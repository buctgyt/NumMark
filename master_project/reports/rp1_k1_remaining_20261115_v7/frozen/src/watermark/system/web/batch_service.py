"""Persistent parameter sweeps over the unchanged single-run computation engine.

Each point has an independently saved random watermark key. The model, split,
clean predictions, dataset, target and watermark message are shared. This is a
single-trial engineering comparison, not a multi-seed statistical benchmark.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import extensions, qim_text
from .csv_data import file_hash
from .general_service import Service as SingleService, PIPELINE
from .service import InputError, checked_id, now, read_json, write_json, ROOT

MAX_VARIANTS = 20
TERMINAL = {"completed", "failed", "skipped", "interrupted"}
COMMON_FIELDS = {"dataset_id", "column", "strength", "message", "repetition", "task", "label_column",
                 "id_column", "protected_columns", "preserve_integer", "bounds", "method", "evaluation_run_id"}
KEY_POLICY = "independent_saved_random_key_per_variant"


def paired_predictions_hash(path):
    """Bind the actual scoring rows, true targets and clean predictions, not just counts."""
    result = hashlib.sha256()
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = ["row_index", "target", "original_prediction"]
        for row in reader:
            result.update(json.dumps([row[k] for k in fields], ensure_ascii=False, separators=(",", ":")).encode())
            result.update(b"\n")
    return result.hexdigest()


def binding(report, path):
    return {"dataset_id": report["configuration"]["dataset_id"],
            "input_sha256": report["configuration"]["input_sha256"],
            "task": report["configuration"]["task"], "model_sha256": report["model"]["model_sha256"],
            "model_artifacts": report["configuration"]["model_artifacts"],
            "original_metrics": report["task"]["original"],
            "evaluation_rows": report["task"]["evaluation_rows"],
            "scoring_rows_targets_clean_predictions_sha256": paired_predictions_hash(path / "predictions.csv")}


class Service(SingleService):
    def __init__(self, directory, limits=None):
        super().__init__(directory, limits)
        self.batch_root = self.root / "batches"
        self.batch_root.mkdir(exist_ok=True)
        self.batch_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="watermark-batch")
        self.batch_futures = {}
        self.batch_engine = {str(Path(__file__).relative_to(ROOT)): file_hash(__file__)}
        for path in self.batch_root.glob("*/batch.json"):
            batch = read_json(path)
            if batch["status"] in ("queued", "running"):
                # Preserve completed rows and mark every unfinished point explicitly.
                for row in batch["variants"]:
                    if row["status"] not in TERMINAL:
                        row.update(status="interrupted", error="服务重启中断此参数组，请新建批次重试")
                batch.update(status="interrupted", error="服务重启中断批次；已完成结果仍可查看", updated_at=now())
                self._save_batch(batch)

    def close(self):
        # Coordinators can still submit single runs while draining the batch queue.
        self.batch_pool.shutdown(wait=True)
        super().close()

    def catalog(self):
        from .examples import example_catalog
        return {**super().catalog(), "batch_experiments": {"max_variants": MAX_VARIANTS,
                "key_policy": KEY_POLICY}, "examples": example_catalog()}

    def _batch_dir(self, batch_id):
        return self.batch_root / checked_id(batch_id)

    def _save_batch(self, batch):
        batch["updated_at"] = now()
        write_json(self._batch_dir(batch["id"]) / "batch.json", batch)

    def batches(self):
        batches = [read_json(p) for p in self.batch_root.glob("*/batch.json")]
        return [{k: b[k] for k in ("id", "filename", "created_at", "updated_at", "status", "error")} |
                {"total": len(b["variants"]), "completed": sum(r["status"] == "completed" for r in b["variants"]),
                 "column": b["configuration"]["column"]}
                for b in sorted(batches, key=lambda b: b["created_at"], reverse=True)]

    def batch(self, batch_id):
        batch = read_json(self._batch_dir(batch_id) / "batch.json")
        for row in batch["variants"]:
            if row["status"] == "running" and row["run_id"]:
                live = self.state(row["run_id"])
                row["progress"], row["stage"] = live["progress"], live["stage"]
        return batch

    def inspect_batch(self, body):
        if not isinstance(body, dict) or set(body) != {"configuration", "qim_strengths", "include_lsb"}:
            raise InputError("批量配置需包含 configuration、qim_strengths、include_lsb")
        common, strengths, include_lsb = body["configuration"], body["qim_strengths"], body["include_lsb"]
        if not isinstance(common, dict) or set(common) - COMMON_FIELDS:
            raise InputError("批量公共配置含未知字段或无效格式")
        if type(include_lsb) is not bool or not isinstance(strengths, list):
            raise InputError("请填写 QIM 步长列表和是否加入 LSB")
        if not 1 <= len(strengths) <= MAX_VARIANTS or len(strengths) + int(include_lsb) > MAX_VARIANTS:
            raise InputError(f"每批需 1–{MAX_VARIANTS} 组参数（包括 LSB）")
        if any(type(q) not in (int, float) for q in strengths):
            raise InputError("QIM 步长必须为数值")
        if len(set(strengths)) != len(strengths):
            raise InputError("QIM 步长不能重复")
        info, data = self._ready(common.get("dataset_id"))
        if info.get("kind") != PIPELINE:
            raise InputError("批量实验需使用通用 CSV 数据")
        adapter = extensions.task(common.get("task"))
        if adapter.kind not in ("classification", "regression"):
            raise InputError("批量联合对比请选择通用分类或回归任务")
        task = adapter.validate(info, common["task"])
        payload = qim_text.encode_message(common.get("message", "数据水印演示"))
        repeat = common.get("repetition", 3)
        frame = qim_text.framing(len(payload), repeat)
        common = {**common, "task": task, "message": payload.decode(), "repetition": repeat}
        variants = []
        for method, q in [("QIM", q) for q in strengths] + ([("LSB", 1)] if include_lsb else []):
            config = {**common, "method": method, "strength": q}
            try:
                selected, roles = self._selection_generic(info, data, config)
                if task["label"] != roles["label_column"]:
                    raise InputError("任务目标需与字段配置中的标签列一致")
                if roles["id_column"] in task["features"]:
                    raise InputError("ID 列不能作为任务特征")
                if len(selected) < frame["coded_bits"]:
                    raise InputError(f"容量不足：需 {frame['coded_bits']} 个载体，当前 {len(selected)} 个")
            except InputError as e:
                raise InputError(f"{method} 步长 {q}：{e}") from e
            variants.append({"method": method, "strength": float(q), "carrier_rows": len(selected),
                             "max_payload_bytes": extensions.method(method).capacity(len(selected), repeat)})
            common.update(roles)
        reference_id = common.get("evaluation_run_id")
        if reference_id:
            ref = self.report(reference_id)["configuration"]
            self._check_engine(ref)
            if ref["dataset_id"] != info["id"] or ref["input_sha256"] != info["sha256"] or ref["task"] != task:
                raise InputError("批量比较必须复用相同数据、目标、特征、种子和划分")
            required = set(adapter.artifacts) - {"predictions.csv"}
            if set(ref.get("model_artifacts", {})) != required or any(
                    file_hash(self._run_dir(reference_id) / name) != sha for name, sha in ref["model_artifacts"].items()):
                raise InputError("参照模型或划分已改变")
        from .examples import source_provenance
        return {"configuration": common, "variants": variants, "total": len(variants),
                "filename": info["filename"], "dataset_rows": info["rows"], "input_sha256": info["sha256"],
                "metric_schema": list(adapter.metrics), "task_kind": adapter.kind,
                "provenance": source_provenance(info["source_sha256"]),
                "key_policy": KEY_POLICY, "watermark_feature_used": common["column"] in task["features"]}

    def submit_batch(self, body):
        checked = self.inspect_batch(body)  # Validate every point before creating any run.
        with self.lock:
            if sum(not f.done() for f in self.batch_futures.values()) >= 4:
                raise InputError("批量队列已满，请等待已有批次完成")
            batch_id = uuid.uuid4().hex
            self._batch_dir(batch_id).mkdir()
            batch = {**checked, "id": batch_id, "created_at": now(), "updated_at": now(),
                     "status": "queued", "error": None, "baseline": None,
                     "reference_run_id": checked["configuration"].get("evaluation_run_id"),
                     "batch_engine": self.batch_engine, "compute_engine": self.general_engine,
                     "protocol": checked.get("protocol", "shared-clean-model-holdout-single-trial-v1")}
            batch["variants"] = [{**r, "index": i + 1, "status": "queued", "run_id": None, "error": None}
                                 for i, r in enumerate(checked["variants"])]
            self._save_batch(batch)
            self.batch_futures[batch_id] = self.batch_pool.submit(self._execute_batch, batch_id)
        return batch

    def _execute_batch(self, batch_id):
        batch = self.batch(batch_id)
        started = time.perf_counter()
        try:
            batch["status"] = "running"
            self._save_batch(batch)
            if batch["reference_run_id"]:
                ref = self.report(batch["reference_run_id"])
                batch["baseline"] = self._baseline(ref)
            for row in batch["variants"]:
                try:
                    config = {**batch["configuration"], "method": row["method"], "strength": row["strength"]}
                    if batch["reference_run_id"]:
                        config["evaluation_run_id"] = batch["reference_run_id"]
                    run = self.submit(config)
                    row.update(status="running", run_id=run["id"])
                    self._save_batch(batch)
                    self.futures[run["id"]].result()
                    state = self.state(run["id"])
                    if state["status"] != "completed":
                        raise InputError(state.get("error") or "参数组未完成")
                    report = self.report(run["id"])
                    current_binding = binding(report, self._run_dir(run["id"]))
                    if not batch["baseline"]:
                        batch["baseline"] = self._baseline(report)
                        batch["reference_run_id"] = run["id"]
                    if current_binding != batch["baseline"]["binding"]:
                        raise InputError("模型、测试行、目标或原始预测不一致，禁止纳入联合对比")
                    row.update(status="completed", paired_verified=True,
                        detection=report["detection"]["watermarked"], distortion=report["distortion"],
                        task= {k: report["task"][k] for k in ("original", "watermarked", "delta", "evaluation_rows", "watermark_feature_used")},
                        timings=report["timings"], trained_in_this_run=report["model"]["trained_in_this_run"],
                        model_sha256=report["model"]["model_sha256"],
                        test_rows_sha256=report["configuration"]["model_artifacts"]["test_rows.npy"],
                        scoring_rows_targets_clean_predictions_sha256=current_binding["scoring_rows_targets_clean_predictions_sha256"],
                        key_id=report["configuration"]["key_id"], artifact_sha256=report["artifact_sha256"])
                except Exception as e:
                    row.update(status="failed", error=str(e)[:600])
                    if not batch["baseline"]:
                        for pending in batch["variants"]:
                            if pending["status"] == "queued":
                                pending.update(status="skipped", error="首组未能建立参照模型，本批停止执行")
                        break
                finally:
                    self._save_batch(batch)
            completed = sum(r["status"] == "completed" for r in batch["variants"])
            batch["status"] = "completed" if completed == len(batch["variants"]) else "partial" if completed else "failed"
            if batch["status"] != "completed":
                batch["error"] = "部分参数未完成，请查看各组错误；缺失结果不计为零"
        except Exception as e:
            batch.update(status="failed", error=str(e)[:600])
            for row in batch["variants"]:
                if row["status"] not in TERMINAL:
                    row.update(status="skipped", error="批次停止执行")
        finally:
            batch["wall_seconds"] = time.perf_counter() - started
            self._save_batch(batch)

    def _baseline(self, report):
        return {"run_id": report["id"], "metrics": report["task"]["original"],
                "model": report["model"], "binding": binding(report, self._run_dir(report["id"]))}

    def batch_export(self, batch_id, filename):
        batch = self.batch(batch_id)
        if filename == "comparison.json":
            return (json.dumps(batch, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
        if filename != "comparison.csv":
            raise InputError("不允许下载该批量文件")
        out = io.StringIO(newline="")
        metrics = [m["id"] for m in batch["metric_schema"]]
        fields = ["index", "method", "strength", "status", "run_id", "extracted_text", "payload_ber",
                  "distortion_rmse", "max_abs", "carrier_rows", "evaluation_rows", "embedding_seconds",
                  "detection_controls_seconds", "training_seconds", "total_seconds", "trained_in_this_run",
                  "model_sha256", "test_rows_sha256", "key_id", "error"]
        fields += [f"{side}_{m}" for m in metrics for side in ("original", "watermarked", "delta")]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for row in batch["variants"]:
            result = {k: row.get(k) for k in fields}
            if row["status"] == "completed":
                result.update(extracted_text=row["detection"]["extracted_text"], payload_ber=row["detection"]["payload_ber"],
                              distortion_rmse=row["distortion"]["rmse"], max_abs=row["distortion"]["max_abs"],
                              evaluation_rows=row["task"]["evaluation_rows"])
                result.update({k: row["timings"].get(k) for k in fields if k.endswith("_seconds")})
                result.update({f"{side}_{m}": row["task"][side].get(m) for m in metrics for side in ("original", "watermarked", "delta")})
            # Preserve numbers as numbers; quote only potentially executable text for spreadsheet export.
            writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
                             for k, v in result.items()})
        return ("\ufeff" + out.getvalue()).encode("utf-8")

    def import_example(self, example_id):
        from .examples import load_example
        import shutil
        import tempfile
        source, manifest = load_example(example_id)
        with tempfile.NamedTemporaryFile(dir=self.temporary, delete=False) as f:
            temporary = Path(f.name)
        try:
            shutil.copyfile(source, temporary)
            info = self.import_file(temporary, source.name, {"header": "yes"})
            return {"dataset": info, "preset": manifest["preset"], "provenance": manifest["provenance"]}
        finally:
            temporary.unlink(missing_ok=True)
