"""Generic CSV workspace layered over the unchanged, replayable shopper engine."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import secrets
import shutil
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import csv_data, qim_text, extensions
from .csv_data import file_hash
from .service import Service as LegacyService, InputError, ROOT, checked_id, digest, now, read_json, write_json

PIPELINE = "generic-csv-v1"


class Service(LegacyService):
    def __init__(self, directory, limits=None):
        super().__init__(directory)
        self.limits = limits or csv_data.Limits()
        self.import_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="csv-import")
        self.imports = {}
        self.temporary = self.root / "incoming"
        self.temporary.mkdir(exist_ok=True)
        self.general_engine = {**self.engine_identity, **{
            str(Path(p).relative_to(ROOT)): file_hash(p) for p in
            (__file__, csv_data.__file__, *extensions.code_sources())}}
        for path in (self.root / "datasets").glob("*/dataset.json"):
            info = read_json(path)
            if info.get("status") in ("queued", "parsing"):
                info.update(status="failed", error="服务重启中断了解析，请重新上传")
                write_json(path, info)

    def close(self):
        self.import_pool.shutdown(wait=True)
        super().close()

    def catalog(self):
        return {**self.task.catalog(), **self.limits.json(), "generic_csv": True,
                "methods": [m.catalog() for m in extensions.METHODS.values()],
                "tasks": [t.catalog() for t in extensions.TASKS.values()] +
                         [{"id": "shopper", "name": "电商示例 · 既有冻结模型", "kind": "classification", "configuration": "frozen"}]}

    def dataset(self, dataset_id):
        info = read_json(self._dataset_dir(dataset_id) / "dataset.json")
        if info.get("fields") and "warnings" not in info:
            info["warnings"] = csv_data.import_warnings(info.get("import_options", {}), info.get("preview", []), info["fields"])
        return info

    def import_file(self, source, filename, opts=None):
        opts = csv_data.options(opts or {})
        with self.lock:
            if sum(not f.done() for f in self.imports.values()) >= 4:
                raise InputError("已有多个文件等待解析，请完成后再上传")
            dataset_id = uuid.uuid4().hex
            path = self._dataset_dir(dataset_id)
            path.mkdir()
            shutil.move(str(source), path / "source.csv")
            info = {"id": dataset_id, "kind": PIPELINE, "status": "queued", "progress": 0,
                    "filename": Path(filename).name[:120] or "data.csv", "created_at": now(),
                    "error": None, "import_options": opts}
            write_json(path / "dataset.json", info)
            self.imports[dataset_id] = self.import_pool.submit(self._parse, info, opts)
        return info

    def reimport(self, dataset_id, opts):
        """New immutable parse of saved source; historical datasets stay intact."""
        if not isinstance(opts, dict):
            raise InputError("解析选项必须为对象")
        opts = csv_data.options(opts)
        info = self.dataset(dataset_id)
        if info.get("status") in ("queued", "parsing"):
            raise InputError("请等待当前解析完成")
        with tempfile.NamedTemporaryFile(dir=self.temporary, delete=False) as f:
            temporary = Path(f.name)
        try:
            shutil.copyfile(self._dataset_dir(dataset_id) / "source.csv", temporary)
            return self.import_file(temporary, info["filename"], opts)
        finally:
            temporary.unlink(missing_ok=True)

    def _parse(self, initial, opts):
        info = dict(initial)
        path = self._dataset_dir(info["id"])
        started = time.perf_counter()
        def progress(n):
            if n != info["progress"]:
                info.update(status="parsing", progress=n)
                write_json(path / "dataset.json", info)
        try:
            info.update(status="parsing")
            write_json(path / "dataset.json", info)
            info.update(csv_data.parse_file(path / "source.csv", path, opts, self.limits, progress))
            # The legacy model remains an explicit option, never inferred for arbitrary inputs.
            required = set(self.task.fields + self.task.protected)
            info["shopper_compatible"] = (required <= set(info["columns"]) <= required | {"target", "row_id"}
                                           and info["rows"] <= 10000 and (path / "input.csv").stat().st_size <= 8 * 1024**2)
            info.update(status="ready", progress=100, import_seconds=time.perf_counter() - started)
        except Exception as e:
            info.update(status="failed", error=str(e)[:600])
            for name in ("numeric.bin", "input.csv"):
                (path / name).unlink(missing_ok=True)
        write_json(path / "dataset.json", info)

    def upload(self, raw, filename, opts=None):
        """Convenience for local callers; HTTP uses a streamed temporary file."""
        with tempfile.NamedTemporaryFile(dir=self.temporary, delete=False) as f:
            f.write(raw)
            name = Path(f.name)
        try:
            return self.import_file(name, filename, opts)
        finally:
            name.unlink(missing_ok=True)

    def _ready(self, dataset_id, verify=False):
        info = self.dataset(dataset_id)
        if info.get("status") != "ready":
            raise InputError("数据尚未解析完成或解析失败")
        path = self._dataset_dir(dataset_id)
        if verify and (file_hash(path / "input.csv") != info["sha256"] or
                       file_hash(path / "numeric.bin") != info["numeric_sha256"]):
            raise InputError("输入或数值缓存已改变，拒绝执行原配置")
        return info, csv_data.matrix(path, info)

    def _selection_generic(self, info, data, body):
        column, q = body.get("column"), body.get("strength")
        if column not in info["columns"]:
            raise InputError("请选择存在的水印列")
        if type(q) not in (float, int) or not np.isfinite(q) or not 1e-6 <= q <= 1e6:
            raise InputError("嵌入步长需在 0.000001 到 1000000 之间")
        label, id_column = body.get("label_column") or None, body.get("id_column") or None
        protected = body.get("protected_columns", [])
        if not isinstance(protected, list) or any(not isinstance(c, str) or c not in info["columns"] for c in protected):
            raise InputError("保护列配置无效")
        if any(c and c not in info["columns"] for c in (label, id_column)) or (label and label == id_column):
            raise InputError("标签和 ID 列必须存在且不同")
        if column in {*protected, label, id_column}:
            raise InputError("水印列不能是标签、ID 或保护列")
        field = info["fields"][info["columns"].index(column)]
        if field["kind"] not in ("integer", "number") or field["missing"] or field["nonfinite"]:
            raise InputError("水印列需为无缺失的有限数值")
        if field["binary"]:
            raise InputError("0/1 指示列不作为水印载体，请选择其他数值列")
        integer = body.get("preserve_integer", field["kind"] == "integer")
        if type(integer) is not bool or (integer and (field["kind"] != "integer" or q != int(q))):
            raise InputError("保持整数时，请选择整数列并使用整数步长")
        extensions.method(body.get("method", "QIM")).validate(field, q, integer)
        bounds = body.get("bounds", [None, None])
        if not isinstance(bounds, list) or len(bounds) != 2 or any(
                v is not None and (type(v) not in (int, float) or not np.isfinite(v)) for v in bounds):
            raise InputError("数值上下界需为有限数值或留空")
        if all(v is not None for v in bounds) and bounds[0] >= bounds[1]:
            raise InputError("数值下界必须小于上界")
        values = data[:, info["columns"].index(column)]
        if np.max(np.abs(values)) > 1e12 or np.max(np.abs(values / q)) >= 2**45:
            raise InputError("数值过大或步长相对数值过小，无法保证量化精度")
        eligible = np.ones(len(values), dtype=bool)
        for bound, lower in zip(bounds, (True, False)):
            if bound is not None:
                if np.any(values < bound) if lower else np.any(values > bound):
                    raise InputError("原始数据已超出指定上下界，请调整约束")
                eligible &= values >= bound + q if lower else values <= bound - q
        return np.flatnonzero(eligible), {"label_column": label, "id_column": id_column,
                 "protected_columns": sorted(set(protected)), "preserve_integer": integer, "bounds": bounds}

    def inspect_capacity(self, body):
        if not isinstance(body, dict):
            raise InputError("容量配置必须为对象")
        if "task" in body and not isinstance(body["task"], dict):
            raise InputError("下游任务配置必须为对象")
        info = self.dataset(body.get("dataset_id"))
        if info.get("kind") != PIPELINE or body.get("task", {}).get("id") == "shopper":
            return super().inspect_capacity(body)
        info, data = self._ready(info["id"])
        selected, _ = self._selection_generic(info, data, body)
        repeat = body.get("repetition", 3)
        return {"carrier_cells": len(selected), "max_payload_bytes": extensions.method(body.get("method", "QIM")).capacity(len(selected), repeat),
                "repetition": repeat, "overhead_bytes": qim_text.OVERHEAD_BYTES}

    def _check_engine(self, config):
        if config["engine"] != self.general_engine or any(file_hash(ROOT / p) != sha for p, sha in self.general_engine.items()):
            raise InputError("实现版本已改变，请重启服务并创建新配置")

    def submit(self, body):
        if not isinstance(body, dict):
            raise InputError("运行配置必须为对象")
        if "task" in body and not isinstance(body["task"], dict):
            raise InputError("下游任务配置必须为对象")
        source_id = body.get("source_run_id")
        old = None
        if source_id:
            if set(body) != {"source_run_id"}:
                raise InputError("重放不能同时修改参数")
            old = read_json(self._run_dir(source_id) / "config.json")
            if old.get("pipeline") != PIPELINE:
                return super().submit(body)
            self._check_engine(old)
            for name, sha in old.get("model_artifacts", {}).items():
                if file_hash(self._run_dir(source_id) / name) != sha:
                    raise InputError("原模型或测试划分已改变，拒绝重放")
            body = {k: old[k] for k in ("method", "dataset_id", "column", "strength", "message", "repetition", "task",
                    "label_column", "id_column", "protected_columns", "preserve_integer", "bounds")}
        info = self.dataset(body.get("dataset_id"))
        if info.get("kind") != PIPELINE:
            return super().submit(body)
        if body.get("task", {}).get("id") == "shopper":
            if body.get("method", "QIM") != "QIM":
                raise InputError("既有冻结电商流程仅支持 QIM，请改用通用分类任务")
            if not info.get("shopper_compatible"):
                raise InputError("当前数据与电商模型字段协议不匹配")
            return super().submit({k: v for k, v in body.items() if k in
                                  {"dataset_id", "column", "strength", "message", "repetition"}})
        allowed = {"dataset_id", "column", "strength", "message", "repetition", "task", "label_column",
                   "id_column", "protected_columns", "preserve_integer", "bounds", "method", "evaluation_run_id"}
        if set(body) - allowed:
            raise InputError("运行配置含未知字段")
        info, data = self._ready(info["id"])
        selected, roles = self._selection_generic(info, data, body)
        adapter = extensions.task(body.get("task", {"id": "none"}))
        task = adapter.validate(info, body.get("task", {"id": "none"}))
        if task["id"] != "none":
            if task["label"] != roles["label_column"]:
                raise InputError("任务标签必须与字段配置中的标签列一致")
            if roles["id_column"] in task["features"]:
                raise InputError("ID 列不能作为任务特征")
        evaluation_id = body.get("evaluation_run_id")
        if evaluation_id:
            if old or task["id"] == "none":
                raise InputError("模型复用需配置下游任务，且不能与重放混用")
            reference = self.report(evaluation_id)["configuration"]
            self._check_engine(reference)
            if reference["dataset_id"] != info["id"] or reference["input_sha256"] != info["sha256"] or reference["task"] != task:
                raise InputError("跨方法比较必须使用相同数据、目标、特征、种子和测试比例")
            required = set(adapter.artifacts) - {"predictions.csv"}
            if set(reference.get("model_artifacts", {})) != required:
                raise InputError("参照运行未保存完整模型与划分")
            for name, sha in reference["model_artifacts"].items():
                if file_hash(self._run_dir(evaluation_id) / name) != sha:
                    raise InputError("参照模型或划分已改变")
        payload = qim_text.encode_message(body.get("message", "数据水印演示"))
        repetition = body.get("repetition", 3)
        watermark = qim_text.framing(len(payload), repetition)
        if len(selected) < watermark["coded_bits"]:
            raise InputError(f"水印容量不足：需 {watermark['coded_bits']} 个载体，当前有 {len(selected)} 个")
        key = (self.root / "keys" / (checked_id(source_id) + ".bin")).read_bytes() if source_id else secrets.token_bytes(32)
        with self.lock:
            if sum(not f.done() for f in self.futures.values()) >= 16:
                raise InputError("任务队列已满")
            run_id = uuid.uuid4().hex
            path = self._run_dir(run_id)
            path.mkdir()
            key_path = self.root / "keys" / (run_id + ".bin")
            with key_path.open("xb") as f:
                os.chmod(key_path, 0o600)
                f.write(key)
            np.save(path / "carrier_rows.npy", selected)
            config = {"pipeline": PIPELINE, "dataset_id": info["id"], "input_sha256": info["sha256"],
                      "column": body["column"], "strength": float(body["strength"]), "message": payload.decode("utf-8"),
                      "method": body.get("method", "QIM"), "key_id": digest(key)[:16], "watermark": watermark, "repetition": repetition,
                      "numeric_protocol": extensions.method(body.get("method", "QIM")).numeric_protocol(roles["preserve_integer"]),
                      "task": task, **roles, "engine": self.general_engine, "source_run_id": source_id,
                      "carrier_rows_file": "carrier_rows.npy", "carrier_rows_sha256": file_hash(path / "carrier_rows.npy")}
            if old:
                config["replay_model_artifacts"] = old.get("model_artifacts", {})
                if old.get("evaluation_run_id"):
                    config["evaluation_run_id"] = old["evaluation_run_id"]
            if evaluation_id:
                config["evaluation_run_id"] = evaluation_id
                config["replay_model_artifacts"] = reference["model_artifacts"]
            write_json(path / "config.json", config)
            state = {"id": run_id, "dataset_id": info["id"], "filename": info["filename"], "status": "queued",
                     "stage": "queued", "progress": 0, "created_at": now(), "updated_at": now(), "error": None,
                     "column": body["column"], "strength": float(body["strength"]), "source_run_id": source_id}
            write_json(path / "state.json", state)
            self.futures[run_id] = self.pool.submit(self._execute_generic, run_id, config, key)
        return state

    def _codec(self, config):
        return extensions.method(config.get("method", "QIM")).codec(config)

    def _extract_generic(self, values, key, config):
        extracted = self._codec(config).extract(values, key, config["strength"], config["watermark"])
        return qim_text.evaluate_extraction(extracted, config["message"].encode("utf-8"), config["repetition"])

    def _execute_generic(self, run_id, config, key):
        started = time.perf_counter()
        path = self._run_dir(run_id)
        try:
            self._update(run_id, status="running", stage="embedding", progress=10)
            self._check_engine(config)
            info, data = self._ready(config["dataset_id"], verify=True)
            if info["sha256"] != config["input_sha256"]:
                raise InputError("输入版本已改变")
            dataset_path = self._dataset_dir(info["id"])
            selected = np.load(path / "carrier_rows.npy", allow_pickle=False)
            j = info["columns"].index(config["column"])
            original = np.array(data[:, j])
            t = time.perf_counter()
            values = self._codec(config).embed(original[selected], config["message"].encode("utf-8"), key,
                                               config["strength"], config["repetition"])
            changed = original.copy()
            changed[selected] = values
            shutil.copyfile(dataset_path / "input.csv", path / "original.csv")
            with (dataset_path / "input.csv").open(encoding="utf-8", newline="") as src, \
                    (path / "watermarked.csv").open("w", encoding="utf-8", newline="") as dst:
                reader, writer = csv.reader(src), csv.writer(dst)
                writer.writerow(next(reader))
                for i, row in enumerate(reader):
                    if changed[i] != original[i]:
                        row[j] = str(int(changed[i])) if config["preserve_integer"] else format(changed[i], ".17g")
                    writer.writerow(row)
            embed_seconds = time.perf_counter() - t
            self._update(run_id, stage="detecting", progress=40)
            t = time.perf_counter()
            # The persisted file is authoritative for both extraction and task inference.
            marked = csv_data.read_column(path / "watermarked.csv", config["column"], info["rows"], info["columns"])
            protected_unchanged = True
            with (path / "original.csv").open(encoding="utf-8", newline="") as a, \
                    (path / "watermarked.csv").open(encoding="utf-8", newline="") as b:
                for left, right in zip(csv.reader(a), csv.reader(b), strict=True):
                    if left[:j] != right[:j] or left[j + 1:] != right[j + 1:]:
                        protected_unchanged = False
                        break
            if not protected_unchanged:
                raise InputError("成品的非水印列发生变化，停止评价")
            detection = {"watermarked": self._extract_generic(marked[selected], key, config),
                         "original": self._extract_generic(original[selected], key, config),
                         "wrong_key": self._extract_generic(marked[selected], hashlib.sha256(key + b"negative-control").digest(), config)}
            timings = {"embedding_seconds": embed_seconds, "detection_controls_seconds": time.perf_counter() - t}
            extra = set()
            adapter = extensions.task(config["task"])
            if config["task"]["id"] == "none":
                model = {"id": "none", "name": "未配置下游任务", "model_sha256": None, "trained_in_this_run": False}
                task = {"status": "not_requested", "original": None, "watermarked": None, "delta": None,
                        "label_status": "not_evaluated", "evaluation_rows": 0, "prediction_changed_count": None,
                        "prediction_changed_fraction": None, "score_mae": None, "changed_examples": []}
            else:
                reference_id = config.get("source_run_id") or config.get("evaluation_run_id")
                old_path = self._run_dir(reference_id) if reference_id else None
                for name, sha in config.get("replay_model_artifacts", {}).items():
                    if file_hash(old_path / name) != sha:
                        raise InputError("重放模型或划分版本已改变")
                model, task, task_timings = adapter.evaluate(dataset_path, info, data, marked,
                    config["column"], config["task"], path,
                    lambda stage, progress: self._update(run_id, stage=stage, progress=progress), old_path)
                timings.update(task_timings)
                extra = set(adapter.artifacts)
                config["model_artifacts"] = {name: file_hash(path / name) for name in extra - {"predictions.csv"}}
                write_json(path / "config.json", config)
            task.update(kind=adapter.kind, metric_schema=list(adapter.metrics))
            if config.get("evaluation_run_id"):
                task["evaluation_run_id"] = config["evaluation_run_id"]
            with (path / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["metric", "original", "watermarked", "delta", "unit"])
                for metric in adapter.metrics:
                    w.writerow([metric["id"], *[(task[k] or {}).get(metric["id"], "") for k in ("original", "watermarked", "delta")], metric["unit"]])
            with (path / "watermark_metrics.csv").open("w", encoding="utf-8", newline="") as f:
                fields = ["reference_message", "extracted_text", "payload_bits", "payload_bit_errors", "payload_ber", "coded_ber", "crc_pass"]
                w = csv.writer(f)
                w.writerow(["case", *fields])
                for case, result in detection.items():
                    w.writerow([case, *[result[k] for k in fields]])
            extracted = detection["watermarked"]
            (path / "extracted_watermark.bin").write_bytes(bytes.fromhex(extracted["payload_hex"]))
            if extracted["utf8_valid"]:
                (path / "extracted_watermark.txt").write_text(extracted["extracted_text"], encoding="utf-8")
                extra.add("extracted_watermark.txt")
            diff = marked - original
            timings["total_seconds"] = time.perf_counter() - started
            report = {"id": run_id, "created_at": now(), "dataset": info, "configuration": config,
                      "model": model, "task": task, "detection": detection, "artifact_sha256": file_hash(path / "watermarked.csv"),
                      "timings": timings, "scope": "watermark all eligible rows; task uses saved clean-trained model and held-out rows only",
                      "distortion": {"column": config["column"], "scope": "all_uploaded_rows", "rmse": float(np.sqrt(np.mean(diff**2))),
                        "max_abs": float(np.abs(diff).max()), "modified_rows": int(np.count_nonzero(diff)),
                        "carrier_rows": len(selected), "total_rows": len(original), "protected_columns_unchanged": protected_unchanged,
                        "integer_preserved": bool(np.equal(marked, np.rint(marked)).all()) if config["preserve_integer"] else None},
                      "downloads": sorted(extra | {"original.csv", "watermarked.csv", "source.csv", "report.json", "report.html", "metrics.csv",
                                    "watermark_metrics.csv", "extracted_watermark.bin", "verification.json", "carrier_rows.npy"})}
            if config.get("evaluation_run_id"):
                reference = self.report(config["evaluation_run_id"])
                report["comparison"] = {"run_id": reference["id"], "method": reference["configuration"]["method"],
                    "strength": reference["configuration"]["strength"], "column": reference["configuration"]["column"],
                    "payload_ber": reference["detection"]["watermarked"]["payload_ber"],
                    "distortion_rmse": reference["distortion"]["rmse"], "watermarked": reference["task"]["watermarked"],
                    "model_sha256": reference["model"]["model_sha256"],
                    "test_rows_sha256": config["model_artifacts"]["test_rows.npy"]}
            write_json(path / "verification.json", {"column": config["column"], "strength": config["strength"],
                       "method": config["method"], "numeric_protocol": config["numeric_protocol"], "watermark": config["watermark"],
                       "carrier_rows_file": "carrier_rows.npy", "carrier_rows_sha256": config["carrier_rows_sha256"],
                       "row_count": info["rows"], "artifact_sha256": report["artifact_sha256"],
                       "order_policy": "preserve exported UTF-8 CSV headers and row order; server retains key"})
            self._update(run_id, stage="reporting", progress=95)
            write_json(path / "report.json", report)
            (path / "report.html").write_text(self._generic_html(report), encoding="utf-8")
            self._update(run_id, status="completed", stage="completed", progress=100)
        except Exception as e:
            self._update(run_id, status="failed", stage="failed", error=str(e)[:600])

    def _generic_html(self, r):
        esc = html.escape
        rows = "".join(f"<tr><td>{k}</td><td>{(r['task']['original'] or {}).get(k, '未评价')}</td>"
                       f"<td>{(r['task']['watermarked'] or {}).get(k, '未评价')}</td><td>{(r['task']['delta'] or {}).get(k, '未评价')}</td></tr>"
                       for k in [m["id"] for m in r["task"].get("metric_schema", [])])
        watermarks = "".join(f"<h3>{esc(case)}</h3><pre>{esc(d['extracted_text'] or d['payload_hex'])}</pre>"
                            f"<p>消息 BER：{d['payload_ber']}；错误位：{d['payload_bit_errors']} / {d['payload_bits']}</p>"
                            for case, d in r["detection"].items())
        return f'''<!doctype html><meta charset="utf-8"><title>水印与任务联合报告</title>
<style>body{{font:16px/1.8 system-ui;max-width:960px;margin:40px auto;padding:20px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f7f7;padding:16px}}td,th{{padding:12px;border-bottom:1px solid #ccc}}table{{width:100%}}</style>
<h1>{esc(r['dataset']['filename'])}</h1><p>上传 {r['dataset']['rows']} 行；任务评分 {r['task']['evaluation_rows']} 行。
CSV 统一为 UTF-8、逗号分隔和显式表头；以转换后的原始文件为对照。</p>
<h2>参考水印消息</h2><pre>{esc(r['configuration']['message'])}</pre>{watermarks}
<h2>下游任务对照</h2><p>{esc(r['model']['name'])}。任务只在原始训练集拟合，固定模型后在同一测试集做两侧推理；无任务时不计算任务指标。回归 MAE、RMSE 越小越好，R² 越大越好；R² 为 null 表示未定义。</p>
<table><tr><th>指标</th><th>原始</th><th>含水印</th><th>差值</th></tr>{rows}</table>
<h2>配置、划分与数据变化</h2><pre>{esc(json.dumps({k:r[k] for k in ('configuration','model','task','distortion','timings','artifact_sha256')}, ensure_ascii=False, indent=2))}</pre>'''

    def download_path(self, run_id, filename):
        report = self.report(run_id)
        if filename not in report["downloads"] or Path(filename).name != filename:
            raise InputError("不允许下载该文件")
        if filename == "source.csv":
            return self._dataset_dir(report["dataset"]["id"]) / "source.csv"
        return self._run_dir(run_id) / filename

    def download(self, run_id, filename):
        return self.download_path(run_id, filename).read_bytes()

    def detect_file(self, run_id, source):
        report = self.report(run_id)
        config = report["configuration"]
        if config.get("pipeline") != PIPELINE:
            if source.stat().st_size > 8 * 1024**2:
                raise InputError("旧版电商运行的核验文件仍限 8 MiB")
            return super().detect_upload(run_id, source.read_bytes())
        self._check_engine(config)
        path = self._run_dir(run_id)
        if file_hash(path / "carrier_rows.npy") != config["carrier_rows_sha256"]:
            raise InputError("核验位置记录已改变")
        values = csv_data.read_column(source, config["column"], report["dataset"]["rows"], report["dataset"]["columns"])
        selected = np.load(path / "carrier_rows.npy", allow_pickle=False)
        key = (self.root / "keys" / (checked_id(run_id) + ".bin")).read_bytes()
        sha = file_hash(source)
        return {"run_id": run_id, "detection": self._extract_generic(values[selected], key, config),
                "input_sha256": sha, "same_artifact": sha == report["artifact_sha256"], "classification_executed": False}

    def detect_upload(self, run_id, raw):
        with tempfile.NamedTemporaryFile(dir=self.temporary, delete=False) as f:
            f.write(raw)
            path = Path(f.name)
        try:
            return self.detect_file(run_id, path)
        finally:
            path.unlink(missing_ok=True)
