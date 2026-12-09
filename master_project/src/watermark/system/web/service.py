"""CSV -> existing QIM -> saved-file detection -> frozen classifier.

The classifier and QIM implementations remain in their original modules.
Only registered model assets are loaded; uploaded files are data, never code.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import re
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from watermark.benchmark.common import legacy
from watermark.benchmark.numerical_tabular_v1 import _predict, metrics
from . import qim_text

ROOT = Path(__file__).resolve().parents[4]
ASSETS = ROOT / "data/derived/numerical_expansion_v1/online_shoppers"
MODEL_ID = "online_shoppers_ridge_v1"
MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 10000
ID_RE = re.compile(r"^[a-f0-9]{32}$")
DOWNLOADS = {"original.csv", "watermarked.csv", "predictions.csv", "metrics.csv",
             "report.json", "report.html", "verification.json", "watermark_metrics.csv",
             "extracted_watermark.txt", "extracted_watermark.bin"}


class InputError(ValueError):
    pass


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    return digest(path.read_bytes())


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_id(value: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise InputError("无效的记录编号")
    return value


@dataclass
class Table:
    headers: list[str]
    rows: list[list[str]]
    numeric: np.ndarray
    encoded: np.ndarray
    labels: np.ndarray | None


class ShopperTask:
    """Registered train-only scaler, ridge classifier, and categorical vocabulary."""

    def __init__(self, assets: Path = ASSETS):
        self.assets = Path(assets)
        self.meta = read_json(self.assets / "metadata.json")
        self.fields = self.meta["field_names"]
        self.protected = self.meta["protected_fields"][:8]
        self.vocab = self.meta["protected_encoding"]["categories"]
        with np.load(self.assets / "model.npz", allow_pickle=False) as z:
            self.model = {k: z[k].copy() for k in z.files}
        self.model_sha = file_digest(self.assets / "model.npz")
        self.metadata_sha = file_digest(self.assets / "metadata.json")
        self.editable = [self.fields[i] for i in range(len(self.fields))
                         if i not in self.meta["integer_columns"]]

    def identity(self):
        if (file_digest(self.assets / "model.npz") != self.model_sha or
                file_digest(self.assets / "metadata.json") != self.metadata_sha):
            raise InputError("登记模型或字段协议已改变，请重启服务后创建新运行")
        return {"id": MODEL_ID, "model_sha256": self.model_sha,
                "metadata_sha256": self.metadata_sha,
                "name": "购买意向分类 · 冻结 Ridge",
                "protocol": "fixed_clean_model_inference", "trained_in_this_run": False,
                "classes": self.model["classes"].tolist()}

    def catalog(self):
        return {"model": self.identity(), "numeric_columns": self.fields,
                "protected_columns": self.protected, "editable_columns": self.editable,
                "label_column": "target", "label_values": [0, 1],
                "optional_columns": ["target", "row_id"], "max_rows": MAX_ROWS,
                "max_bytes": MAX_BYTES,
                "default_column": "ProductRelated_Duration", "default_strength": 10.0,
                "source": {"name": self.meta["name"], "url": self.meta["source_page"],
                           "license": self.meta["license"], "attribution": self.meta["attribution"]},
                "watermark": {"name": "QIM", "protocol": qim_text.PROTOCOL,
                              "encoding": "UTF-8", "default_message": "数据水印演示",
                              "max_payload_bytes": qim_text.MAX_PAYLOAD_BYTES,
                              "overhead_bytes": qim_text.OVERHEAD_BYTES,
                              "repetitions": list(qim_text.REPETITIONS), "default_repetition": 3}}

    def parse(self, raw: bytes) -> Table:
        if not raw or len(raw) > MAX_BYTES:
            raise InputError("CSV 为空或超过 8 MB")
        try:
            text = raw.decode("utf-8-sig")
            if "\x00" in text:
                raise InputError("CSV 含有非法空字符")
            reader = csv.reader(io.StringIO(text, newline=""), strict=True)
            headers = next(reader)
            if not headers or len(headers) != len(set(headers)):
                raise InputError("CSV 表头为空或有重复字段")
            required = self.fields + self.protected
            missing = set(required) - set(headers)
            extra = set(headers) - set(required) - {"target", "row_id"}
            if missing or extra:
                raise InputError("字段不匹配。缺少：" + ", ".join(sorted(missing)) +
                                 "；未知：" + ", ".join(sorted(extra)))
            rows = []
            for row in reader:
                if len(row) != len(headers) or any(len(v) > 256 for v in row):
                    raise InputError(f"CSV 第 {reader.line_num} 行列数不一致或单元格过长")
                rows.append(row)
                if len(rows) > MAX_ROWS:
                    raise InputError("首版最多支持 10,000 行")
            if not rows:
                raise InputError("CSV 没有数据行")
            values = np.array([[float(row[headers.index(f)]) for f in self.fields]
                               for row in rows], dtype=float)
            if not np.isfinite(values).all():
                raise InputError("数值字段必须为有限值，不能含缺失值、NaN 或 Infinity")
            if np.max(np.abs(values)) > 1e12:
                raise InputError("数值超出本模型的输入范围")
            integers = self.meta["integer_columns"]
            if np.any(values < 0) or np.any(values[:, integers] != np.rint(values[:, integers])):
                raise InputError("数值列需非负，页面访问计数需为整数")
            if np.any(values[:, [6, 7]] > 1):
                raise InputError("BounceRates 与 ExitRates 必须在 0 到 1 之间")
            encoded = []
            for field, vocab in zip(self.protected, self.vocab):
                column = np.asarray([row[headers.index(field)] for row in rows])
                encoded.extend([(column == cat).astype(float) for cat in vocab])
            labels = None
            if "target" in headers:
                label_strings = [row[headers.index("target")] for row in rows]
                if any(v not in ("0", "1") for v in label_strings):
                    raise InputError("target 必须为 0 或 1；无标签时请移除整列")
                labels = np.array(label_strings, dtype=int)
            if "row_id" in headers:
                ids = [row[headers.index("row_id")] for row in rows]
                if any(not x for x in ids) or len(set(ids)) != len(ids):
                    raise InputError("row_id 必须非空且唯一")
            return Table(headers, rows, values, np.column_stack(encoded), labels)
        except (UnicodeDecodeError, csv.Error, StopIteration) as e:
            raise InputError("无法读取 CSV，请使用带表头的 UTF-8 CSV") from e
        except ValueError as e:
            if isinstance(e, InputError):
                raise
            raise InputError("CSV 数值字段包含无法解析的值") from e

    def evaluate(self, table: Table):
        features = np.column_stack([table.numeric, table.encoded])
        prediction, scores = _predict(self.model, features, "classification")
        if not np.isfinite(scores).all():
            raise InputError("模型输出不是有限值")
        result = metrics(table.labels, prediction, "classification", self.model["classes"], scores) \
            if table.labels is not None else None
        return prediction, scores, result

    def sample(self, count=None) -> bytes:
        with np.load(self.assets / "prepared.npz", allow_pickle=False) as z:
            indices = np.flatnonzero(z["split"] == 3)[:count]
            values, protected = z["values"][indices], z["protected"][indices]
            target, ids = z["target"][indices], z["row_ids"][indices]
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["row_id", *self.fields, *self.protected, "target"])
        for i in range(len(indices)):
            writer.writerow([ids[i], *[format(v, ".17g") for v in values[i]],
                             *protected[i], int(target[i])])
        return output.getvalue().encode("utf-8")


class Service:
    def __init__(self, directory: Path, task: ShopperTask | None = None):
        self.root = Path(directory).resolve()
        self.task = task or ShopperTask()
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="watermark-web")
        self.futures = {}
        for name in ("datasets", "runs", "keys"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        os.chmod(self.root / "keys", 0o700)
        # Persist interruption rather than leaving a run indefinitely "running".
        for path in (self.root / "runs").glob("*/state.json"):
            state = read_json(path)
            if state["status"] in ("queued", "running"):
                state.update(status="failed", stage="interrupted", updated_at=now(),
                             error="服务已重启，原运行中断。请重新执行该配置。")
                write_json(path, state)
        self.engine_files = [Path(__file__), ROOT / "SciWaterBench/owb/methods.py",
                             ROOT / "SciWaterBench/owb/keys.py", ROOT / "SciWaterBench/owb/payload.py",
                             ROOT / "src/watermark/payload.py",
                             ROOT / "src/watermark/benchmark/numerical_tabular_v1.py",
                             Path(qim_text.__file__)]
        self.engine_identity = {str(p.relative_to(ROOT)): file_digest(p) for p in self.engine_files}
        self.qim_class = legacy("owb.methods").ScalarMethod
        self.text_qim = qim_text.TextQIM()

    def close(self):
        self.pool.shutdown(wait=True)

    def _run_dir(self, run_id):
        return self.root / "runs" / checked_id(run_id)

    def _dataset_dir(self, dataset_id):
        return self.root / "datasets" / checked_id(dataset_id)

    def upload(self, raw: bytes, filename: str):
        table = self.task.parse(raw)
        dataset_id = uuid.uuid4().hex
        path = self._dataset_dir(dataset_id)
        path.mkdir()
        (path / "input.csv").write_bytes(raw)
        unknown = {}
        for field, vocab in zip(self.task.protected, self.task.vocab):
            count = sum(row[table.headers.index(field)] not in vocab for row in table.rows)
            if count:
                unknown[field] = count
        info = {"id": dataset_id, "filename": Path(filename).name[:120] or "data.csv",
                "sha256": digest(raw), "rows": len(table.rows), "columns": table.headers,
                "has_labels": table.labels is not None, "created_at": now(),
                "preview": table.rows[:5], "unknown_category_counts": unknown}
        write_json(path / "dataset.json", info)
        return info

    def datasets(self):
        return sorted([read_json(p) for p in (self.root / "datasets").glob("*/dataset.json")],
                      key=lambda x: x["created_at"], reverse=True)

    def state(self, run_id):
        return read_json(self._run_dir(run_id) / "state.json")

    def runs(self):
        return sorted([read_json(p) for p in (self.root / "runs").glob("*/state.json")],
                      key=lambda x: x["created_at"], reverse=True)

    def _update(self, run_id, **fields):
        with self.lock:
            state = self.state(run_id)
            state.update(fields, updated_at=now())
            write_json(self._run_dir(run_id) / "state.json", state)

    def _input(self, dataset_id):
        path = self._dataset_dir(dataset_id)
        info = read_json(path / "dataset.json")
        raw = (path / "input.csv").read_bytes()
        if digest(raw) != info["sha256"]:
            raise InputError("上传数据已改变，拒绝使用原记录执行")
        return info, raw, self.task.parse(raw)

    def _selection(self, table: Table, column, strength):
        if column not in self.task.editable:
            raise InputError("只能修改登记的连续数值列，计数、类别和标签字段受保护")
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not np.isfinite(strength):
            raise InputError("嵌入步长必须是有限正数")
        if not 1e-6 <= strength <= 1e6:
            raise InputError("嵌入步长需在 0.000001 到 1000000 之间")
        values = table.numeric[:, self.task.fields.index(column)]
        eligible = values > strength
        if column in ("BounceRates", "ExitRates"):
            eligible &= values < 1 - strength
        selected = np.flatnonzero(eligible)
        if len(selected) and np.max(np.abs(values[selected] / strength)) >= 2 ** 45:
            raise InputError("步长相对数值过小，无法保证 float64 量化精度")
        return selected

    def inspect_capacity(self, body):
        if not isinstance(body, dict):
            raise InputError("容量配置必须为对象")
        _, _, table = self._input(body.get("dataset_id"))
        selected = self._selection(table, body.get("column"), body.get("strength"))
        repetition = body.get("repetition", 3)
        try:
            limit = qim_text.capacity(len(selected), repetition)
        except ValueError as e:
            raise InputError(str(e)) from e
        return {"carrier_cells": len(selected), "max_payload_bytes": limit,
                "repetition": repetition, "overhead_bytes": qim_text.OVERHEAD_BYTES}

    def submit(self, body):
        if not isinstance(body, dict):
            raise InputError("运行配置必须为对象")
        identity = self.task.identity()
        source_id = body.get("source_run_id")
        if source_id:
            if set(body) != {"source_run_id"}:
                raise InputError("重放使用完整的原配置，不能同时提交参数修改")
            old = self._run_dir(source_id)
            config = read_json(old / "config.json")
            if config["model"] != identity or config["engine"] != self.engine_identity:
                raise InputError("代码或模型版本已改变，无法按原协议重放，请创建新配置")
            key = (self.root / "keys" / (checked_id(source_id) + ".bin")).read_bytes()
            dataset_id, column = config["dataset_id"], config["column"]
            strength, message = config["strength"], config["message"]
            repetition = config["watermark"]["repetition"]
        else:
            if set(body) - {"dataset_id", "column", "strength", "message", "model_id", "repetition"}:
                raise InputError("运行配置含未知字段")
            if body.get("model_id", MODEL_ID) != MODEL_ID:
                raise InputError("模型未登记")
            dataset_id, column = body.get("dataset_id"), body.get("column")
            strength, message = body.get("strength"), body.get("message", "数据水印演示")
            repetition = body.get("repetition", 3)
            key = secrets.token_bytes(32)
        try:
            payload = qim_text.encode_message(message)
            metadata = qim_text.framing(len(payload), repetition)
        except ValueError as e:
            raise InputError(str(e)) from e
        info, _, table = self._input(dataset_id)
        selected = self._selection(table, column, strength)
        if len(selected) < metadata["coded_bits"]:
            limit = qim_text.capacity(len(selected), repetition)
            raise InputError(f"水印容量不足：消息为 {len(payload)} 个 UTF-8 字节，需 {metadata['coded_bits']} 个可用数值；"
                             f"当前只有 {len(selected)} 个，最多容纳 {limit} 字节。请缩短消息、增加数据行，或选择不重复编码。")
        with self.lock:
            if sum(not f.done() for f in self.futures.values()) >= 16:
                raise InputError("任务队列已满，请等待当前任务完成")
            run_id = uuid.uuid4().hex
            path = self._run_dir(run_id)
            path.mkdir()
            key_path = self.root / "keys" / (run_id + ".bin")
            with key_path.open("xb") as f:
                os.chmod(key_path, 0o600)
                f.write(key)
            config = {"dataset_id": dataset_id, "input_sha256": info["sha256"],
                      "column": column, "strength": float(strength), "message": message,
                      "method": "QIM", "key_id": digest(key)[:16], "model": identity,
                      "watermark": metadata,
                      "engine": self.engine_identity,
                      "carrier_rows": selected.tolist(), "source_run_id": source_id}
            write_json(path / "config.json", config)
            state = {"id": run_id, "dataset_id": dataset_id, "filename": info["filename"],
                     "status": "queued", "stage": "queued", "progress": 0,
                     "created_at": now(), "updated_at": now(), "error": None,
                     "column": column, "strength": float(strength), "source_run_id": source_id}
            write_json(path / "state.json", state)
            self.futures[run_id] = self.pool.submit(self._execute, run_id, config, key)
        return state

    def _detect_values(self, values, key, strength, message, metadata=None):
        if metadata is None:  # Explicit compatibility with the first 8-byte protocol.
            result = self.qim_class("QIM").detect(values, key, {"strength": strength})
            extracted = qim_text.extraction_result(bytes.fromhex(result["payload_hex"]),
                         result["coded_bits"], result["decoded_frame_bits"], result["crc_pass"], None)
        else:
            extracted = self.text_qim.extract(values, key, strength, metadata)
        # Reference content enters only here, after blind extraction has finished.
        return qim_text.evaluate_extraction(extracted, message.encode("utf-8"),
                   metadata["repetition"] if metadata else 3, legacy_frame=metadata is None)

    def _execute(self, run_id, config, key):
        started = time.perf_counter()
        path = self._run_dir(run_id)
        try:
            self._update(run_id, status="running", stage="embedding", progress=15)
            self.task.identity()
            if any(file_digest(ROOT / p) != sha for p, sha in config["engine"].items()):
                raise InputError("实现文件在提交后改变，请重启服务并创建新运行")
            info, raw, original = self._input(config["dataset_id"])
            if digest(raw) != config["input_sha256"]:
                raise InputError("输入版本不一致")
            selected = np.asarray(config["carrier_rows"], dtype=int)
            j = self.task.fields.index(config["column"])
            values = original.numeric[selected, j]
            t = time.perf_counter()
            marked_values = self.text_qim.embed(values, config["message"].encode("utf-8"),
                             key, config["strength"], config["watermark"]["repetition"])
            embed_seconds = time.perf_counter() - t
            rows = [row.copy() for row in original.rows]
            csv_column = original.headers.index(config["column"])
            for i, value in zip(selected, marked_values):
                rows[i][csv_column] = format(value, ".17g")
            stream = io.StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(original.headers)
            writer.writerows(rows)
            (path / "original.csv").write_bytes(raw)
            (path / "watermarked.csv").write_bytes(stream.getvalue().encode("utf-8"))
            self._update(run_id, stage="detecting", progress=40)
            # Both detection and classification consume the serialized artifact.
            marked_raw = (path / "watermarked.csv").read_bytes()
            marked = self.task.parse(marked_raw)
            t = time.perf_counter()
            detection = {
                "watermarked": self._detect_values(marked.numeric[selected, j], key, config["strength"], config["message"], config["watermark"]),
                "original": self._detect_values(original.numeric[selected, j], key, config["strength"], config["message"], config["watermark"]),
                "wrong_key": self._detect_values(marked.numeric[selected, j],
                                                hashlib.sha256(key + b"negative-control").digest(),
                                                config["strength"], config["message"], config["watermark"])}
            detect_seconds = time.perf_counter() - t
            self._update(run_id, stage="evaluating", progress=65)
            t = time.perf_counter()
            pred0, scores0, metrics0 = self.task.evaluate(original)
            original_seconds = time.perf_counter() - t
            t = time.perf_counter()
            pred1, scores1, metrics1 = self.task.evaluate(marked)
            marked_seconds = time.perf_counter() - t
            delta = {k: metrics1[k] - metrics0[k] if metrics0[k] is not None and metrics1[k] is not None else None
                     for k in ("accuracy", "macro_f1", "auroc")} if metrics0 is not None else None
            diff = marked.numeric[:, j] - original.numeric[:, j]
            changed_rows = np.flatnonzero(pred0 != pred1)
            with (path / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["row_index", "target", "original_prediction", "watermarked_prediction",
                            "original_class1_score", "watermarked_class1_score", "changed"])
                for i in range(len(rows)):
                    w.writerow([i, "" if original.labels is None else int(original.labels[i]),
                                int(pred0[i]), int(pred1[i]), float(scores0[i, 1]),
                                float(scores1[i, 1]), int(pred0[i] != pred1[i])])
            with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["metric", "original", "watermarked", "delta", "unit"])
                for metric in ("accuracy", "macro_f1", "auroc"):
                    w.writerow([metric, metrics0[metric] if metrics0 else "",
                                metrics1[metric] if metrics1 else "", delta[metric] if delta else "", "fraction"])
            with (path / "watermark_metrics.csv").open("w", newline="", encoding="utf-8") as f:
                fields = ["reference_message", "extracted_text", "utf8_valid", "payload_bits", "payload_bit_errors",
                          "payload_ber", "coded_bit_count", "coded_bit_errors", "coded_ber", "frame_ber", "crc_pass"]
                w = csv.writer(f)
                w.writerow(["case", *fields])
                for case, result in detection.items():
                    w.writerow([case, *[result[k] for k in fields]])
            extracted = detection["watermarked"]
            (path / "extracted_watermark.bin").write_bytes(bytes.fromhex(extracted["payload_hex"]))
            if extracted["utf8_valid"]:
                (path / "extracted_watermark.txt").write_text(extracted["extracted_text"], encoding="utf-8")
            report = {"id": run_id, "created_at": now(), "dataset": info,
                      "configuration": config, "model": self.task.identity(),
                      "artifact_sha256": digest(marked_raw), "detection": detection,
                      "task": {"original": metrics0, "watermarked": metrics1, "delta": delta,
                               "label_status": "available" if metrics0 else "not_provided",
                               "prediction_changed_count": len(changed_rows),
                               "prediction_changed_fraction": float(len(changed_rows) / len(rows)),
                               "score_mae": float(np.abs(scores1 - scores0).mean()),
                               "score_kind": "ridge_class_scores_not_probabilities",
                               "changed_examples": [{"row": int(i), "original": int(pred0[i]),
                                                     "watermarked": int(pred1[i])} for i in changed_rows[:20]]},
                      "distortion": {"column": config["column"], "scope": "all_uploaded_rows",
                                     "rmse": float(np.sqrt(np.mean(diff ** 2))),
                                     "max_abs": float(np.max(np.abs(diff))),
                                     "mean_original": float(original.numeric[:, j].mean()),
                                     "mean_watermarked": float(marked.numeric[:, j].mean()),
                                     "variance_original": float(original.numeric[:, j].var()),
                                     "variance_watermarked": float(marked.numeric[:, j].var()),
                                     "modified_rows": int(np.count_nonzero(diff)),
                                     "carrier_rows": len(selected), "total_rows": len(rows),
                                     "protected_columns_unchanged": all(
                                         a[k] == b[k] for a, b in zip(original.rows, marked.rows)
                                         for k in range(len(original.headers)) if k != csv_column)},
                      "timings": {"embedding_seconds": embed_seconds, "detection_controls_seconds": detect_seconds,
                                  "original_classification_seconds": original_seconds,
                                  "watermarked_classification_seconds": marked_seconds,
                                  "total_seconds": time.perf_counter() - started},
                      "scope": "uploaded_input_only; no automatic general-utility verdict",
                      "downloads": sorted(DOWNLOADS - (set() if extracted["utf8_valid"] else {"extracted_watermark.txt"}))}
            self._update(run_id, stage="reporting", progress=90)
            write_json(path / "verification.json", {"method": "QIM", "key_id": config["key_id"],
                       "strength": config["strength"], "column": config["column"],
                       "carrier_rows": config["carrier_rows"], "row_count": len(rows),
                       "watermark": config["watermark"],
                       "artifact_sha256": report["artifact_sha256"],
                       "order_policy": "preserve CSV row order; server retains key"})
            write_json(path / "report.json", report)
            (path / "report.html").write_text(self._html_report(report), encoding="utf-8")
            self._update(run_id, status="completed", stage="completed", progress=100)
        except Exception as error:
            self._update(run_id, status="failed", stage="failed", error=str(error)[:600])

    def _html_report(self, report):
        esc = html.escape
        task = report["task"]
        rows = ""
        for name in ("accuracy", "macro_f1", "auroc"):
            values = [task[k].get(name) if task[k] else None for k in ("original", "watermarked", "delta")]
            rows += "<tr><th>" + name + "</th>" + "".join(
                "<td>" + ("未评价" if v is None else f"{v:.6f}") + "</td>" for v in values) + "</tr>"
        watermark_rows = ""
        for case, title in (("watermarked", "含水印文件"), ("original", "原始文件对照"), ("wrong_key", "错误凭据对照")):
            d = report["detection"][case]
            extracted = d["extracted_text"] if d["utf8_valid"] else "无法解码为 UTF-8；原始字节：" + d["payload_hex"]
            watermark_rows += (f"<tr><th>{title}</th><td><pre>{esc(extracted)}</pre></td>"
                               f"<td>{d['payload_bit_errors']} / {d['payload_bits']}</td><td>{d['payload_ber']:.8g}</td>"
                               f"<td>{d['coded_ber']:.8g}</td><td>{'通过' if d['crc_pass'] else '未通过'}</td></tr>")
        return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>数据水印运行报告</title>
<style>body{{font:16px/1.7 system-ui;max-width:920px;margin:48px auto;padding:24px;color:#182b39}}
table{{width:100%;border-collapse:collapse}}th,td{{padding:12px;border-bottom:1px solid #dce3e8;text-align:left}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:20px}}a{{color:#087f76}}</style>
<h1>水印与分类任务联合报告</h1><p>{esc(report['dataset']['filename'])} · {report['dataset']['rows']} 行</p>
<h2>水印提取与 BER</h2><p>原始水印消息：</p><pre>{esc(report['configuration']['message'])}</pre>
<table><tr><th>文件／凭据</th><th>实际提取消息</th><th>错误位／消息位</th><th>消息 BER</th><th>编码位 BER</th><th>CRC16</th></tr>{watermark_rows}</table>
<p>消息 BER＝提取消息与原消息的 UTF-8 比特错误数／原消息比特数，不包含帧头、CRC 和重复位。
编码位 BER 比较完整帧重复编码后的位序列；所有比较均在提取完成后执行。CRC 是辅助校验，不代替 BER。</p>
<p>模型和预处理固定，标签及类别字段保持原值。</p>
<table><tr><th>指标</th><th>原始</th><th>含水印</th><th>差值</th></tr>{rows}</table>
<p>预测类别变化：{task['prediction_changed_count']} / {report['dataset']['rows']}。
无标签时只比较输出变化，不计算准确率或 F1。</p>
<p>数据来源：<a href="{esc(self.task.meta['source_page'], quote=True)}">{esc(self.task.meta['name'])}</a>，CC BY 4.0。
上传数据的具体来源由上传者确定；示例取自既有验证划分。</p>
<h2>配置与成品</h2><pre>{esc(json.dumps({'configuration': report['configuration'], 'artifact_sha256': report['artifact_sha256'], 'distortion': report['distortion'], 'timings': report['timings']}, ensure_ascii=False, indent=2))}</pre></html>'''

    def report(self, run_id):
        if self.state(run_id)["status"] != "completed":
            raise InputError("运行尚未完成")
        return read_json(self._run_dir(run_id) / "report.json")

    def download(self, run_id, filename):
        if filename not in DOWNLOADS:
            raise InputError("不允许下载该文件")
        self.report(run_id)
        return (self._run_dir(run_id) / filename).read_bytes()

    def detect_upload(self, run_id, raw):
        report = self.report(run_id)
        config = report["configuration"]
        metadata = config.get("watermark")
        if metadata is None:
            # The historical payload/framing and QIM primitives must still match.
            required = {p: sha for p, sha in self.engine_identity.items() if "/system/web/" not in p}
            compatible = all(config["engine"].get(p) == sha and file_digest(ROOT / p) == sha
                             for p, sha in required.items())
        else:
            compatible = (config["engine"] == self.engine_identity and
                          all(file_digest(ROOT / p) == sha for p, sha in config["engine"].items()))
        if config["model"] != self.task.identity() or not compatible:
            raise InputError("实现或字段协议已改变，无法按该运行的版本核验")
        table = self.task.parse(raw)
        if len(table.rows) != report["dataset"]["rows"]:
            raise InputError("核验文件行数与该运行不一致；当前 QIM 协议要求保持行序与行数")
        key = (self.root / "keys" / (checked_id(run_id) + ".bin")).read_bytes()
        selected = np.array(config["carrier_rows"], dtype=int)
        result = self._detect_values(table.numeric[selected, self.task.fields.index(config["column"])],
                                     key, config["strength"], config["message"], metadata)
        return {"run_id": run_id, "detection": result, "input_sha256": digest(raw),
                "same_artifact": digest(raw) == report["artifact_sha256"],
                "classification_executed": False}
