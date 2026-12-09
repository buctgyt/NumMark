"""Configuration-driven execution, failure records, controls and provenance."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import hmac
import json
import platform
from pathlib import Path
import re
import resource
import sys
import time
import traceback

import numpy as np

from .common import ROOT, Incompatible, dump, json_value, quality, resolve, sha256
from .datasets import load_dataset
from .input_checks import check_constraints, field_quality
from .methods import METHODS, Method, evaluate_claim
from .tasks import Task


def read_config(path):
    config = json.loads(Path(path).read_text())
    if config.get("schema_version") != 1 or config.get("protocol_mode") != "engineering":
        raise ValueError("v1 runner accepts schema_version=1, protocol_mode=engineering only; formal protocol is not frozen")
    if not isinstance(config.get("seed"), int):
        raise ValueError("Explicit integer seed required")
    if not bytes.fromhex(config["message_hex"]):
        raise ValueError("Nonempty byte-aligned evaluator message required")
    for key in ("null_calibration_families", "null_test_families"):
        if not isinstance(config.get(key), int) or config[key] < 1:
            raise ValueError(f"Positive {key} required")
    ids = []
    for dataset in config["datasets"]:
        ids.append(dataset["id"])
        method_ids = [m["id"] for m in dataset["methods"]]
        if len(set(method_ids)) != len(method_ids):
            raise ValueError("Duplicate method configuration IDs")
        for point in dataset["methods"]:
            budget = point.get("budget", {})
            if set(budget) - {"rmse", "max_abs"} or any(not np.isfinite(v) or v < 0 for v in budget.values()):
                raise ValueError("Only nonnegative finite rmse/max_abs budgets are supported")
        for name in [dataset["id"], *method_ids]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Dataset/method IDs must be simple path components")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Unique nonempty dataset IDs required")
    return config


def root_key(config):
    if "key_file" in config:
        key = bytes.fromhex(resolve(config["key_file"]).read_text().strip())
        if len(key) != 32:
            raise ValueError("Key file must contain one 32-byte hex key")
        return key
    return hashlib.sha256(f"RP1-engineering-public-seed/{config['seed']}".encode()).digest()


def derive(root, label):
    return hmac.new(root, label.encode(), hashlib.sha256).digest()


def subset_for_embedding(dataset, task):
    rows = task.embedding_rows()
    metadata = dict(dataset.metadata)
    for k in ("row_ids", "labels", "split", "task_numeric", "task_categorical"):
        if k in metadata:
            metadata[k] = metadata[k][rows]
    return replace(dataset, values=dataset.values[rows], metadata=metadata), rows


def error_record(exc, stage):
    if isinstance(exc, (FileNotFoundError, ModuleNotFoundError)):
        status = "blocked_missing_dependency"
    elif isinstance(exc, Incompatible):
        status = "incompatible"
    else:
        status = "execution_error"
    return {"status": status, "failed_stage": stage, "error_type": type(exc).__name__, "reason": str(exc)}


def preflight(config):
    rows = []
    for entry in config["datasets"]:
        try:
            data = load_dataset(entry)
            if not check_constraints(data.values, data.metadata["column_ids"], entry.get("value_constraints", {}))["valid"]:
                raise ValueError("Original input violates declared value constraints")
            task = Task(entry["task"], data)
            subset, selected = subset_for_embedding(data, task)
        except Exception as exc:
            rows.append({"dataset": entry["id"], **error_record(exc, "dataset_or_task")})
            continue
        for point in entry["methods"]:
            record = {"dataset": entry["id"], "configuration": point["id"], "method": point["name"]}
            try:
                method = Method(point["name"], point["parameters"], subset, len(bytes.fromhex(config["message_hex"])))
                record.update(status="ready_for_engineering_run", source_sha256=data.source_hash,
                              shape=list(data.values.shape), embedding_shape=list(subset.values.shape),
                              task=task.kind, original_task_metrics=task.baseline,
                              implementation=method.capability["identity"])
            except Exception as exc:
                record.update(error_record(exc, "method_preflight"))
            rows.append(record)
    return {"protocol_mode": "engineering", "formal_ready": False, "checks": rows}


def save_task(task, values, folder, prefix="task"):
    before = len(getattr(task, "optimization_log", []))
    metrics, arrays = task.evaluate(values)
    dump(folder / f"{prefix}.json", metrics)
    if hasattr(task, "optimization_log"):
        dump(folder / f"{prefix}_optimizer.json", task.optimization_log[before:])
    with (folder / f"{prefix}_arrays.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    return metrics


def detect_case(method, original, candidate, side, key, payload):
    reference = original if method.capability["original_access"] else None
    return evaluate_claim(method.detect(candidate, key, side, original=reference), payload)


def detection_experiment(method, original, candidate, side, key, root, label, payload, config, unmarked_values=None):
    # Calibration and validation use disjoint derived keys. Both arrays in a
    # family share its key, so the family is the aggregation unit. These are
    # conditional wrong-key diagnostics on ONE data instance, not population FPR.
    unmarked_values = original if unmarked_values is None else unmarked_values
    unmarked = detect_case(method, original, unmarked_values, side, key, payload)
    calibration = []
    validation = []
    for phase, count, output in (("calibration", config["null_calibration_families"], calibration),
                                  ("validation", config["null_test_families"], validation)):
        for i in range(count):
            wrong = derive(root, f"{label}/{phase}/{i}")
            for source, array in (("unmarked_roundtrip", unmarked_values), ("candidate", candidate)):
                r = detect_case(method, original, array, side, wrong, payload)
                output.append({"family": i, "input": source,
                               "key_sha256": hashlib.sha256(wrong).hexdigest(), **r})
    scores = [float(unmarked["score"])] + [float(r["score"]) for r in calibration]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite calibration score")
    threshold = float(np.nextafter(max(scores), np.inf))

    def decide(r):
        return bool(r["claim_valid"] and np.isfinite(r["score"]) and r["score"] >= threshold)

    positive = detect_case(method, original, candidate, side, key, payload)
    positive["accepted"] = decide(positive)
    for r in validation:
        r["accepted"] = decide(r)
    families = config["null_test_families"]
    false_families = sum(any(r["accepted"] for r in validation if r["family"] == i) for i in range(families))
    return {"threshold": threshold, "threshold_rule": "nextafter(max calibration negatives including unmarked control)",
            "positive": positive, "unmarked_control": unmarked, "calibration": calibration,
            "validation": validation, "false_families": false_families, "test_families": families,
            "conditional_wrong_key_family_rate": false_families / families,
            "formal_fpr_claim": False, "uncertainty": "one dataset and one embedding; no population FPR or stability claim"}


def run(config_path, output_override=None):
    config_path = Path(config_path).resolve()
    config = read_config(config_path)
    output = resolve(output_override or config["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "config.json", config)
    started = time.monotonic()
    inputs = {str(config_path): sha256(config_path)}
    payload, root = bytes.fromhex(config["message_hex"]), root_key(config)
    if "key_file" in config:
        inputs[str(resolve(config["key_file"]))] = sha256(resolve(config["key_file"]))
    records = []
    for entry in config["datasets"]:
        folder = output / entry["id"]
        folder.mkdir()
        try:
            data = load_dataset(entry)
            original_validity = check_constraints(data.values, data.metadata["column_ids"], entry.get("value_constraints", {}))
            if not original_validity["valid"]:
                raise ValueError("Original input violates declared value constraints")
            inputs[str(data.source)] = data.source_hash
            for path in entry.get("provenance_paths", []):
                path = resolve(path)
                inputs[str(path)] = sha256(path)
            task = Task(entry["task"], data)
            inputs.update(task.input_files)
            subset, selected = subset_for_embedding(data, task)
            dump(folder / "dataset.json", {"source": str(data.source), "sha256": data.source_hash,
                 "shape": data.values.shape, "embedding_rows": np.flatnonzero(selected),
                 "task_baseline": task.baseline, "source_role": entry.get("source_role", "unregistered"),
                 "original_validity": original_validity,
                 "reference_files": task.input_files})
            roundtrip_path = folder / ("unmarked_roundtrip" + data.suffix)
            data.save(data.values, roundtrip_path)
            roundtrip = data.read_candidate(roundtrip_path)
            dump(folder / "readwrite_quality.json", quality(data.values, roundtrip))
            save_task(task, roundtrip, folder, "readwrite_task")
        except Exception as exc:
            record = {"dataset": entry["id"], **error_record(exc, "dataset_or_task")}
            dump(folder / "failure.json", record)
            records.append(record)
            continue
        for point in entry["methods"]:
            case = folder / point["id"]
            case.mkdir()
            row = {"dataset": entry["id"], "configuration": point["id"], "method": point["name"]}
            stage = "method_preflight"
            start = time.monotonic()
            try:
                method = Method(point["name"], point["parameters"], subset, len(payload))
                row.update(implementation=method.capability["identity"],
                           literature_id=method.capability["literature_id"],
                           information_bits=method.information_bits,
                           detector_original_access=method.capability["original_access"])
                label = entry["id"] + "/" + point["id"]
                key = derive(root, label + "/embed")
                stage = "embed"
                t = time.monotonic()
                marked, side, diagnostics = method.embed(subset.values.copy(), key, payload)
                row["embed_seconds"] = time.monotonic() - t
                candidate = data.values.copy()
                candidate[selected] = marked
                stage = "serialize_and_read"
                path = case / ("candidate" + data.suffix)
                data.save(candidate, path)
                saved = data.read_candidate(path)
                if not np.array_equal(saved[~selected], roundtrip[~selected]):
                    raise ValueError("Unselected evaluation/training rows changed")
                dump(case / "side.json", side)
                side = json.loads((case / "side.json").read_text())
                row["candidate_file"] = str(path.relative_to(output))
                row["candidate_sha256"] = sha256(path)
                row["side_bytes"] = (case / "side.json").stat().st_size
                row["detector_original_array_bytes"] = subset.values.nbytes if method.capability["original_access"] else 0
                row["quality"] = quality(data.values, saved)
                row["quality_embedding_rows"] = quality(subset.values, saved[selected])
                row["input_validity"] = check_constraints(saved[selected], subset.metadata["column_ids"], entry.get("value_constraints", {}))
                if entry["kind"] == "csv":
                    row["field_quality"] = field_quality(subset.values, saved[selected], subset.metadata["column_ids"])
                row["budget_metric_scope"] = "embedding_rows; full-array quality also reported"
                row["quality_vs_readwrite"] = quality(roundtrip, saved)
                dump(case / "embedding.json", diagnostics)
                # Scientific/task evaluation proceeds even if detection fails.
                # A failure in either evaluator does not suppress the other.
                failures = []
                for evaluation in ("task", "detection"):
                    stage = evaluation
                    try:
                        t = time.monotonic()
                        if evaluation == "task":
                            row["task"] = save_task(task, saved, case)
                        else:
                            row["detection"] = detection_experiment(method, subset.values, saved[selected], side,
                                                                     key, root, label, payload, config,
                                                                     unmarked_values=roundtrip[selected])
                            dump(case / "detection.json", row["detection"])
                        row[evaluation + "_seconds"] = time.monotonic() - t
                    except Exception as exc:
                        failures.append(error_record(exc, evaluation))
                row["evaluation_failures"] = failures
                budget = point.get("budget", {})
                row["budget_failures"] = [k for k, v in budget.items() if row["quality_embedding_rows"][k] > v]
                if failures:
                    row["status"] = "execution_error"
                elif not row["detection"]["positive"]["accepted"]:
                    row["status"] = "completed_detection_failed"
                elif row["budget_failures"]:
                    row["status"] = "completed_budget_exceeded"
                elif not row["input_validity"]["valid"]:
                    row["status"] = "completed_input_invalid"
                else:
                    row["status"] = "completed"
                if config.get("matched_noise_control", False):
                    stage = "matched_noise_control"
                    noise_key = derive(root, label + "/matched-noise")
                    rng = np.random.default_rng(int.from_bytes(noise_key[:8], "big"))
                    z = rng.standard_normal(subset.values.shape)
                    magnitude = quality(subset.values, saved[selected])["rmse"]
                    z *= magnitude / np.sqrt(np.mean(z ** 2))
                    noise = data.values.copy()
                    noise[selected] += z
                    noise_path = case / ("matched_noise" + data.suffix)
                    data.save(noise, noise_path)
                    noise_saved = data.read_candidate(noise_path)
                    row["matched_noise_quality"] = quality(data.values, noise_saved)
                    row["matched_noise_validity"] = check_constraints(noise_saved[selected], subset.metadata["column_ids"], entry.get("value_constraints", {}))
                    row["matched_noise_task"] = save_task(task, noise_saved, case, "matched_noise_task")
                    row["matched_noise_scope"] = "RMS matched before serialization; saved RMS reported, no max-error matching claim"
            except Exception as exc:
                row.update(error_record(exc, stage))
                (case / "traceback.txt").write_text(traceback.format_exc())
            row["total_seconds"] = time.monotonic() - start
            dump(case / "result.json", row)
            records.append(row)
            print(json.dumps({k: row[k] for k in ("dataset", "configuration", "status")}), flush=True)
        if sha256(data.source) != data.source_hash:
            raise RuntimeError("Source input changed during run")
    counts = dict(Counter(r["status"] for r in records))
    summary = {"protocol_mode": "engineering", "formal_comparison": False,
               "counts": counts, "records": records,
               "elapsed_seconds": time.monotonic() - started,
               "process_peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               "memory_scope": "whole sequential process, not isolated per-method peaks",
               "key_scope": "external key file" if "key_file" in config else "public deterministic engineering seed; not secret",
               "pending": ["stage2 data prechecks and formal protocol", "remaining adapters and independent branches", "cross-dataset formal validation"]}
    dump(output / "summary.json", summary)
    fields = ["dataset", "configuration", "method", "status", "information_bits", "detector_original_access",
              "side_bytes", "detector_original_array_bytes", "candidate_sha256", "embedding_rmse", "embedding_max_abs",
              "detected", "message_ber", "task_kind", "task_delta_json", "budget_failures_json", "reason"]
    fields.extend(["input_valid", "violating_values"])
    with (output / "metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            flat = {k: row.get(k) for k in fields if k in row}
            flat.update(embedding_rmse=row.get("quality_embedding_rows", {}).get("rmse"),
                        embedding_max_abs=row.get("quality_embedding_rows", {}).get("max_abs"),
                        detected=row.get("detection", {}).get("positive", {}).get("accepted"),
                        message_ber=row.get("detection", {}).get("positive", {}).get("message_ber"),
                        task_kind=row.get("task", {}).get("task"),
                        input_valid=row.get("input_validity", {}).get("valid"),
                        violating_values=row.get("input_validity", {}).get("violating_values"),
                        task_delta_json=json.dumps(row.get("task", {}).get("delta", {})),
                        budget_failures_json=json.dumps(row.get("budget_failures", [])))
            writer.writerow(flat)
    lines = ["# 第3阶段框架运行报告", "", "工程验证；不作为正式方法排名、科学可用性或FPR结论。", "",
             "| 数据 | 配置 | 状态 | 原因 |", "|---|---|---|---|"]
    lines.extend(f"| {r['dataset']} | {r.get('configuration', 'dataset')} | {r['status']} | {r.get('reason', '')} |" for r in records)
    lines.extend(["", "每项结果的检测、质量与任务评分引用同一份保存后回读的成品。",
                  "详细数值见 summary.json；原始输入、参考、代码和成品哈希见 manifest.json。"])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    sources = {str(p): sha256(p) for p in Path(__file__).parent.glob("*.py")}
    for mod in list(sys.modules.values()):
        file = getattr(mod, "__file__", None)
        if file:
            p = Path(file).resolve()
            if p.is_file() and any(p.is_relative_to(ROOT / base) for base in ("src", "scripts/rp1", "SciWaterBench", "v2_srp_watermark/src")):
                sources[str(p)] = sha256(p)
    for path in (ROOT / "SciWaterBench/owb/fast_hash.so", ROOT / "SciWaterBench/baselines_v07/native.so"):
        if path.exists():
            sources[str(path)] = sha256(path)
    files = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    dump(output / "manifest.json", {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
         "inputs": inputs, "code": sources, "artifacts": files, "python": platform.python_version(),
         "numpy": np.__version__, "input_hashes_unchanged": all(sha256(p) == h for p, h in inputs.items())})
    return summary


def verify(output, full_detection=False):
    output = resolve(output)
    manifest = json.loads((output / "manifest.json").read_text())
    mismatches = []
    for group in ("inputs", "code", "artifacts"):
        for name, expected in manifest[group].items():
            path = output / name if group == "artifacts" else Path(name)
            if not path.is_file() or sha256(path) != expected:
                mismatches.append({"group": group, "path": str(path)})
    if mismatches:
        return {"verified": False, "mismatches": mismatches, "recomputed_cases": 0}
    config = read_config(output / "config.json")
    root, payload = root_key(config), bytes.fromhex(config["message_hex"])
    count = 0
    for entry in config["datasets"]:
        folder = output / entry["id"]
        if (folder / "failure.json").exists():
            continue
        data = load_dataset(entry)
        task = Task(entry["task"], data)
        subset, selected = subset_for_embedding(data, task)
        for point in entry["methods"]:
            case = folder / point["id"]
            row = json.loads((case / "result.json").read_text())
            if not row["status"].startswith("completed"):
                continue
            saved = data.read_candidate(output / row["candidate_file"])
            q = quality(data.values, saved)
            metrics, arrays = task.evaluate(saved)
            method = Method(point["name"], point["parameters"], subset, len(payload))
            side = json.loads((case / "side.json").read_text())
            key = derive(root, entry["id"] + "/" + point["id"] + "/embed")
            decoded = detect_case(method, subset.values, saved[selected], side, key, payload)
            expected = dict(row["detection"]["positive"])
            expected.pop("accepted")
            validity = check_constraints(saved[selected], subset.metadata["column_ids"], entry.get("value_constraints", {}))
            if json_value(q) != row["quality"] or json_value(metrics) != row["task"] or json_value(decoded) != expected or json_value(validity) != row.get("input_validity", json_value(validity)):
                mismatches.append({"group": "recompute", "path": str(case)})
            if full_detection:
                roundtrip = data.read_candidate(folder / ("unmarked_roundtrip" + data.suffix))
                detection = detection_experiment(method, subset.values, saved[selected], side, key, root,
                                                 entry["id"] + "/" + point["id"], payload, config,
                                                 unmarked_values=roundtrip[selected])
                if json_value(detection) != row["detection"]:
                    mismatches.append({"group": "full_detection_recompute", "path": str(case)})
            count += 1
    return {"verified": not mismatches, "mismatches": mismatches, "recomputed_cases": count,
            "full_detection_recomputed": full_detection,
            "scope": "hashes, quality, input validity, task and all detection trials" if full_detection else "hashes plus positive detection, quality and task recomputation; calibration negatives are hash-checked"}
