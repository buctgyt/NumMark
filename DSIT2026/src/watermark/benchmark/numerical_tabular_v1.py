"""Frozen numerical records and replayable clean/marked ridge task interfaces.

Preparation is deliberately separate from watermark evaluation. Baseline scores
are descriptive and are not scientific-use acceptance thresholds.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/rp1/numerical_expansion_v1/tabular.json"
OUT = ROOT / "results/rp1_numerical_expansion_v1/tabular"
SPLITS = ("train", "development", "calibration", "validation")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "RP1 numerical benchmark research"})
        with urllib.request.urlopen(request, timeout=120) as response, open(tmp, "wb") as dest:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                dest.write(block)
        os.replace(tmp, path)
    return {"url": url, "path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)}


def row_hashes(x):
    return np.asarray([hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in x], dtype="U64")


def group_split(groups, target, fractions, seed, classification):
    """Assign entire input groups; deterministic stratification uses labels only for splits."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    assignment = np.empty(len(unique), dtype=np.int8)
    if classification:
        strata = np.asarray([Counter(target[inverse == i].tolist()).most_common(1)[0][0] for i in range(len(unique))])
    else:
        strata = np.zeros(len(unique), dtype=int)
    for label in np.unique(strata):
        idx = np.flatnonzero(strata == label)
        rng.shuffle(idx)
        boundaries = np.rint(np.cumsum([0, *fractions]) * len(idx)).astype(int)
        for part in range(len(fractions)):
            assignment[idx[boundaries[part]:boundaries[part + 1]]] = part
    return assignment[inverse]


def _csv_records(content):
    return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))


def load_source(spec):
    raw = ROOT / "data/raw/numerical_expansion_v1" / spec["slug"]
    uid = spec["uci_id"]
    sources = [download(f"https://archive.ics.uci.edu/api/dataset?id={uid}", raw / "uci_metadata.json"),
               download(f"https://archive.ics.uci.edu/static/public/{uid}/{spec['archive_stem']}.zip", raw / "source.zip")]
    api = json.loads((raw / "uci_metadata.json").read_text())["data"]
    with zipfile.ZipFile(raw / "source.zip") as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt source archive")
        members = [{"name": n, "sha256": hashlib.sha256(archive.read(n)).hexdigest(), "bytes": len(archive.read(n))}
                   for n in archive.namelist() if not n.endswith("/")]
        if uid == 468:
            rows = _csv_records(archive.read("online_shoppers_intention.csv"))
            names = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
                     "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues"]
            protected_names = [k for k in rows[0] if k not in names and k != "Revenue"]
            x = np.array([[float(r[k]) for k in names] for r in rows])
            protected = np.array([[r[k] for k in protected_names] for r in rows])
            y = np.array([int(r["Revenue"].lower() == "true") for r in rows], dtype=np.int64)
            ids = np.array([f"uci468:csv:{i + 2}" for i in range(len(rows))])
            full_groups = np.array([hashlib.sha256(json.dumps([r[k] for k in names + protected_names]).encode()).hexdigest() for r in rows])
            integers = [0, 2, 4]
            units = ["count", "source does not state time unit", "count", "source does not state time unit", "count",
                     "source does not state time unit", "dimensionless rate", "dimensionless rate", "source does not state currency"]
            notes = ["Official API calls some fractional durations/PageValues integer; adapter follows observed values and textual variable definitions.",
                     "SpecialDay and all categorical/Boolean covariates protected; training-only one-hot dictionaries, unknown categories map to all-zero.",
                     "No absolute timestamps or user identifiers supplied: future-period/general-user leakage cannot be audited beyond official one-user-per-session description."]
            extra = {}
        elif uid == 148:
            train_bytes = subprocess.run(["gzip", "-dc"], input=archive.read("shuttle.trn.Z"), capture_output=True, check=True).stdout
            train = np.loadtxt(io.BytesIO(train_bytes), dtype=np.int64)
            test = np.loadtxt(io.BytesIO(archive.read("shuttle.tst")), dtype=np.int64)
            if train.shape[1] != 10 or test.shape[1] != 10:
                raise ValueError("Shuttle must have nine inputs plus label")
            raw_train_hash = row_hashes(train[:, :9])
            test_hash = row_hashes(test[:, :9])
            keep = ~np.isin(raw_train_hash, test_hash)
            excluded_ids = [f"uci148:train:{i + 1}" for i in np.flatnonzero(~keep)]
            full = np.concatenate([train[keep], test])
            x, y = full[:, 1:9], full[:, 9]
            protected = full[:, :1].astype(str)
            protected_names = ["feature_1_time_source_units_unknown"]
            names = [f"feature_{i}" for i in range(2, 10)]
            ids = np.array([f"uci148:train:{i + 1}" for i in np.flatnonzero(keep)] + [f"uci148:test:{i + 1}" for i in range(len(test))])
            full_groups = row_hashes(full[:, :9])
            integers = list(range(8))
            units = ["not supplied"] * 8
            notes = ["Official webpage/API incorrectly lists class names as feature names and seven features; original files have nine numeric inputs and one label.",
                     "Feature 1 is described as time and is a protected numeric covariate. Names/units of features 2--9 are undocumented; no physical constraints are invented.",
                     "Original temporal order was randomized by Statlog; this is a numerical classification task, not a time-series forecasting benchmark.",
                     "Official test retained in full. Official-training rows with identical nine input values in test are excluded; remaining duplicate inputs stay within one partition."]
            extra = {"official_train_rows": len(train), "official_test_rows": len(test), "retained_train_rows": int(keep.sum()),
                     "excluded_train_row_ids": excluded_ids, "excluded_train_count": len(excluded_ids),
                     "official_train_test_input_overlap_unique": int(len(set(raw_train_hash) & set(test_hash))),
                     "protected_numeric": True}
        else:
            sources.append(download(api["data_url"], raw / "uci_data.csv"))
            rows = _csv_records((raw / "uci_data.csv").read_bytes())
            names = list(rows[0])[:-1]
            x = np.array([[float(r[k]) for k in names] for r in rows])
            y = np.array([float(r[list(rows[0])[-1]]) for r in rows])
            protected, protected_names = np.empty((len(x), 0), dtype="U1"), []
            ids = np.array([f"uci165:official_csv:{i + 2}" for i in range(len(rows))])
            full_groups = row_hashes(x[:, :7])
            integers = [7]
            units = ["kg/m^3"] * 7 + ["day"]
            notes = ["Official UCI API CSV used as numerical input; original XLS archive retained and hashed. CSV-to-XLS numerical equivalence not independently checked.",
                     "Recipe grouping uses first seven ingredient quantities; identical recipes across ages never cross partitions. Experimental batch IDs and measurement uncertainties are unavailable.",
                     "Prediction errors reported in MPa; no engineering acceptability threshold is inferred from this dataset.",
                     "UCI API types slag as integer although observed values are fractional; all seven ingredient quantities treated as continuous nonnegative numbers."]
            extra = {"csv_source": "UCI official API data_url", "target_unit": "MPa"}
    return x, y, protected, names, protected_names, ids, full_groups, integers, units, notes, extra, sources, api, members


def _encode_protected(protected, split, numeric=False):
    if numeric:
        return protected.astype(float), {"type": "numeric", "columns": protected.shape[1]}
    encoded, vocab = [], []
    for j in range(protected.shape[1]):
        categories = np.unique(protected[split == 0, j]).tolist()
        vocab.append(categories)
        encoded.extend([(protected[:, j] == cat).astype(float)[:, None] for cat in categories])
    return (np.concatenate(encoded, axis=1) if encoded else np.empty((len(split), 0))), {"type": "train_only_one_hot", "categories": vocab}


def _fit(x, y, task, alpha):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    design = np.column_stack([np.ones(len(x)), (x - mean) / scale])
    classes = np.unique(y) if task == "classification" else np.array([], dtype=int)
    target = (y[:, None] == classes).astype(float) if task == "classification" else y
    regularizer = np.eye(design.shape[1]) * alpha
    regularizer[0, 0] = 0
    weight = np.linalg.solve(design.T @ design + regularizer, design.T @ target)
    return {"mean": mean, "scale": scale, "weight": weight, "classes": classes}


def _predict(model, x, task):
    raw = np.column_stack([np.ones(len(x)), (x - model["mean"]) / model["scale"]]) @ model["weight"]
    return (model["classes"][np.argmax(raw, axis=1)], raw) if task == "classification" else (raw, raw)


def metrics(y, pred, task, classes=None, scores=None):
    if task == "regression":
        error = np.asarray(pred) - y
        total = np.sum((y - y.mean()) ** 2)
        return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
                "r2": float(1 - np.sum(error ** 2) / total) if total else None}
    classes = np.asarray(classes)
    confusion = np.array([[np.sum((y == a) & (pred == b)) for b in classes] for a in classes])
    diagonal = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros(len(classes), dtype=float), where=denominator != 0)
    present = confusion.sum(axis=1) > 0
    result = {"accuracy": float(np.mean(y == pred)), "macro_f1": float(f1.mean()),
              "balanced_accuracy_present_classes": float(np.mean(diagonal[present] / confusion.sum(axis=1)[present])),
              "classes": classes.tolist(), "support": confusion.sum(axis=1).tolist(), "f1_per_class": f1.tolist(),
              "confusion_matrix": confusion.tolist(), "macro_policy": "all training classes; absent classes get F1=0"}
    if len(classes) == 2 and scores is not None:
        positive = y == classes[1]
        npos, nneg = int(positive.sum()), int((~positive).sum())
        score = scores[:, 1] - scores[:, 0]
        result["auroc"] = float((rankdata(score)[positive].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else None
    return result


def constraints(candidate, meta):
    violations = []
    if not np.isfinite(candidate).all():
        violations.append("nonfinite")
    for idx in meta["integer_columns"]:
        if np.any(candidate[:, idx] != np.rint(candidate[:, idx])):
            violations.append(f"noninteger:{meta['field_names'][idx]}")
    if meta["dataset_id"] in ("D11", "D13") and np.any(candidate < 0):
        violations.append("negative_value")
    if meta["dataset_id"] == "D11" and np.any(candidate[:, [6, 7]] > 1):
        violations.append("rate_outside_0_1")
    if meta["dataset_id"] == "D13" and np.any(candidate[:, 7] < 1):
        violations.append("age_below_1_day")
    return violations


def evaluate(dataset_dir, candidate_values=None, mode="inference-mark", phase="validation"):
    """Replay task. candidate_values must align with all saved row_ids.

    inference-mark changes only model inputs at validation time; train-mark fits
    on candidate training rows then scores the same clean validation records.
    This function never estimates a watermark detection threshold.
    """
    path = Path(dataset_dir)
    meta = json.loads((path / "metadata.json").read_text())
    with np.load(path / "prepared.npz", allow_pickle=False) as z:
        original, y, split, protected = z["values"], z["target"], z["split"], z["protected_encoded"]
        row_ids = z["row_ids"]
    candidate = original if candidate_values is None else np.asarray(candidate_values)
    if candidate.shape != original.shape:
        raise ValueError("candidate_values must match prepared values shape and row order")
    violations = constraints(candidate, meta)
    if violations:
        raise ValueError("Field constraints failed: " + ", ".join(violations))
    phase_code = SPLITS.index(phase) if isinstance(phase, str) else int(phase)
    if phase_code not in (1, 2, 3):
        raise ValueError("Task evaluation phase must be development, calibration or validation")
    train, val = split == 0, split == phase_code
    if mode == "inference-mark":
        with np.load(path / "model.npz", allow_pickle=False) as z:
            model = dict(z)
        inputs = np.column_stack([candidate[val], protected[val]])
    elif mode == "train-mark":
        model = _fit(np.column_stack([candidate[train], protected[train]]), y[train], meta["task"], meta["model"]["alpha"])
        inputs = np.column_stack([original[val], protected[val]])
    else:
        raise ValueError("mode must be inference-mark or train-mark")
    pred, scores = _predict(model, inputs, meta["task"])
    return {"prediction": pred, "scores": scores, "target": y[val], "row_ids": row_ids[val], "mode": mode, "phase": SPLITS[phase_code],
            "metrics": metrics(y[val], pred, meta["task"], model["classes"], scores),
            "constraints": {"passed": True, "silent_projection": False}}


def prepare_one(spec, cfg):
    (x, y, protected, names, protected_names, ids, groups, integers, units, notes, extra,
     sources, api, members) = load_source(spec)
    classification = spec["task"] == "classification"
    if spec["uci_id"] == 148:
        ntrain = extra["retained_train_rows"]
        split = np.full(len(x), 3, dtype=np.int8)
        split[:ntrain] = group_split(groups[:ntrain], y[:ntrain], spec["split_fractions"], cfg["seed"], True)
    else:
        split = group_split(groups, y, spec["split_fractions"], cfg["seed"], classification)
    protected_encoded, encoding = _encode_protected(protected, split, extra.get("protected_numeric", False))
    input_x = np.column_stack([x, protected_encoded])
    model = _fit(input_x[split == 0], y[split == 0], spec["task"], cfg["model"]["alpha"])
    derived = ROOT / "data/derived/numerical_expansion_v1" / spec["slug"]
    derived.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(derived / "prepared.npz", values=x, target=y, split=split, row_ids=ids, field_names=np.asarray(names),
                        protected=protected, protected_names=np.asarray(protected_names), protected_encoded=protected_encoded,
                        group_ids=groups)
    np.savez_compressed(derived / "model.npz", **model)
    exact = row_hashes(input_x)
    leak = {f"{SPLITS[a]}__{SPLITS[b]}": len(set(groups[split == a]) & set(groups[split == b]))
            for a in range(4) for b in range(a + 1, 4)}
    exact_leak = {f"{SPLITS[a]}__{SPLITS[b]}": len(set(exact[split == a]) & set(exact[split == b]))
                  for a in range(4) for b in range(a + 1, 4)}
    # Unknown categories may encode to the same zero vector, so task-input equality
    # is separately reported rather than mislabeled as source-record leakage.
    meta = {"dataset_id": spec["id"], "name": api["name"], "source_page": api["repository_url"], "doi": api["dataset_doi"],
            "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": {"creators": api["creators"], "title": api["name"], "doi": api["dataset_doi"], "repository": "UCI Machine Learning Repository"},
            "task": spec["task"], "shape": list(x.shape), "field_names": names, "integer_columns": integers,
            "field_units": dict(zip(names, units)), "protected_fields": protected_names + ["target", "row_ids", "split", "group_ids"],
            "protected_encoding": encoding, "splits": {name: int(np.sum(split == i)) for i, name in enumerate(SPLITS)},
            "split_code": dict(enumerate(SPLITS)), "split_policy": spec, "source_precision": "Shuttle original text contains integers; other sources CSV decimal strings parsed to float64; no measurement accuracy inferred.",
            "prepared_dtype": str(x.dtype), "measurement_precision": "not supplied; numeric representation is not sensor/measurement accuracy",
            "model": cfg["model"], "model_input_features": input_x.shape[1], "sources": sources, "archive_members": members,
            "notes": notes, "extra": extra, "usage_tolerance": None,
            "readiness": "data_precheck_and_clean_task_baseline_ready; detection/embedding not run",
            "source_field_evidence": "raw/uci_metadata.json variables and additional_info.variable_info; inconsistencies documented in notes",
            "precheck": {"finite_values": bool(np.isfinite(x).all()), "finite_targets": bool(np.isfinite(y).all()),
                         "unique_row_ids": len(set(ids)) == len(ids), "unique_input_groups": len(set(groups)),
                         "duplicate_complete_model_inputs": len(x) - len(set(exact)), "cross_partition_group_overlap": leak,
                         "cross_partition_encoded_input_overlap": exact_leak,
                         "class_counts": {name: {str(k): int(v) for k, v in zip(*np.unique(y[split == i], return_counts=True))}
                                          for i, name in enumerate(SPLITS)} if classification else None}}
    meta.update(id=spec["id"], domain={468: "ecommerce", 148: "instrument_telemetry", 165: "materials_science"}[spec["uci_id"]],
                structure="numerical_table", source_url=api["repository_url"], rows=len(x), split_counts=meta["splits"],
                ready=True, constraints={"integer_columns": integers, "lower_bounds": ([0] * x.shape[1] if spec["id"] in ("D11", "D13") else [None] * x.shape[1]),
                                         "upper_bounds": ([None] * 6 + [1, 1, None] if spec["id"] == "D11" else [None] * x.shape[1]),
                                         "measurement_precision_known": False, "no_silent_projection": True})
    if spec["id"] == "D13":
        meta["constraints"]["lower_bounds"][7] = 1
    descriptions = {
        "D11": ["Number of administrative pages visited", "Total time on administrative pages; source unit unspecified",
                "Number of informational pages visited", "Total time on informational pages; source unit unspecified",
                "Number of product-related pages visited", "Total time on product-related pages; source unit unspecified",
                "Google Analytics bounce-rate feature", "Google Analytics exit-rate feature",
                "Average value of a page visited before a transaction; currency unspecified"],
        "D12": ["Original numerical attribute " + str(i) + "; reliable semantic definition unavailable" for i in range(2, 10)],
        "D13": ["Cement quantity per cubic metre", "Blast-furnace slag quantity per cubic metre",
                "Fly-ash quantity per cubic metre", "Water quantity per cubic metre", "Superplasticizer quantity per cubic metre",
                "Coarse-aggregate quantity per cubic metre", "Fine-aggregate quantity per cubic metre", "Concrete curing age"]}
    meta["fields"] = [{"name": name, "description": descriptions[spec["id"]][j], "unit": units[j],
                       "integer_required": j in integers, "lower_bound": meta["constraints"]["lower_bounds"][j],
                       "upper_bound": meta["constraints"]["upper_bounds"][j],
                       "observed_min": float(x[:, j].min()), "observed_max": float(x[:, j].max()),
                       "observed_unique_values": len(np.unique(x[:, j])),
                       "observed_fractional_values": int(np.sum(x[:, j] != np.rint(x[:, j]))),
                       "observed_range_is_not_constraint": True, "measurement_accuracy": None}
                      for j, name in enumerate(names)]
    meta["precheck"]["all_evaluation_classes_present_in_training"] = bool(set(y.tolist()) <= set(y[split == 0].tolist())) if classification else None
    if any(leak.values()) or not meta["precheck"]["unique_row_ids"] or constraints(x, meta):
        raise ValueError("Source preparation did not pass constraints/split audit")
    dump(derived / "metadata.json", meta)
    report_dir = OUT / spec["slug"]
    report_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    predictions = {}
    constant = Counter(y[split == 0].tolist()).most_common(1)[0][0] if classification else float(y[split == 0].mean())
    for i, name in enumerate(SPLITS):
        selected = split == i
        pred, raw = _predict(model, input_x[selected], spec["task"])
        constant_pred = np.full(selected.sum(), constant)
        constant_scores = np.zeros((selected.sum(), len(model["classes"]))) if classification else None
        scores[name] = {"ridge": metrics(y[selected], pred, spec["task"], model["classes"], raw),
                        "constant": metrics(y[selected], constant_pred, spec["task"], model["classes"], constant_scores)}
        predictions.update({name + "_row_ids": ids[selected], name + "_target": y[selected], name + "_prediction": pred,
                            name + "_scores": raw, name + "_constant_prediction": constant_pred})
    np.savez_compressed(report_dir / "predictions.npz", **predictions)
    meta.update(task_metrics=scores["validation"]["ridge"], constant_metrics=scores["validation"]["constant"])
    dump(derived / "metadata.json", meta)
    dump(report_dir / "metrics.json", scores)
    dump(report_dir / "precheck.json", meta)
    clean = evaluate(derived)
    refit = evaluate(derived, x, mode="train-mark")
    if not np.array_equal(clean["prediction"], predictions["validation_prediction"]):
        raise AssertionError("Saved model replay differs")
    if not np.allclose(refit["scores"], predictions["validation_scores"], atol=1e-12, rtol=1e-12):
        raise AssertionError("Clean train-mark replay differs")
    dev = evaluate(derived, phase="development")
    if not np.array_equal(dev["prediction"], predictions["development_prediction"]):
        raise AssertionError("Development replay differs")
    # Verify nontrivial marked inputs actually reach the task. This is a smoke
    # check of the interface, not a watermark experiment or usability claim.
    changed = x.copy()
    test_row = np.flatnonzero(split == 3)[0]
    changed[test_row, 0] += 1 if 0 in integers else max(1e-3, abs(float(x[test_row, 0])) * 1e-3)
    probe = evaluate(derived, changed)
    delta = float(np.max(np.abs(probe["scores"] - clean["scores"])))
    rejected = False
    try:
        evaluate(derived, x[:-1])
    except ValueError:
        rejected = True
    fractional = x.astype(float)
    fractional[0, integers[0]] += .5
    fractional_rejected = False
    try:
        evaluate(derived, fractional)
    except ValueError:
        fractional_rejected = True
    val_change_refit = evaluate(derived, changed, mode="train-mark")
    heldout_not_used_for_fit = bool(np.allclose(val_change_refit["scores"], clean["scores"], atol=1e-12, rtol=1e-12))
    checks = {"saved_model_replay_exact": True, "clean_train_mark_replay_close": True,
              "development_phase_replay_exact": True, "noninteger_candidate_rejected": fractional_rejected,
              "heldout_candidate_not_used_in_train_mark_fit": heldout_not_used_for_fit,
              "changed_validation_input_score_max_delta": delta, "changed_validation_input_reaches_model": delta > 0,
              "bad_shape_rejected": rejected, "cross_partition_source_group_overlap_zero": not any(leak.values()),
              "probe_is_not_watermark_evaluation": True}
    if not checks["changed_validation_input_reaches_model"] or not rejected or not fractional_rejected or not heldout_not_used_for_fit:
        raise AssertionError("Task interface smoke check failed")
    dump(report_dir / "validation.json", checks)
    with open(report_dir / "split_index.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_id", "split_code", "split_name", "group_id"])
        writer.writerows(zip(ids, split.tolist(), [SPLITS[i] for i in split], groups))
    paths = [derived / "prepared.npz", derived / "model.npz", derived / "metadata.json", *sorted(report_dir.glob("*"))]
    dump(report_dir / "manifest.json", {"files": {str(p.relative_to(ROOT)): sha(p) for p in paths if p.name != "manifest.json"},
                                       "source_hashes": sources})
    return {"dataset_id": spec["id"], "slug": spec["slug"], "rows": len(x), "modifiable_fields": x.shape[1],
            "task": spec["task"], "splits": meta["splits"], "derived_dir": str(derived.relative_to(ROOT)),
            "validation": scores["validation"], "status": meta["readiness"], "checks": checks,
            "source": meta["source_page"], "notes": notes, "extra": extra}


def run(workers=3):
    cfg = json.loads(CONFIG.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda spec: prepare_one(spec, cfg), cfg["datasets"]))
    dump(OUT / "summary.json", results)
    import scipy
    dump(OUT / "environment.json", {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                                    "platform": platform.platform(), "created_utc": datetime.now(timezone.utc).isoformat(),
                                    "download_workers": workers, "no_new_packages_installed": True})
    lines = ["# 首批新增数值表格数据：预检与无水印任务基线", "",
             "已下载3项UCI真实公开数值数据，保留来源与哈希、受保护字段、划分索引、模型和预测。全部为CC BY 4.0。",
             "仅完成数据准备与原始任务基线；没有新增水印嵌入、检测校准或科学可用性结论。固定 Ridge 是轻量参考模型，不是最优任务模型。", "",
             "| ID | 数据集 | 保留记录 | 可改数值字段 | train/dev/cal/val | 验证集 Ridge | 常数基线 |", "|---|---|---:|---:|---|---|---|"]
    for r in results:
        m, c = r["validation"]["ridge"], r["validation"]["constant"]
        metric = f"accuracy={m['accuracy']:.4f}, macro-F1={m['macro_f1']:.4f}" if r["task"] == "classification" else f"RMSE={m['rmse']:.4f} MPa, R²={m['r2']:.4f}"
        baseline = f"accuracy={c['accuracy']:.4f}, macro-F1={c['macro_f1']:.4f}" if r["task"] == "classification" else f"RMSE={c['rmse']:.4f} MPa"
        lines.append(f"| {r['dataset_id']} | {r['slug']} | {r['rows']} | {r['modifiable_fields']} | {'/'.join(str(v) for v in r['splits'].values())} | {metric} | {baseline} |")
    lines += ["", "## 数据定义与边界", ""]
    for r in results:
        lines += [f"### {r['dataset_id']} {r['slug']}", "", f"官方来源：{r['source']}", ""]
        lines += ["- " + note for note in r["notes"]]
        if r["dataset_id"] == "D12":
            lines += [f"- 原官方训练集 {r['extra']['official_train_rows']} 条，测试集 {r['extra']['official_test_rows']} 条；排除与测试数值输入重复的训练记录 {r['extra']['excluded_train_count']} 条。"]
        lines += [""]
    lines += ["## 可复算接口", "", "运行：`TMPDIR=artifacts/benchmark_stage3_tmp OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/rp1/prepare_numerical_tabular_v1.py --workers 3`。", "",
              "`watermark.benchmark.numerical_tabular_v1.evaluate(dataset_dir, candidate_values, mode='inference-mark')` 用冻结模型评价被修改的验证输入；`mode='train-mark'` 在被修改的训练记录上重新拟合标准化和 Ridge，评价共同的干净验证集。candidate_values 必须匹配 prepared.npz 的全部行顺序与形状，标签与保护协变量不可修改。", "",
              "模型 alpha=1 在本批执行前固定；开发集、校准集和验证集不参与参数选择或训练。校准划分仅预留给后续水印检测，未通过这些划分计算检测阈值。", "",
              "表示精度与测量精度分开登记；整数、非负量、比例范围均在评价入口检查，不静默投影。原始分组跨划分重叠为0。没有实体/设备/实验批次标识的数据无法宣称实体级完全独立。", "",
              "后续正式水印比较仍需登记兼容方法、预算及检测校准；当前准备结果不能代替正式水印效果。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    files = [CONFIG, Path(__file__), ROOT / "scripts/rp1/prepare_numerical_tabular_v1.py", *sorted(OUT.rglob("*"))]
    dump(OUT / "manifest.json", {"files": {str(p.relative_to(ROOT)): sha(p) for p in files if p.is_file() and p != OUT / "manifest.json" and p.suffix != ".log"},
                                 "excluded": "Live console .log files; numerical results and source checksums are included"})
    return results
