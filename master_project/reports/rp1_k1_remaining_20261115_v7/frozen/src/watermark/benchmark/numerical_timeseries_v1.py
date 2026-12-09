"""Real numerical time-series preparation and fixed, candidate-aware task evaluation.

Only numeric sensor records are watermark inputs. Labels, subject/cycle/time IDs,
and splits are immutable evaluation information. No image/audio/video is loaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request
import zipfile

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/numerical_expansion_v1"
DERIVED = ROOT / "data/derived/numerical_expansion_v1"
OUT = ROOT / "results/rp1_numerical_expansion_v1/timeseries"
PHASES = ("train", "development", "calibration", "validation")
SOURCES = {
    "har": ("D14", 240, "human+activity+recognition+using+smartphones", "10.24432/C54S4K"),
    "hydraulic": ("D15", 447, "condition+monitoring+of+hydraulic+systems", "10.24432/C5CW21"),
    "appliances": ("D16", 374, "appliances+energy+prediction", "10.24432/C5VC8G"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def source(name):
    did, uid, slug, doi = SOURCES[name]
    path = RAW / name / "source.zip"
    url = f"https://archive.ics.uci.edu/static/public/{uid}/{slug}.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        part = path.with_suffix(".download")
        with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as f:
            while chunk := r.read(1024 * 1024):
                f.write(chunk)
        part.rename(path)
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Incomplete source archive: {path}")
    info = {"dataset_id": did, "uci_id": uid, "source_page": f"https://archive.ics.uci.edu/dataset/{uid}/{slug}",
            "download_url": url, "doi": doi, "license": "CC BY 4.0 (UCI official page, checked 2026-10-22)",
            "source_zip_sha256": sha(path), "source_bytes": path.stat().st_size}
    info["attribution"] = {"har": "Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013)",
                           "hydraulic": "Helwig, Pignanelli and Schuetze (2015)",
                           "appliances": "Candanedo (2017)"}[name]
    if name == "har":
        info["bundled_readme_terms"] = "Legacy inner README prohibits commercial use; current UCI page states CC BY 4.0. Record both; no claim of unrestricted redistribution."
        info["license_status"] = "local academic use compatible; resolve source-term discrepancy before broader redistribution"
    dump(path.parent / "source_manifest.json", info)
    return zipfile.ZipFile(path), info


def class_metrics(y, pred, classes):
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    lookup = {int(c): i for i, c in enumerate(classes)}
    for a, b in zip(y, pred):
        cm[lookup[int(a)], lookup[int(b)]] += 1
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(len(classes), float), where=denom > 0)
    recall = np.divide(np.diag(cm), cm.sum(1), out=np.zeros(len(classes), float), where=cm.sum(1) > 0)
    return {"n": len(y), "accuracy": float(np.mean(y == pred)), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(recall.mean()), "classes": classes.tolist(), "confusion_matrix": cm.tolist()}


def regression_metrics(y, pred):
    err = pred - y
    denom = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "rmse_Wh": float(np.sqrt(np.mean(err ** 2))),
            "mae_Wh": float(np.mean(abs(err))), "r2": float(1 - np.sum(err ** 2) / denom)}


def sequence_features(x):
    """Recomputed from candidate numeric arrays, never cached clean features."""
    delta = np.diff(x, axis=1)
    centered = x - x.mean(axis=1, keepdims=True)
    variance = np.mean(centered ** 2, axis=1)
    ac = np.mean(centered[:, 1:] * centered[:, :-1], axis=1) / np.maximum(variance, 1e-16)
    parts = [x.mean(1), x.std(1), x.min(1), x.max(1), np.median(x, axis=1),
             np.quantile(x, .25, axis=1), np.quantile(x, .75, axis=1),
             np.sqrt(np.mean(x ** 2, axis=1)), np.mean(abs(delta), axis=1), delta.std(1), ac]
    power = abs(np.fft.rfft(centered, axis=1)) ** 2 / x.shape[1] ** 2
    for ix in np.array_split(np.arange(1, power.shape[1]), 4):
        parts.append(power[:, ix].sum(1))
    for a in range(x.shape[-1]):
        for b in range(a + 1, x.shape[-1]):
            parts.append(np.mean(centered[:, :, a] * centered[:, :, b], axis=1)[:, None])
    return np.concatenate(parts, axis=1)


def features(name, values, prepared):
    if name != "appliances":
        return sequence_features(values)
    # At origin t, use only t-5,...,t to predict t+1. Never future observations.
    ix = np.maximum(np.arange(len(values))[:, None] - np.arange(5, -1, -1), 0)
    windows = values[ix]
    minutes = prepared["timestamp"].astype("datetime64[m]").astype(np.int64) % (24 * 60)
    cyc = 2 * np.pi * minutes / (24 * 60)
    return np.c_[values, windows.mean(1), windows.std(1), windows[:, :, 0], np.sin(cyc), np.cos(cyc)]


def fit_model(x, y, classification):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1
    z = np.c_[np.ones(len(x)), (x - mean) / scale]
    if classification:
        classes = np.unique(y)
        yi = np.searchsorted(classes, y)
        target = np.eye(len(classes))[yi]
        # Fixed regularization chosen before observing this dataset's validation.
        alpha = 1.0
        def loss(flat):
            w = flat.reshape(z.shape[1], len(classes))
            logits = z @ w
            logits -= logits.max(1, keepdims=True)
            ep = np.exp(logits)
            prob = ep / ep.sum(1, keepdims=True)
            val = -np.log(np.maximum(prob[np.arange(len(z)), yi], 1e-300)).sum()
            val += .5 * alpha * np.sum(w[1:] ** 2)
            grad = z.T @ (prob - target)
            grad[1:] += alpha * w[1:]
            return val, grad.ravel()
        opt = minimize(loss, np.zeros(z.shape[1] * len(classes)), jac=True, method="L-BFGS-B",
                       options={"maxiter": 1500, "ftol": 1e-10})
        model = {"kind": np.array("softmax"), "mean": mean, "scale": scale,
                 "weights": opt.x.reshape(z.shape[1], len(classes)), "classes": classes,
                 "constant": np.array(classes[np.argmax(np.bincount(yi))])}
        info = {"algorithm": "fixed L2 softmax on recomputed sequence statistics", "alpha": alpha,
                "optimizer_success": bool(opt.success), "optimizer_message": str(opt.message), "iterations": int(opt.nit)}
    else:
        alpha = 10.0
        penalty = np.eye(z.shape[1]) * alpha
        penalty[0, 0] = 0
        weights = np.linalg.solve(z.T @ z + penalty, z.T @ y)
        model = {"kind": np.array("ridge"), "mean": mean, "scale": scale, "weights": weights,
                 "constant": np.array(y.mean())}
        info = {"algorithm": "fixed Ridge on six-step causal history", "alpha": alpha}
    info.update({"fit_rows": len(x), "feature_count": x.shape[1], "standardization_fit": "train_only",
                 "selection": "fixed before execution; no validation-based tuning", "task_scenario": "I: fixed clean-trained model, candidate inference input"})
    return model, info


def predict(x, model):
    score = np.c_[np.ones(len(x)), (x - model["mean"]) / model["scale"]] @ model["weights"]
    return model["classes"][score.argmax(1)] if str(model["kind"]) == "softmax" else score


def evaluate(dataset_dir, candidate_values, phase=None, return_arrays=False):
    """Evaluate same-shaped replacement values using immutable targets/splits/model.

    Returns all four phase metrics for auditing. Validation is the comparison
    endpoint; train metrics are descriptive and never retrain the frozen model.
    """
    directory = Path(dataset_dir)
    if phase is not None and phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES} or None")
    with np.load(directory / "prepared.npz", allow_pickle=False) as f:
        prepared = dict(f)
    with np.load(directory / "model.npz", allow_pickle=False) as f:
        model = dict(f)
    candidate = np.asarray(candidate_values)
    original = prepared["values"]
    if candidate.shape != original.shape or not np.isfinite(candidate).all():
        raise ValueError("candidate_values must have the original shape and finite numeric entries")
    name = json.loads((directory / "metadata.json").read_text())["name"]
    x = features(name, candidate, prepared)
    pred = predict(x, model)
    cls = str(model["kind"]) == "softmax"
    changed = np.any(candidate != original, axis=tuple(range(1, candidate.ndim)))
    if name == "appliances":
        ix = np.maximum(np.arange(len(candidate))[:, None] - np.arange(5, -1, -1), 0)
        exposed = changed[ix].any(1)
    else:
        exposed = changed
    result = {"dataset": name, "candidate_features_recomputed": True, "scenario": "fixed_clean_model",
              "modified_record_fraction": float(changed.mean()), "phases": {}}
    if return_arrays:
        result["arrays"] = {}
    for k, phase_name in enumerate(PHASES):
        if phase is not None and phase_name != phase:
            continue
        mask = (prepared["split"] == k) & prepared["eligible"]
        if not mask.any():
            continue
        y = prepared["target"][mask]
        metrics = class_metrics(y, pred[mask], model["classes"]) if cls else regression_metrics(y, pred[mask])
        metrics["changed_input_fraction"] = float(exposed[mask].mean())
        result["phases"][phase_name] = metrics
        if return_arrays:
            result["arrays"][phase_name] = {"prediction": pred[mask], "target": y,
                                                "row_ids": prepared["row_ids"][mask]}
    return result


def save(name, prepared, metadata):
    directory = DERIVED / name
    directory.mkdir(parents=True, exist_ok=True)
    values = prepared["values"]
    assert np.isfinite(values).all()
    assert len(values) == len(prepared["target"]) == len(prepared["split"])
    np.savez_compressed(directory / "prepared.npz", **prepared)
    metadata.update({"name": name, "prepared_shape": list(values.shape), "prepared_dtype": str(values.dtype),
                     "observed_min_per_channel": values.reshape(-1, values.shape[-1]).min(0).tolist(),
                     "observed_max_per_channel": values.reshape(-1, values.shape[-1]).max(0).tolist(),
                     "missing_numeric_values": int((~np.isfinite(values)).sum()),
                     "measurement_quantum": None, "measurement_quantum_note": "Source text representation does not establish sensor measurement resolution.",
                     "split_codes": dict(enumerate(PHASES)), "protected_arrays": [k for k in prepared if k != "values"],
                     "watermark_evaluation_entry": "watermark.benchmark.numerical_timeseries_v1:evaluate"})
    dump(directory / "metadata.json", metadata)
    x = features(name, values, prepared)
    train = (prepared["split"] == 0) & prepared["eligible"]
    model, model_info = fit_model(x[train], prepared["target"][train], name != "appliances")
    np.savez_compressed(directory / "model.npz", **model)
    dump(directory / "model_protocol.json", model_info)
    result = evaluate(directory, values)
    pred = predict(x, model)
    constant_pred = np.full(len(values), model["constant"])
    cls = name != "appliances"
    result["constant_baseline"] = {}
    result["persistence_baseline"] = {}
    for k, phase in enumerate(PHASES):
        mask = (prepared["split"] == k) & prepared["eligible"]
        y = prepared["target"][mask]
        result["constant_baseline"][phase] = class_metrics(y, constant_pred[mask], model["classes"]) if cls else regression_metrics(y, constant_pred[mask])
        if not cls:
            result["persistence_baseline"][phase] = regression_metrics(y, values[mask, 0])
    np.savez_compressed(directory / "baseline_predictions.npz", prediction=pred, constant_prediction=constant_pred,
                        row_ids=prepared["row_ids"], eligible=prepared["eligible"], split=prepared["split"], target=prepared["target"])
    result["model"] = model_info
    result["split_counts"] = {phase: int(((prepared["split"] == k) & prepared["eligible"]).sum()) for k, phase in enumerate(PHASES)}
    result["source"] = metadata["source"]
    result["limitations"] = metadata["limitations"]
    result["baseline_only_no_watermark_experiment"] = True
    metadata.update({"id": SOURCES[name][0], "domain": {"har": "human_motion_sensors", "hydraulic": "industrial_hydraulic_sensors", "appliances": "building_energy_sensors"}[name],
                     "source_url": metadata["source"]["source_page"], "license": "CC BY 4.0 on UCI page; legacy bundled noncommercial clause" if name == "har" else "CC BY 4.0",
                     "rows": len(values), "shape": list(values.shape), "split_counts": result["split_counts"],
                     "model": model_info, "task_metrics": result["phases"], "constant_metrics": result["constant_baseline"],
                     "ready": True, "ready_scope": "real-data precheck and fixed clean-trained task; no watermark experiment yet"})
    metadata["integer_columns"] = ["Appliances", "lights"] if name == "appliances" else []
    metadata["integer_column_indices"] = [0, 1] if name == "appliances" else []
    metadata["lower_bounds"] = ({f: 0.0 for f in prepared["field_names"].tolist()
                                 if f in ("Appliances", "lights", "Windspeed", "Visibility") or f.startswith("RH")} if name == "appliances" else {})
    metadata["upper_bounds"] = ({f: 100.0 for f in prepared["field_names"].tolist() if f.startswith("RH")} if name == "appliances" else {})
    metadata["weakness"] = {"har": "Single handset protocol; overlapping windows within subjects; this fixed statistical-feature model does not establish cross-device generalization.",
                            "hydraulic": "Temperature-to-cooler classification is very easy (validation accuracy 1.0); one rig, no independent session labels. Keep grouped protocol and do not interpret unchanged accuracy as preservation of all physical uses.",
                            "appliances": "Single building and time period; fixed Ridge is a lightweight baseline and remaining event peaks are difficult; only next-step inference is supported."}[name]
    result["weakness"] = metadata["weakness"]
    dump(directory / "metadata.json", metadata)
    result["artifacts"] = {str(p.relative_to(ROOT)): sha(p) for p in sorted(directory.iterdir()) if p.is_file() and p.name != "baseline.json"}
    dump(directory / "baseline.json", result)
    dump(OUT / f"{name}.json", result)
    return result


def prepare_har():
    archive, provenance = source("har")
    # UCI's outer distribution contains the original inner archive.
    if "UCI HAR Dataset.zip" in archive.namelist():
        archive = zipfile.ZipFile(io.BytesIO(archive.read("UCI HAR Dataset.zip")))
    fields = [f"{kind}_{axis}" for kind in ("total_acc", "body_gyro") for axis in "xyz"]
    arrays, labels, subjects, row_ids, official = [], [], [], [], []
    prefix = "UCI HAR Dataset/"
    for phase in ("train", "test"):
        get = lambda p: np.loadtxt(archive.open(prefix + phase + "/" + p))
        vals = np.stack([get(f"Inertial Signals/{f}_{phase}.txt") for f in fields], axis=-1)
        arrays.append(vals)
        labels.append(get(f"y_{phase}.txt").astype(np.int16))
        subjects.append(get(f"subject_{phase}.txt").astype(np.int16))
        row_ids.extend([f"{phase}:{i+1}" for i in range(len(vals))])
        official.extend([phase] * len(vals))
    values, target, subject_id = np.concatenate(arrays), np.concatenate(labels), np.concatenate(subjects)
    official = np.array(official)
    train_subjects = np.unique(subject_id[official == "train"])
    np.random.default_rng(20261022).shuffle(train_subjects)
    split = np.full(len(values), 3, np.int8)
    assignments = [train_subjects[:15], train_subjects[15:18], train_subjects[18:]]
    for k, group in enumerate(assignments):
        split[np.isin(subject_id, group)] = k
    assert all(len(np.unique(split[subject_id == s])) == 1 for s in np.unique(subject_id))
    assert np.all((split == 3) == (official == "test"))
    prepared = dict(values=values, target=target, split=split, eligible=np.ones(len(values), bool),
                    row_ids=np.array(row_ids), field_names=np.array(fields), subject_id=subject_id,
                    sample_offset_seconds=np.arange(128) / 50, original_split=official)
    meta = {"source": provenance, "structure": "window,time,channel", "task": "six-class activity classification",
            "units": ["g"] * 3 + ["rad/s"] * 3, "sampling_rate_hz": 50, "window_seconds": 2.56,
            "split_rule": "Official test subjects remain validation; fixed seed partitions the 21 official train subjects into 15/3/3 train/dev/cal subjects.",
            "subjects_per_split": {p: np.unique(subject_id[split == k]).tolist() for k, p in enumerate(PHASES)},
            "constraints": "Finite signed numeric values; IDs/labels protected; no invented sensor-resolution quantization.",
            "limitations": ["Official filtered 128-step windows with 50% overlap, not untouched continuous sensor data.",
                            "All overlapping windows from a subject share one split; windows within a subject are not independent repeats.",
                            "Only total acceleration and angular velocity are inputs; derived body acceleration and 561-feature table excluded.",
                            "No images, audio, video, or model-watermark data used; published videos used for original labeling are not downloaded.",
                            "Single device protocol and 30 subjects; no device/clinical generalization claim."]}
    return save("har", prepared, meta)


def prepare_hydraulic():
    archive, provenance = source("hydraulic")
    profile = np.loadtxt(archive.open("profile.txt"))
    # Native 1 Hz group only: no interpolation of faster channels or virtual
    # cooling-efficiency signals that could trivially encode the cooler label.
    fields = ["TS1", "TS2", "TS3", "TS4"]
    values = np.stack([np.loadtxt(archive.open(f"{f}.txt")) for f in fields], axis=-1)
    target = profile[:, 0].astype(np.int16)
    # Entire operating configurations are held together, including repeated runs.
    # Configuration labels are used only to build group-disjoint partitions.
    configs, inverse = np.unique(profile[:, :4], axis=0, return_inverse=True)
    split = np.full(len(values), -1, np.int8)
    rng = np.random.default_rng(20261022)
    for cls in np.unique(target):
        ids = np.flatnonzero(configs[:, 0] == cls)
        rng.shuffle(ids)
        a, b, c = int(.60 * len(ids)), int(.75 * len(ids)), int(.85 * len(ids))
        if min(a, b-a, c-b, len(ids)-c) < 1:
            raise ValueError("Too few configuration groups to create four splits")
        for k, subset in enumerate(np.split(ids, [a, b, c])):
            split[np.isin(inverse, subset)] = k
    # Remove two cycles on each side of a cross-split boundary. This is a
    # conservative engineering guard; cannot guarantee removal of slow drift.
    eligible = np.ones(len(values), bool)
    boundaries = np.flatnonzero(split[1:] != split[:-1]) + 1
    for b in boundaries:
        eligible[max(0, b-2):min(len(values), b+2)] = False
    for group in np.unique(inverse):
        assert len(np.unique(split[inverse == group])) == 1
    assert all(set(np.unique(target[(split == k) & eligible])) == set(np.unique(target)) for k in range(4))
    prepared = dict(values=values, target=target, split=split, eligible=eligible,
                    row_ids=np.array([f"cycle:{i+1}" for i in range(len(values))]), field_names=np.array(fields),
                    cycle_index=np.arange(1, len(values)+1), condition_profile=profile,
                    configuration_group=inverse, sample_offset_seconds=np.arange(60))
    meta = {"source": provenance, "structure": "cycle,time,channel", "task": "cooler condition classification: 3/20/100 percent",
            "units": ["degree_C"] * 4, "sampling_rate_hz": 1, "window_seconds": 60,
            "split_rule": "Four-condition operating configuration groups, stratified by cooler label and shuffled with fixed seed; 60/15/10/15% groups; two-cycle guards at each cross-split boundary.",
            "configuration_groups": len(configs), "cross_split_boundaries": len(boundaries), "guard_excluded_cycles": int((~eligible).sum()),
            "groups_per_split": {p: np.unique(inverse[split == k]).tolist() for k, p in enumerate(PHASES)},
            "constraints": "Finite temperature measurements; immutable cooler labels, condition profiles, cycle IDs; no virtual CE/CP/SE inputs.",
            "limitations": ["Four native 1 Hz temperature channels only; 100 Hz pressure and 10 Hz flow signals remain in source archive but are not evaluated.",
                            "One test rig; split tests held-out operating configurations, not new machines or strictly future periods.",
                            "Condition profiles guide group stratification only and are never model inputs; using temperatures for cooler condition may be an easy task.",
                            "Source lacks independent experiment/session timestamps. Two-cycle exclusion reduces adjacency but cannot establish independent physical runs.",
                            "Precheck rejected an initial five-cycle guard because most configuration runs last ten cycles and calibration/validation lost classes. Guard reduced to two before fitting any hydraulic model; no performance-based selection.",
                            "Unstable cycles are retained and their source flag is recorded; no outcome-driven filtering."]}
    return save("hydraulic", prepared, meta)


def prepare_appliances():
    archive, provenance = source("appliances")
    member = next(n for n in archive.namelist() if n.endswith("energydata_complete.csv"))
    rows = list(csv.DictReader(io.TextIOWrapper(archive.open(member), encoding="utf-8-sig")))
    fields = [f for f in rows[0] if f not in ("date", "rv1", "rv2")]
    assert fields[0] == "Appliances"
    values = np.array([[float(row[f]) for f in fields] for row in rows])
    timestamp = np.array([r["date"] for r in rows], dtype="datetime64[s]")
    assert np.all(np.diff(timestamp).astype("timedelta64[s]").astype(int) == 600)
    n = len(values)
    split = np.zeros(n, np.int8)
    for k, cut in enumerate((int(.60*n), int(.75*n), int(.85*n)), start=1):
        split[cut:] = k
    target = np.r_[values[1:, 0], 0.0]
    ix = np.maximum(np.arange(n)[:, None] - np.arange(5, -1, -1), 0)
    eligible = (np.arange(n) >= 5) & (np.arange(n) < n-1)
    eligible &= np.all(split[ix] == split[:, None], axis=1)
    eligible[:-1] &= split[:-1] == split[1:]
    units = ["Wh" if f in ("Appliances", "lights") else "percent" if f.startswith("RH") else
             "mm_Hg" if f == "Press_mm_hg" else "m/s" if f == "Windspeed" else "km" if f == "Visibility" else "degree_C" for f in fields]
    prepared = dict(values=values, target=target, split=split, eligible=eligible,
                    row_ids=timestamp.astype(str), field_names=np.array(fields), timestamp=timestamp,
                    target_index=np.minimum(np.arange(n)+1, n-1))
    meta = {"source": provenance, "structure": "time,channel", "task": "next 10-minute appliance energy prediction from six past/current records",
            "units": units, "sample_period_seconds": 600, "history_steps": 6, "prediction_horizon_steps": 1,
            "split_rule": "Chronological raw-record 60/15/10/15%; only score origins whose six input records and next-step target remain in the same split.",
            "constraints": "Protect timestamps and future target; energy nonnegative, source integer Wh fields retained; relative humidity 0..100 percent; no clipping or fabricated quantization.",
            "limitations": ["Single house and about 4.5 months; no cross-building generalization claim.",
                            "Two source random variables rv1/rv2 excluded; source hourly weather was interpolated by authors and is not independent 10-minute weather measurement.",
                            "Forecasting task is a declared adaptation of source energy prediction, using only past/current values; original next-step target remains immutable.",
                            "Rolling windows overlap within each split; rows are not independent trials.",
                            "Final target is an unused zero placeholder with eligible=False; it is never scored."]}
    return save("appliances", prepared, meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        started = time.monotonic()
        result = globals()[f"prepare_{name}"]()
        print(json.dumps({"dataset": name, "elapsed_seconds": round(time.monotonic()-started, 2),
                          "validation": result["phases"]["validation"], "split_counts": result["split_counts"]}), flush=True)
    summary = {name: json.loads((OUT / f"{name}.json").read_text()) for name in SOURCES if (OUT / f"{name}.json").exists()}
    dump(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
