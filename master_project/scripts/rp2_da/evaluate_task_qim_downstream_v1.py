#!/usr/bin/env python3
"""Compare the frozen fit-period TA-QIM candidate and six reference branches.

This is a diagnostic on the model-fitting period, not an independent
confirmation.  Every branch is passed through the same frozen Original POD,
sensors, normalisation and ten LSTMs; no branch is refitted.  Weeks [0,50)
of each branch are its own recurrent burn-in, and [50,1253) are scored against
Original.  Future-period arrays and OISST Test are never opened.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"

import numpy as np
import torch
import netCDF4
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "downstream/sdeim_python/src"))
from sdeim.lstm import KernelLSTM, Normalization, denormalize, normalize, predict_with_burn_in

BASE = ROOT / "results/rp1_confirmation_v2/sdeim"
ARRAYS = BASE / "original"
DEFAULT_OUT = ROOT / "results/rp2_independent_confirmation_v2/downstream/task_qim_comparison"
FORMAL_MANIFEST = ROOT / "results/rp2_independent_confirmation_v2/development/task_qim_formal_candidate/ta_qim_formal_candidate_manifest.json"
FIT_STOP, SCORE_START, N = 1253, 50, 44219
SEEDS = list(range(10))
BRANCHES = ("original", "ta_qim", "AK", "HGW", "task_off", "sensor_null", "random_direction")
QIM_BRANCHES = ("ta_qim", "task_off", "sensor_null", "random_direction")
REFERENCE_MARGIN = 0.005


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def path_from(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_packed_prefix(path: Path, stop: int = FIT_STOP,
                       expected_shape: tuple[int, int, int] = (1670, 180, 360)) -> np.ndarray:
    """Decode only the fit-period prefix of the packed sst.npy ZIP member."""
    with zipfile.ZipFile(path) as archive, archive.open("sst.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported native NPY header {version}")
        if shape != expected_shape or dtype != np.dtype("int16") or fortran or not 0 < stop <= shape[0]:
            raise ValueError("Unexpected native packed SST header")
        count = int(stop * shape[1] * shape[2])
        payload = stream.read(count * dtype.itemsize)
        if len(payload) != count * dtype.itemsize:
            raise ValueError("Truncated native fit-period SST prefix")
        return np.frombuffer(payload, dtype=dtype).reshape(stop, shape[1], shape[2])


def ci95(values: list[float] | np.ndarray) -> list[float]:
    x = np.asarray(values, dtype=np.float64)
    if x.size < 2 or not np.isfinite(x).all():
        raise ValueError("A finite paired seed panel is required")
    half = float(student_t.ppf(.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return [float(x.mean() - half), float(x.mean() + half)]


def distortion(chunks, sensor_values: np.ndarray, original: np.ndarray,
               sensors: np.ndarray) -> dict[str, Any]:
    sums = np.zeros(2, dtype=np.float64)
    counts = np.zeros(2, dtype=np.int64)
    maximum = 0.0
    for start, values in chunks:
        difference = np.asarray(values, dtype=np.float64) - original[start:start + len(values)]
        if not np.isfinite(difference).all():
            raise ValueError("Nonfinite branch field")
        sums[0] += np.sum(difference * difference)
        counts[0] += difference.size
        scored = difference[:, SCORE_START:]
        sums[1] += np.sum(scored * scored)
        counts[1] += scored.size
        maximum = max(maximum, float(np.max(np.abs(difference))))
    sensor_delta = sensor_values - original[sensors]
    return {
        "field_rms_celsius_full_fit": float(np.sqrt(sums[0] / counts[0])),
        "field_rms_celsius_scored": float(np.sqrt(sums[1] / counts[1])),
        "field_max_abs_delta_celsius": maximum,
        "sensor_rms_celsius_full_fit": float(np.sqrt(np.mean(sensor_delta ** 2))),
        "sensor_rms_celsius_scored": float(np.sqrt(np.mean(sensor_delta[:, SCORE_START:] ** 2))),
        "sensor_max_abs_delta_celsius": float(np.max(np.abs(sensor_delta))),
        "sensor_inputs_identical_including_burn_in": bool(np.array_equal(sensor_values, original[sensors])),
    }


def load_branches(branch_manifest: dict, original: np.ndarray, sensors: np.ndarray,
                  ocean: np.ndarray, mean: np.ndarray) -> tuple[dict, dict]:
    inputs = {"original": np.array(original[sensors], dtype=np.float64)}
    details = {"original": {"path": str((ARRAYS / "train_anomalies.npy").relative_to(ROOT)),
        "sha256": sha256(ARRAYS / "train_anomalies.npy"),
        "field_rms_celsius_full_fit": 0.0, "field_rms_celsius_scored": 0.0,
        "field_max_abs_delta_celsius": 0.0, "sensor_rms_celsius_full_fit": 0.0,
        "sensor_rms_celsius_scored": 0.0, "sensor_max_abs_delta_celsius": 0.0,
        "sensor_inputs_identical_including_burn_in": True}}
    formal = json.loads(FORMAL_MANIFEST.read_text())
    if formal["status"] != "FIT_ONLY_TAQIM_CANDIDATE_READY" or formal["fit_indices"] != [0, FIT_STOP]:
        raise ValueError("Formal TA-QIM candidate is not ready on the fit scope")
    source_digest = details["original"]["sha256"]
    if branch_manifest["source_sha256"] != source_digest or formal["inputs"]["source_sha256"] != source_digest:
        raise ValueError("Branch preparation and TA-QIM use different Original fit sources")
    for name in QIM_BRANCHES:
        row = branch_manifest["branches"][name]
        if not row.get("detection", {}).get("accepted", False):
            raise ValueError(f"QIM branch has not passed save/read detection: {name}")
        p = path_from(row["path"])
        digest = sha256(p)
        if digest != row["sha256"]:
            raise ValueError(f"Changed branch artifact: {name}")
        if name == "ta_qim" and (digest != formal["candidate"]["sha256"] or
                                 p.resolve() != path_from(formal["candidate"]["path"]).resolve()):
            raise ValueError("TA-QIM branch does not match the frozen formal candidate")
        x = np.load(p, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, FIT_STOP) or x.dtype != np.float64:
            raise ValueError(f"Incorrect {name} shape/dtype")
        inputs[name] = np.array(x[sensors], dtype=np.float64)
        chunks = ((a, x[a:a + 1024]) for a in range(0, N, 1024))
        details[name] = {"path": str(p.relative_to(ROOT)), "sha256": digest,
                         **distortion(chunks, inputs[name], original, sensors),
                         "physical_benchmark": row["physical_benchmark"],
                         "readback_detection": row["detection"]}
        physical = details[name]["physical_benchmark"]
        details[name]["physical_RMS_reference_pass"] = bool(physical["rms_within_limit"])
        details[name]["physical_max_abs_reference_pass"] = bool(physical["max_abs_within_limit"])
        details[name]["constraint_role"] = ("candidate_or_control_within_physical_reference_limits"
            if physical["rms_within_limit"] and physical["max_abs_within_limit"]
            else "physical_reference_failure_negative_control; not matched-all-constraints evidence")
    for name, native_name in (("AK", "AK"), ("HGW", "HGW-OISST-adapted")):
        p = ROOT / "results/rq2_native_v1.68/artifacts" / native_name / "embed_001/artifact.npz"
        raw = read_packed_prefix(p)
        with np.load(p, allow_pickle=False) as archive:
            if not np.array_equal(archive["time_index"][:FIT_STOP], np.arange(FIT_STOP)):
                raise ValueError(f"Unexpected native {name} time order")
            if not np.array_equal(archive["ocean_pk_indices"], ocean):
                raise ValueError(f"Unexpected native {name} ocean layout")
            flat = raw.reshape(FIT_STOP, -1)
            inputs[name] = flat[:, ocean[sensors]].T.astype(np.float64) * .01 - mean[sensors, None]
            chunks = ((a, flat[:, ocean[a:a + 1024]].T.astype(np.float64) * .01 - mean[a:a + 1024, None])
                      for a in range(0, N, 1024))
            details[name] = {"path": str(p.relative_to(ROOT)), "sha256": sha256(p),
                "native_key": "embed_001", "decode": "int16 * 0.01 in float64 minus frozen Original mean",
                "role": "native positive baseline; payload and field RMS are not matched to QIM",
                **distortion(chunks, inputs[name], original, sensors)}
        del raw, flat
    if not details["sensor_null"]["sensor_inputs_identical_including_burn_in"]:
        raise ValueError("Sensor-null branch must preserve every fixed sensor input, including burn-in")
    return inputs, details


def coefficients(model: KernelLSTM, values: np.ndarray, ist: Normalization,
                 tst: Normalization, b_plus: np.ndarray, z: np.ndarray) -> np.ndarray:
    x = normalize(values, ist)
    xi = denormalize(predict_with_burn_in(model, x[:, :SCORE_START], x[:, SCORE_START:]), tst)
    return b_plus @ values[:, SCORE_START:] + z @ xi


def score_coefficients(phi: np.ndarray, candidate: np.ndarray, baseline: np.ndarray,
                       truth: np.ndarray) -> dict[str, Any]:
    weeks = truth.shape[1]
    sq_error = np.zeros(weeks)
    sq_truth = np.zeros(weeks)
    abs_error, drift_sq, drift_max = 0.0, 0.0, 0.0
    # Compute both actual reconstructions in identical batches.  Subtracting
    # their metrics alone could hide large, cancelling output changes.
    for a in range(0, len(phi), 1024):
        block = phi[a:a + 1024]
        rec = block @ candidate
        original_rec = block @ baseline
        expected = np.asarray(truth[a:a + 1024])
        error = rec - expected
        drift = rec - original_rec
        sq_error += np.sum(error * error, axis=0)
        sq_truth += np.sum(expected * expected, axis=0)
        abs_error += float(np.sum(np.abs(error)))
        drift_sq += float(np.sum(drift * drift))
        drift_max = max(drift_max, float(np.max(np.abs(drift))))
    if np.any(sq_truth <= 0):
        raise ValueError("Original weekly norm must be positive")
    weekly_re = np.sqrt(sq_error / sq_truth)
    size = truth.size
    return {"RE": float(weekly_re.mean()), "RMSE": float(np.sqrt(sq_error.sum() / size)),
            "MAE": float(abs_error / size), "weekly_RE": weekly_re.tolist(),
            "reconstruction_difference_RMS": float(np.sqrt(drift_sq / size)),
            "reconstruction_difference_max_abs": drift_max}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch-manifest", type=Path, default=DEFAULT_OUT / "branch_manifest.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    frozen_path = BASE / "manifest.json"
    frozen = json.loads(frozen_path.read_text())
    if frozen["split"]["fit_indices"] != [0, FIT_STOP] or frozen["fixed_pipeline"]["seeds"] != SEEDS:
        raise ValueError("Unexpected frozen Original fitting scope")
    branch_path = args.branch_manifest.resolve()
    manifest = json.loads(branch_path.read_text())
    if manifest.get("status") != "FIT_PERIOD_BRANCHES_READY":
        raise ValueError("Branch preparation is not complete")
    if manifest.get("fit_indices") != [0, FIT_STOP]:
        raise ValueError("Branch manifest does not declare the fit-only scope")
    if set(QIM_BRANCHES) - set(manifest["branches"]):
        raise ValueError("Branch manifest is incomplete")
    tracked: dict[str, str] = {}

    def frozen_array(name: str, directory: Path = ARRAYS):
        path = directory / name
        relative = str(path.relative_to(ROOT))
        digest = sha256(path)
        if digest != frozen["artifacts"][relative]:
            raise ValueError(f"Frozen artifact changed: {relative}")
        tracked[relative] = digest
        return np.load(path, mmap_mode="r", allow_pickle=False)

    original = frozen_array("train_anomalies.npy")
    mean = frozen_array("train_mean.npy")
    sensors = np.asarray(frozen_array("cpqr_sensor_indices.npy"), dtype=np.int64)
    ocean = np.asarray(frozen_array("ocean_indices.npy"), dtype=np.int64)
    phi = frozen_array("Phi_300.npy")
    b_plus = frozen_array("B_pseudoinverse.npy")
    z = frozen_array("Z.npy")
    if original.shape != (N, FIT_STOP) or original.dtype != np.float64:
        raise ValueError("Unexpected Original fit array")
    rp2_basis = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
    rp2_sensors = np.load(rp2_basis / "sensor_indices.npy", allow_pickle=False)
    qs = np.load(rp2_basis / "Q_s.npy", allow_pickle=False)
    if not np.array_equal(sensors, rp2_sensors):
        raise ValueError("TA-QIM construction and downstream use different sensor locations")
    projection_residual = float(np.linalg.norm(phi - qs @ (qs.T @ phi)))
    if projection_residual > 1e-9:
        raise ValueError("TA-QIM spatial protection basis does not contain the frozen POD")
    # The native packed reference and float64 anomaly archive must describe
    # exactly the same Original source.  This never rounds a QIM candidate.
    source_path = ROOT / frozen["source"]["train_path"]
    source_error = 0.0
    with netCDF4.Dataset(source_path) as ds:
        var = ds.variables["sst"]
        var.set_auto_maskandscale(False)
        for week in range(FIT_STOP):
            decoded = np.asarray(var[week], dtype=np.float64).reshape(-1)[ocean] * .01
            source_error = max(source_error, float(np.max(np.abs(decoded - mean - original[:, week]))))
    if source_error > 1e-12:
        raise ValueError("Original archive differs from the native int16 * .01 physical mapping")
    inputs, details = load_branches(manifest, original, sensors, ocean, mean)
    results = {name: {"field_and_sensor_distortion": details[name], "seed_rows": []} for name in BRANCHES}
    for seed in SEEDS:
        directory = BASE / "paired_original" / f"seed_{seed}"
        ist = Normalization(frozen_array("input_mean.npy", directory), frozen_array("input_std.npy", directory), 0)
        tst = Normalization(frozen_array("target_mean.npy", directory), frozen_array("target_std.npy", directory), 0)
        model_path = directory / "trained_lstm.pt"
        rel = str(model_path.relative_to(ROOT))
        digest = sha256(model_path)
        if digest != frozen["artifacts"][rel]:
            raise ValueError(f"Frozen model changed: {rel}")
        tracked[rel] = digest
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        if state["fit_time_indices"] != [0, FIT_STOP] or state["seed"] != seed or state["branch"] != "original":
            raise ValueError("Frozen model metadata mismatch")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = KernelLSTM(state["input_size"], state["hidden_size"], state["output_size"])
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        baseline_coeff = coefficients(model, inputs["original"], ist, tst, b_plus, z)
        original_metrics = score_coefficients(phi, baseline_coeff, baseline_coeff, original[:, SCORE_START:])
        for name in BRANCHES:
            # Original and sensor-null execute this same inference path too.
            value = coefficients(model, inputs[name], ist, tst, b_plus, z)
            metrics = score_coefficients(phi, value, baseline_coeff, original[:, SCORE_START:])
            row = {"seed": seed, **metrics,
                   **{f"delta_{metric}": float(metrics[metric] - original_metrics[metric]) for metric in ("RE", "RMSE", "MAE")}}
            if name in ("original", "sensor_null") and (metrics["reconstruction_difference_max_abs"] != 0.0 or
                    any(row[f"delta_{k}"] != 0.0 for k in ("RE", "RMSE", "MAE"))):
                raise ValueError(f"Actual model identity check failed for {name}, seed {seed}")
            results[name]["seed_rows"].append(row)
            print(f"seed={seed} branch={name} delta_RE={row['delta_RE']:.6g} output_RMS={row['reconstruction_difference_RMS']:.6g}", flush=True)
        write_json(output / f"seed_{seed}.json", {name: results[name]["seed_rows"][-1] for name in BRANCHES})
    baseline_re = np.array([r["RE"] for r in results["original"]["seed_rows"]])
    baseline_sd = float(baseline_re.std(ddof=1))
    csv_rows = []
    for name in BRANCHES:
        rows = results[name]["seed_rows"]
        aggregate = {}
        for metric in ("RE", "RMSE", "MAE", "delta_RE", "delta_RMSE", "delta_MAE",
                       "reconstruction_difference_RMS", "reconstruction_difference_max_abs"):
            values = np.asarray([r[metric] for r in rows])
            aggregate[metric + "_mean"] = float(values.mean())
            aggregate[metric + "_ci95_across_seeds"] = ci95(values)
        interval = aggregate["delta_RE_ci95_across_seeds"]
        aggregate["reference_margin_RE"] = REFERENCE_MARGIN
        aggregate["reference_interval_inside_margin"] = bool(interval[0] >= -REFERENCE_MARGIN and interval[1] <= REFERENCE_MARGIN)
        aggregate["reference_interval_inside_Original_seed_SD"] = bool(interval[0] >= -baseline_sd and interval[1] <= baseline_sd)
        aggregate["reference_Original_seed_SD_at_most_margin"] = baseline_sd <= REFERENCE_MARGIN
        aggregate["interpretation"] = "fit-period descriptive reference only; no independent equivalence conclusion"
        results[name]["aggregate"] = aggregate
        csv_rows.append({"branch": name, **{k: v for k, v in details[name].items() if isinstance(v, (int, float, bool))},
                         **{k: v for k, v in aggregate.items() if not isinstance(v, list)}})
    contrasts = {}
    for control in ("task_off", "random_direction", "sensor_null", "AK", "HGW"):
        per_seed = []
        for ta, other in zip(results["ta_qim"]["seed_rows"], results[control]["seed_rows"]):
            per_seed.append({"seed": ta["seed"],
                "TA_minus_control_abs_delta_RE": abs(ta["delta_RE"]) - abs(other["delta_RE"]),
                "TA_minus_control_output_drift_RMS": ta["reconstruction_difference_RMS"] - other["reconstruction_difference_RMS"]})
        contrasts[control] = {"seed_rows": per_seed, "negative_favors_TA_QIM": True,
            **{key: {"mean": float(np.mean([r[key] for r in per_seed])),
                      "paired_ci95": ci95([r[key] for r in per_seed])}
               for key in ("TA_minus_control_abs_delta_RE", "TA_minus_control_output_drift_RMS")}}
    summary = {"schema_version": "rp2_taqim_fit_downstream_v1", "status": "FIT_PERIOD_COMPARISON_COMPLETE",
        "evaluation_mode": "in_sample_frozen_model_diagnostic", "fit_indices": [0, FIT_STOP],
        "scored_indices": [SCORE_START, FIT_STOP], "branch_burn_in_indices": [0, SCORE_START],
        "burn_in_source": "each branch's own first 50 sensor weeks", "seeds": SEEDS,
        "test_access": False, "future_eval_arrays_opened": False, "new_training": False,
        "independent_confirmation": False, "primary_confirmed": False,
        "limitation": "Models, POD and TA-QIM construction use weeks [0,1253); scored weeks [50,1253) overlap fitting. Results cannot establish future-period equivalence or final method superiority. One embedding key per branch; AK/HGW retain unmatched native payloads and distortion.",
        "original_RE_mean": float(baseline_re.mean()), "original_RE_seed_SD": baseline_sd,
        "identity_checks": {"Original_repeated_inference": "PASS", "sensor_null_actual_inference": "PASS", "all_ten_seeds_exact_output_and_metric_identity": True},
        "branches": results, "TA_QIM_absolute_drift_contrasts": contrasts,
        "provenance": {"frozen_model_manifest": str(frozen_path.relative_to(ROOT)), "frozen_model_manifest_sha256": sha256(frozen_path),
            "branch_manifest": str(branch_path.relative_to(ROOT)), "branch_manifest_sha256": sha256(branch_path),
            "formal_candidate_manifest_sha256": sha256(FORMAL_MANIFEST), "frozen_inputs_sha256": tracked,
            "Original_packed_mapping_max_abs_error": source_error,
            "TA_QIM_sensor_indices_identical": True, "POD_outside_Q_s_frobenius": projection_residual,
            "construction_basis_sha256": {str((rp2_basis / name).relative_to(ROOT)): sha256(rp2_basis / name)
                                          for name in ("sensor_indices.npy", "Q_s.npy")},
            "script_sha256": sha256(Path(__file__)), "torch_threads": 4, "prediction_dtype": "float32 native LSTM; float64 SDEIM and metrics"}}
    # Recheck the frozen candidate and every branch after scoring.
    for name, entry in details.items():
        if sha256(path_from(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Input changed during inference: {name}")
    summary["inputs_unchanged_after_scoring"] = True
    write_json(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in csv_rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(csv_rows)
    print(json.dumps({"status": summary["status"], "summary": str(output / "summary.json")}), flush=True)


if __name__ == "__main__":
    main()
