#!/usr/bin/env python3
"""Evaluate the frozen, train-only LSTM-SDEIM panel on every RP1 key.

The model, POD basis, sensors and normalisation are prepared by
``prepare_independent_sdeim_v1.py`` using weeks ``[0, 1253)``. This runner
only reads those objects and scores the later, disjoint interval
``[1253, 1617)``. AK, SRP-WM and HGW are evaluated for all twenty keys; the
ST-Mark aliases are the same native-reference artifact and therefore form one
longitudinal candidate.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# These settings precede importing numerical libraries.  Threadpoolctl below
# also enforces the limit if this module is imported by a long-lived process.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
import netCDF4
import numpy as np
import torch
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "downstream" / "sdeim_python" / "src"))
from sdeim.data import matlab_vectorize  # noqa: E402
from sdeim.kernel import build_kernel, optimal_coordinates  # noqa: E402
from sdeim.lstm import (  # noqa: E402
    KernelLSTM, Normalization, denormalize, fit_normalization, normalize, predict_with_burn_in,
)
from sdeim.metrics import reconstruction_metrics  # noqa: E402
from sdeim.reconstruct import sdeim  # noqa: E402
from sdeim.sensors import cpqr_sensors  # noqa: E402

START, STOP = 1253, 1617
BLOCKS = [(1253, 1305), (1305, 1357), (1357, 1409), (1409, 1461),
          (1461, 1513), (1513, 1565), (1565, 1617)]
ARTIFACT_ROOT = ROOT / "results" / "rp1_confirmation_v2" / "artifacts"
BASE = ROOT / "results" / "rp1_confirmation_v2" / "sdeim"
SEEDS = list(range(10))
METHOD_KEYS = {
    "AK": [f"embed_{i:03d}" for i in range(1, 21)],
    "SRP-WM": [f"embed_{i:03d}" for i in range(1, 21)],
    "HGW-OISST-adapted": [f"embed_{i:03d}" for i in range(1, 21)],
    "ST-Mark": ["native_reference"],
}
PRIMARY_MARGIN = 0.005


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_close(name: str, actual: np.ndarray, expected: np.ndarray,
                  atol: float = 1e-10) -> float:
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise RuntimeError(f"{name}: invalid shape or nonfinite values")
    error = float(np.max(np.abs(actual - expected)))
    if error > atol:
        raise RuntimeError(f"{name}: maximum error {error} exceeds {atol}")
    return error


def validate_frozen_fit(train: np.ndarray, truth: np.ndarray,
                        train_mean: np.ndarray, ocean_indices: np.ndarray,
                        sensors: np.ndarray, phi: np.ndarray,
                        b_plus: np.ndarray, z: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Recompute data/fit equations; do not train or use eval values for fitting."""
    manifest_path = BASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    split = manifest["split"]
    if (split["fit_indices"] != [0, START] or split["evaluation_indices"] != [START, STOP]
            or split["burn_in_weeks"] != 50 or split["test_access"]
            or manifest["source"]["test_path_opened"]
            or manifest["fixed_pipeline"]["fit_only_on_indices"] != [0, START]):
        raise RuntimeError("frozen manifest has incorrect fit/evaluation separation")
    verified = {}
    for name, expected in manifest["artifacts"].items():
        actual = sha256(ROOT / name)
        if actual != expected:
            raise RuntimeError(f"frozen preparation artifact changed: {name}")
        verified[name] = actual
    arrays = BASE / "original"
    source = ROOT / manifest["source"]["train_path"]
    # Read the Original source through the same decoded field -> MATLAB vector
    # -> ocean index mapping used for candidate data.  Evaluation is read only
    # after accumulating the fit-period matrix and its mean.
    with netCDF4.Dataset(source) as ds:
        var = ds.variables["sst"]
        var.set_auto_maskandscale(False)
        independent_train = np.empty_like(train)
        for j in range(START):
            decoded = np.asarray(var[j], dtype=np.float64) * 0.01
            independent_train[:, j] = matlab_vectorize(decoded)[ocean_indices]
        recomputed_mean = independent_train.mean(axis=1)
        mean_error = require_close("train-only mean", recomputed_mean, train_mean, 0.0)
        independent_train -= recomputed_mean[:, None]
        train_error = require_close("train-only anomalies", independent_train, train, 0.0)
        original = np.empty_like(truth)
        for j, t in enumerate(range(START, STOP)):
            decoded = np.asarray(var[t], dtype=np.float64) * 0.01
            original[:, j] = matlab_vectorize(decoded)[ocean_indices] - train_mean
    original_error = require_close("independent Original evaluation decode", original, truth, 0.0)
    if not np.array_equal(sensors, cpqr_sensors(phi, sensors.size)):
        raise RuntimeError("saved sensors differ from CPQR on the fixed POD")
    recomputed_b, recomputed_b_plus, recomputed_z = build_kernel(phi, sensors)
    kernel_errors = {
        "B": require_close("B", np.load(arrays / "B.npy"), recomputed_b),
        "B_pseudoinverse": require_close("B pseudoinverse", b_plus, recomputed_b_plus),
        "Z": require_close("Z", z, recomputed_z),
    }
    inputs = independent_train[sensors]
    targets = optimal_coordinates(phi, z, independent_train)
    input_stats, target_stats = fit_normalization(inputs, 1), fit_normalization(targets, 1)
    norm_errors = {}
    for prefix, stats in (("input", input_stats), ("target", target_stats)):
        for name in ("mean", "std"):
            filename = f"{prefix}_{name}.npy"
            norm_errors[filename] = require_close(filename, np.load(arrays / filename), getattr(stats, name))
            for seed in SEEDS:
                require_close(f"seed {seed} {filename}",
                              np.load(BASE / "paired_original" / f"seed_{seed}" / filename),
                              getattr(stats, name))
    targets_error = require_close("train-only targets", np.load(arrays / "train_kernel_targets.npy"), targets)
    input_error = require_close("train-only sensor inputs", np.load(arrays / "train_sensor_observations.npy"), inputs, 0.0)
    singular = np.load(arrays / "singular_values.npy")[:phi.shape[1]]
    coefficients = independent_train.T @ phi
    lhs = independent_train @ coefficients
    rhs = phi * np.square(singular)[None, :]
    pod_residual = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
    pod_orthogonal = float(np.linalg.norm(phi.T @ phi - np.eye(phi.shape[1]), ord=2))
    if pod_residual > 1e-10 or pod_orthogonal > 1e-10:
        raise RuntimeError(f"POD does not satisfy training covariance equation: {pod_residual}")
    checkpoint_splits = {}
    for seed in SEEDS:
        path = BASE / "paired_original" / f"seed_{seed}" / "trained_lstm.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["fit_time_indices"] != [0, START] or state["seed"] != seed or state["branch"] != "original":
            raise RuntimeError(f"seed {seed}: incorrect checkpoint training metadata")
        checkpoint_splits[str(seed)] = state["fit_time_indices"]
    return {
        "status": "PASS", "fit_indices": [0, START], "eval_indices": [START, STOP],
        "test_access": False, "all_fit_objects_train_only": True,
        "manifest_sha256": sha256(manifest_path), "frozen_artifact_hashes_verified": len(verified),
        "source_path": str(source.relative_to(ROOT)), "source_sha256": sha256(source),
        "mask_sha256": sha256(ROOT / manifest["source"]["mask_path"]),
        "preparation_script_sha256": sha256(ROOT / "scripts/rp1/prepare_independent_sdeim_v1.py"),
        "evaluator_script_sha256": sha256(Path(__file__)),
        "train_mean_max_abs_difference": mean_error, "train_anomalies_max_abs_difference": train_error,
        "original_eval_max_abs_difference": original_error,
        "normalization_max_abs_differences": norm_errors,
        "train_target_max_abs_difference": targets_error, "train_sensor_max_abs_difference": input_error,
        "pod_train_covariance_relative_residual": pod_residual,
        "pod_orthonormality_error": pod_orthogonal, "kernel_max_abs_differences": kernel_errors,
        "cpqr_sensor_indices_equal": True, "checkpoint_fit_indices": checkpoint_splits,
        "interpretation": "Source-decoded data, train-only fit equations, saved hashes and checkpoint metadata agree; models were not retrained by this verification.",
    }, original


def ci95(values: np.ndarray) -> list[float]:
    x = np.asarray(values, dtype=float)
    if x.size < 2:
        return [float("nan"), float("nan")]
    mean = float(x.mean())
    half = float(student_t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size))
    return [mean - half, mean + half]


def _one_field(path: Path) -> np.ndarray:
    if path.suffix == ".npz":
        with np.load(path) as z:
            raw = np.asarray(z["sst"])
        out = raw.astype(np.float64) * 0.01
        out[raw == 32767] = np.nan
        return out
    with netCDF4.Dataset(path) as ds:
        var = ds.variables["sst"]
        var.set_auto_maskandscale(False)
        return np.asarray(np.ma.filled(var[:], np.nan), dtype=np.float64)


def _artifact_path(row: dict[str, Any]) -> Path:
    p = ROOT / row["artifact"]
    if not p.exists():
        raise FileNotFoundError(p)
    expected = row["validation"]["readback_artifact_sha256"]
    actual = sha256(p)
    if actual != expected:
        raise RuntimeError(f"Candidate hash does not match generation record: {p}")
    return p


def artifact_halves(method: str, key: str) -> list[dict[str, Path]]:
    result: list[dict[str, Path]] = []
    for start, stop in BLOCKS:
        index = json.loads((ARTIFACT_ROOT / f"block_{start}_{stop}" /
                            "artifact_index.json").read_text())
        rows = [r for r in index["cells"] if r["method"] == method]
        if key == "native_reference":
            paths: dict[str, Path] = {}
            for row in rows:
                if row["host_block"] in paths:
                    if ROOT / row["artifact"] != paths[row["host_block"]]:
                        raise RuntimeError("ST-Mark aliases refer to different native artifacts")
                else:
                    paths[row["host_block"]] = _artifact_path(row)
        else:
            paths = {r["host_block"]: _artifact_path(r) for r in rows
                     if r["key_id"] == key}
        expected = {"S01_north_latitude_half", "S02_south_latitude_half"}
        if set(paths) != expected:
            raise RuntimeError(f"missing {method}/{key} halves in block {start}:{stop}")
        result.append(paths)
    return result


def candidate_matrix(method: str, key: str, ocean_indices: np.ndarray,
                     train_mean: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    matrix = np.empty((len(ocean_indices), STOP - START), dtype=np.float64)
    provenance = []
    cursor = 0
    for (start, stop), halves in zip(BLOCKS, artifact_halves(method, key)):
        north = _one_field(halves["S01_north_latitude_half"])
        south = _one_field(halves["S02_south_latitude_half"])
        field = np.concatenate((north, south), axis=1)
        if field.shape[0] != stop - start:
            raise RuntimeError(f"{method}/{key}: block shape {field.shape}")
        for j in range(field.shape[0]):
            matrix[:, cursor + j] = matlab_vectorize(field[j])[ocean_indices]
        cursor += field.shape[0]
        provenance.append({"indices": [start, stop], "artifacts": {
            half: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for half, path in halves.items()}})
    if cursor != STOP - START or not np.isfinite(matrix).all():
        raise RuntimeError(f"nonfinite or incomplete candidate {method}/{key}")
    matrix -= train_mean[:, None]
    return matrix, provenance


def load_models(base: Path, train: np.ndarray, sensors: np.ndarray):
    burn = np.asarray(train[sensors, -50:], dtype=np.float64)
    models: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        # ``base`` is the SDEIM root; the arrays used by the fixed model live
        # below ``original`` while seed checkpoints are its sibling.
        sd = base / "paired_original" / f"seed_{seed}"
        ist = Normalization(np.load(sd / "input_mean.npy"),
                            np.load(sd / "input_std.npy"), 0)
        tst = Normalization(np.load(sd / "target_mean.npy"),
                            np.load(sd / "target_std.npy"), 0)
        state = torch.load(sd / "trained_lstm.pt", map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = KernelLSTM(int(state["input_size"]), int(state["hidden_size"]),
                               int(state["output_size"]))
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        models[seed] = {"model": model, "input_stats": ist,
                        "target_stats": tst, "burn": normalize(burn, ist)}
    return models


def score_candidate(candidate_anom: np.ndarray, truth: np.ndarray,
                    sensors: np.ndarray,
                    phi: np.ndarray, b_plus: np.ndarray, z: np.ndarray,
                    models: dict[int, dict[str, Any]],
                    original_rows: dict[int, dict[str, Any]]) -> dict[str, Any]:
    candidate_inputs = candidate_anom[sensors]
    rows: list[dict[str, Any]] = []
    weekly_deltas: list[np.ndarray] = []
    for seed in SEEDS:
        m = models[seed]
        cx = normalize(candidate_inputs, m["input_stats"])
        cxi = denormalize(predict_with_burn_in(m["model"], m["burn"], cx),
                          m["target_stats"])
        crc = sdeim(phi, b_plus, z, candidate_inputs, cxi)
        cm = reconstruction_metrics(crc, truth)
        om = original_rows[seed]
        weekly = np.asarray(cm["weekly_relative_error"]) - np.asarray(om["weekly_relative_error"])
        weekly_deltas.append(weekly)
        rows.append({
            "seed": seed,
            "original_mean_relative_error": float(om["mean_relative_error"]),
            "candidate_mean_relative_error": float(cm["mean_relative_error"]),
            "delta_re": float(cm["mean_relative_error"] - om["mean_relative_error"]),
            "delta_rmse": float(cm["rmse"] - om["rmse"]),
            "delta_mae": float(cm["mae"] - om["mae"]),
            "original_rmse": float(om["rmse"]), "candidate_rmse": float(cm["rmse"]),
            "original_mae": float(om["mae"]), "candidate_mae": float(cm["mae"]),
            "weekly_delta_re": weekly.tolist(),
            "block_delta_re": [float(weekly[a - START:b - START].mean()) for a, b in BLOCKS],
        })
    deltas = np.asarray([r["delta_re"] for r in rows], dtype=float)
    baseline = np.asarray([r["original_mean_relative_error"] for r in rows], dtype=float)
    interval = ci95(deltas)
    sd = float(baseline.std(ddof=1))
    if sd > PRIMARY_MARGIN:
        status = "证据不足"
    elif interval[0] >= -PRIMARY_MARGIN and interval[1] <= PRIMARY_MARGIN:
        status = "满足"
    elif interval[1] < -PRIMARY_MARGIN or interval[0] > PRIMARY_MARGIN:
        status = "不满足"
    else:
        status = "证据不足"
    strict = min(PRIMARY_MARGIN, sd)
    strict_status = ("满足" if sd <= PRIMARY_MARGIN and interval[0] >= -strict and interval[1] <= strict
                     else "不满足" if interval[1] < -strict or interval[0] > strict
                     else "证据不足")
    weekly = np.asarray(weekly_deltas, dtype=float)
    block_deltas = np.asarray([weekly[:, a - START:b - START].mean() for a, b in BLOCKS])
    block_ci = ci95(block_deltas)
    for values in (weekly, deltas, baseline, block_deltas, np.asarray(interval)):
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite downstream evaluation values")
    return {
        "seed_rows": rows,
        "delta_re_mean": float(deltas.mean()), "delta_re_ci95_t": interval,
        "delta_rmse_mean": float(np.mean([r["delta_rmse"] for r in rows])),
        "delta_mae_mean": float(np.mean([r["delta_mae"] for r in rows])),
        "original_re_mean": float(baseline.mean()), "original_re_sd": sd,
        "original_re_seed_ci95_t": ci95(baseline),
        "primary_equivalence_margin": PRIMARY_MARGIN, "primary_status": status,
        "original_seed_spread_status": "stable" if sd <= PRIMARY_MARGIN else "too_wide",
        "strict_original_sd_epsilon": strict, "strict_sensitivity_status": strict_status,
        "weekly_delta_re_mean": weekly.mean(axis=0).tolist(),
        "weekly_delta_re_min": weekly.min(axis=0).tolist(),
        "weekly_delta_re_max": weekly.max(axis=0).tolist(),
        "time_block_sensitivity": {
            "block_indices": BLOCKS, "block_seed_mean_delta_re": block_deltas.tolist(),
            "delta_re_ci95_t_over_7_block_means": block_ci,
            "inside_primary_margin": bool(block_ci[0] >= -PRIMARY_MARGIN and block_ci[1] <= PRIMARY_MARGIN),
            "interpretation": "Descriptive t interval over seven contiguous 52-week block means, averaged across fixed seeds. Blocks can be serially dependent; this sensitivity is not an independent-block population guarantee and does not replace primary seed inference.",
        },
        "inference_scope": "Ten independent training seeds conditional on this fixed evaluation period and fixed embedding key; weeks and ocean cells are not independent replicates.",
        "evidence_rule": "paired 95% t CI wholly inside +/-0.005 and Original seed SD <=0.005; CI crossing margin or unstable baseline is evidence_insufficient",
    }


def main() -> None:
    torch.set_num_threads(4)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    base = BASE
    arrays = BASE / "original"
    train = np.load(arrays / "train_anomalies.npy", mmap_mode="r")
    truth = np.asarray(np.load(arrays / "eval_anomalies.npy", mmap_mode="r")[:, :STOP - START], dtype=float)
    train_mean = np.load(arrays / "train_mean.npy", mmap_mode="r")
    phi = np.load(arrays / "Phi_300.npy", mmap_mode="r")
    b_plus = np.load(arrays / "B_pseudoinverse.npy", mmap_mode="r")
    z = np.load(arrays / "Z.npy", mmap_mode="r")
    ocean_indices = np.asarray(np.load(arrays / "ocean_indices.npy"), dtype=np.int64)
    sensors = np.asarray(np.load(arrays / "cpqr_sensor_indices.npy"), dtype=np.int64)
    if truth.shape != (len(ocean_indices), STOP - START):
        raise RuntimeError(f"truth shape {truth.shape}")
    print("[rp1-sdeim] verifying source decode, frozen hashes and train-only fitting equations", flush=True)
    verification, decoded_original = validate_frozen_fit(
        train, truth, train_mean, ocean_indices, sensors, phi, b_plus, z)
    original_inputs = truth[sensors]
    models = load_models(base, train, sensors)

    original_rows: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        m = models[seed]
        ox = normalize(original_inputs, m["input_stats"])
        oxi = denormalize(predict_with_burn_in(m["model"], m["burn"], ox), m["target_stats"])
        orc = sdeim(phi, b_plus, z, original_inputs, oxi)
        om = reconstruction_metrics(orc, truth)
        original_rows[seed] = om
    baseline = np.asarray([original_rows[s]["mean_relative_error"] for s in SEEDS])
    if not np.isfinite(baseline).all():
        raise RuntimeError("nonfinite Original baseline")
    identity = score_candidate(decoded_original, truth, sensors, phi, b_plus, z, models, original_rows)
    for row in identity["seed_rows"]:
        if any(row[name] != 0.0 for name in ("delta_re", "delta_rmse", "delta_mae")) or np.any(row["weekly_delta_re"]):
            raise RuntimeError("Original through candidate evaluation path did not give zero deltas")
    print("[rp1-sdeim] train-only fitting checks and full Original identity passed", flush=True)

    output: dict[str, Any] = {
        "status": "PASS",
        "scope": "all_20_keys_for_AK_SRP_WM_HGW_plus_one_ST_native_reference",
        "evaluation_mode": "independent_eval_fixed_train_only_model",
        "fit_indices": [0, START], "eval_indices": [START, STOP], "burn_in_weeks": 50,
        "seeds": SEEDS,
        "original_input_identity_check": {
            "exact": True, "max_abs_difference": verification["original_eval_max_abs_difference"],
            "source": "independent packed Original decode, candidate-equivalent ocean mapping, and frozen train mean",
            "full_score_path_all_10_seeds_zero_deltas": True, "seed_rows": identity["seed_rows"],
        },
        "train_eval_separation": verification,
        "original_baseline": {
            "seed_rows": [{"seed": s, "mean_relative_error": float(original_rows[s]["mean_relative_error"]),
                           "rmse": float(original_rows[s]["rmse"]), "mae": float(original_rows[s]["mae"])}
                          for s in SEEDS],
            "mean_re": float(baseline.mean()), "sd_re": float(baseline.std(ddof=1)),
            "ci95_t": ci95(baseline), "primary_stable": bool(baseline.std(ddof=1) <= PRIMARY_MARGIN),
        },
        "methods": {}, "method_key_counts": {},
    }
    for method, keys in METHOD_KEYS.items():
        method_rows: dict[str, Any] = {}
        for key in keys:
            print(f"[rp1-sdeim] scoring {method}/{key}", flush=True)
            candidate, provenance = candidate_matrix(method, key, ocean_indices, train_mean)
            row = score_candidate(candidate, truth, sensors, phi, b_plus, z,
                                  models, original_rows)
            row["method"] = method
            row["key"] = key
            row["input_artifacts"] = provenance
            method_rows[key] = row
        statuses = [v["primary_status"] for v in method_rows.values()]
        aggregate = ("不满足" if "不满足" in statuses else
                     "证据不足" if "证据不足" in statuses else "满足")
        output["methods"][method] = {"keys": method_rows, "aggregate_status": aggregate,
                                     "key_count": len(keys),
                                     "status_counts": {s: statuses.count(s) for s in ["满足", "不满足", "证据不足"]}}
        output["method_key_counts"][method] = len(keys)
    output["decision_rule"] = {
        "primary_margin": PRIMARY_MARGIN,
        "primary_status_field": "primary_status",
        "strict_sensitivity_is_nonbinding": True,
        "baseline_stability_limit": PRIMARY_MARGIN,
        "threshold_timing_disclosure": "Primary +/-0.005 margin retained from the initial confirmation specification. Numeric Original seed SD <=0.005 stability convention and stricter min(0.005, Original SD) sensitivity were documented after the provisional canonical-only output; they are not retrospectively claimed as preregistered before that output.",
        "method_aggregate": "any failed key => 不满足; otherwise any evidence不足 => 证据不足; otherwise 满足",
    }
    out = BASE / "independent_sdeim_summary.json"
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "output": str(out),
                      "methods": {m: v["aggregate_status"] for m, v in output["methods"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
