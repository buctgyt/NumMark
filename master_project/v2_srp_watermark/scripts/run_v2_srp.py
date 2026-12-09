#!/usr/bin/env python3
"""Build and validate SRP-WM V2, then run strict blind detection and linear S-DEIM."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import netCDF4
import numpy as np
import scipy.sparse.linalg
import yaml

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "downstream/sdeim_python/src"))

from srpwm.core import area_weight_vector, build_spatial_basis, build_temporal_basis, generate_raw_carrier, project_carrier
from srpwm.io import write_v2_candidate
from sdeim.ab import load_authorized_ocean_matrix, subspace_comparison
from sdeim.data import load_ocean_layout, load_ocean_matrix
from sdeim.kernel import build_kernel, kernel_diagnostics
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod
from sdeim.reconstruct import best_fit, optimal_sdeim, qdeim
from sdeim.sensors import cpqr_sensors
from watermark.carrier import read_key


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def summary(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    return {"rmse": float(np.sqrt(np.mean(np.square(x)))),
            "mae": float(np.mean(np.abs(x))), "max_abs": float(np.max(np.abs(x))),
            "frobenius_norm": float(np.linalg.norm(x))}


def verify_frozen(cfg: dict) -> dict:
    artifacts = Path(cfg["artifacts"]["original_sdeim"])
    files = {
        "original_train": Path(cfg["data"]["original_train"]),
        "train_anomalies": artifacts / "train_anomalies.npy",
        "singular_values": artifacts / "singular_values.npy",
        "ocean_indices": artifacts / "ocean_indices.npy",
        "Phi_300": artifacts / "Phi_300.npy",
        "train_mean": artifacts / "train_mean.npy",
        "master_key": Path(cfg["private"]["master_key"]),
        "v1_metrics": ROOT / "results/watermark_v1_metrics.json",
        "v1_detection": ROOT / "results/detection_watermarked.json",
        "v1_deterministic": ROOT / "downstream/sdeim_python/results/ab_comparison/deterministic_comparison.json",
    }
    checks = {name: {"path": str(path), "expected": cfg["frozen_sha256"][name], "actual": sha256(path)}
              for name, path in files.items()}
    for item in checks.values():
        item["match"] = item["actual"] == item["expected"]
    if not all(item["match"] for item in checks.values()):
        raise RuntimeError("Frozen input/artifact checksum mismatch")
    return checks


def core_stage(cfg: dict) -> dict:
    frozen = verify_frozen(cfg)
    artifact_dir = Path(cfg["artifacts"]["directory"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    original_dir = Path(cfg["artifacts"]["original_sdeim"])
    original_path = Path(cfg["data"]["original_train"])
    full_mask, ocean_idx, lat, lon = load_ocean_layout(
        cfg["data"]["mask"], cfg["data"]["mask_variable"], int(cfg["data"]["ocean_value"])
    )
    frozen_indices = np.load(original_dir / "ocean_indices.npy")
    if not np.array_equal(ocean_idx, frozen_indices):
        raise RuntimeError("Ocean index ordering differs from frozen S-DEIM ordering")
    a_original = load_ocean_matrix(original_path, ocean_idx, cfg["data"]["sst_variable"])
    mean = a_original.mean(axis=1, dtype=np.float64)
    x = a_original - mean[:, None]
    frozen_x = np.load(original_dir / "train_anomalies.npy", mmap_mode="r")
    frozen_mean = np.load(original_dir / "train_mean.npy")
    data_validation = {
        "shape": list(x.shape),
        "max_abs_anomaly_difference_from_frozen": float(np.max(np.abs(x - frozen_x))),
        "max_abs_mean_difference_from_frozen": float(np.max(np.abs(mean - frozen_mean))),
        "ocean_indices_exact": True,
    }
    if data_validation["max_abs_anomaly_difference_from_frozen"] > 1e-12:
        raise RuntimeError("Original anomalies do not reproduce frozen artifacts")

    k = int(cfg["representation"]["protected_modes"])
    u_k = np.load(original_dir / "Phi_300.npy", mmap_mode="r")[:, :k]
    singular = np.load(original_dir / "singular_values.npy")
    v_k = (x.T @ u_k) / singular[:k][None, :]
    representation_validation = {
        "U_orthonormality_error": float(np.linalg.norm(u_k.T @ u_k - np.eye(k), ord=2)),
        "V_orthonormality_error": float(np.linalg.norm(v_k.T @ v_k - np.eye(k), ord=2)),
        "original_left_triplet_relative_error": float(np.linalg.norm(x @ v_k - u_k * singular[:k]) /
                                                       np.linalg.norm(u_k * singular[:k])),
        "original_right_triplet_relative_error": float(np.linalg.norm(x.T @ u_k - v_k * singular[:k]) /
                                                        np.linalg.norm(v_k * singular[:k])),
    }
    area = area_weight_vector(ocean_idx, lat, len(lon))
    q_spatial = build_spatial_basis(u_k, area)
    w, q_tau = build_temporal_basis(v_k)
    key = read_key(cfg["private"]["master_key"])
    print("Generating raw keyed carrier G", flush=True)
    raw = generate_raw_carrier(
        key, x.shape[0], x.shape[1], int(cfg["payload"]["dataset_id_hex"], 16),
        int(cfg["payload"]["coded_bits"]), int(cfg["time"]["block_weeks"]),
        int(cfg["time"]["partial_block_min_weeks"]),
    )
    print("Applying temporal and spatial protected projections", flush=True)
    d0, retention = project_carrier(raw, q_tau, q_spatial)
    del raw
    target_rms = float(cfg["strength"]["target_rms"])
    d0_rms = float(np.sqrt(np.mean(np.square(d0))))
    gamma = target_rms / d0_rms
    d = d0 * gamma
    del d0
    theoretical_max = float(np.max(np.abs(d)))
    compatibility = {
        "target_rms": target_rms, "unscaled_D0_rms": d0_rms, "gamma": gamma,
        "theoretical_max_abs": theoretical_max,
        "max_abs_bound": float(cfg["strength"]["max_abs_delta"]),
        "compatible": bool(theoretical_max <= float(cfg["strength"]["max_abs_delta"])),
        **retention,
    }
    if not compatibility["compatible"]:
        payload = {"status": "STOPPED_MAX_BOUND_INCOMPATIBLE", "frozen_checks": frozen,
                   "data_validation": data_validation, "strength": compatibility}
        write_json(Path(cfg["outputs"]["core_metrics"]), payload)
        raise SystemExit("Target RMS is incompatible with max_abs bound; no clipping performed")

    watermarked_ocean = a_original + d
    candidate = Path(cfg["outputs"]["candidate"])
    print("Writing float64 V2 candidate", flush=True)
    write_v2_candidate(
        original_path, candidate, ocean_idx, watermarked_ocean,
        cfg["data"]["sst_variable"], int(cfg["io"]["compression_level"]),
    )
    del watermarked_ocean
    stored = load_authorized_ocean_matrix(candidate, ocean_idx, cfg["data"]["sst_variable"])
    stored_d = stored - a_original
    stored_mean = stored.mean(axis=1, dtype=np.float64)
    xw = stored - stored_mean[:, None]
    norm_d = np.linalg.norm(stored_d)
    pair_norms = np.linalg.norm(stored_d[:, 0::2] + stored_d[:, 1::2], axis=0)
    actual_constraints = {
        "actual_perturbation": summary(stored_d),
        "spatial_POD_orthogonality_ratio": float(np.linalg.norm(u_k.T @ stored_d) / norm_d),
        "temporal_POD_orthogonality_ratio": float(np.linalg.norm(stored_d @ v_k) / norm_d),
        "area_weighted_mean_error_l2": float(np.linalg.norm(area @ stored_d)),
        "area_weighted_mean_error_max_abs": float(np.max(np.abs(area @ stored_d))),
        "max_pair_error_l2": float(pair_norms.max()),
        "train_mean_difference": summary(stored_mean - mean),
        "write_roundoff_rmse": float(np.sqrt(np.mean(np.square(stored_d - d)))),
        "write_roundoff_max_abs": float(np.max(np.abs(stored_d - d))),
    }
    del d

    print("Recomputing exact SVD of V2 Watermarked Train", flush=True)
    u_w, s_w, explained_w, cumulative_w = exact_pod(xw, k)
    subspaces = {str(value): subspace_comparison(u_k, u_w, value) for value in (10, 50, 100, 300)}
    protected_left = xw @ v_k
    protected_right = xw.T @ u_k
    expected_left = u_k * singular[:k]
    expected_right = v_k * singular[:k]
    protected_errors = {
        "Xw_Vk_relative_frobenius_error": float(np.linalg.norm(protected_left - expected_left) /
                                                 np.linalg.norm(expected_left)),
        "XwT_Uk_relative_frobenius_error": float(np.linalg.norm(protected_right - expected_right) /
                                                  np.linalg.norm(expected_right)),
        "combined_max_relative_error": float(max(
            np.linalg.norm(protected_left - expected_left) / np.linalg.norm(expected_left),
            np.linalg.norm(protected_right - expected_right) / np.linalg.norm(expected_right))),
    }
    relative_singular = np.abs(s_w[:k] - singular[:k]) / singular[:k]
    print("Checking dominant-order residual spectral norm", flush=True)
    x_perp_plus_d = xw - expected_left @ v_k.T
    residual_norm = float(scipy.sparse.linalg.svds(
        x_perp_plus_d, k=1, which="LM", return_singular_vectors=False,
        tol=1e-10, maxiter=1000,
    )[0])
    del x_perp_plus_d
    original_sensors = np.load(original_dir / "cpqr_sensor_indices.npy")
    v2_sensors = cpqr_sensors(u_w, int(cfg["representation"].get("sensor_count", 100)))
    overlap = int(len(np.intersect1d(original_sensors, v2_sensors)))
    pod = {
        "singular_values_original_1_300": singular[:k].tolist(),
        "singular_values_v2_1_300": s_w[:k].tolist(),
        "singular_relative_change_max": float(relative_singular.max()),
        "singular_relative_change_mean": float(relative_singular.mean()),
        "subspaces": subspaces,
        "POD300_normalized_projection_distance": subspaces["300"]["normalized_projector_distance"],
        "POD300_max_principal_angle_degrees": subspaces["300"]["max_principal_angle_degrees"],
        "residual_spectral_norm": residual_norm,
        "sigma_300": float(singular[k - 1]),
        "dominant_order_condition": bool(residual_norm < singular[k - 1]),
        "dominant_order_margin": float(singular[k - 1] - residual_norm),
        **protected_errors,
    }
    cpqr = {"original_sensor_count": len(original_sensors), "v2_sensor_count": len(v2_sensors),
            "identical_sensor_count": overlap,
            "jaccard_similarity": float(overlap / len(np.union1d(original_sensors, v2_sensors))),
            "ordered_exact_equal": bool(np.array_equal(original_sensors, v2_sensors))}

    for name, value in {
        "Q_s": q_spatial, "Q_tau": q_tau, "W": w, "V_300": v_k,
        "train_mean": stored_mean, "Phi_300": u_w, "singular_values": s_w,
        "explained_variance": explained_w, "cumulative_explained_variance": cumulative_w,
        "cpqr_sensor_indices": v2_sensors, "area_weight_vector": area,
        "ocean_indices": ocean_idx, "lat": lat, "lon": lon,
    }.items():
        np.save(artifact_dir / f"{name}.npy", value)
    payload = {
        "status": "CORE_COMPLETE", "method": "SRP-WM V2",
        "frozen_checks": frozen, "candidate": str(candidate), "candidate_sha256": sha256(candidate),
        "data_validation": data_validation, "representation_validation": representation_validation,
        "rank_Q_s": int(q_spatial.shape[1]), "rank_Q_tau": int(q_tau.shape[1]),
        "strength": compatibility, "constraints": actual_constraints,
        "protected_POD": pod, "cpqr": cpqr,
    }
    write_json(Path(cfg["outputs"]["core_metrics"]), payload)
    return payload


def null_key(index: int) -> bytes:
    return hashlib.sha256(f"SRP-WM-V2-NULL-KEY-{index:03d}".encode()).digest()


def detector_command(candidate: Path, key_path: Path, config_path: Path, output: Path) -> tuple[int, str]:
    command = [str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/detect_watermark.py"),
               str(candidate), str(key_path), str(config_path), "--output", str(output)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    return completed.returncode, completed.stderr[-2000:]


def detection_stage(cfg: dict, config_path: Path) -> dict:
    candidate = Path(cfg["outputs"]["candidate"])
    result_dir = Path(cfg["outputs"]["detection"]).parent
    detail = result_dir / "detection_details"
    detail.mkdir(parents=True, exist_ok=True)
    jobs = {
        "v2_correct": (candidate, Path(cfg["private"]["master_key"]), detail / "v2_correct.json"),
        "original_correct": (Path(cfg["data"]["original_train"]), Path(cfg["private"]["master_key"]), detail / "original_correct.json"),
    }
    for label, (data_path, key_path, output) in jobs.items():
        print(f"Strict blind detector: {label}", flush=True)
        code, stderr = detector_command(data_path, key_path, config_path, output)
        if code != 0:
            raise RuntimeError(f"Detector failed for {label}: {stderr}")
    null_dir = Path(cfg["artifacts"]["directory"]) / "null_keys"
    null_dir.mkdir(parents=True, exist_ok=True)
    arguments = []
    for index in range(int(cfg["detection"]["wrong_key_count"])):
        key_path = null_dir / f"wrong_{index:03d}.key"
        key_path.write_text(null_key(index).hex() + "\n")
        arguments.append((candidate, key_path, config_path, detail / f"wrong_{index:03d}.json"))
    print(f"Strict blind detector: {len(arguments)} deterministic wrong keys", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(cfg["detection"]["wrong_key_workers"])) as executor:
        outcomes = list(executor.map(lambda values: detector_command(*values), arguments))
    failures = [item for item in outcomes if item[0] != 0]
    if failures:
        raise RuntimeError(f"{len(failures)} wrong-key detector processes failed: {failures[0][1]}")
    correct = json.loads((detail / "v2_correct.json").read_text())
    original = json.loads((detail / "original_correct.json").read_text())
    wrong = [json.loads((detail / f"wrong_{index:03d}.json").read_text())
             for index in range(len(arguments))]
    z = np.asarray([item["confidence_z"] for item in wrong])
    payload = {
        "strict_blind_inputs": ["candidate NetCDF", "secret key", "public config"],
        "projection_artifacts_read_by_detector": False,
        "v2_correct_key": correct,
        "original_correct_key": original,
        "wrong_key_null": {
            "count": len(wrong), "crc_pass_count": int(sum(item["crc_pass"] for item in wrong)),
            "payload_match_count": int(sum(item["payload_match"] for item in wrong)),
            "z_mean": float(z.mean()), "z_std": float(z.std(ddof=1)),
            "z_min": float(z.min()), "z_p95": float(np.quantile(z, 0.95)), "z_max": float(z.max()),
            "per_key": [{"index": index, "crc_pass": item["crc_pass"],
                         "payload_match": item["payload_match"], "coded_ber": item["coded_ber"],
                         "payload_ber": item["payload_ber"], "confidence_z": item["confidence_z"]}
                        for index, item in enumerate(wrong)],
        },
    }
    write_json(Path(cfg["outputs"]["detection"]), payload)
    return payload


def sdeim_stage(cfg: dict, core: dict, detection: dict) -> dict:
    correct = detection["v2_correct_key"]
    if not (correct["crc_pass"] and correct["coded_ber"] == 0.0):
        payload = {"status": "SKIPPED_DETECTION_GATE", "crc_pass": correct["crc_pass"],
                   "coded_ber": correct["coded_ber"]}
        write_json(Path(cfg["outputs"]["comparison"]), payload)
        return payload
    artifact_dir = Path(cfg["artifacts"]["directory"])
    ocean_idx = np.load(artifact_dir / "ocean_indices.npy")
    candidate = load_authorized_ocean_matrix(cfg["outputs"]["candidate"], ocean_idx, cfg["data"]["sst_variable"])
    mean = candidate.mean(axis=1, dtype=np.float64)
    train = candidate - mean[:, None]
    absolute_test = load_ocean_matrix(cfg["data"]["original_test"], ocean_idx, cfg["data"]["sst_variable"])
    test = absolute_test - mean[:, None]
    phi = np.load(artifact_dir / "Phi_300.npy", mmap_mode="r")
    sensors = cpqr_sensors(phi, 100)
    b, b_plus, z = build_kernel(phi, sensors)
    observations = np.asarray(test[sensors, :])
    v2_metrics = {
        "best_fit": reconstruction_metrics(best_fit(phi, test), test),
        "qdeim": reconstruction_metrics(qdeim(phi, b_plus, observations), test),
        "optimal_sdeim": reconstruction_metrics(optimal_sdeim(phi, b_plus, z, observations, test), test),
        "kernel": kernel_diagnostics(b, z),
    }
    np.save(artifact_dir / "B.npy", b); np.save(artifact_dir / "B_pseudoinverse.npy", b_plus); np.save(artifact_dir / "Z.npy", z)
    original_linear = json.loads((ROOT / "downstream/sdeim_python/results/linear_baselines.json").read_text())
    v1_deterministic = json.loads((ROOT / "downstream/sdeim_python/results/ab_comparison/deterministic_comparison.json").read_text())
    original_metrics = {name: original_linear[name] for name in ("best_fit", "qdeim", "optimal_sdeim")}
    v1_metrics = {name: v1_deterministic["linear_metrics"]["watermarked"][name]["anomaly"]
                  for name in ("best_fit", "qdeim", "optimal_sdeim")}
    v1_integrity = json.loads((ROOT / "results/watermark_v1_metrics.json").read_text())
    v1_detection = json.loads((ROOT / "results/detection_watermarked.json").read_text())
    v2_perturb = core["constraints"]["actual_perturbation"]
    fair = {
        "original": {
            "watermark_rmse": 0.0, "max_abs_delta": 0.0,
            "detection_crc": detection["original_correct_key"]["crc_pass"],
            "detection_coded_ber": detection["original_correct_key"]["coded_ber"],
            "detection_z": detection["original_correct_key"]["confidence_z"],
            "train_mean_rmse": 0.0, "pod300_distance": 0.0,
            "pod300_max_angle_deg": 0.0, "cpqr_overlap": 100,
            "linear_sdeim": original_metrics,
        },
        "v1_lambda_1e-3": {
            "watermark_rmse": v1_integrity["perturbation"]["rmse"],
            "max_abs_delta": v1_integrity["perturbation"]["max_abs"],
            "detection_crc": v1_detection["crc_pass"], "detection_coded_ber": v1_detection["coded_ber"],
            "detection_z": v1_detection["confidence_z"],
            "train_mean_rmse": v1_deterministic["train_mean_difference"]["rmse"],
            "pod300_distance": v1_deterministic["subspace_comparison"]["300"]["normalized_projector_distance"],
            "pod300_max_angle_deg": v1_deterministic["subspace_comparison"]["300"]["max_principal_angle_degrees"],
            "cpqr_overlap": v1_deterministic["cpqr"]["identical_sensor_count"],
            "linear_sdeim": v1_metrics,
        },
        "v2_srp": {
            "watermark_rmse": v2_perturb["rmse"], "max_abs_delta": v2_perturb["max_abs"],
            "detection_crc": correct["crc_pass"], "detection_coded_ber": correct["coded_ber"],
            "detection_z": correct["confidence_z"],
            "train_mean_rmse": core["constraints"]["train_mean_difference"]["rmse"],
            "pod300_distance": core["protected_POD"]["POD300_normalized_projection_distance"],
            "pod300_max_angle_deg": core["protected_POD"]["POD300_max_principal_angle_degrees"],
            "cpqr_overlap": core["cpqr"]["identical_sensor_count"],
            "linear_sdeim": {name: v2_metrics[name] for name in ("best_fit", "qdeim", "optimal_sdeim")},
        },
    }
    payload = {"status": "COMPLETE", "detection_gate_passed": True,
               "v2_deterministic_sdeim": v2_metrics, "fair_comparison": fair}
    write_json(Path(cfg["outputs"]["comparison"]), payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT / "configs/v2_srp.yaml"))
    parser.add_argument("--stage", choices=("core", "detect", "sdeim", "all"), default="all")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text())
    if args.stage in ("core", "all"):
        core = core_stage(cfg)
    else:
        core = json.loads(Path(cfg["outputs"]["core_metrics"]).read_text())
    if args.stage == "core":
        print({"status": core["status"], "strength": core["strength"],
               "constraints": core["constraints"], "protected_POD": core["protected_POD"],
               "cpqr": core["cpqr"]}, flush=True)
        return
    if args.stage in ("detect", "all"):
        detection = detection_stage(cfg, Path(cfg["detection"]["public_config"]))
    else:
        detection = json.loads(Path(cfg["outputs"]["detection"]).read_text())
    if args.stage == "detect":
        print({"correct": {key: detection["v2_correct_key"][key] for key in
                           ("crc_pass", "coded_ber", "payload_ber", "confidence_z")},
               "wrong": {key: detection["wrong_key_null"][key] for key in
                          ("count", "crc_pass_count", "z_mean", "z_max")}}, flush=True)
        return
    comparison = sdeim_stage(cfg, core, detection)
    print({"core_status": core["status"], "detection_crc": detection["v2_correct_key"]["crc_pass"],
           "detection_ber": detection["v2_correct_key"]["coded_ber"],
           "comparison_status": comparison["status"]}, flush=True)


if __name__ == "__main__":
    main()
