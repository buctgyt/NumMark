#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import scipy.linalg
from scipy.io import loadmat

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.data import ocean_sensor_coordinates
from sdeim.kernel import build_kernel, kernel_diagnostics
from sdeim.metrics import reconstruction_metrics
from sdeim.pod import exact_pod, orthonormality_error
from sdeim.reconstruct import best_fit, optimal_sdeim, qdeim
from sdeim.sensors import cpqr_sensors
from sdeim.utils import load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/baseline.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    artifact = Path(cfg["artifacts"])
    result_dir = Path(cfg["results"])
    m = int(cfg["model"]["modes"])
    r = int(cfg["model"]["sensors"])
    train = np.load(artifact / "train_anomalies.npy", mmap_mode="r")
    test = np.load(artifact / "test_anomalies.npy", mmap_mode="r")
    start = time.perf_counter()
    phi, singular_values, explained, cumulative = exact_pod(train, m)
    svd_seconds = time.perf_counter() - start
    sensors = cpqr_sensors(phi, r)
    b, b_plus, z = build_kernel(phi, sensors)
    observations = np.asarray(test[sensors, :])
    best = best_fit(phi, test)
    q = qdeim(phi, b_plus, observations)
    optimal = optimal_sdeim(phi, b_plus, z, observations, test)

    np.save(artifact / "singular_values.npy", singular_values)
    np.save(artifact / "explained_variance.npy", explained)
    np.save(artifact / "cumulative_explained_variance.npy", cumulative)
    np.save(artifact / "Phi_300.npy", phi)
    np.save(artifact / "cpqr_sensor_indices.npy", sensors)
    np.save(artifact / "B.npy", b)
    np.save(artifact / "B_pseudoinverse.npy", b_plus)
    np.save(artifact / "Z.npy", z)
    coords = ocean_sensor_coordinates(
        np.load(artifact / "ocean_indices.npy"), sensors,
        np.load(artifact / "lat.npy"), np.load(artifact / "lon.npy"),
    )
    np.save(artifact / "sensor_lat_lon.npy", coords)

    official_file = Path(cfg["official"]["root"]) / "test_inputs.mat"
    official = loadmat(official_file, variable_names=["phi_m", "p"])
    official_phi = official["phi_m"]
    official_sensors = official["p"].reshape(-1).astype(np.int64)[:r] - 1
    cosines = scipy.linalg.svdvals(official_phi.T @ phi)
    official_subspace = {
        "min_principal_cosine": float(cosines.min()),
        "max_principal_angle_degrees": float(np.degrees(np.arccos(np.clip(cosines.min(), -1, 1)))),
        "projector_frobenius_difference": float(np.sqrt(max(0.0, 2 * m - 2 * np.sum(np.square(cosines))))),
        "sensor_indices_exact_equal": bool(np.array_equal(sensors, official_sensors)),
        "sensor_intersection_count": int(len(np.intersect1d(sensors, official_sensors))),
    }

    phi_r = phi[:, :r]
    sensors_r = cpqr_sensors(phi_r, r)
    b_r, b_r_plus, z_r = build_kernel(phi_r, sensors_r)
    q_r = qdeim(phi_r, b_r_plus, np.asarray(test[sensors_r, :]))
    s_r = q_r if z_r.shape[1] == 0 else optimal_sdeim(phi_r, b_r_plus, z_r, np.asarray(test[sensors_r, :]), test)
    degeneracy_error = float(np.max(np.abs(q_r - s_r)))

    metrics = {
        "m": m,
        "r": r,
        "svd_seconds": svd_seconds,
        "pod_cumulative_explained_variance_at_300": float(cumulative[m - 1]),
        "phi_orthonormality_spectral_error": orthonormality_error(phi),
        **kernel_diagnostics(b, z),
        "official_comparison": official_subspace,
        "m_equals_r_null_dimension": int(z_r.shape[1]),
        "m_equals_r_qdeim_sdeim_max_abs_difference": degeneracy_error,
        "best_fit": reconstruction_metrics(best, test),
        "qdeim": reconstruction_metrics(q, test),
        "optimal_sdeim": reconstruction_metrics(optimal, test),
    }
    if metrics["optimal_sdeim"]["mean_relative_error"] > metrics["qdeim"]["mean_relative_error"]:
        raise AssertionError("Optimal S-DEIM is worse than Q-DEIM")
    if metrics["best_fit"]["mean_relative_error"] > metrics["optimal_sdeim"]["mean_relative_error"] + 1e-12:
        raise AssertionError("Best-fit POD should not be worse than constrained optimal S-DEIM")
    if z.shape != (m, m - r) or metrics["B_Z_spectral_norm"] > 1e-10:
        raise AssertionError("Kernel diagnostics failed")
    write_json(result_dir / "linear_baselines.json", metrics)
    print({
        "explained_at_300": metrics["pod_cumulative_explained_variance_at_300"],
        "B_rank": metrics["B_rank"], "null_dimension": metrics["null_dimension"],
        "official_comparison": official_subspace,
        "best_fit_mean_re": metrics["best_fit"]["mean_relative_error"],
        "qdeim_mean_re": metrics["qdeim"]["mean_relative_error"],
        "optimal_mean_re": metrics["optimal_sdeim"]["mean_relative_error"],
    })


if __name__ == "__main__":
    main()

