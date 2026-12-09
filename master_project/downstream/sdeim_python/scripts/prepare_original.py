#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.data import matlab_unvectorize, matlab_vectorize, preprocess_original
from sdeim.utils import environment_info, load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/baseline.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    data = cfg["data"]
    artifact = Path(cfg["artifacts"])
    artifact.mkdir(parents=True, exist_ok=True)
    train, test, mean, full_mask, ocean_indices, lat, lon = preprocess_original(
        data["train"], data["test"], data["mask"], data["sst_variable"],
        data["mask_variable"], data["ocean_value"],
    )
    if train.shape != (data["ocean_points"], data["train_snapshots"]):
        raise AssertionError(f"Unexpected Train shape {train.shape}")
    if test.shape != (data["ocean_points"], data["test_snapshots"]):
        raise AssertionError(f"Unexpected Test shape {test.shape}")
    probe = np.arange(180 * 360, dtype=np.float64).reshape(180, 360)
    roundtrip_error = float(np.max(np.abs(matlab_unvectorize(matlab_vectorize(probe)) - probe)))
    np.save(artifact / "train_anomalies.npy", train)
    np.save(artifact / "test_anomalies.npy", test)
    np.save(artifact / "train_mean.npy", mean)
    np.save(artifact / "ocean_indices.npy", ocean_indices)
    np.save(artifact / "ocean_mask_full_vector.npy", full_mask)
    np.save(artifact / "lat.npy", lat)
    np.save(artifact / "lon.npy", lon)

    official_path = Path(cfg["official"]["root"]) / "test_inputs.mat"
    official = loadmat(official_path, variable_names=["T_train"])["T_train"]
    official_max_abs = float(np.max(np.abs(official - train)))
    official_equal = bool(np.array_equal(official, train))
    del official
    report = {
        "environment": environment_info(),
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "ocean_points": int(len(ocean_indices)),
        "flatten_order": "MATLAB ncread lon×lat then A(:); Python grid.T.reshape(-1, order='F')",
        "roundtrip_max_abs_error": roundtrip_error,
        "land_points_in_state": int(np.count_nonzero(~full_mask[ocean_indices])),
        "train_temporal_mean_max_abs_after_centering": float(np.max(np.abs(train.mean(axis=1)))),
        "test_centering_source": "train_mean_only",
        "official_T_train_exact_equal": official_equal,
        "official_T_train_max_abs_difference": official_max_abs,
    }
    write_json(Path(cfg["results"]) / "data_preparation.json", report)
    print(report)


if __name__ == "__main__":
    main()

