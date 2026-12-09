#!/usr/bin/env python3
"""Prepare the independent RP1 LSTM-SDEIM confirmation panel.

The decomposition, sensor locations, normalisation parameters and all ten
Original LSTM models are fitted from the first ``train_stop`` weeks only.
The remaining weeks are saved as an evaluation archive and are never used to
fit any of those objects.  In particular this script does not open the OISST
Test endpoint.

This is intentionally a standalone preparation step.  Candidate watermark
fields can subsequently be passed through the frozen panel by an evaluation
runner without retraining the model or recomputing the POD basis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch
import netCDF4

ROOT = Path(__file__).resolve().parents[2]
SDEIM_SRC = ROOT / "downstream" / "sdeim_python" / "src"
sys.path.insert(0, str(SDEIM_SRC))

from sdeim.data import load_ocean_layout, matlab_vectorize  # noqa: E402
from sdeim.kernel import build_kernel, kernel_diagnostics, optimal_coordinates  # noqa: E402
from sdeim.lstm import (  # noqa: E402
    fit_normalization,
    normalize,
    train_lstm_sequence,
)
from sdeim.pod import exact_pod, orthonormality_error  # noqa: E402
from sdeim.sensors import cpqr_sensors  # noqa: E402


PACKED_SCALE = 0.01
TRAIN_STOP_DEFAULT = 1253
EVAL_STOP_DEFAULT = 1617
SOURCE_WEEKS = 1670
POD_MODES = 300
SENSOR_COUNT = 100
SEEDS = tuple(range(10))
EPOCHS = 300
LEARNING_RATE = 0.01
DROP_PERIOD = 50
DROP_FACTOR = 0.1
WEIGHT_DECAY = 1e-4
STD_DDOF = 1
BURN_IN_WEEKS = 50
TORCH_THREADS = 4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def environment_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
        "torch_threads": TORCH_THREADS,
        "deterministic_algorithms": True,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "pid": os.getpid(),
    }


def read_ocean_matrix(source: Path, ocean_indices: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Read packed OISST as exact ``int16 * .01`` float64 values."""
    with netCDF4.Dataset(source) as nc:
        var = nc.variables["sst"]
        if var.ndim != 3 or var.shape[1:] != (180, 360):
            raise ValueError(f"Unexpected OISST shape: {var.shape}")
        if not 0 <= start < stop <= var.shape[0]:
            raise ValueError(f"Invalid time slice [{start}, {stop}) for {var.shape[0]} weeks")
        # Disable netCDF4's float32 auto scaling.  The canonical RP1 mapping
        # is the packed integer promoted to float64 and multiplied by .01.
        var.set_auto_maskandscale(False)
        matrix = np.empty((len(ocean_indices), stop - start), dtype=np.float64)
        for j, t in enumerate(range(start, stop)):
            packed = np.asarray(var[t], dtype=np.int16)
            matrix[:, j] = matlab_vectorize(packed).astype(np.float64)[ocean_indices] * PACKED_SCALE
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite source values in [{start}, {stop})")
    return matrix


def time_values(source: Path, start: int, stop: int) -> list[str]:
    with netCDF4.Dataset(source) as nc:
        var = nc.variables["time"]
        values = np.asarray(var[start:stop])
        dates = netCDF4.num2date(values, units=var.units, calendar=getattr(var, "calendar", "standard"))
    return [d.isoformat() for d in dates]


def save_array(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(value))


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output is nonempty: {output}; pass --overwrite to replace it")
    output.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        # Do not remove unrelated files in the parent.  The confirmation output
        # directory is isolated, so clearing only its known subtrees is safe.
        for child in output.iterdir():
            if child.is_dir():
                import shutil
                shutil.rmtree(child)
            else:
                child.unlink()

    source = Path(args.source).resolve()
    mask_path = Path(args.mask).resolve()
    train_stop = int(args.train_stop)
    eval_stop = int(args.eval_stop)
    if train_stop <= BURN_IN_WEEKS or train_stop >= eval_stop:
        raise ValueError("train_stop must leave a nonempty post-training evaluation interval")

    started = time.perf_counter()
    full_mask, ocean_indices, lat, lon = load_ocean_layout(mask_path)
    train_abs = read_ocean_matrix(source, ocean_indices, 0, train_stop)
    eval_abs = read_ocean_matrix(source, ocean_indices, train_stop, eval_stop)
    train_mean = train_abs.mean(axis=1, dtype=np.float64)
    train_anom = train_abs - train_mean[:, None]
    eval_anom = eval_abs - train_mean[:, None]
    if abs(float(train_anom.mean(axis=1).max())) > 1e-12:
        raise ValueError("training anomaly centering failed")

    original_dir = output / "original"
    original_dir.mkdir(parents=True, exist_ok=True)
    # Keep both absolute eval fields and anomalies.  The evaluator can use the
    # former for exact field metrics and the latter for the fixed S-DEIM model.
    arrays = {
        "train_mean.npy": train_mean,
        "train_anomalies.npy": train_anom,
        "eval_absolute.npy": eval_abs,
        "eval_anomalies.npy": eval_anom,
        "ocean_indices.npy": ocean_indices,
        "ocean_mask_full_vector.npy": full_mask,
        "lat.npy": lat,
        "lon.npy": lon,
    }
    for name, value in arrays.items():
        save_array(original_dir / name, value)

    print(f"[rp1-sdeim] fitting POD on {train_anom.shape[1]} weeks, {train_anom.shape[0]} ocean cells", flush=True)
    pod_started = time.perf_counter()
    phi, singular, explained, cumulative = exact_pod(train_anom, POD_MODES)
    pod_seconds = time.perf_counter() - pod_started
    sensors = cpqr_sensors(phi, SENSOR_COUNT)
    b, b_plus, z = build_kernel(phi, sensors)
    train_inputs = np.asarray(train_anom[sensors, :], dtype=np.float64)
    targets = optimal_coordinates(phi, z, train_anom)
    input_stats = fit_normalization(train_inputs, STD_DDOF)
    target_stats = fit_normalization(targets, STD_DDOF)
    derived = {
        "Phi_300.npy": phi,
        "singular_values.npy": singular,
        "explained_variance.npy": explained,
        "cumulative_explained_variance.npy": cumulative,
        "cpqr_sensor_indices.npy": sensors,
        "B.npy": b,
        "B_pseudoinverse.npy": b_plus,
        "Z.npy": z,
        "input_mean.npy": input_stats.mean,
        "input_std.npy": input_stats.std,
        "target_mean.npy": target_stats.mean,
        "target_std.npy": target_stats.std,
        "train_sensor_observations.npy": train_inputs,
        "train_kernel_targets.npy": targets,
        "sensor_lat_lon.npy": np.column_stack((
            lat[ocean_indices[sensors] // len(lon)],
            lon[ocean_indices[sensors] % len(lon)],
        )),
    }
    for name, value in derived.items():
        save_array(original_dir / name, value)

    # Train each seed from the same frozen train-only inputs/targets.  The
    # explicit deterministic settings make the seed panel reproducible on CPU.
    models_dir = output / "paired_original"
    x_norm = normalize(train_inputs, input_stats)
    y_norm = normalize(targets, target_stats)
    model_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        seed_started = time.perf_counter()
        import random
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        model, losses, learning_rates = train_lstm_sequence(
            x_norm,
            y_norm,
            hidden_size=POD_MODES,
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            drop_period=DROP_PERIOD,
            drop_factor=DROP_FACTOR,
            weight_decay=WEIGHT_DECAY,
            seed=seed,
            threads=TORCH_THREADS,
            verbose_every=0,
        )
        seed_dir = models_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "branch": "original",
            "input_size": int(train_inputs.shape[0]),
            "hidden_size": POD_MODES,
            "output_size": int(targets.shape[0]),
            "fit_time_indices": [0, train_stop],
        }, seed_dir / "trained_lstm.pt")
        save_array(seed_dir / "training_loss.npy", np.asarray(losses, dtype=np.float64))
        save_array(seed_dir / "learning_rates.npy", np.asarray(learning_rates, dtype=np.float64))
        for name, value in (("input_mean", input_stats.mean), ("input_std", input_stats.std),
                            ("target_mean", target_stats.mean), ("target_std", target_stats.std)):
            save_array(seed_dir / f"{name}.npy", value)
        model_rows.append({
            "seed": seed,
            "path": str((seed_dir / "trained_lstm.pt").relative_to(ROOT)),
            "sha256": sha256(seed_dir / "trained_lstm.pt"),
            "epochs": EPOCHS,
            "final_training_loss": float(losses[-1]),
            "minimum_training_loss": float(min(losses)),
            "elapsed_seconds": time.perf_counter() - seed_started,
        })
        print(f"[rp1-sdeim] seed={seed} final_loss={losses[-1]:.8g} elapsed={model_rows[-1]['elapsed_seconds']:.1f}s", flush=True)

    tracked = [p for p in output.rglob("*") if p.is_file() and p.name != "manifest.json"]
    tracked.sort()
    manifest: dict[str, Any] = {
        "status": "PREPARED",
        "workflow": "RP1_INDEPENDENT_LSTM_SDEIM_CONFIRMATION",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "train_path": str(source.relative_to(ROOT)),
            "mask_path": str(mask_path.relative_to(ROOT)),
            "test_path_opened": False,
            "packed_decode": "int16 * 0.01 in float64",
            "archive_weeks": SOURCE_WEEKS,
        },
        "split": {
            "fit_indices": [0, train_stop],
            "evaluation_indices": [train_stop, eval_stop],
            "fit_dates": time_values(source, 0, train_stop),
            "evaluation_dates": time_values(source, train_stop, eval_stop),
            "burn_in_weeks": BURN_IN_WEEKS,
            "burn_in_source": "last 50 fit-period weeks",
            "test_access": False,
        },
        "fixed_pipeline": {
            "ocean_cells": int(ocean_indices.size),
            "pod_rank": POD_MODES,
            "pod_method": "scipy.linalg.svd gesdd economy",
            "sensor_count": SENSOR_COUNT,
            "normalization_ddof": STD_DDOF,
            "lstm_hidden_size": POD_MODES,
            "lstm_epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "drop_period": DROP_PERIOD,
            "drop_factor": DROP_FACTOR,
            "weight_decay": WEIGHT_DECAY,
            "seeds": list(SEEDS),
            "torch_threads": TORCH_THREADS,
            "fit_only_on_indices": [0, train_stop],
        },
        "diagnostics": {
            "pod_seconds": pod_seconds,
            "pod_orthonormality_error": orthonormality_error(phi),
            "pod_cumulative_explained_variance_at_rank": float(cumulative[POD_MODES - 1]),
            "kernel": kernel_diagnostics(b, z),
            "normalization": {
                "input_replaced_std_count": input_stats.replaced_std_count,
                "target_replaced_std_count": target_stats.replaced_std_count,
            },
            "model_panel": model_rows,
        },
        "artifacts": {
            str(path.relative_to(ROOT)): sha256(path) for path in tracked
        },
        "elapsed_seconds": time.perf_counter() - started,
        "environment": environment_info(),
    }
    write_json(output / "manifest.json", manifest)
    print(f"[rp1-sdeim] wrote {output / 'manifest.json'}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(ROOT / "data/processed/oisst_train_original.nc"))
    parser.add_argument("--mask", default=str(ROOT / "data/lsmask.nc"))
    parser.add_argument("--output", default=str(ROOT / "results/rp1_confirmation_v2/sdeim"))
    parser.add_argument("--train-stop", type=int, default=TRAIN_STOP_DEFAULT)
    parser.add_argument("--eval-stop", type=int, default=EVAL_STOP_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
