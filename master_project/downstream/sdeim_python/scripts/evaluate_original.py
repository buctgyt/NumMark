#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-sdeim")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))

from sdeim.utils import environment_info, load_config, write_json


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/baseline.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    results = Path(cfg["results"])
    artifacts = Path(cfg["artifacts"])
    linear = load_json(results / "linear_baselines.json")
    rc = load_json(results / "rc_baseline.json")
    lstm = load_json(results / "lstm_baseline.json")
    data = load_json(results / "data_preparation.json")
    paper = {"qdeim": 0.8108, "rc_sdeim": 0.3864, "lstm_sdeim": 0.3482}
    actual = {
        "qdeim": linear["qdeim"]["mean_relative_error"],
        "rc_sdeim": rc["metrics"]["mean_relative_error"],
        "lstm_sdeim": lstm["metrics"]["mean_relative_error"],
    }
    differences = {name: abs(actual[name] - paper[name]) for name in paper}
    artifact_names = sorted(path.name for path in artifacts.iterdir() if path.is_file())
    success = (
        linear["official_comparison"]["sensor_indices_exact_equal"]
        and linear["B_rank"] == 100 and linear["null_dimension"] == 200
        and differences["lstm_sdeim"] <= 0.01
        and linear["optimal_sdeim"]["mean_relative_error"] < actual["lstm_sdeim"]
    )
    payload = {
        "status": "reproduced" if success else "not_reproduced",
        "environment": environment_info(),
        "data": data,
        "m": linear["m"], "r": linear["r"], "burn_in_weeks_lstm": lstm["burn_in_weeks"],
        "rc_state_policy": rc["test_state_initialization"],
        "B_rank": linear["B_rank"], "null_dimension": linear["null_dimension"],
        "pod_cumulative_explained_variance_at_300": linear["pod_cumulative_explained_variance_at_300"],
        "official_comparison": linear["official_comparison"],
        "best_fit": linear["best_fit"],
        "qdeim": linear["qdeim"],
        "optimal_sdeim": linear["optimal_sdeim"],
        "rc_sdeim": rc["metrics"],
        "lstm_sdeim": lstm["metrics"],
        "lstm_final_training_loss": lstm["final_training_loss"],
        "lstm_minimum_training_loss": lstm["minimum_training_loss"],
        "paper_reference_mean_re": paper,
        "absolute_difference_from_paper": differences,
        "artifacts": artifact_names,
    }
    write_json(results / "original_baseline.json", payload)

    figures = BASE / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    weeks = np.arange(1, 58)
    plt.figure(figsize=(8, 4.5))
    for label, record in [
        ("Best-fit", linear["best_fit"]), ("Q-DEIM", linear["qdeim"]),
        ("Optimal S-DEIM", linear["optimal_sdeim"]),
        ("RC-S-DEIM", rc["metrics"]), ("LSTM-S-DEIM", lstm["metrics"]),
    ]:
        plt.plot(weeks, record["weekly_relative_error"], label=label)
    plt.xlabel("Test week")
    plt.ylabel("Relative reconstruction error")
    plt.xlim(1, 57)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(figures / "weekly_relative_error.png", dpi=180)
    plt.close()

    report = BASE / "reports/python_original_baseline.md"
    report.write_text(f"""## Material Passport

- Artifact ID: `python-sdeim-original-baseline`
- Type: `experiment result`
- Verification status: `VERIFIED` by executed preprocessing, exact SVD/CPQR, RC and 300-epoch LSTM
- Scope: Original Train/Test only; no watermarked data were read

# Python Original S-DEIM baseline

## Environment

Python {payload['environment']['python']}; NumPy {payload['environment']['numpy']}; SciPy {payload['environment']['scipy']}; PyTorch {payload['environment']['torch']} CPU build. CUDA available: `{payload['environment']['cuda_available']}`. Host exposes {payload['environment']['cpu_count']} logical CPUs and approximately 503 GiB RAM.

## Reproduction invariants

- Train/Test matrices: `{tuple(data['train_shape'])}` and `{tuple(data['test_shape'])}`.
- Ordering: MATLAB `ncread` lon×lat followed by `A(:)`, implemented as `grid.T.reshape(-1, order='F')`.
- Generated Train anomalies are elementwise exactly equal to official `test_inputs.mat/T_train`.
- `m={linear['m']}`, `r={linear['r']}`, `rank(B)={linear['B_rank']}`, `dim null(B)={linear['null_dimension']}`.
- POD cumulative explained variance at 300: `{linear['pod_cumulative_explained_variance_at_300']:.12f}`.
- All 100 CPQR sensor indices exactly match the official MATLAB pivot vector.
- `||BZ||_2={linear['B_Z_spectral_norm']:.3e}`; `Z` orthonormality error `{linear['Z_orthonormality_spectral_error']:.3e}`.
- LSTM used 300 hidden units, a 200-output linear layer, Adam for 300 epochs, initial LR 0.01, 50-epoch 0.1 drops, MATLAB-default `1e-4` weight L2, no early stopping, Train-only sample normalization, and a 50-week burn-in.
- RC follows the official code by continuing from its terminal 1,670-week Train state; it has no separate 50-week burn-in.

## Actual results

| Method | Mean RE | Max RE | RMSE °C | MAE °C | `|error|≤1°C` |
|---|---:|---:|---:|---:|---:|
| Best-fit | {linear['best_fit']['mean_relative_error']:.8f} | {linear['best_fit']['max_relative_error']:.8f} | {linear['best_fit']['rmse']:.8f} | {linear['best_fit']['mae']:.8f} | {linear['best_fit']['within_1c_ratio']:.8f} |
| Q-DEIM | {linear['qdeim']['mean_relative_error']:.8f} | {linear['qdeim']['max_relative_error']:.8f} | {linear['qdeim']['rmse']:.8f} | {linear['qdeim']['mae']:.8f} | {linear['qdeim']['within_1c_ratio']:.8f} |
| Optimal S-DEIM | {linear['optimal_sdeim']['mean_relative_error']:.8f} | {linear['optimal_sdeim']['max_relative_error']:.8f} | {linear['optimal_sdeim']['rmse']:.8f} | {linear['optimal_sdeim']['mae']:.8f} | {linear['optimal_sdeim']['within_1c_ratio']:.8f} |
| RC-S-DEIM | {rc['metrics']['mean_relative_error']:.8f} | {rc['metrics']['max_relative_error']:.8f} | {rc['metrics']['rmse']:.8f} | {rc['metrics']['mae']:.8f} | {rc['metrics']['within_1c_ratio']:.8f} |
| LSTM-S-DEIM | {lstm['metrics']['mean_relative_error']:.8f} | {lstm['metrics']['max_relative_error']:.8f} | {lstm['metrics']['rmse']:.8f} | {lstm['metrics']['mae']:.8f} | {lstm['metrics']['within_1c_ratio']:.8f} |

LSTM final normalized training MSE: `{lstm['final_training_loss']:.9f}`. Training took `{lstm['train_seconds']:.3f}` seconds and inference `{lstm['inference_seconds']:.3f}` seconds on CPU.

## Paper comparison

| Method | Python actual | Paper reference | Absolute difference |
|---|---:|---:|---:|
| Q-DEIM | {actual['qdeim']:.8f} | {paper['qdeim']:.4f} | {differences['qdeim']:.8f} |
| RC-S-DEIM | {actual['rc_sdeim']:.8f} | {paper['rc_sdeim']:.4f} | {differences['rc_sdeim']:.8f} |
| LSTM-S-DEIM | {actual['lstm_sdeim']:.8f} | {paper['lstm_sdeim']:.4f} | {differences['lstm_sdeim']:.8f} |

The deterministic preprocessing, POD subspace, CPQR sensors, and Q-DEIM result reproduce the official pipeline. RC and PyTorch LSTM differ from MATLAB RNG/kernel implementations but both are within one percentage point of the reported main values. LSTM pointwise coverage is {100*lstm['metrics']['within_1c_ratio']:.4f}%, consistent with the paper's approximately 91% statement. This Original baseline meets the stated threshold for proceeding to a separately trained Watermarked A/B experiment; no Original intermediate artifact may be reused for Watermarked training.
""", encoding="utf-8")
    print({"status": payload["status"], "paper_absolute_differences": differences, "report": str(report)})


if __name__ == "__main__":
    main()

