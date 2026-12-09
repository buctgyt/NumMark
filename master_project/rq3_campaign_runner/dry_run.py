from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

from .contract import BRANCHES, MODEL_SEEDS
from .hashing import sha256_file


def _load_sdeim(repo: Path):
    source = repo / "downstream/sdeim_python/src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from sdeim.lstm import KernelLSTM
    from sdeim.utils import set_deterministic
    import torch
    return KernelLSTM, set_deterministic, torch


def _check_config(config: dict[str, Any]) -> list[str]:
    errors = []
    model = config.get("model", {})
    lstm = config.get("lstm", {})
    if model.get("modes") != 300 or model.get("sensors") != 100 or model.get("burn_in") != 50:
        errors.append("baseline model modes/sensors/burn_in mismatch")
    if lstm.get("hidden_size") != 300 or lstm.get("output_size", 200) != 200:
        errors.append("LSTM hidden/output size mismatch")
    for key, expected in {"epochs": 300, "learning_rate": 0.01, "drop_period": 50, "drop_factor": 0.1, "weight_decay": 1e-4, "std_ddof": 1, "torch_threads": 32}.items():
        if lstm.get(key) != expected:
            errors.append(f"baseline/ab LSTM {key} mismatch")
    if lstm.get("early_stopping", False) is not False:
        errors.append("early stopping must be false")
    return errors


def run_dry_run(repo_root: str | Path, output_root: str | Path) -> dict[str, Any]:
    repo = Path(repo_root).resolve()
    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline_path = repo / "downstream/sdeim_python/configs/baseline.yaml"
    ab_path = repo / "downstream/sdeim_python/configs/ab.yaml"
    baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
    ab = yaml.safe_load(ab_path.read_text(encoding="utf-8"))
    errors = _check_config(baseline) + _check_config({**baseline, **ab, "lstm": {**baseline.get("lstm", {}), **ab.get("lstm", {})}})
    KernelLSTM, set_deterministic, torch = _load_sdeim(repo)
    torch.set_num_threads(32)
    rows = []
    for branch in BRANCHES:
        for seed in MODEL_SEEDS:
            try:
                set_deterministic(seed)
                model = KernelLSTM(100, 300, 200).to("cpu")
                rows.append({
                    "branch": branch,
                    "seed": seed,
                    "model": {"class": "sdeim.lstm:KernelLSTM", "input_size": 100, "hidden_size": 300, "output_size": 200, "device": "cpu", "parameters": int(sum(p.numel() for p in model.parameters()))},
                    "constructed": True,
                    "training_executed": False,
                    "test_read": False,
                    "output_schema": "rq3_metrics_output_v1.46",
                })
                del model
            except Exception as exc:
                rows.append({"branch": branch, "seed": seed, "constructed": False, "training_executed": False, "test_read": False, "error": str(exc)})
                errors.append(f"{branch}/seed_{seed}: model construction failed: {exc}")
    if len(rows) != 25:
        errors.append(f"expected 25 dry-run branch/seed rows, got {len(rows)}")
    if any(not row.get("constructed") for row in rows):
        errors.append("one or more model constructions failed")
    result = {
        "schema_version": "rq3_dry_run_v1.46",
        "status": "PASS" if not errors else "FAIL",
        "config": {"baseline": str(baseline_path.relative_to(repo)), "baseline_sha256": sha256_file(baseline_path), "ab": str(ab_path.relative_to(repo)), "ab_sha256": sha256_file(ab_path)},
        "branches": list(BRANCHES),
        "seeds": list(MODEL_SEEDS),
        "rows": rows,
        "training_executed": False,
        "test_read": False,
        "errors": errors,
    }
    (output / "dry_run_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
