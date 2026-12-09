#!/usr/bin/env python3
"""Independent same-seed gauge diagnostic and native V2 equivalence experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "scripts"))

from run_v1_v2_lstm_ab import load_branch, train_branch
from sdeim.ab import load_authorized_ocean_matrix
from sdeim.equivalence import paired_equivalence_statistics
from sdeim.utils import environment_info, load_config, write_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_frozen(cfg: dict) -> dict:
    checks = {}
    for relative, expected in cfg["frozen_sha256"].items():
        actual = sha256(ROOT / relative)
        checks[relative] = {"expected": expected, "actual": actual, "match": actual == expected}
    failed = [name for name, item in checks.items() if not item["match"]]
    if failed:
        raise RuntimeError(f"Frozen checksum mismatch: {failed}")
    return checks


def load_native_states(cfg: dict) -> tuple[dict, dict]:
    original_dir = Path(cfg["branches"]["original"])
    v2_dir = Path(cfg["branches"]["v2"])
    ocean = np.load(original_dir / "ocean_indices.npy")
    absolute_test = load_authorized_ocean_matrix(
        cfg["data"]["test"], ocean, cfg["data"]["sst_variable"]
    )
    original_train = np.load(original_dir / "train_anomalies.npy", mmap_mode="r")
    v2_raw = load_authorized_ocean_matrix(
        cfg["data"]["v2_candidate"], ocean, cfg["data"]["sst_variable"]
    )
    v2_train = v2_raw - np.load(v2_dir / "train_mean.npy")[:, None]
    return (load_branch(original_dir, original_train, absolute_test),
            load_branch(v2_dir, v2_train, absolute_test))


def run_native_pairs(seeds: list[int], original: dict, v2: dict, cfg: dict,
                     artifact_root: Path, result_root: Path) -> list[dict]:
    pairs = []
    for seed in seeds:
        pair = {"seed": seed}
        for label, state in (("original", original), ("v2", v2)):
            print(f"seed={seed} branch={label}_native start", flush=True)
            pair[label] = train_branch(
                f"{label}_native", seed, state, cfg, artifact_root / label / f"seed_{seed}"
            )
            print({"seed": seed, "branch": f"{label}_native",
                   "mean_re": pair[label]["anomaly"]["mean_relative_error"],
                   "loss": pair[label]["final_training_loss"],
                   "seconds": pair[label]["elapsed_seconds"]}, flush=True)
        pair["delta_re_v2_minus_original"] = (
            pair["v2"]["anomaly"]["mean_relative_error"] -
            pair["original"]["anomaly"]["mean_relative_error"]
        )
        pairs.append(pair)
        write_json(result_root / "per_seed" / f"seed_{seed}.json", pair)
    return pairs


def gauge_diagnostic(cfg: dict, before: dict, original: dict, v2: dict) -> dict:
    seeds = [int(value) for value in cfg["gauge_diagnostic_seeds"]]
    if seeds != list(range(40, 45)):
        raise ValueError("Gauge diagnostic seeds must remain 40--44")
    result_root = Path(cfg["paths"]["gauge_results"])
    native_pairs = run_native_pairs(
        seeds, original, v2, cfg, Path(cfg["paths"]["gauge_artifacts"]), result_root
    )
    canonical = json.loads((Path(cfg["paths"]["canonical_results"]) /
                            "paired_seeds_40_44.json").read_text())
    canonical_by_seed = {item["seed"]: item for item in canonical["pairs"]}
    rows = []
    for native in native_pairs:
        seed = native["seed"]
        canonical_pair = canonical_by_seed[seed]
        native_delta = native["delta_re_v2_minus_original"]
        canonical_delta = canonical_pair["delta_re_v2_minus_original"]
        rows.append({
            "seed": seed, "native_delta_re": native_delta,
            "canonical_delta_re": canonical_delta,
            "native_abs_delta_re": abs(native_delta),
            "canonical_abs_delta_re": abs(canonical_delta),
            "absolute_delta_reduction": abs(native_delta) - abs(canonical_delta),
            "relative_abs_delta_reduction": (
                (abs(native_delta) - abs(canonical_delta)) / abs(native_delta)
                if native_delta != 0.0 else None
            ),
        })
    payload = {
        "role": "same-seed mechanism diagnostic; not a primary downstream conclusion",
        "seeds": seeds, "same_initialization_contract": True,
        "initialization_note": "Each branch calls set_deterministic(seed) immediately before constructing the identical 100-300-200 LSTM architecture.",
        "per_seed": rows,
        "summary": {
            "native_mean_absolute_delta": float(np.mean([row["native_abs_delta_re"] for row in rows])),
            "canonical_mean_absolute_delta": float(np.mean([row["canonical_abs_delta_re"] for row in rows])),
            "mean_absolute_delta_reduction": float(np.mean([row["absolute_delta_reduction"] for row in rows])),
            "reduced_seed_count": int(sum(row["absolute_delta_reduction"] > 0 for row in rows)),
        },
        "native_pairs": native_pairs,
        "canonical_result_source": str(Path(cfg["paths"]["canonical_results"]) / "paired_seeds_40_44.json"),
        "frozen_checks_before": before,
        "frozen_checks_after": verify_frozen(cfg),
    }
    payload["frozen_inputs_unchanged"] = payload["frozen_checks_before"] == payload["frozen_checks_after"]
    write_json(result_root / "same_seed_40_44.json", payload)
    print({"status": "GAUGE_DIAGNOSTIC_COMPLETE", "summary": payload["summary"],
           "frozen_inputs_unchanged": payload["frozen_inputs_unchanged"]}, flush=True)
    return payload


def confirmatory(cfg: dict, before: dict, original: dict, v2: dict) -> dict:
    seeds = [int(value) for value in cfg["confirmatory_seeds"]]
    if seeds != list(range(50, 70)):
        raise ValueError("Confirmatory seeds must remain 50--69")
    margin = float(cfg["equivalence_margin"])
    if margin != 0.005:
        raise ValueError("Frozen equivalence margin must remain 0.005")
    result_root = Path(cfg["paths"]["confirmatory_results"])
    pairs = run_native_pairs(
        seeds, original, v2, cfg, Path(cfg["paths"]["confirmatory_artifacts"]), result_root
    )
    deltas = np.asarray([pair["delta_re_v2_minus_original"] for pair in pairs])
    stats = paired_equivalence_statistics(
        deltas, margin, float(cfg["alpha"]), int(cfg["bootstrap"]["iterations"]),
        int(cfg["bootstrap"]["seed"]),
    )
    after = verify_frozen(cfg)
    payload = {
        "role": "confirmatory primary native-pipeline equivalence experiment",
        "primary_endpoint": "LSTM-S-DEIM mean relative reconstruction error",
        "seeds": seeds, "pairs": pairs, "statistics": stats,
        "protocol": {"m": 300, "r": 100, "hidden": 300, "epochs": 300,
                     "initial_lr": 0.01, "drop_period": 50, "drop_factor": 0.1,
                     "weight_decay": 1e-4, "burn_in": 50, "early_stopping": False,
                     "equivalence_margin": margin},
        "environment": environment_info(), "frozen_checks_before": before,
        "frozen_checks_after": after, "frozen_inputs_unchanged": before == after,
        "primary_conclusion": (
            "V2 satisfies LSTM-S-DEIM downstream statistical equivalence within the prespecified +/-0.005 margin."
            if stats["statistically_equivalent"] else
            "V2 does not satisfy both TOST conditions for the prespecified +/-0.005 margin."
        ),
    }
    write_json(result_root / "confirmatory_seeds_50_69.json", payload)
    write_json(result_root / "tost_results.json", stats)
    print({"status": "CONFIRMATORY_COMPLETE", "statistics": stats,
           "frozen_inputs_unchanged": before == after}, flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(BASE / "configs/v2_final_validation.yaml"))
    parser.add_argument("--stage", choices=("gauge", "confirmatory"), required=True)
    args = parser.parse_args(); cfg = load_config(args.config)
    before = verify_frozen(cfg)
    original, v2 = load_native_states(cfg)
    if args.stage == "gauge":
        gauge_diagnostic(cfg, before, original, v2)
    else:
        confirmatory(cfg, before, original, v2)


if __name__ == "__main__":
    main()
