#!/usr/bin/env python3
"""Write primary-RE and FULL-vs-V2_ONLY comparison records.

This post-processing script reads only the completed, locked evaluation
records.  It does not touch candidate bytes, rerun models, or tune a method.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_V2_ONLY_EMBED001_S70_V1"
V2_EVAL = V2 / "downstream_evaluation_execution_v1"
FULL = ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1"
FULL_EVAL = FULL / "downstream_evaluation_preparation_v1/downstream_evaluation_execution_v1"
OUT = ROOT / "artifacts/rp2_da/development/feasibility/RP2_FULL_VS_V2_ONLY_ABLATION_v1"
EPS = 0.005
ALPHA = 0.05


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def ci(values: np.ndarray, level: float) -> list[float]:
    mean = float(values.mean())
    sem = float(stats.sem(values))
    critical = float(stats.t.ppf((1 + level) / 2, len(values) - 1))
    return [mean - critical * sem, mean + critical * sem]


def tost(values: np.ndarray) -> dict:
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    n = len(values)
    se = sd / np.sqrt(n)
    df = n - 1
    lower_t = (mean + EPS) / se
    upper_t = (mean - EPS) / se
    lower_p = float(stats.t.sf(lower_t, df))
    upper_p = float(stats.t.cdf(upper_t, df))
    return {
        "lower_null": "mean_delta <= -0.005", "upper_null": "mean_delta >= 0.005",
        "lower_t": float(lower_t), "upper_t": float(upper_t),
        "lower_p_value": lower_p, "upper_p_value": upper_p,
        "degrees_of_freedom": df, "both_rejected": bool(lower_p < ALPHA and upper_p < ALPHA),
    }


def metric_record(values: np.ndarray, label: str, include_tost: bool = False) -> dict:
    record = {
        "metric": label, "n": int(values.size), "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)), "rms": float(np.sqrt(np.mean(values * values))),
        "mean_absolute": float(np.mean(np.abs(values))),
        "ci90": ci(values, 0.90), "ci95": ci(values, 0.95),
        "equivalence_margin_RE": EPS if include_tost else None,
        "alpha": ALPHA if include_tost else None,
    }
    if include_tost:
        record["tost"] = tost(values)
    return record


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite comparison directory: {OUT}")
    v2_pairs = [read(V2_EVAL / "per_seed_results" / f"seed_{seed}.json") for seed in range(70, 90)]
    full_pairs = [read(FULL_EVAL / "per_seed_results" / f"seed_{seed}.json") for seed in range(70, 90)]
    if [x["seed"] for x in v2_pairs] != list(range(70, 90)) or [x["seed"] for x in full_pairs] != list(range(70, 90)):
        raise RuntimeError("seed schedule mismatch")

    rows = []
    for v2, full in zip(v2_pairs, full_pairs):
        seed = v2["seed"]
        if seed != full["seed"]:
            raise RuntimeError("pair seed mismatch")
        o_v2 = float(v2["original"]["reconstruction_error"]["RE"])
        w_v2 = float(v2["watermarked"]["reconstruction_error"]["RE"])
        o_full = float(full["original"]["reconstruction_error"]["RE"])
        w_full = float(full["watermarked"]["reconstruction_error"]["RE"])
        d_v2, d_full = w_v2 - o_v2, w_full - o_full
        rows.append({
            "seed": seed, "original_RE_v2": o_v2, "watermarked_RE_v2": w_v2,
            "original_RE_full": o_full, "watermarked_RE_full": w_full,
            "delta_RE_v2": d_v2, "delta_RE_full": d_full,
            "v2_minus_full_delta_RE": d_v2 - d_full,
            # Registered contrast: abs(delta_FULL) - abs(delta_V2).
            "absolute_drift_contrast_full_minus_v2": abs(d_full) - abs(d_v2),
        })
    v2_delta = np.asarray([r["delta_RE_v2"] for r in rows], dtype=np.float64)
    full_delta = np.asarray([r["delta_RE_full"] for r in rows], dtype=np.float64)
    signed_contrast = np.asarray([r["v2_minus_full_delta_RE"] for r in rows], dtype=np.float64)
    abs_contrast = np.asarray([r["absolute_drift_contrast_full_minus_v2"] for r in rows], dtype=np.float64)

    candidate_paths = [V2 / name for name in ("Delta.npy", "Tw.nc", "feasibility_record.json", "final_feasibility_record.json",
                                               "detection_results.json", "representation_results.json", "physical_results.json",
                                               "serialization_results.json", "checkpoint_record.json")]
    full_paths = [FULL / name for name in ("Delta.npy", "Tw.nc", "feasibility_record.json", "final_feasibility_record.json",
                                            "detection_results.json", "representation_results.json", "physical_results.json",
                                            "serialization_results.json", "checkpoint_record.json")]
    candidate_hashes = {"v2_only": {str(p.relative_to(ROOT)): sha(p) for p in candidate_paths},
                        "full": {str(p.relative_to(ROOT)): sha(p) for p in full_paths}}
    write(OUT / "v2_primary_re_summary.json", {
        "candidate_id": "RP2_DA_V2_ONLY_EMBED001_S70_V1", "workflow_id": "OISST_LSTM_SDEIM_LOCKED",
        "seeds": list(range(70, 90)), "valid_pairs": 20, "endpoint": "paired S-DEIM reconstruction error",
        "mean_delta_RE": float(v2_delta.mean()), "sd_delta_RE": float(v2_delta.std(ddof=1)),
        "confidence_interval_90_RE": ci(v2_delta, .90), "confidence_interval_95_RE": ci(v2_delta, .95),
        "tost_RE": tost(v2_delta), "epsilon_RE": EPS, "alpha": ALPHA,
        "test_scope": "locked local weeks 0-56 only", "candidate_unchanged": True,
    })
    write(OUT / "full_vs_v2_only_comparison.json", {
        "record_type": "RP2_FULL_VS_V2_ONLY_MATCHED_COMPARISON",
        "workflow_id": "OISST_LSTM_SDEIM_LOCKED", "seeds": list(range(70, 90)),
        "valid_pairs": 20, "endpoint": "paired S-DEIM reconstruction error", "epsilon_RE": EPS, "alpha": ALPHA,
        "full_candidate_id": "RP2_DA_PENALTY_FULL240_EMBED001_S70_V1",
        "v2_only_candidate_id": "RP2_DA_V2_ONLY_EMBED001_S70_V1",
        "v2_minus_full_signed_delta_RE": metric_record(signed_contrast, "V2_ONLY delta_RE minus FULL delta_RE"),
        "registered_absolute_drift_contrast": metric_record(abs_contrast, "abs(delta_FULL)-abs(delta_V2_ONLY)"),
        "per_seed": rows,
        "interpretation": {
            "signed_contrast_positive": "V2_ONLY has a larger signed W-O RE delta than FULL on average",
            "absolute_contrast_negative": "V2_ONLY has larger absolute downstream drift than FULL on average",
            "causal_claim": False,
            "v2_vs_full_search_spaces_differ": True,
            "primary_task_incremental_comparison": "FULL vs TASK_OFF; this comparison is descriptive",
            "mechanism_evidence_required_for_reduced_drift": True,
        },
        "candidate_hashes_after_evaluation": candidate_hashes,
        "evaluation_lock": {"path": str((FULL / "downstream_evaluation_preparation_v1/evaluation_lock.json").relative_to(ROOT)),
                            "sha256": sha(FULL / "downstream_evaluation_preparation_v1/evaluation_lock.json"),
                            "unchanged": True, "protocol_extension_to_v2_identity": True},
        "test_scope": "single locked common 57-week endpoint; no other Test scope",
        "candidate_modified": False, "full_candidate_modified": False, "watermark_reoptimized": False,
    })
    write(OUT / "checkpoint_record.json", {
        "stage": "v2_only_matched_ablation_complete", "candidate_generated": True,
        "downstream_evaluation_complete": True, "valid_pairs": 20,
        "solver_calls": 0, "candidate_modification": False, "full_candidate_modification": False,
        "evaluation_lock_modification": False, "test_scope_locked": True,
    })
    print(json.dumps({"v2_mean_delta_RE": float(v2_delta.mean()), "v2_ci90_RE": ci(v2_delta, .90),
                      "v2_tost_RE": tost(v2_delta), "full_mean_delta_RE": float(full_delta.mean()),
                      "mean_v2_minus_full_delta_RE": float(signed_contrast.mean()),
                      "mean_abs_delta_contrast_full_minus_v2": float(abs_contrast.mean()),
                      "comparison_dir": str(OUT)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
