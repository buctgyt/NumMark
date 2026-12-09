#!/usr/bin/env python3
"""Prepare the isolated RP2-A v1.82 Option A temporal support.

This is a support-preparation command, not an embedding or solver command.
It consumes a separately produced fit-only temporal POD array ``V_fit`` with
shape ``(1253, R)`` and explicit provenance.  It then writes the deterministic
Option A schedules, the fit-derived 52-week template, the fixed evaluation
extension, and rank-safe temporal factors.  If the required fit-only input is
missing or its provenance is incomplete, the command writes a fail-closed
manifest and exits with status 2.

It never opens NetCDF, imports a solver, reads a candidate, accesses Test, or
uses the historical full-Train ``V300.npy``/``J.npy`` objects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DEFAULT_MANIFEST = DEFAULT_OUTPUT / "option_a_temporal_support_manifest.json"

from src.watermark.rp2_da.fit_only_option_a import (  # noqa: E402
    EVAL_START,
    EVAL_STOP,
    FIT_START,
    FIT_STOP,
    SCHEMA_VERSION,
    derive_option_a_temporal_support,
    validate_fit_v_provenance,
    write_support,
)


def resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Symlinked provenance is forbidden: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Fit V provenance must be a JSON object")
    return value


def write_blocked(path: Path, *, blockers: list[dict], fit_v: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "BLOCKED_OPTION_A_FIT_V_REQUIRED",
        "fit_indices": [FIT_START, FIT_STOP],
        "eval_indices": [EVAL_START, EVAL_STOP],
        "test_access": False,
        "solver_imported": False,
        "solver_executed": False,
        "candidate_generated": False,
        "fit_v_path": str(fit_v) if fit_v else None,
        "blockers": blockers,
        "next_action": "Produce and independently review V_fit with basis_scope [0,1253), then rerun this support-only command.",
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "blockers": blockers, "output": str(path)}, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-v", type=Path, help="Fit-only V array with shape (1253, R).")
    parser.add_argument("--fit-v-provenance", type=Path, help="JSON provenance for --fit-v.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output directory for Option A temporal support.")
    args = parser.parse_args()
    output = resolve_repo_path(args.output)
    manifest_path = output / "option_a_temporal_support_manifest.json"

    if args.fit_v is None or args.fit_v_provenance is None:
        write_blocked(manifest_path, blockers=[{
            "id": "FIT_ONLY_V_AND_PROVENANCE_REQUIRED",
            "severity": "blocking",
            "reason": "Option A must derive its seasonal template from a separately fit V array with explicit fit-only provenance; no historical full-Train array is accepted.",
        }])
        return 2

    fit_v_path = resolve_repo_path(args.fit_v)
    provenance_path = resolve_repo_path(args.fit_v_provenance)
    try:
        if not fit_v_path.is_file() or not provenance_path.is_file():
            raise ValueError("fit V or fit V provenance file is missing")
        provenance = read_json(provenance_path)
        validate_fit_v_provenance(fit_v_path, provenance)
        fit_v = np.load(fit_v_path, mmap_mode="r", allow_pickle=False)
        if fit_v.shape[0] != FIT_STOP - FIT_START or fit_v.ndim != 2:
            raise ValueError(f"fit V must have shape ({FIT_STOP - FIT_START}, R); observed {fit_v.shape}")
        if fit_v.dtype != np.dtype("float64"):
            raise TypeError("fit V must be float64")
        if not np.isfinite(fit_v).all():
            raise ValueError("fit V contains non-finite values")
        support = derive_option_a_temporal_support(np.asarray(fit_v), requested_rank=300)
        if support["q_tau_eval"].shape[1] > support["q_tau_eval"].shape[0]:
            raise ValueError("rank-safe eval Q_tau has rank greater than P_eval")
        manifest = write_support(
            output,
            support,
            fit_v_path=fit_v_path,
            fit_v_provenance={**provenance, "provenance_path": str(provenance_path)},
        )
        # Correct the fit-V shape in the manifest without reading a source
        # field; this is metadata for the array consumed above.
        manifest["fit_v"]["shape"] = list(fit_v.shape)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "status": manifest["status"],
            "fit_pair_count": support["contract"]["fit_pair_count"],
            "eval_pair_count": support["contract"]["eval_pair_count"],
            "eval_q_tau_shape": list(support["q_tau_eval"].shape),
            "output": str(manifest_path),
        }, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_blocked(manifest_path, blockers=[{
            "id": "FIT_ONLY_OPTION_A_VALIDATION_FAILED",
            "severity": "blocking",
            "reason": f"{type(exc).__name__}: {exc}",
        }], fit_v=fit_v_path)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
