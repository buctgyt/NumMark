#!/usr/bin/env python3
"""Fail-closed entry point for an independent RP2-DA candidate.

This command is deliberately a preparation gate, not a candidate generator.
The existing RP2 dictionary and solver are tied to the full 1,670-week
preparation.  Until a fit-only dictionary contract defines how a basis fitted
on weeks ``[0, 1253)`` is extended to the evaluation weeks ``[1253, 1617)``,
reusing those objects would leak full-period information.  The command writes
an explicit blocker manifest and exits non-zero; it never opens Test, imports
a solver, writes a watermark, or relabels a Phase-7 artifact.

Once the fit-only dictionary contract is implemented, this same entry point is
the intended boundary for generation.  It should remain fail-closed until all
checks in ``generation_contract`` are satisfied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/rp2_independent_confirmation_v1"
MANIFEST = OUT / "fit_only_preparation_manifest.json"

FIT = (0, 1253)
EVAL = (1253, 1617)
TRAIN = ROOT / "data/processed/oisst_train_original.nc"
MASK = ROOT / "data/lsmask.nc"
PHASE7 = ROOT / "results/rp2_da/phase7_common_family_v1/RP2_PHASE7_COMMON_FAMILY_20261008"
FULL_PREP = ROOT / (
    "artifacts/rp2_da/development/feasibility/"
    "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF/preparation/canonical_taskoff_s70"
)
FULL_PROBLEM = ROOT / (
    "artifacts/rp2_da/development/feasibility/"
    "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF/problem_assembly/taskoff_s70/problem_manifest.json"
)
FULL_DICTIONARY = ROOT / (
    "artifacts/rp2_da/development/feasibility/"
    "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF/problem_assembly/taskoff_s70/dictionary_manifest.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def reject_test_path(path: Path) -> None:
    """Reject a path that could be a Test source before any access."""
    lowered = str(path).lower()
    if "test" in path.name.lower() or "/test" in lowered or "validation" in lowered:
        raise RuntimeError(f"Test/validation path is forbidden: {path}")


def source_metadata() -> dict:
    """Read metadata from the locked Original Train source only.

    This is not fitting.  It verifies that the source has enough weeks for the
    fixed fit/evaluation split.  No Test or validation file is discovered.
    """
    reject_test_path(TRAIN)
    reject_test_path(MASK)
    if TRAIN.is_symlink() or MASK.is_symlink():
        raise RuntimeError("Symlinked source is forbidden")
    try:
        import netCDF4  # local import keeps module import inert
    except Exception as exc:  # pragma: no cover - environment diagnostic
        return {"status": "BLOCKED_RUNTIME", "reason": f"netCDF4 unavailable: {exc}"}
    with netCDF4.Dataset(TRAIN, "r") as dataset:
        shape = tuple(dataset.variables["sst"].shape)
        time_shape = tuple(dataset.variables["time"].shape)
    return {
        "status": "PASS" if shape[0] >= EVAL[1] else "FAIL",
        "sst_shape": list(shape),
        "time_shape": list(time_shape),
        "fit_indices": list(FIT),
        "eval_indices": list(EVAL),
        "test_access": False,
    }


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_existing_objects() -> list[dict]:
    """Prove why the historical preparation cannot be relabeled fit-only."""
    checks: list[dict] = []

    basis_path = FULL_PREP / "basis_provenance.json"
    support_path = FULL_PREP / "support_provenance.json"
    basis = read_json(basis_path)
    support = read_json(support_path)
    basis_scope = basis.get("scope") if basis else None
    support_shape = support.get("shape") if support else None
    checks.append({
        "id": "FULL_TRAIN_PREPARATION_SCOPE",
        "status": "REJECTED_AS_FIT_ONLY" if basis_scope != list(FIT) else "PASS",
        "path": rel(basis_path),
        "observed_scope": basis_scope,
        "required_scope": list(FIT),
        "reason": "POD and normalization were fitted on all 1,670 weeks.",
    })
    checks.append({
        "id": "FULL_TRAIN_SUPPORT_SHAPE",
        "status": "REJECTED_AS_FIT_ONLY" if support_shape != [44219, FIT[1]] else "PASS",
        "path": rel(support_path),
        "observed_shape": support_shape,
        "required_shape": [44219, FIT[1]],
    })

    problem = read_json(FULL_PROBLEM)
    dimensions = problem.get("dimensions") if problem else None
    checks.append({
        "id": "FULL_SOLVER_PROBLEM_SCOPE",
        "status": "REJECTED_AS_FIT_ONLY" if not dimensions or dimensions.get("M") != FIT[1] else "PASS",
        "path": rel(FULL_PROBLEM),
        "observed_dimensions": dimensions,
        "required_M": FIT[1],
        "reason": "Solver dimensions and objective matrices are bound to M=1,670.",
    })

    dictionary = read_json(FULL_DICTIONARY)
    operator = dictionary.get("operator_semantics", "") if dictionary else ""
    checks.append({
        "id": "FULL_DICTIONARY_SCOPE",
        "status": "REJECTED_AS_FIT_ONLY" if "1670" in operator else "PASS",
        "path": rel(FULL_DICTIONARY),
        "operator_semantics": operator,
        "reason": "The historical carrier operator maps into a 1,670-week field.",
    })

    checks.append({
        "id": "PHASE7_REUSE",
        "status": "REJECTED_AS_INDEPENDENT_CANDIDATE" if PHASE7.is_dir() else "ABSENT",
        "path": rel(PHASE7),
        "reason": "Phase 7 is a full-Train pilot and cannot be relabeled as fit-only.",
    })
    return checks


def build_manifest() -> dict:
    blockers = [
        {
            "id": "RP2_LOCK_SCOPE_CONFLICT",
            "severity": "blocking",
            "reason": "RP2_PreImplementation_Lock_v1.81 freezes full-Train M=1670 support; the independent confirmation requires a fit-only construction scope [0,1253).",
        },
        {
            "id": "FIT_ONLY_POD_NORMALIZATION_MISSING",
            "severity": "blocking",
            "reason": "No RP2 preparation artifact fits POD, CPQR and normalization on [0,1253).",
        },
        {
            "id": "FIT_ONLY_DICTIONARY_CONTRACT_MISSING",
            "severity": "blocking",
            "reason": "The existing dictionary has M=1670; an evaluation-time extension from a fit-only basis is not registered.",
        },
        {
            "id": "TEMPORAL_EXTENSION_CONTRACT_MISSING",
            "severity": "blocking",
            "reason": "The fit-only temporal basis and pair schedule have no locked extension rule for evaluation weeks [1253,1617); the old 52-week schedule is not aligned to the new boundary.",
        },
        {
            "id": "FIT_ONLY_SOLVER_ASSEMBLY_MISSING",
            "severity": "blocking",
            "reason": "The existing solver objective and hard constraints are assembled from full-period objects and cannot be reused.",
        },
    ]
    try:
        source = source_metadata()
    except Exception as exc:
        source = {"status": "BLOCKED", "reason": f"{type(exc).__name__}: {exc}"}
        blockers.append({
            "id": "SOURCE_METADATA_CHECK_FAILED",
            "severity": "blocking",
            "reason": str(exc),
        })
    existing = inspect_existing_objects()
    return {
        "schema_version": "rp2_fit_only_candidate_preparation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "BLOCKED_FIT_ONLY_CANDIDATE_GENERATION",
        "fit_indices": list(FIT),
        "eval_indices": list(EVAL),
        "test_access": False,
        "solver_imported": False,
        "solver_executed": False,
        "candidate_generated": False,
        "phase7_candidate_reused": False,
        "source_metadata": source,
        "existing_object_checks": existing,
        "blockers": blockers,
        "generation_contract": {
            "fit_support": "Only Original sst[0:1253] may be read for POD/CPQR/normalization/teacher fitting.",
            "eval_support": "Original sst[1253:1617] is score-only and must not affect fitted objects.",
            "lock_scope": "A new RP2 lock version must reconcile the full-Train v1.81 method dimensions with the fit-only confirmation scope.",
            "temporal_extension": "Register how the fit-period temporal basis and pair schedule produce a fixed evaluation-period operator without reading evaluation values.",
            "dictionary": "Rebuild a dictionary whose provenance records the fit scope and registered eval extension.",
            "solver": "Reassemble objective/constraints from the fit-only dictionary; no full-Train Gram reuse.",
            "candidate": "Write candidate_freeze_manifest.json only after all fit/eval and no-Test checks pass.",
            "forbidden": [
                "Test or validation sources",
                "results/rp2_da/phase7_common_family_v1",
                "full-Train preparation objects as fit-only inputs",
                "retuning, rescaling, or relabeling a historical candidate",
            ],
        },
        "next_action": "Implement and independently review the fit-only dictionary/evaluation-extension contract before numerical generation.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST,
                        help="Output manifest path (repository-relative or absolute).")
    args = parser.parse_args()
    output = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "blockers": manifest["blockers"],
                      "output": str(output.relative_to(ROOT))}, ensure_ascii=False))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
