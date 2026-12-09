#!/usr/bin/env python3
"""Preflight the RP2-A Option A independent-confirmation boundary.

This command registers the transition from the frozen RP1 result to RP2 and
checks that the confirmation cannot accidentally reuse the old full-Train
Phase-7 pilot.  It does not open NetCDF variables, read Test, run a solver,
generate a watermark, or run a downstream model.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/rp2_independent_confirmation_v2"
REGISTRY = ROOT / "configs/rp2_da/rp2_confirmation_registry_v2.json"
PROTOCOL = ROOT / "docs/RP2_Independent_Confirmation_Protocol_v1.1.md"
FREEZE = ROOT / "results/rp1_confirmation_v2/RP1_FREEZE_RECORD_v1.json"
TRAIN = ROOT / "data/processed/oisst_train_original.nc"
MASK = ROOT / "data/lsmask.nc"
KEY = ROOT / "keys/watermark_v1.key"
KEY_MANIFEST = ROOT / "manifests/key_null_manifest.json"
PILOT = ROOT / "results/rp2_da/phase7_common_family_v1/RP2_PHASE7_COMMON_FAMILY_20261008"
FIT_ARTIFACT = OUT / "fit_only_candidate"
FIT_PREPARATION = OUT / "fit_only_preparation_manifest.json"
TEMPORAL_SUPPORT = OUT / "option_a_temporal_support/option_a_temporal_support_manifest.json"
FIT_BASIS = OUT / "fit_only_basis/fit_only_basis_manifest.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    blockers: list[dict] = []

    freeze = read_json(FREEZE)
    freeze_ok = freeze.get("status") == "FROZEN"
    checks.append({"id": "RP1_FREEZE", "status": "PASS" if freeze_ok else "FAIL",
                   "path": str(FREEZE.relative_to(ROOT)), "sha256": sha(FREEZE)})
    if not freeze_ok:
        blockers.append({"id": "RP1_NOT_FROZEN", "severity": "blocking"})

    registry = read_json(REGISTRY)
    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    registry_ok = (
        registry.get("status") == "DESIGN_REGISTERED_OPTION_A_BEFORE_INDEPENDENT_CONFIRMATION"
        and registry["rp2_candidate"]["method_id"] == "RP2-DA-OISST-FITSEASON-ROBUST-v1.82"
        and registry["rp2_candidate"]["independent_scope"]["fit_data_indices"] == [0, 1253]
        and registry["rp2_candidate"]["independent_scope"]["eval_indices"] == [1253, 1617]
        and registry["rp2_candidate"]["independent_scope"]["test_access"] is False
        and len(registry["confirmation_plan"]["required_profiles"]) == 4
    )
    checks.append({"id": "RP2_REGISTRY_AND_PROTOCOL", "status": "PASS" if registry_ok else "FAIL",
                   "registry_sha256": sha(REGISTRY), "protocol_sha256": sha(PROTOCOL),
                   "protocol_status": "PROTOCOL_LOCKED" if "PROTOCOL_LOCKED" in protocol_text else "UNKNOWN"})
    if not registry_ok or "PROTOCOL_LOCKED" not in protocol_text:
        blockers.append({"id": "RP2_REGISTRY_PROTOCOL_MISMATCH", "severity": "blocking"})

    for path, expected in ((TRAIN, "e7fb6850e2e8ca4d71b6be289636eef2f3aed4af1dc6797b055ca133837e3ea5"),
                           (MASK, "7f5a9e7459a42c29ec5658e1458f71205034de1a01fc30f8225d5905a8fe2078")):
        actual = sha(path)
        checks.append({"id": path.name, "status": "PASS" if actual == expected else "FAIL",
                       "path": str(path.relative_to(ROOT)), "sha256": actual})
        if actual != expected:
            blockers.append({"id": "SOURCE_HASH_MISMATCH", "severity": "blocking", "path": str(path)})

    pilot_reused = PILOT.is_dir()
    checks.append({"id": "PHASE7_PILOT", "status": "REJECTED_AS_INDEPENDENT_INPUT" if pilot_reused else "ABSENT",
                   "path": str(PILOT.relative_to(ROOT)),
                   "reason": "full-Train construction and score indices 1618:1669 are not the locked fit/eval split"})

    fit_preparation = read_json(FIT_PREPARATION) if FIT_PREPARATION.is_file() else None
    preparation_status = fit_preparation.get("status") if fit_preparation else "MISSING"
    checks.append({
        "id": "FIT_ONLY_PREPARATION",
        "status": "PASS" if preparation_status == "COMPLETE" else "BLOCKED",
        "path": str(FIT_PREPARATION.relative_to(ROOT)),
        "preparation_status": preparation_status,
        "blocker_ids": [row.get("id") for row in (fit_preparation or {}).get("blockers", [])],
    })
    fit_ready = FIT_ARTIFACT.is_dir() and (FIT_ARTIFACT / "candidate_freeze_manifest.json").is_file()
    checks.append({"id": "FIT_ONLY_CANDIDATE", "status": "READY" if fit_ready else "MISSING",
                   "path": str(FIT_ARTIFACT.relative_to(ROOT)),
                   "required_fit_indices": [0, 1253], "required_eval_indices": [1253, 1617]})
    if not fit_ready:
        blockers.append({"id": "FIT_ONLY_CANDIDATE_REQUIRED", "severity": "blocking",
                         "reason": "A new candidate must be generated from fit-period objects before confirmation; the Phase-7 full-Train pilot cannot be relabeled.",
                         "preparation_blockers": [row.get("id") for row in (fit_preparation or {}).get("blockers", [])]})

    temporal_support = read_json(TEMPORAL_SUPPORT) if TEMPORAL_SUPPORT.is_file() else None
    support_ready = (
        isinstance(temporal_support, dict)
        and temporal_support.get("status") == "OPTION_A_TEMPORAL_SUPPORT_READY"
        and temporal_support.get("test_access") is False
        and temporal_support.get("fit_v", {}).get("shape") == [1253, 300]
        and temporal_support.get("eval_q_tau", {}).get("selected_rank", 0) <= 26
    )
    checks.append({
        "id": "OPTION_A_TEMPORAL_SUPPORT",
        "status": "READY" if support_ready else "MISSING_OR_INVALID",
        "path": str(TEMPORAL_SUPPORT.relative_to(ROOT)),
        "selected_rank": (temporal_support or {}).get("eval_q_tau", {}).get("selected_rank"),
        "fit_v_shape": (temporal_support or {}).get("fit_v", {}).get("shape"),
    })
    if not support_ready:
        blockers.append({"id": "OPTION_A_TEMPORAL_SUPPORT_REQUIRED", "severity": "blocking",
                         "reason": "The fit-only V provenance and q95 seasonal support must be frozen before candidate construction."})

    fit_basis = read_json(FIT_BASIS) if FIT_BASIS.is_file() else None
    basis_ready = (
        isinstance(fit_basis, dict)
        and fit_basis.get("status") == "FIT_ONLY_BASIS_READY"
        and fit_basis.get("test_access") is False
        and fit_basis.get("dimensions", {}).get("P_fit") == 624
        and fit_basis.get("dimensions", {}).get("q_tau") == (temporal_support or {}).get("eval_q_tau", {}).get("selected_rank")
    )
    checks.append({"id": "FIT_ONLY_SPATIAL_TASK_BASIS", "status": "READY" if basis_ready else "MISSING_OR_INVALID",
                   "path": str(FIT_BASIS.relative_to(ROOT)), "dimensions": (fit_basis or {}).get("dimensions")})
    if not basis_ready:
        blockers.append({"id": "FIT_ONLY_BASIS_REQUIRED", "severity": "blocking",
                         "reason": "Fit-only CPQR, spatial protection and normalization objects must be generated before solver assembly."})

    # The RP2-A v1.82 construction path has no CPU fallback.  Keep this as an
    # execution blocker while allowing the design/registry work to proceed.
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        device_count = int(torch.cuda.device_count())
        runtime_status = "PASS" if cuda_available and device_count >= 1 else "BLOCKED"
    except Exception as exc:  # pragma: no cover - diagnostic only
        cuda_available, device_count, runtime_status = False, 0, "BLOCKED"
        checks.append({"id": "CUDA_RUNTIME_EXCEPTION", "exception": f"{type(exc).__name__}: {exc}"})
    checks.append({"id": "LOCKED_CUDA_RUNTIME", "status": runtime_status,
                   "cuda_available": cuda_available, "cuda_device_count": device_count,
                   "cpu_fallback": False})
    if runtime_status != "PASS":
        blockers.append({"id": "LOCKED_CUDA_RUNTIME_UNAVAILABLE", "severity": "blocking",
                         "reason": "RP2-A v1.82 requires an explicitly bound CUDA runtime and forbids CPU fallback."})

    # The confirmation registry requires a 20-key/payload panel.  The single
    # historical key is enough for the old pilot but cannot silently become a
    # method-level confirmation panel.
    panel_manifest = OUT / "key_panel_manifest.json"
    source_panel = read_json(KEY_MANIFEST)
    embedding_ids = list(source_panel.get("key_panel", {}).get("embedding_key_ids", []))
    wrong_ids = list(source_panel.get("key_panel", {}).get("wrong_key_ids", []))
    panel_ready = len(embedding_ids) == 20 and len(wrong_ids) == 20 and embedding_ids == [f"embed_{i:03d}" for i in range(1, 21)]
    if panel_ready:
        panel_manifest.write_text(json.dumps({
            "status": "READY", "source_manifest": str(KEY_MANIFEST.relative_to(ROOT)),
            "source_sha256": sha(KEY_MANIFEST), "embedding_key_ids": embedding_ids,
            "wrong_key_ids": wrong_ids, "secret_material_written": False,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checks.append({"id": "KEY_PAYLOAD_PANEL", "status": "READY" if panel_ready else "MISSING",
                   "required_slots": [f"embed_{i:03d}" for i in range(1, 21)],
                   "historical_single_key": str(KEY.relative_to(ROOT)),
                   "source_manifest": str(KEY_MANIFEST.relative_to(ROOT))})
    if not panel_ready:
        blockers.append({"id": "KEY_PANEL_REQUIRED", "severity": "blocking",
                         "reason": "The registered independent confirmation requires 20 fixed key/payload slots; only the historical embed_001 key is currently registered."})

    blocker_ids = {row["id"] for row in blockers}
    if not blockers:
        final_status = "PREFLIGHT_PASS"
    elif {"FIT_ONLY_CANDIDATE_REQUIRED", "KEY_PANEL_REQUIRED", "LOCKED_CUDA_RUNTIME_UNAVAILABLE"}.issubset(blocker_ids):
        final_status = "BLOCKED_CONFIRMATION_INPUTS_AND_CUDA_RUNTIME"
    elif {"FIT_ONLY_CANDIDATE_REQUIRED", "KEY_PANEL_REQUIRED"}.issubset(blocker_ids):
        final_status = "BLOCKED_CONFIRMATION_INPUTS"
    elif "FIT_ONLY_CANDIDATE_REQUIRED" in blocker_ids and "LOCKED_CUDA_RUNTIME_UNAVAILABLE" in blocker_ids:
        final_status = "BLOCKED_FIT_ONLY_CANDIDATE_AND_CUDA_RUNTIME"
    elif "OPTION_A_TEMPORAL_SUPPORT_REQUIRED" in blocker_ids:
        final_status = "BLOCKED_OPTION_A_SUPPORT_OR_CANDIDATE"
    elif "FIT_ONLY_CANDIDATE_REQUIRED" in blocker_ids:
        final_status = "BLOCKED_FIT_ONLY_CANDIDATE_REQUIRED"
    elif "LOCKED_CUDA_RUNTIME_UNAVAILABLE" in blocker_ids:
        final_status = "BLOCKED_CUDA_RUNTIME"
    else:
        final_status = "PREFLIGHT_BLOCKED"
    manifest = {
        "schema_version": "rp2_independent_confirmation_preflight_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": final_status,
        "phase": "RP2 design and independent-confirmation start",
        "scientific_scope": "OISST weekly SST with fixed LSTM-SDEIM",
        "fit_indices": [0, 1253], "eval_indices": [1253, 1617],
        "test_access": False, "solver_executed": False, "candidate_generated": False,
        "downstream_executed": False, "checks": checks, "blockers": blockers,
        "runtime": {"python": platform.python_version(), "executable": sys.executable},
        "next_action": "Generate and freeze the Option A fit-only RP2-A candidate; then run the four-profile independent confirmation in the isolated output directory.",
    }
    (OUT / "preflight_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "blockers": blockers, "output": str(OUT / "preflight_manifest.json")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
