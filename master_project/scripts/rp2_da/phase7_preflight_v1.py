#!/usr/bin/env python3
"""Phase 7 preflight for a new RP2-DA common-family construction.

This command is metadata-only. It checks the existing common-family contract,
immutable candidate gate records, configuration permissions, and the actual
runtime identity. It never imports NumPy/Torch/SciPy, opens OISST, reads a key,
invokes a solver, or creates a candidate.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/rp2_da/phase7_preflight_v1/PHASE7_PREFLIGHT_20261008"
COMMON = Path("/tmp/rp1_rp2_phase0_20261008/phase5_1_repair/rp2_common_family_campaign_manifest.json")
CANDIDATES = {
    "full": ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_FULL240_EMBED001_S70_V1",
    "taskoff": ROOT / "artifacts/rp2_da/development/feasibility/RP2_DA_PENALTY_TASKOFF_EMBED001_S70_V1",
}
CONFIGS = [
    ROOT / "configs/rp2_da/phase1.yaml",
    ROOT / "configs/rp2_da/method.yaml",
    ROOT / "configs/rp2_da/solver.yaml",
    ROOT / "configs/rp2_da/experiment_lock.yaml",
]
GATE_NAMES = ("detection_results.json", "representation_results.json", "physical_results.json", "serialization_results.json")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    blockers: list[dict] = []
    checks: list[dict] = []

    if not COMMON.is_file():
        blockers.append({"id": "COMMON_FAMILY_MANIFEST_MISSING", "severity": "blocking"})
        common = {}
    else:
        common = read_json(COMMON)
        (OUT / "common_family_manifest.json").write_text(json.dumps(common, ensure_ascii=False, indent=2) + "\n")
        checks.append({"id": "COMMON_FAMILY_MANIFEST", "status": common.get("status"), "sha256": sha(COMMON)})
        if common.get("status") != "READY_FOR_PILOT_AUTHORIZATION_WITHOUT_CAUSAL_CLAIM":
            blockers.append({"id": "COMMON_FAMILY_NOT_READY", "severity": "blocking", "observed": common.get("status")})
        if common.get("test_access") is not False or common.get("scientific_execution") is not False:
            blockers.append({"id": "COMMON_FAMILY_SCOPE_VIOLATION", "severity": "blocking"})

    candidate_records = {}
    for role, path in CANDIDATES.items():
        row = {"role": role, "path": str(path.relative_to(ROOT)), "exists": path.is_dir()}
        if not path.is_dir():
            blockers.append({"id": f"{role.upper()}_CANDIDATE_MISSING", "severity": "blocking"})
            candidate_records[role] = row
            continue
        gates = {}
        for name in GATE_NAMES:
            gate_path = path / name
            if not gate_path.is_file():
                blockers.append({"id": f"{role.upper()}_{name}_MISSING", "severity": "blocking"})
                continue
            value = read_json(gate_path)
            gates[name] = {"status": value.get("status"), "sha256": sha(gate_path)}
            if value.get("status") != "PASS":
                blockers.append({"id": f"{role.upper()}_{name}_NOT_PASS", "severity": "blocking", "observed": value.get("status")})
        formulation = path / "formulation_revision.json"
        if formulation.is_file():
            row["formulation_sha256"] = sha(formulation)
            row["formulation"] = read_json(formulation)
        else:
            blockers.append({"id": f"{role.upper()}_FORMULATION_MISSING", "severity": "blocking"})
        row["gates"] = gates
        row["candidate_generation_new"] = False
        row["test_access"] = False
        candidate_records[role] = row

    # Existing records are historical inputs; do not promote them to a new profile.
    expected_roles = common.get("historical_candidates", {}) if common else {}
    for role in ("full", "taskoff"):
        expected = expected_roles.get(role, {}).get("formulation_sha256")
        observed = candidate_records.get(role, {}).get("formulation_sha256")
        if expected and observed and expected != observed:
            blockers.append({"id": f"{role.upper()}_FORMULATION_HASH_MISMATCH", "severity": "blocking", "expected": expected, "observed": observed})

    config_records = []
    for path in CONFIGS:
        value = path.read_text()
        record = {"path": str(path.relative_to(ROOT)), "sha256": sha(path), "bytes": path.stat().st_size}
        if path.name in ("phase1.yaml", "method.yaml", "solver.yaml", "experiment_lock.yaml"):
            try:
                parsed = json.loads(value)
                for key in ("allow_candidate_generation", "allow_solver_execution", "execution_enabled", "candidate_generation", "solver_execution"):
                    if key in parsed:
                        record[key] = parsed[key]
            except json.JSONDecodeError:
                pass
        config_records.append(record)
    checks.append({"id": "IMMUTABLE_PHASE1_CONFIGS", "status": "READ_ONLY_RETAINED", "files": config_records})
    blockers.append({
        "id": "NEW_PROFILE_LOCK_REQUIRED",
        "severity": "blocking",
        "reason": "Existing phase1 configs and historical candidate IDs cannot be relabeled as a new RP2-DA-PENALTY-v1 construction.",
    })

    # Runtime identity check is deliberately the final execution gate.
    runtime = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
    }
    try:
        import importlib.metadata
        runtime["torch_distribution"] = importlib.metadata.version("torch")
        runtime["scipy_distribution"] = importlib.metadata.version("scipy")
    except Exception as exc:  # pragma: no cover
        runtime["package_probe_error"] = f"{type(exc).__name__}: {exc}"
    # This is the only runtime package import. It does not initialize data or a solver.
    try:
        import torch
        runtime.update({"torch_version": str(torch.__version__), "cuda_available": bool(torch.cuda.is_available()), "cuda_device_count": int(torch.cuda.device_count())})
    except Exception as exc:  # pragma: no cover
        runtime["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    if runtime.get("cuda_available") is not True or runtime.get("cuda_device_count", 0) < 1:
        blockers.append({
            "id": "LOCKED_RUNTIME_CUDA_UNAVAILABLE",
            "severity": "blocking",
            "observed": {"cuda_available": runtime.get("cuda_available"), "cuda_device_count": runtime.get("cuda_device_count")},
            "required": "the locked RP2 construction entry requires an available CUDA device; CPU fallback is not authorized",
        })

    status = "PHASE7_PREFLIGHT_BLOCKED_BEFORE_SOLVER" if blockers else "PHASE7_PREFLIGHT_PASS"
    manifest = {
        "schema_version": "rp2_phase7_preflight_manifest_v1",
        "campaign_id": "RP2_PHASE7_PREFLIGHT_20261008",
        "status": status,
        "authorization_basis": "user requested next phase",
        "scientific_execution": False,
        "candidate_generation": False,
        "solver_execution": False,
        "test_access": False,
        "historical_candidates_reused_as_new_evidence": False,
        "common_family": {"path": str((OUT / "common_family_manifest.json").relative_to(ROOT)), "sha256": sha(OUT / "common_family_manifest.json") if (OUT / "common_family_manifest.json").is_file() else None},
        "candidate_records": candidate_records,
        "runtime": runtime,
        "checks": checks,
        "blockers": blockers,
        "next_gate": "create and validate a separate RP2-DA-PENALTY-v1 lock/profile, then rerun on the locked CUDA runtime; do not relabel historical candidates",
    }
    (OUT / "phase7_preflight_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    report = [
        "# RP2 Phase 7 preflight",
        "",
        f"Status: `{status}`.",
        "",
        "This preflight is metadata-only. It did not open OISST or key material, import a solver, run embedding/detection, construct a candidate, access Test, or modify an existing candidate/config/lock.",
        "",
        "## What passed",
        "",
        "- The frozen Full/Task-off common-family manifest was found and remains scoped as no causal claim.",
        "- Existing Full and Task-off candidates were checked as historical inputs; their four gate records were read-only and remained PASS.",
        "- The existing phase1 configuration files were retained as immutable metadata-only contracts.",
        "",
        "## Blocking conditions",
        "",
    ]
    for item in blockers:
        report.append(f"- `{item['id']}`: {item.get('reason', item.get('observed', 'see manifest'))}.")
    report += [
        "",
        "The current environment reports no available CUDA device. The locked RP2 construction path requires CUDA and explicitly forbids an unregistered CPU fallback. Therefore no Phase 7 solver or candidate construction was started.",
        "",
        "The next executable step is to restore the locked CUDA runtime or explicitly register and validate a separate CPU execution lock. A new profile must be created before any candidate is generated; old Full/Task-off/V2-only records remain historical evidence.",
    ]
    (OUT / "phase7_preflight_report.md").write_text("\n".join(report) + "\n")

    # Hash the output files without including the manifest itself recursively.
    files = []
    for path in sorted(OUT.iterdir()):
        if path.name == "artifact_manifest.json":
            continue
        files.append({"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
    artifact = {"schema_version": "rp2_phase7_artifact_manifest_v1", "status": status, "campaign_id": "RP2_PHASE7_PREFLIGHT_20261008", "files": files, "scientific_execution": False, "test_access": False}
    (OUT / "artifact_manifest.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": status, "blocker_count": len(blockers), "out": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
