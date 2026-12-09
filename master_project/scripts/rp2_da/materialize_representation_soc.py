"""Validate dictionary structure and save RMS/trust-ball SOCs, without solving.

Run: .venv/bin/python -B -m scripts.rp2_da.materialize_representation_soc
Only existing Original Train preparation and dictionary/Gram records are read.
The output is component-level solver data, not a full problem or a candidate.
"""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
PREP = BASE / "preparation/canonical_taskoff_s70"
DIC = BASE / "dictionary/taskoff_s70_v1"
CLOSURE = BASE / "dependency_closure/taskoff_s70_v1"
OBJECTIVE = BASE / "objective/taskoff_s70_exact_gram_v1"
OUTPUT = BASE / "representation_soc/taskoff_s70_v1"
RMS_CAP = 0.001941739


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    started = time.monotonic()
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use the locked CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("numpy", "scipy", "torch", "clarabel")):
        raise RuntimeError("Start a fresh process for deterministic numerical preparation")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    for name, version in (("numpy", "2.5.3"), ("scipy", "1.18.1")):
        if importlib.metadata.version(name) != version:
            raise RuntimeError(f"Runtime mismatch: {name}")
    os.umask(0o077)
    cap = 64 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = min(cap, hard) if hard != resource.RLIM_INFINITY else cap
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    def expire(signum, frame):
        raise TimeoutError("SOC preparation reached six-hour limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(21600)
    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, LockIdentity, Phase2Action, Phase2Guard,
    )

    inputs = {}

    def verify(path, expected=None):
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise RuntimeError("Symlinked input/output is forbidden")
        digest = sha256(path)
        if expected is not None and digest != expected:
            raise RuntimeError(f"Input identity mismatch: {path.name}")
        inputs[str(path.relative_to(ROOT))] = digest
        return {"path": str(path.relative_to(ROOT)), "sha256": digest}

    lock = LockIdentity()
    for name, digest in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                         (lock.execution_lock_id, lock.execution_lock_sha256),
                         (lock.runtime_record_id, lock.runtime_record_sha256)):
        verify(ROOT / "docs" / (name + ".md"), digest)
    dictionary_ref = verify(DIC / "dictionary_instance_manifest.json",
                            "54b7afdf48af0516b8fad5db691bc9a1835cb37a8a02cda6088762a3602e37cd")
    dictionary = read_json(DIC / "dictionary_instance_manifest.json")
    if (dictionary["cell_id"], dictionary["dimension"], dictionary["precision"], dictionary["status"]) != (CELL, 480, "float64", "MATERIALIZED"):
        raise RuntimeError("Dictionary identity mismatch")
    verify(DIC / "carrier_operator.npz", dictionary["operator"]["table_sha256"])
    verify(CLOSURE / "key_binding.json", dictionary["key_identity_reference"]["binding_sha256"])
    certificate_ref = verify(CLOSURE / "dominant_order_certificate.json", dictionary["certificate_reference"]["sha256"])
    certificate = read_json(CLOSURE / "dominant_order_certificate.json")
    if (certificate["status"] != "CERTIFIED" or certificate["cell_id"] != CELL
            or certificate["lock_reference"]["sha256"] != lock.scientific_lock_sha256):
        raise RuntimeError("Certificate identity mismatch")
    ref = certificate["Delta_ref"]
    if ref["representation"] != "literal_zero_operator" or ref["frobenius_norm"] != 0 or ref["shape"] != [44219, 1670]:
        raise RuntimeError("Only the certified zero reference is supported; no reference substitution")
    radius = certificate["trust_radius"]
    if not radius > 0 or certificate["error_bound"] < 0:
        raise RuntimeError("Invalid certified trust radius/error bound")
    # Compare exact binary64 values with the certificate's exact decimal margin.
    if (Decimal.from_float(certificate["rbar_ref"]) + Decimal.from_float(radius)
            > Decimal.from_float(certificate["sigma_300"]) - Decimal(certificate["dominant_order_margin_decimal"])):
        raise RuntimeError("Trust radius exceeds the certificate's allowed bound")
    if certificate["rbar_ref"] != certificate["certified_upper_bound"]:
        raise RuntimeError("Certificate reference bound mismatch")

    verify(PREP / "preparation_manifest.json")
    prep = read_json(PREP / "preparation_manifest.json")
    if prep["preparation_status"] != "COMPLETE" or prep["source_role"] != "original_train_full_preparation" or prep["test_access"]:
        raise RuntimeError("Invalid preparation role")
    # Check certificate source identities without opening host SST/teacher data.
    for name, digest in certificate["input_sha256"].items():
        if prep["files"][name]["sha256"] != digest:
            raise RuntimeError(f"Certificate and preparation disagree: {name}")
    for name in ("U300.npy", "V300.npy", "Sigma300.npy", "Q_s.npy", "Q_tau.npy",
                 "J.npy", "sensor_indices.npy", "basis_provenance.json", "support_provenance.json"):
        verify(PREP / name, prep["files"][name]["sha256"])
    for name, digest in dictionary["support_identity"]["basis_references"].items():
        if inputs[str((PREP / name).relative_to(ROOT))] != digest:
            raise RuntimeError("Dictionary basis mismatch")
    gram_ref = verify(OBJECTIVE / "gram_matrix.npy", "8b1565dad7c09dfd7cac66ed39c7fb04674bba9a8324a2856cffb5671966c072")
    verify(OBJECTIVE / "objective_matrix.npy", "f99fd40f3d25998dde8e91191862a242d005f0eff147af09a3bab96a939aeefe")
    verify(OBJECTIVE / "diagnostics.json", "0fa9352bb6cc8627e834f599045794e603c9901116abb19d6f7231306b433ccb")
    gram_diagnostics = read_json(OBJECTIVE / "diagnostics.json")
    if gram_diagnostics["status"] != "PASS":
        raise RuntimeError("Gram diagnostics not passed")
    for relative in ("src/watermark/rp2_da/numerical_dictionary.py", "src/watermark/rp2_da/phase_guard.py",
                     "src/watermark/rp2_da/phase2_guard.py", "src/watermark/rp2_da/solver/representation_soc.py",
                     "scripts/rp2_da/materialize_representation_soc.py"):
        verify(ROOT / relative)
    # Source-only snapshots; no results, private keys or scientific datasets.
    protected = list((ROOT / "src/watermark").glob("*.py"))
    protected += list((ROOT / "v2_srp_watermark/src").rglob("*.py"))
    protected += list((ROOT / "downstream/sdeim_python/src").rglob("*.py"))
    for path in sorted(protected):
        verify(path)
    output_ref = str((OUTPUT / "checkpoint_record.json").relative_to(ROOT))
    guard = Phase2Guard(deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=output_ref)
    if any(p.is_symlink() for p in (OUTPUT, *OUTPUT.parents)):
        raise RuntimeError("Output path must not be redirected")
    OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    boundary = {name: False for name in (
        "solver_imported", "solver_executed", "candidate_generated", "detection_executed",
        "evaluation_executed", "test_access", "validation_workflow", "confirmation_workflow",
        "raw_key_read", "raw_oisst_read", "host_sst_loaded", "teacher_loaded", "lock_modified",
    )}
    checkpoint = {"checkpoint_id": "RP2_CORE_REPRESENTATION_STRUCTURAL_AND_SOC", "cell_id": CELL,
                  "status": "RUNNING", "input_sha256": inputs, "execution_boundary": boundary,
                  "created_at_utc": datetime.now(timezone.utc).isoformat(), "scientific_claim": "none"}
    write_json(OUTPUT / "checkpoint_record.json", checkpoint)
    try:
        import numpy as np
        from scipy import sparse
        from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator
        from src.watermark.rp2_da.solver.representation_soc import (
            energy_factor, soc_component, validate_operator_range,
        )

        gram = np.load(OBJECTIVE / "gram_matrix.npy", allow_pickle=False)
        if gram.shape != (480, 480):
            raise RuntimeError("Wrong Gram dimension")
        factor, factor_check = energy_factor(gram)
        denominator = 44219 * 1670 * RMS_CAP**2
        if denominator != gram_diagnostics["normalization"]["v1_81_energy_denominator"]:
            raise RuntimeError("Locked RMS normalization mismatch")
        normalized = factor / np.sqrt(denominator)
        saved_objective = np.load(OBJECTIVE / "objective_matrix.npy", allow_pickle=False)
        objective_residual = float(np.linalg.norm(saved_objective / denominator - 0.02 * normalized.T @ normalized)
                                   / np.linalg.norm(saved_objective / denominator))
        if objective_residual > 1e-12:
            raise RuntimeError("Normalized energy factor disagrees with existing objective")
        operator = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
        u = np.load(PREP / "U300.npy", allow_pickle=False)
        v = np.load(PREP / "V300.npy", allow_pickle=False)
        if u.shape != (44219, 300) or v.shape != (1670, 300):
            raise RuntimeError("Wrong protected basis dimensions")

        def progress(label, entry):
            print(json.dumps({"probe": label, "Ut_Delta_relative": entry["Ut_Delta_relative_frobenius"],
                              "Delta_V_relative": entry["Delta_V_relative_frobenius"],
                              "elapsed_seconds": time.monotonic() - started}), flush=True)

        validation = validate_operator_range(operator, u, v, factor, progress=progress)
        validation.update(cell_id=CELL, dictionary_reference=dictionary_ref,
                          support_identity=dictionary["support_identity"], factorization=factor_check)
        policy = {
            "Dproj_equality_rows": 0, "Dsv_equality_rows": 0,
            "reason": "dictionary range enforces protected spatial and temporal subspaces",
            "Dproj_readback_gate": {"required": True, "threshold": 1e-10, "executed": False,
                "formula": "||Uw-Uo(Uo.T Uw)||_F/sqrt(300)"},
            "Dsv_readback_gate": {"required": True, "threshold": 1e-8, "executed": False,
                "formula": "0.5*sum_i |sigma_w_i/sum(sigma_w)-sigma_o_i/sum(sigma_o)|; i=1..300"},
            "Dspec": {"required": True, "independent_post_construction_hard_gate": True,
                      "threshold": 5e-4, "solver_rows": 0, "surrogate": False, "executed": False},
            "original_dominant_order_readback_gate": {"required": True, "executed": False},
            "max_absolute_readback_gate": {"required": True, "threshold": 0.01, "executed": False},
            "RMS_readback_gate": {"required": True, "threshold": RMS_CAP, "executed": False},
        }
        validation["handling_policy"] = policy
        files = {}

        def save_array(name, array):
            with (OUTPUT / name).open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            restored = np.load(OUTPUT / name, allow_pickle=False)
            if not np.array_equal(restored, array) or restored.dtype != np.dtype("float64"):
                raise RuntimeError(f"Read-back failed: {name}")
            files[name] = {"sha256": sha256(OUTPUT / name), "shape": list(array.shape), "dtype": "float64"}

        save_array("physical_energy_factor.npy", factor)
        save_array("rms_energy_factor.npy", normalized)
        z_ref = np.zeros(480, dtype=np.float64)
        save_array("z_ref.npy", z_ref)
        common = {"cell_id": CELL, "profile": "TASK_OFF", "coefficient_dimension": 480,
                  "dtype": "float64", "support_identity": dictionary["support_identity"],
                  "dictionary_reference": dictionary_ref, "gram_reference": gram_ref,
                  "factorization": factor_check, "handling_policy": policy,
                  "clarabel_compatible": True, "solver_imported": False, "solver_executed": False,
                  "scope": "SOC component only; not a complete solver problem"}
        for name, current, bound in (("rms", normalized, 1.0), ("dominant", factor, radius)):
            a, b, cone = soc_component(current, bound, z_ref)
            checks = []
            for multiple in (0.0, 0.5, 1.0, 2.0):
                z = np.arange(1, 481, dtype=np.float64)
                z *= multiple * bound / np.linalg.norm(current @ z)
                slack = b - a @ z
                expected = np.concatenate(([bound], current @ (z - z_ref)))
                error = float(np.max(np.abs(slack - expected)))
                norm = float(np.linalg.norm(slack[1:]))
                member = bool(norm <= slack[0] + 1e-12 * bound)
                if error > 1e-12 * max(bound, 1) or member != (multiple <= 1):
                    raise RuntimeError(f"SOC sign/radius check failed: {name}")
                checks.append({"radius_multiple": multiple, "slack_max_absolute_error": error,
                               "norm_over_radius": norm / bound, "expected_cone_membership": member})
            matrix_name = f"{name}_A.npz"
            sparse.save_npz(OUTPUT / matrix_name, a)
            restored = sparse.load_npz(OUTPUT / matrix_name)
            if (restored != a).nnz or restored.dtype != np.dtype("float64") or not restored.has_sorted_indices:
                raise RuntimeError("Sparse SOC read-back failed")
            files[matrix_name] = {"sha256": sha256(OUTPUT / matrix_name), **cone}
            save_array(f"{name}_b.npy", b)
            manifest = {**common, "status": "READY", "cone": cone, "A_file": matrix_name,
                        "b_file": f"{name}_b.npy", "reference_file": "z_ref.npy",
                        "radius": bound, "slack_validation": checks,
                        "files": {matrix_name: files[matrix_name], f"{name}_b.npy": files[f"{name}_b.npy"]}}
            if name == "rms":
                manifest.update(factor_file="rms_energy_factor.npy", rms_cap=RMS_CAP,
                    energy_denominator=denominator, normalized_objective_parity_residual=objective_residual,
                    formula="||G_normalized z||_2 = ||L_rms z||_2 <= 1",
                    normalized_operator="G_physical/(sqrt(N*M)*rms_cap)",
                    coefficient_semantics="physical coefficients unchanged; only SOC map normalized")
            else:
                manifest.update(factor_file="physical_energy_factor.npy", certificate_reference=certificate_ref,
                    formula="||L_physical (z-z_ref)||_2 <= certified trust_radius",
                    reference="z_ref=0 maps exactly to the certified Delta_ref=0",
                    certified_upper_bound=certificate["certified_upper_bound"], error_bound=certificate["error_bound"],
                    trust_radius_source="certificate unchanged; no new radius selected",
                    Dspec_replaced=False, spectral_surrogate=False,
                    scope_note="Certified sufficient Frobenius trust ball; not the exact original spectral feasible set")
            manifest["files"][manifest["factor_file"]] = files[manifest["factor_file"]]
            write_json(OUTPUT / f"{name}_soc_manifest.json", manifest)
            files[f"{name}_soc_manifest.json"] = {"sha256": sha256(OUTPUT / f"{name}_soc_manifest.json")}
        write_json(OUTPUT / "representation_validation.json", validation)
        files["representation_validation.json"] = {"sha256": sha256(OUTPUT / "representation_validation.json")}
        unchanged = {name: sha256(ROOT / name) == digest for name, digest in inputs.items()}
        if not all(unchanged.values()) or any(name in sys.modules for name in ("torch", "clarabel")):
            raise RuntimeError("Protected inputs changed or forbidden runtime imported")
        checkpoint.update(status="COMPLETE", files=files, protected_inputs_unchanged=unchanged,
            completed_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
            resources={"address_space_cap_bytes": cap, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                       "wall_limit_seconds": 21600, "BLAS_threads": 1, "device": "CPU float64; CUDA/model operations absent"},
            representation_status="PASS", soc_components_ready=True, ready_for_solver=False,
            total_soc_rows=962, soc_dimensions=[481, 481], variable_dimension=480, equality_rows=0,
            remaining_blockers=["Detection affine map still needs detection SOC/non-degeneracy assembly and validation.",
                                "Global P/q/A/b/cone assembly, normalized objective and full problem checks remain.",
                                "Independent candidate read-back gates remain required after future authorized solving."])
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
    except BaseException as exc:
        checkpoint.update(status="FAILED", error_type=type(exc).__name__, error=str(exc), ready_for_solver=False)
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        raise
    finally:
        signal.alarm(0)
    print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT),
                      "max_structural_residual": validation["max_residual"],
                      "soc_dimensions": [481, 481], "ready_for_solver": False}), flush=True)


if __name__ == "__main__":
    main()
