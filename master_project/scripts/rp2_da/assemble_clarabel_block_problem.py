"""Assemble the exact RP2 conic problem as memory-bounded row blocks.

This command writes P, q, b and exact per-block CSC A references.  It does
not import Clarabel and deliberately does not materialize the 36,790,688 x 480
detection matrix.  The block representation is the solver-builder input;
native ``clarabel.DefaultSolver`` construction remains a separate action.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
BASE = ROOT / "artifacts/rp2_da/development/feasibility" / CELL
OBJECTIVE = BASE / "objective/taskoff_s70_exact_gram_v1"
DETECTION = BASE / "detection_soc/taskoff_s70_v1"
REP = BASE / "representation_soc/taskoff_s70_v1"
OUTPUT = BASE / "clarabel_problem/taskoff_s70_block_lifted_v1"
DIMENSION = 480
ROWS_DETECTION = 36_790_688
CAP = 64 * 1024 ** 3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    path.chmod(0o600)


def hardlink(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.link(source, destination)
    destination.chmod(0o600)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_array(path: Path, shape: tuple[int, ...]) -> str:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != shape or array.dtype != np.dtype("float64") or not np.isfinite(array[:]).all():
        raise RuntimeError(f"Array contract failed: {path}")
    return sha256(path)


def main() -> None:
    if sys.prefix != str(ROOT / ".venv") or platform.python_version() != "3.13.2":
        raise RuntimeError("Use locked CPython 3.13.2 .venv")
    if any(name in sys.modules for name in ("clarabel", "torch")):
        raise RuntimeError("Clarabel/PyTorch imports are forbidden during assembly")
    from src.watermark.rp2_da.phase2_guard import (
        CudaDeterministicPolicy, Phase2Action, Phase2Guard,
    )
    from src.watermark.rp2_da.solver.block_lifted import (
        RowBlock, build_cone_sequence, resource_estimate,
    )

    relative_output = str(OUTPUT.relative_to(ROOT))
    guard = Phase2Guard(deterministic_policy=CudaDeterministicPolicy())
    guard.authorize(output_path=relative_output)
    guard.require(Phase2Action.TASK_OFF_PROBLEM_ASSEMBLY, output_path=relative_output)
    if OUTPUT.exists():
        raise RuntimeError("Refusing to overwrite existing block-lifted problem")

    objective_path = OBJECTIVE / "objective_matrix.npy"
    objective_manifest = OBJECTIVE / "diagnostics.json"
    det_manifest_path = DETECTION / "detection_soc_manifest.json"
    det_manifest = load_json(det_manifest_path)
    if det_manifest.get("status") != "READY" or not det_manifest.get("clarabel_compatible"):
        raise RuntimeError("Detection SOC manifest is not ready")
    if det_manifest.get("aggregate_A_shape") != [ROWS_DETECTION, DIMENSION]:
        raise RuntimeError("Detection row/column dimensions are not canonical")
    if det_manifest.get("solver_executed") is not False:
        raise RuntimeError("Detection manifest records solver execution")

    P_sha = verify_array(objective_path, (DIMENSION, DIMENSION))
    P = np.load(objective_path, mmap_mode="r", allow_pickle=False)
    if not np.array_equal(P, P.T):
        raise RuntimeError("Objective matrix is not exactly symmetric")
    q = np.zeros(DIMENSION, dtype=np.float64)

    rms_manifest = load_json(REP / "rms_soc_manifest.json")
    dom_manifest = load_json(REP / "dominant_soc_manifest.json")
    if not all(m.get("clarabel_compatible") and m.get("dtype") == "float64" for m in (rms_manifest, dom_manifest)):
        raise RuntimeError("Representation SOC components are not ready")
    if rms_manifest.get("cone", {}).get("A_shape") != [481, 480] or dom_manifest.get("cone", {}).get("A_shape") != [481, 480]:
        raise RuntimeError("Representation SOC shapes are not canonical")
    if dom_manifest.get("Dspec_replaced") or dom_manifest.get("handling_policy", {}).get("Dspec", {}).get("surrogate"):
        raise RuntimeError("Dspec surrogate or replacement detected")

    OUTPUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    write_json(OUTPUT / "checkpoint_record.json", {
        "checkpoint_id": "RP2_CORE_CLARABEL_BLOCK_LIFTED_ASSEMBLY",
        "cell_id": CELL, "status": "RUNNING",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "solver_imported": False, "solver_executed": False,
        "candidate_generated": False, "evaluation_executed": False, "test_access": False,
    })
    try:
        hardlink(objective_path, OUTPUT / "P.npy")
        np.save(OUTPUT / "q.npy", q, allow_pickle=False)
        (OUTPUT / "q.npy").chmod(0o600)

        # b is modest (about 280 MiB) compared with the detection A blocks,
        # so it is emitted as one exact row-concatenated float64 vector.
        rms_b = np.load(REP / rms_manifest["b_file"], allow_pickle=False)
        dom_b = np.load(REP / dom_manifest["b_file"], allow_pickle=False)
        if rms_b.shape != (481,) or dom_b.shape != (481,) or rms_b.dtype != np.float64 or dom_b.dtype != np.float64:
            raise RuntimeError("Representation RHS contract failed")
        total_rows = int(det_manifest["aggregate_rows"]) + 481 + 481
        b_path = OUTPUT / "b.npy"
        b = np.lib.format.open_memmap(b_path, mode="w+", dtype=np.float64, shape=(total_rows,))
        block_dir = OUTPUT / "detection_blocks"
        block_dir.mkdir(mode=0o700)
        blocks: list[RowBlock] = []
        b_cursor = 0
        for entry in det_manifest["block_manifest"]:
            bit = int(entry["bit_id"])
            source_a = DETECTION / f"bit_{bit:03d}_A.npz"
            source_b = DETECTION / f"bit_{bit:03d}_b.npy"
            a_name = f"bit_{bit:03d}_A.npz"
            b_name = f"bit_{bit:03d}_b.npy"
            hardlink(source_a, block_dir / a_name)
            hardlink(source_b, block_dir / b_name)
            block_rows = int(entry["row_count"])
            block_b = np.load(source_b, mmap_mode="r", allow_pickle=False)
            if block_b.shape != (block_rows,) or block_b.dtype != np.float64:
                raise RuntimeError(f"Detection RHS mismatch bit {bit}")
            b[b_cursor:b_cursor + block_rows] = block_b[:]
            blocks.append(RowBlock(
                block_id=f"detection_bit_{bit:03d}", role="detection_soc_and_floor",
                rows=block_rows, columns=DIMENSION, nnz=int(entry["matrix_nnz"]),
                a_path=str((block_dir / a_name).relative_to(ROOT)),
                b_path=str((block_dir / b_name).relative_to(ROOT)),
                cone={"soc_dimension": int(entry["soc_dimension"]), "floor_dimension": 1},
                # The source block hashes are already covered by the completed
                # detection-SOC manifest.  Re-hashing 198 GiB here would add
                # hours without changing the contract; hardlinks preserve the
                # exact bytes and inode identity.
                row_offset=b_cursor, source_sha256={
                    "A": "inherited_from_detection_soc_manifest",
                    "b": "inherited_from_detection_soc_manifest",
                },
            ))
            b_cursor += block_rows
        b[b_cursor:b_cursor + 481] = rms_b
        rms_block = RowBlock("rms_soc", "rms_physical_cap", 481, DIMENSION,
                             int(rms_manifest["cone"]["A_nnz"]),
                             str((REP / rms_manifest["A_file"]).relative_to(ROOT)),
                             str((REP / rms_manifest["b_file"]).relative_to(ROOT)),
                             {"dimension": int(rms_manifest["cone"]["dimension"])}, b_cursor,
                             {"A": rms_manifest["files"][rms_manifest["A_file"]]["sha256"],
                              "b": rms_manifest["files"][rms_manifest["b_file"]]["sha256"]})
        b_cursor += 481
        b[b_cursor:b_cursor + 481] = dom_b
        dominant_block = RowBlock("dominant_order_soc", "dominant_order_trust_ball", 481, DIMENSION,
                                  int(dom_manifest["cone"]["A_nnz"]),
                                  str((REP / dom_manifest["A_file"]).relative_to(ROOT)),
                                  str((REP / dom_manifest["b_file"]).relative_to(ROOT)),
                                  {"dimension": int(dom_manifest["cone"]["dimension"])}, b_cursor,
                                  {"A": dom_manifest["files"][dom_manifest["A_file"]]["sha256"],
                                   "b": dom_manifest["files"][dom_manifest["b_file"]]["sha256"]})
        b.flush()
        del b
        b_path.chmod(0o600)
        if b_cursor + 481 != total_rows:
            raise RuntimeError("Global b cursor mismatch")

        cones = build_cone_sequence(blocks, rms_block, dominant_block)
        write_json(OUTPUT / "cone_list.json", {"cone_count": len(cones), "cones": cones})
        write_json(OUTPUT / "A_blocks.json", {
            "format": "row_block_csc",
            "global_shape": [total_rows, DIMENSION],
            "global_nnz": int(det_manifest["aggregate_A_nnz"]) + rms_block.nnz + dominant_block.nnz,
            "blocks": [b.__dict__ if hasattr(b, "__dict__") else {
                "block_id": b.block_id, "role": b.role, "rows": b.rows, "columns": b.columns,
                "nnz": b.nnz, "A_path": b.a_path, "b_path": b.b_path,
                "cone": b.cone, "row_offset": b.row_offset, "source_sha256": b.source_sha256,
            } for b in blocks + [rms_block, dominant_block]],
            "row_order": "detection bits 0..239, RMS, dominant-order",
            "global_csc_materialized": False,
            "exact_affine_blocks": True,
        })
        estimate = resource_estimate(rows=total_rows, columns=DIMENSION,
                                     nnz=int(det_manifest["aggregate_A_nnz"]) + rms_block.nnz + dominant_block.nnz,
                                     max_block_nnz=max(b.nnz for b in blocks),
                                     total_b_rows=total_rows, cap_bytes=CAP)
        write_json(OUTPUT / "memory_estimate.json", estimate)
        write_json(OUTPUT / "clarabel_problem_manifest.json", {
            "record_type": "rp2_clarabel_block_lifted_problem",
            "record_version": "1.0", "cell_id": CELL, "profile": "TASK_OFF",
            "precision": "float64", "variable_dimension": DIMENSION,
            "P": {"path": str((OUTPUT / "P.npy").relative_to(ROOT)), "shape": [DIMENSION, DIMENSION], "dtype": "float64", "sha256": sha256(OUTPUT / "P.npy")},
            "q": {"path": str((OUTPUT / "q.npy").relative_to(ROOT)), "shape": [DIMENSION], "dtype": "float64", "sha256": sha256(OUTPUT / "q.npy")},
            "A": {"path": str((OUTPUT / "A_blocks.json").relative_to(ROOT)), "format": "row_block_csc", "shape": [total_rows, DIMENSION], "dtype": "float64", "global_csc_materialized": False},
            "b": {"path": str((OUTPUT / "b.npy").relative_to(ROOT)), "shape": [total_rows], "dtype": "float64", "sha256": sha256(OUTPUT / "b.npy")},
            "K": {"path": str((OUTPUT / "cone_list.json").relative_to(ROOT)), "count": len(cones), "order_matches_A": True},
            "clarabel_compatible": True,
            "block_lifted_solver_ready": True,
            "native_clarabel_constructor_ready": False,
            "native_constructor_note": "Clarabel 0.11.1 requires one global CSC A; block lifting is retained to stay within the locked 64 GiB construction cap.",
            "solver_imported": False, "solver_executed": False, "candidate_generated": False, "evaluation_executed": False,
            "Dproj_Dsv": {"solver_equality_rows": 0, "structural_validation_reference": str((REP / "representation_validation.json").relative_to(ROOT))},
            "Dspec": {"solver_rows": 0, "independent_post_construction_gate": True, "surrogate": False},
            "memory_estimate": "memory_estimate.json",
            "input_sha256": {"objective_matrix.npy": P_sha, "detection_soc_manifest.json": sha256(det_manifest_path),
                              "rms_soc_manifest.json": sha256(REP / "rms_soc_manifest.json"), "dominant_soc_manifest.json": sha256(REP / "dominant_soc_manifest.json")},
            "scientific_claim": "none",
        })
        checkpoint = {
            "checkpoint_id": "RP2_CORE_CLARABEL_BLOCK_LIFTED_ASSEMBLY", "cell_id": CELL,
            "status": "COMPLETE", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "solver_imported": False, "solver_executed": False, "candidate_generated": False,
            "evaluation_executed": False, "test_access": False, "global_detection_csc_materialized": False,
            "clarabel_compatible": True, "block_lifted_solver_ready": True,
            "native_clarabel_constructor_ready": False, "memory_cap_bytes": CAP,
            "memory_cap_satisfied": estimate["block_lifted"]["fits_locked_cap"],
            "output_files": {name: sha256(OUTPUT / name) for name in ("P.npy", "q.npy", "b.npy", "A_blocks.json", "cone_list.json", "memory_estimate.json", "clarabel_problem_manifest.json")},
        }
        write_json(OUTPUT / "checkpoint_record.json", checkpoint)
        print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT), "global_shape": [total_rows, DIMENSION],
                          "cone_count": len(cones), "global_csc_materialized": False,
                          "memory_cap_satisfied": checkpoint["memory_cap_satisfied"],
                          "native_clarabel_constructor_ready": False}), flush=True)
    except BaseException as exc:
        write_json(OUTPUT / "failure_record.json", {"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                                                     "solver_executed": False, "candidate_generated": False})
        raise


if __name__ == "__main__":
    main()
