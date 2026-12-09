"""Scientific diagnosis of the 240-bit detection intersection.

Each bit is solved independently under the locked 480-dimensional dictionary
and RMS cone. No dominant trust-ball, candidate, Test access, or full
240-bit canonical solve is performed. A deterministic top-k pairwise max-min
campaign then tests compatibility among the worst individual bits.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import gc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp2_da.solve_scaled_equivalent_taskoff import BASE, SOURCE, digest, read, require

CELL = "RP2_P2_CANONICAL_EMBED001_S70_TASKOFF"
SCALED = BASE / "scaled_resolve/taskoff_s70_scaled_v1"
PREP = BASE / "preparation/canonical_taskoff_s70"
DIC = BASE / "dictionary/taskoff_s70_v1"
OUT = BASE / "bitwise_detection_intersection/taskoff_s70_v1"
DIM = 480
BIT_COUNT = 240
SOC_DIM = 482
FLOOR_START = BIT_COUNT * SOC_DIM
RMS_START = FLOOR_START + BIT_COUNT
RMS_ROWS = 481
RMS_CAP = 0.001941739
TOL = 1e-8
TOP_K = 5


def write(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    path.chmod(0o600)


def cone_residual(vec, cones):
    import numpy as np
    cursor = 0
    absolute = relative = 0.0
    for cone in cones:
        block = vec[cursor:cursor + cone["dimension"]]
        if cone["type"] == "SecondOrderConeT":
            violation = max(0.0, float(np.linalg.norm(block[1:]) - block[0]))
        elif cone["type"] == "NonnegativeConeT":
            violation = max(0.0, -float(np.min(block)))
        else:
            raise ValueError("Unexpected cone type")
        absolute = max(absolute, violation)
        relative = max(relative, violation / max(1.0, float(np.linalg.norm(block))))
        cursor += cone["dimension"]
    if cursor != len(vec):
        raise ValueError("Cone layout mismatch")
    return {"max_absolute_violation": absolute, "max_relative_violation": relative}


def main():
    os.umask(0o077)
    require(not OUT.exists(), "Refusing to overwrite bitwise diagnosis")
    OUT.mkdir(parents=True, mode=0o700)
    from src.watermark.rp2_da.preparation import establish_resources, observe_runtime, apply_policy_and_bind
    from src.watermark.rp2_da.phase2_guard import Phase2Guard, Phase2Action, CudaDeterministicPolicy, LockIdentity
    establish_resources()
    lock = LockIdentity()
    lock_hashes = {}
    for name, expected in ((lock.scientific_lock_id, lock.scientific_lock_sha256),
                           (lock.execution_lock_id, lock.execution_lock_sha256),
                           (lock.runtime_record_id, lock.runtime_record_sha256)):
        actual = digest(ROOT / "docs" / (name + ".md"))
        require(actual == expected, "Lock identity changed")
        lock_hashes[name] = actual
    policy = CudaDeterministicPolicy()
    runtime, versions, torch = observe_runtime(policy)
    device = apply_policy_and_bind(torch, runtime, policy, 0,
                                  requested_uuid="0d6ebb7c-6ea4-27f9-92b3-989e74d2f91c")
    guard = Phase2Guard(runtime=runtime, deterministic_policy=policy)
    output_ref = str(OUT.relative_to(ROOT))
    guard.authorize(output_path=output_ref)
    guard.require(Phase2Action.FEASIBILITY_DIAGNOSTICS, output_path=output_ref)
    import numpy as np
    from scipy import sparse
    from scipy.linalg import solve_triangular
    import clarabel
    require(clarabel.__version__ == "0.11.1", "Clarabel version mismatch")
    Aall = sparse.load_npz(SCALED / "A.npz").tocsc()
    ball = np.load(SCALED / "b.npy", allow_pickle=False).astype(np.float64, copy=False)
    require(Aall.shape == (116882, DIM) and ball.shape == (116882,), "Canonical matrix shape mismatch")
    sm = read(SCALED / "scaling_manifest.json")
    bit_scales = np.asarray([x["scalar"] for x in sm["detection"]], dtype=np.float64)
    floor_scales = np.asarray([x["scalar"] for x in sm["floors"]], dtype=np.float64)
    rms_scale = float(sm["other_cones"][0]["scalar"])
    require(np.all(bit_scales > 0) and np.all(floor_scales > 0) and rms_scale > 0, "Invalid positive scales")
    # Unscaled RMS factor is used only for physical RMS and independent bit certificates.
    ar_scaled = Aall[RMS_START:RMS_START + RMS_ROWS].toarray()
    br_scaled = ball[RMS_START:RMS_START + RMS_ROWS].copy()
    ar = ar_scaled / rms_scale
    br = br_scaled / rms_scale
    L = -ar[1:]
    require(np.array_equal(L, np.triu(L)) and np.all(np.diag(L) > 0), "Invalid RMS factor")
    gram = np.load(BASE / "objective/taskoff_s70_exact_gram_v1/gram_matrix.npy", mmap_mode="r", allow_pickle=False)
    require(gram.shape == (DIM, DIM), "Gram shape mismatch")
    records = []
    z_records = np.zeros((BIT_COUNT, DIM), dtype=np.float64)
    settings = clarabel.DefaultSettings()
    for name, value in read(SOURCE / "solver_settings.json").items():
        if name != "time_limit":
            setattr(settings, name, value)

    def solve_margin(bits):
        # Maximize common margin t for one or more exact SOC blocks.
        count = len(bits)
        ext_rows = count * SOC_DIM + RMS_ROWS
        ext = np.zeros((ext_rows, DIM + 1), dtype=np.float64)
        rhs = np.zeros(ext_rows, dtype=np.float64)
        scales = []
        cones = []
        cursor = 0
        for bit in bits:
            lo, hi = bit * SOC_DIM, (bit + 1) * SOC_DIM
            c = bit_scales[bit]
            ext[cursor:cursor + SOC_DIM, :DIM] = Aall[lo:hi].toarray()
            rhs[cursor:cursor + SOC_DIM] = ball[lo:hi]
            ext[cursor, -1] = c
            scales.append(c)
            cones.append({"type": "SecondOrderConeT", "dimension": SOC_DIM, "bit_id": int(bit)})
            cursor += SOC_DIM
        ext[cursor:, :DIM] = ar_scaled
        rhs[cursor:] = br_scaled
        scales.append(rms_scale)
        cones.append({"type": "SecondOrderConeT", "dimension": RMS_ROWS, "role": "rms"})
        row_scales = np.concatenate([np.repeat(scales[i], SOC_DIM) for i in range(count)]
                                    + [np.repeat(rms_scale, RMS_ROWS)])
        # Detection and RMS rows are already scaled. The only unscaled entry
        # introduced above is t, which is multiplied by its cone scale c.
        Aext = sparse.csc_matrix(ext)
        bext = rhs
        q = np.zeros(DIM + 1, dtype=np.float64)
        q[-1] = -min(scales[:count])
        P = sparse.csc_matrix((DIM + 1, DIM + 1), dtype=np.float64)
        solver = clarabel.DefaultSolver(P, q, Aext, bext,
                                        [clarabel.SecondOrderConeT(SOC_DIM) for _ in bits]
                                        + [clarabel.SecondOrderConeT(RMS_ROWS)], settings)
        started = time.monotonic()
        sol = solver.solve()
        info = solver.get_info()
        x = np.asarray(sol.x, dtype=np.float64)
        slacks = np.asarray(sol.s, dtype=np.float64)
        result = {
            "bits": [int(b) for b in bits], "status": str(sol.status),
            "iterations": int(sol.iterations), "solve_seconds": float(sol.solve_time),
            "wall_seconds": time.monotonic() - started,
            "solver_res_primal": float(info.res_primal), "solver_res_dual": float(info.res_dual),
            "gap_abs": float(info.gap_abs), "gap_rel": float(info.gap_rel),
            "primal_cone": cone_residual(bext - Aext @ x, cones),
            "t": float(x[-1]), "z": x[:DIM],
        }
        # Convert each selected bit to its original exact margin and physical RMS.
        margins = []
        floors = []
        for bit in bits:
            lo, hi = bit * SOC_DIM, (bit + 1) * SOC_DIM
            b_orig = ball[lo:hi] / bit_scales[bit]
            a_orig = Aall[lo:hi].toarray() / bit_scales[bit]
            raw = b_orig - a_orig @ x[:DIM]
            margins.append(float(raw[0] - np.linalg.norm(raw[1:])))
            floor = ball[FLOOR_START + bit] / floor_scales[bit] - (Aall[FLOOR_START + bit].toarray().ravel() / floor_scales[bit]) @ x[:DIM]
            floors.append(float(floor))
        result["margins"] = margins
        result["min_margin"] = float(min(margins))
        result["floor_margins"] = floors
        result["rms_ratio"] = float(np.linalg.norm(L @ x[:DIM]))
        result["RMS"] = result["rms_ratio"] * RMS_CAP
        result["candidate_generated"] = False
        result["test_access"] = False
        # For a negative optimum, verify an independent support-function upper bound.
        certs = []
        for bit, margin in zip(bits, margins):
            lo, hi = bit * SOC_DIM, (bit + 1) * SOC_DIM
            b_orig = ball[lo:hi] / bit_scales[bit]
            a_orig = Aall[lo:hi].toarray() / bit_scales[bit]
            aa, cc = float(b_orig[0]), -a_orig[0]
            vv, BB = b_orig[1:], -a_orig[1:]
            w = (vv + BB @ x[:DIM])
            normw = float(np.linalg.norm(w))
            if normw == 0:
                w = np.zeros_like(w)
            else:
                w = w / (normw * (1 + 32 * np.finfo(float).eps))
            g = cc - BB.T @ w
            u = solve_triangular(L.T, g, lower=True)
            upper = float(aa - w @ vv + np.linalg.norm(u))
            certs.append({"bit_id": int(bit), "upper_bound": upper,
                          "returned_margin": margin,
                          "status": "PASS" if upper < -TOL else "NOT_INFEASIBLE",
                          "tolerance": TOL, "witness_norm": float(np.linalg.norm(w))})
        result["independent_margin_certificates"] = certs
        # Clarabel owns native allocations; release every per-cell object
        # before the next independent diagnostic solve.
        del solver, sol, Aext, ext, rhs, q, P
        gc.collect()
        return result

    for bit in range(BIT_COUNT):
        result = solve_margin([bit])
        z_records[bit] = result.pop("z")
        result["bit_id"] = bit
        records.append(result)
        write(OUT / "per_bit_records.partial.json", records)
        np.save(OUT / "per_bit_optimizer_z.partial.npy", z_records)
        if bit % 10 == 0 or bit == BIT_COUNT - 1:
            print(json.dumps({"progress_bit": bit, "status": result["status"],
                              "margin": result["min_margin"]}), flush=True)

    margins = np.asarray([r["min_margin"] for r in records], dtype=np.float64)
    feasible = margins >= -TOL
    impossible = margins < -TOL
    worst_indices = np.argsort(margins)[:TOP_K].tolist()
    hist_counts, hist_edges = np.histogram(margins, bins=20)
    summary = {
        "cell_id": CELL, "bit_count": BIT_COUNT, "dimension": DIM,
        "constraints": {"dictionary": True, "representation_structural": True,
                         "RMS": True, "dominant_trust_ball": False, "dominant_original": False},
        "feasible_bits_count": int(feasible.sum()), "impossible_bits_count": int(impossible.sum()),
        "minimum_margin": float(margins.min()), "median_margin": float(np.median(margins)),
        "maximum_margin": float(margins.max()),
        "worst_bits": [{"bit_id": int(i), "maximum_margin": float(margins[i]),
                        "status": records[i]["status"]} for i in worst_indices],
        "histogram": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
        "top_k": TOP_K, "records_file": "per_bit_records.json",
        "candidate_generated": False, "test_access": False, "full_rp2_da": False,
        "lock_hashes": lock_hashes, "runtime_versions": versions, "device": device,
    }
    write(OUT / "per_bit_records.json", records)
    np.save(OUT / "per_bit_optimizer_z.npy", z_records)
    write(OUT / "distribution_summary.json", summary)

    # Pairwise max-min compatibility over the deterministic five worst bits.
    pair_records = []
    for ai, bit_i in enumerate(worst_indices):
        for bit_j in worst_indices[ai + 1:]:
            pair = solve_margin([int(bit_i), int(bit_j)])
            pair["pair_id"] = f"{bit_i:03d}_{bit_j:03d}"
            pair["compatible_at_zero_margin"] = bool(pair["t"] >= -TOL
                                                       and min(pair["floor_margins"]) >= -TOL
                                                       and pair["status"] in ("Solved", "AlmostSolved"))
            pair.pop("z", None)
            pair_records.append(pair)
            print(json.dumps({"pair": pair["pair_id"], "status": pair["status"],
                              "t": pair["t"], "compatible": pair["compatible_at_zero_margin"]}), flush=True)
    write(OUT / "pairwise_topk_records.json", pair_records)
    compatible = [p for p in pair_records if p["compatible_at_zero_margin"]]
    pair_incompat = [p for p in pair_records if not p["compatible_at_zero_margin"]]
    if impossible.sum() > 0:
        classification = "240_BIT_DETECTION_INTERSECTION_INFEASIBLE" if len(impossible) >= 2 else "MIXED_SINGLE_BIT_AND_SOLVER_REVIEW"
    elif len(pair_incompat) > 0:
        classification = "240_BIT_DETECTION_INTERSECTION_INFEASIBLE"
    elif all(r["status"] in ("Solved", "AlmostSolved") for r in records):
        classification = "SOLVER_NUMERICAL_ISSUE_OR_UNRESOLVED_INTERSECTION"
    else:
        classification = "MIXED"
    final = {
        "cell_id": CELL, "status": classification, "bit_id_diagnostics": True,
        "feasible_bits_count": int(feasible.sum()), "impossible_bits_count": int(impossible.sum()),
        "worst_bits": summary["worst_bits"], "top_k": TOP_K,
        "pair_count": len(pair_records), "pairwise_compatible_count": len(compatible),
        "pairwise_incompatible_count": len(pair_incompat),
        "interpretation": {
            "A_solver_numerical_issue": "individual and pairwise certificates/convergence pass while intersection is not certified",
            "B_detection_intersection_infeasible": "at least one independently certified impossible bit or incompatible worst-bit pair",
            "C_dictionary_dimension_insufficient": "individual dictionary-only capacity is not tested by this RMS-bounded run; use prior dictionary-only record",
            "D_mixed": "mixed solver/certificate outcomes prevent a single-source classification",
        },
        "dominant_trust_ball_used": False, "original_dominant_checked": False,
        "candidate_generated": False, "test_access": False, "full_rp2_da": False,
        "lock_modified": False, "scientific_parameters_changed": False,
    }
    write(OUT / "final_classification.json", final)
    write(OUT / "checkpoint_record.json", {
        "status": "COMPLETE", "cell_id": CELL, "per_bit_solver_calls": BIT_COUNT,
        "pairwise_solver_calls": len(pair_records), "candidate_generated": False,
        "test_access": False, "full_rp2_da": False, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    })
    signal.alarm(0)
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
