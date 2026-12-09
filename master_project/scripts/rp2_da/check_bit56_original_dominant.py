"""Check the original dominant-order condition for the bit-56 RMS-only point."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp2_da.solve_scaled_equivalent_taskoff import BASE, digest, read, require

OUT = BASE / "bit56_scientific_source/taskoff_s70_v1"
PREP = BASE / "preparation/canonical_taskoff_s70"
DIC = BASE / "dictionary/taskoff_s70_v1"
TOL = 1e-8


def write(name, value):
    p = OUT / name
    p.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    p.chmod(0o600)


def main():
    os.umask(0o077)
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, svds
    from src.watermark.rp2_da.numerical_dictionary import CanonicalDictionaryOperator

    rms = read(OUT / "rms_only.json")
    require(rms["certificate"]["status"] == "PASS", "RMS certificate is not valid")
    require(rms["maximum_margin_upper_bound"] >= 0, "RMS-only is not bit-feasible")
    require(rms["RMS"] <= rms["current_RMS_budget"] + 1e-10, "RMS point exceeds budget")
    z = np.load(OUT / "rms_only_vectors.npz", allow_pickle=False)["z"]
    require(z.shape == (480,) and z.dtype == np.float64, "Invalid RMS diagnostic point")
    basis = {name: np.load(PREP / (name + ".npy"), mmap_mode="r", allow_pickle=False)
             for name in ("train_anomalies", "U300", "Sigma300", "V300")}
    X, U, sigma, V = basis["train_anomalies"], basis["U300"], basis["Sigma300"], basis["V300"]
    require(X.shape == (44219, 1670), "Original Train support shape mismatch")
    require(U.shape == (44219, 300) and V.shape == (1670, 300) and sigma.shape == (300,), "Basis shape mismatch")
    op = CanonicalDictionaryOperator.from_table(PREP, DIC / "carrier_operator.npz")
    delta = op.apply(z)
    require(delta.shape == X.shape and delta.dtype == np.float64, "Dictionary output shape/dtype mismatch")
    # The original scientific residual is R = X - U300 Sigma300 V300.T.
    # Use a LinearOperator to avoid introducing a saved watermarked field.
    def matvec(q):
        q = np.asarray(q, dtype=np.float64)
        return X @ q - U @ (sigma * (V.T @ q)) + delta @ q
    def rmatvec(q):
        q = np.asarray(q, dtype=np.float64)
        return X.T @ q - V @ (sigma * (U.T @ q)) + delta.T @ q
    A = LinearOperator(X.shape, matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    started = time.monotonic()
    left, vals, right = svds(A, k=1, which="LM", return_singular_vectors=True,
                             tol=1e-12, maxiter=1000, solver="arpack", random_state=70)
    elapsed = time.monotonic() - started
    lhs = float(vals[0])
    u, v = left[:, 0], right[0, :]
    residual_left = float(np.linalg.norm(matvec(v) - lhs*u) / max(1.0, abs(lhs)))
    residual_right = float(np.linalg.norm(rmatvec(u) - lhs*v) / max(1.0, abs(lhs)))
    rhs = float(sigma[299] - 0.1)
    margin = rhs - lhs
    trust = read(BASE / "dependency_closure/taskoff_s70_v1/dominant_order_certificate.json")
    trust_norm = float(np.linalg.norm(delta, "fro"))
    trust_radius = float(trust["trust_radius"])
    record = {
        "status": "PASS" if residual_left <= 1e-8 and residual_right <= 1e-8 else "INCONCLUSIVE",
        "bit_id": 56,
        "method": "direct original residual LinearOperator with deterministic ARPACK svds; no trust-ball substitution",
        "original_condition": "||R+Delta||_2 <= sigma_300 - 0.1",
        "spectral_lhs": lhs,
        "spectral_rhs": rhs,
        "spectral_margin_rhs_minus_lhs": margin,
        "sigma_300": float(sigma[299]),
        "residual_left_relative": residual_left,
        "residual_right_relative": residual_right,
        "svds_tolerance": 1e-12,
        "svds_maxiter": 1000,
        "svds_elapsed_seconds": elapsed,
        "delta_frobenius": trust_norm,
        "trust_ball_norm": trust_norm,
        "certified_trust_radius": trust_radius,
        "trust_ball_margin": trust_radius - trust_norm,
        "rms_only_optimizer_status": rms["optimizer_status"],
        "rms_only_margin": rms["maximum_margin_estimate"],
        "current_RMS_budget": rms["current_RMS_budget"],
        "test_access": False,
        "formal_candidate_generated": False,
        "downstream_evaluation": False,
    }
    write("original_dominant_order.json", record)
    print(json.dumps(record), flush=True)

    dictionary = read(OUT / "dictionary_only.json")
    if dictionary["certificate_status"] == "PASS" and dictionary["detection_attainable"] is False:
        classification = "DICTIONARY_CAPACITY_FAILURE"
    elif record["status"] != "PASS":
        classification = "ORIGINAL_DOMINANT_ORDER_CHECK_INCONCLUSIVE"
    elif lhs <= rhs and trust_norm > trust_radius:
        classification = "CONSERVATIVE_TRUST_BALL_OVERRESTRICTION"
    elif lhs > rhs:
        classification = "ORIGINAL_DOMINANT_ORDER_LIMITING_OR_MIXED"
    else:
        classification = "DOMINANT_ORDER_NOT_LIMITING"
    write("final_blocker_classification.json", {
        "status": classification,
        "bit_id": 56,
        "dictionary_only": dictionary["optimizer_status"],
        "dictionary_only_maximum_margin": dictionary["maximum_margin"],
        "RMS_only_maximum_margin": rms["maximum_margin_estimate"],
        "minimum_required_RMS": "NOT_APPLICABLE_RMS_ONLY_FEASIBLE",
        "current_RMS_budget": rms["current_RMS_budget"],
        "original_dominant_order": record,
        "canonical_240_bit_solve": False,
        "full_rp2_da": False,
        "formal_candidate_generated": False,
        "test_access": False,
        "lock_modified": False,
        "scientific_parameters_changed": False,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    })


if __name__ == "__main__":
    main()
