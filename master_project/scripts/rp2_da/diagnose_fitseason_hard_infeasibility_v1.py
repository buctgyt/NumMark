#!/usr/bin/env python3
"""Check a conservative analytic infeasibility bound for RP2-A detection.

The V1 construction map from a physical field to one centered bit vector is a
contraction of the paired Frobenius norm.  Therefore a global physical RMS
cap bounds every bit perturbation norm.  If that bound cannot bridge the
registered host score to the registered SOC margin, no solver or task target
can make the candidate feasible.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DETECTION = ROOT / "results/rp2_independent_confirmation_v2/development/detection_soc"
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/feasibility"
N, M = 44219, 1253
RHO = 0.00105


def sha256(path: Path) -> str:
    h = hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    output = OUT / "fitseason_detection_physical_bound_manifest.json"
    try:
        R = np.load(DETECTION / "R_all.npy", allow_pickle=False)
        score = np.load(DETECTION / "score_affine_all.npy", allow_pickle=False)
        counts = np.load(DETECTION / "row_counts.npy", allow_pickle=False)
        if R.shape != (240, 481, 481) or score.shape != (240, 481) or counts.shape != (240,):
            raise ValueError("compressed detection dimensions are invalid")
        # ||D||_F <= rho sqrt(N M) under the locked normalized energy cap.
        perturbation_norm_bound = RHO * np.sqrt(N * M)
        rows = []
        for bit in range(240):
            host = R[bit, :, 480]
            host_norm = float(np.linalg.norm(host))
            host_signed_sum = float(score[bit, 480])
            n = int(counts[bit]); alpha = 0.05 * np.sqrt(n)
            # The detector map is pair differencing, partition centering and
            # sign multiplication; each is non-expansive in l2.
            upper_score = host_signed_sum + np.sqrt(n) * perturbation_norm_bound
            lower_margin = alpha * max(0.0, host_norm - perturbation_norm_bound)
            impossible = bool(host_norm > perturbation_norm_bound and upper_score < lower_margin)
            rows.append({"bit": bit, "count": n, "host_norm": host_norm,
                         "host_signed_sum": host_signed_sum, "alpha": float(alpha),
                         "upper_score_under_rms_cap": float(upper_score),
                         "lower_required_margin_under_rms_cap": float(lower_margin),
                         "impossible_by_bound": impossible})
        impossible = [r for r in rows if r["impossible_by_bound"]]
        manifest = {
            "schema_version": "rp2_fitseason_hard_infeasibility_v1",
            "status": "RP2_A_HARD_INFEASIBILITY_DETECTED" if impossible else "NO_ANALYTIC_INFEASIBILITY_CERTIFICATE",
            "scope": "fit-only detection SOC and locked physical RMS cap",
            "test_access": False, "eval_source_opened": False, "candidate_generated": False,
            "rho_celsius": RHO, "N": N, "M_fit": M,
            "global_field_frobenius_bound_celsius": float(perturbation_norm_bound),
            "bound": "||delta_bit||_2 <= ||D||_F <= rho*sqrt(N*M); score <= s0+sqrt(n)||delta_bit||; margin >= alpha*(||h0||-||delta_bit||)",
            "infeasible_bits": [r["bit"] for r in impossible],
            "minimum_margin_gap": float(min(r["upper_score_under_rms_cap"] - r["lower_required_margin_under_rms_cap"] for r in rows)),
            "rows": rows,
            "detection_manifest_sha256": sha256(DETECTION / "fitseason_detection_soc_manifest.json"),
            "interpretation": "A positive certificate means the registered detection condition cannot be met under the registered physical RMS budget, independent of downstream objective or solver implementation.",
            "next_action": "Do not relax a gate silently; revise the RP2 design lock (detection normalization/payload or physical budget) before candidate generation.",
        }
        output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "infeasible_bit_count": len(impossible), "minimum_gap": manifest["minimum_margin_gap"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_hard_infeasibility_v1", "status": "BLOCKED_INFEASIBILITY_DIAGNOSIS", "test_access": False, "eval_source_opened": False, "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
