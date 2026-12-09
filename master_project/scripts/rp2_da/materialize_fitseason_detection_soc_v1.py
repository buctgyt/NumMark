#!/usr/bin/env python3
"""Build exact compressed V1 detection cones for the fit-only RP2-A operator.

For each payload bit this streams the projected fit carrier through the V1
pair-centering rule, accumulating the augmented Gram of ``[A_j, r_j]``.  The
saved isometric factors are an exact representation of the construction-level
detection SOC; no sampling or detection-score approximation is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DICT = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary/carrier_fit_embed001.npz"
SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy"
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/detection_soc"
N, M, P, D, BITS, Q, K = 44219, 1253, 624, 480, 240, 23, 301
# The first implementation accumulated only within each coefficient chunk.
# That omits cross-chunk entries of A.T @ A and therefore cannot claim an
# exact compressed SOC representation.  Keep production fail-closed until a
# two-pass/full cross-chunk implementation is reviewed.
PRODUCTION_DISABLED = True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def arr(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis", type=Path, default=BASIS)
    p.add_argument("--support", type=Path, default=SUPPORT)
    p.add_argument("--dictionary", type=Path, default=DICT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--chunk", type=int, default=8)
    args = p.parse_args()
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    support = args.support if args.support.is_absolute() else ROOT / args.support
    dictionary = args.dictionary if args.dictionary.is_absolute() else ROOT / args.dictionary
    source = args.source if args.source.is_absolute() else ROOT / args.source
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "fitseason_detection_soc_manifest.json"
    if PRODUCTION_DISABLED:
        prior_hash = sha256(manifest_path) if manifest_path.is_file() else None
        manifest = {
            "schema_version": "rp2_fitseason_detection_soc_v1",
            "status": "FIT_ONLY_DETECTION_SOC_INVALID",
            "fit_indices": [0, M], "fit_pair_indices": [0, 1248],
            "test_access": False, "eval_source_opened": False,
            "candidate_generated": False, "solver_executed": False,
            "production_disabled": True,
            "invalid_reason": "The previous builder accumulated only within chunks and omitted cross-chunk A.T@A terms; its R_all.npy is not an exact SOC representation.",
            "prior_manifest_sha256": prior_hash,
            "required_fix": "Recompute the complete per-bit augmented Gram including every cross-chunk coefficient pair before enabling production.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(manifest, ensure_ascii=False))
        return 2
    try:
        import torch
        if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for exact detection SOC production")
        if args.chunk < 1 or args.chunk > 32:
            raise ValueError("chunk must be in [1,32]")
        for path in (basis / "fit_only_basis_manifest.json", support / "option_a_temporal_support_manifest.json", dictionary, source):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        bmeta = json.loads((basis / "fit_only_basis_manifest.json").read_text())
        smeta = json.loads((support / "option_a_temporal_support_manifest.json").read_text())
        if bmeta.get("status") != "FIT_ONLY_BASIS_READY" or bmeta.get("test_access") is not False:
            raise ValueError("fit-only basis is not ready")
        if smeta.get("status") != "OPTION_A_TEMPORAL_SUPPORT_READY" or smeta.get("test_access") is not False:
            raise ValueError("fit-only temporal support is not ready")
        x = np.load(source, mmap_mode="r", allow_pickle=False)
        if x.shape != (N, M) or x.dtype != np.float64:
            raise ValueError("fit Original matrix shape/dtype mismatch")
        qs = arr(basis / "Q_s.npy").astype(np.float64, copy=False)
        qt = arr(support / "Q_tau_fit.npy").astype(np.float64, copy=False)
        j = arr(support / "J_fit.npy").astype(np.float64, copy=False)
        if qs.shape != (N, K) or qt.shape != (P, Q) or j.shape != (M, P):
            raise ValueError("fit factor shapes mismatch")
        with np.load(dictionary, allow_pickle=False) as t:
            offsets, indices, signs, coded = t["carrier_offsets"], t["carrier_indices"], t["carrier_signs"], t["coded_signs"]
        sensors = arr(basis / "sensor_indices.npy")
        sensor_mask = np.zeros(N, dtype=bool); sensor_mask[sensors] = True
        device = torch.device(args.device)
        qst, qtt = (torch.as_tensor(v, dtype=torch.float64, device=device) for v in (qs, qt))
        # V1 detection uses the raw paired difference divided by two.  The
        # candidate operator internally stores a normalized J (1/sqrt(2)); its
        # lifted field therefore recovers the same /2 difference at readback.
        pos = np.argmax(j, axis=0); neg = np.argmin(j, axis=0)
        host_pair = (np.asarray(x[:, pos]) - np.asarray(x[:, neg])) / 2.0
        host_flat = host_pair.ravel()
        h_aug = np.zeros((BITS, D + 1, D + 1), dtype=np.float64)
        d_aug = np.zeros((BITS, D + 1), dtype=np.float64)
        row_counts = np.zeros(BITS, dtype=np.int64)
        for bit in range(BITS):
            lo, hi = int(offsets[bit]), int(offsets[bit + 1])
            ix = indices[lo:hi].astype(np.int64, copy=False)
            count = hi - lo
            if count % P:
                raise ValueError("carrier slice is not pair-major")
            row_counts[bit] = count
            r = host_flat[ix].reshape(P, count // P).copy()
            r -= r.mean(axis=1, keepdims=True)
            r *= signs[lo:hi].reshape(P, count // P)
            rv = r.ravel()
            h_aug[bit, D, D] = float(rv @ rv)
            d_aug[bit, D] = float(rv.sum())
        for start in range(0, D, args.chunk):
            stop = min(D, start + args.chunk); width = stop - start
            raw = np.zeros((N * P, width), dtype=np.float64)
            for col in range(start, stop):
                bit = col if col < BITS else col - BITS
                lo, hi = int(offsets[bit]), int(offsets[bit + 1])
                ix = indices[lo:hi].astype(np.int64, copy=False)
                val = signs[lo:hi].astype(np.float64, copy=False) * float(coded[bit])
                if col >= BITS:
                    val *= sensor_mask[ix // P]
                raw[ix, col - start] = val
            raw_t = torch.as_tensor(raw.reshape(N, P, width), dtype=torch.float64, device=device)
            temporal_coeff = torch.einsum("npd,pq->nqd", raw_t, qtt)
            raw_t = raw_t - torch.einsum("nqd,pq->npd", temporal_coeff, qtt)
            flat_t = raw_t.reshape(N, P * width)
            flat_t = flat_t - qst @ (qst.T @ flat_t)
            projected = flat_t.reshape(N, P, width).reshape(N * P, width)
            for bit in range(BITS):
                lo, hi = int(offsets[bit]), int(offsets[bit + 1])
                ix = indices[lo:hi].astype(np.int64, copy=False)
                # The operator stores a normalized pair field.  The V1
                # detector reads the reconstructed weekly field and applies
                # (week_1 - week_2)/2, hence the additional 1/sqrt(2).
                values = (projected[torch.as_tensor(ix, dtype=torch.long, device=device)] / np.sqrt(2.0)).detach().cpu().numpy()
                count = hi - lo; values = values.reshape(P, count // P, width)
                values -= values.mean(axis=1, keepdims=True)
                values *= signs[lo:hi].reshape(P, count // P, 1)
                a = values.reshape(count, width)
                h_aug[bit, start:stop, start:stop] += a.T @ a
                d_aug[bit, start:stop] += a.sum(axis=0)
                # Cross term between the current A columns and the fixed host r.
                r = host_flat[ix].reshape(P, count // P).copy()
                r -= r.mean(axis=1, keepdims=True)
                r *= signs[lo:hi].reshape(P, count // P)
                h_aug[bit, start:stop, D] += a.T @ r.ravel()
                h_aug[bit, D, start:stop] += r.ravel() @ a
            del raw_t, raw, flat_t, projected
            torch.cuda.empty_cache()
            print(f"detection coordinates {stop}/{D}", flush=True)
        factors = np.empty((BITS, D + 1, D + 1), dtype=np.float64)
        betas = np.empty((BITS, D + 1), dtype=np.float64)
        scores = np.empty((BITS, D + 1), dtype=np.float64)
        diagnostics = []
        for bit in range(BITS):
            gram = (h_aug[bit] + h_aug[bit].T) / 2.0
            vals, vecs = np.linalg.eigh(gram)
            scale = max(1.0, float(np.max(np.abs(vals))))
            if vals[0] < -1e-9 * scale:
                raise ValueError(f"bit {bit} augmented Gram is indefinite: {vals[0]}")
            vals = np.maximum(vals, 0.0)
            factor = np.sqrt(vals)[:, None] * vecs.T
            target = np.asarray(d_aug[bit]) * float(coded[bit])
            beta, *_ = np.linalg.lstsq(factor.T, target, rcond=1e-12)
            residual = float(np.linalg.norm(factor.T @ beta - target))
            if residual > 1e-7 * max(1.0, np.linalg.norm(target)):
                raise ValueError(f"bit {bit} compressed margin residual too large: {residual}")
            factors[bit] = factor; betas[bit] = beta; scores[bit] = factor.T @ beta
            diagnostics.append({"bit": bit, "rows": int(row_counts[bit]), "min_eigenvalue": float(vals[0]), "margin_residual": residual})
        np.save(output / "R_all.npy", factors)
        np.save(output / "beta_all.npy", betas)
        np.save(output / "score_affine_all.npy", scores)
        np.save(output / "coded_signs.npy", coded)
        np.save(output / "row_counts.npy", row_counts)
        manifest = {
            "schema_version": "rp2_fitseason_detection_soc_v1", "status": "FIT_ONLY_DETECTION_SOC_READY",
            "fit_indices": [0, M], "fit_pair_indices": [0, 1248], "test_access": False,
            "eval_source_opened": False, "candidate_generated": False, "solver_executed": False,
            "device": args.device, "chunk": args.chunk, "bits": BITS,
            "rows_total": int(row_counts.sum()), "factor_shape": [BITS, D + 1, D + 1],
            "eta": 0.05, "floor_rule": "alpha * 1e-12 * sqrt(n_j)",
            "basis_manifest_sha256": sha256(basis / "fit_only_basis_manifest.json"),
            "support_manifest_sha256": sha256(support / "option_a_temporal_support_manifest.json"),
            "dictionary_sha256": sha256(dictionary), "source_train_sha256": sha256(source),
            "files": {name: {"path": str((output / name).relative_to(ROOT)), "sha256": sha256(output / name), "shape": list(np.load(output / name, allow_pickle=False).shape)}
                      for name in ("R_all.npy", "beta_all.npy", "score_affine_all.npy", "coded_signs.npy", "row_counts.npy")},
            "diagnostics": diagnostics, "next_action": "Pass compressed per-bit factors to the new fitseason solver; no candidate has been generated.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)), "rows_total": int(row_counts.sum())}, ensure_ascii=False)); return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_detection_soc_v1", "status": "BLOCKED_FIT_ONLY_DETECTION_SOC", "fit_indices": [0, M], "test_access": False, "eval_source_opened": False, "candidate_generated": False, "solver_executed": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n"); print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
