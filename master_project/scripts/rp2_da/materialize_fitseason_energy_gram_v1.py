#!/usr/bin/env python3
"""Compute the exact fit-only physical energy Gram for RP2-A.

The carrier table is expanded in coefficient chunks, projected by the locked
spatial and seasonal factors, and reduced with the identity
``B.T P_s P_tau B = B.TB - C.TC - S.TS + R.TR``.  Only fit factors and the
private fit carrier table are read.  The evaluation SST matrix is never opened.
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
OUT = ROOT / "results/rp2_independent_confirmation_v2/development/energy_gram"
N, P, D, Q, K = 44219, 624, 480, 23, 301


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
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--chunk", type=int, default=8)
    args = p.parse_args()
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    support = args.support if args.support.is_absolute() else ROOT / args.support
    dictionary = args.dictionary if args.dictionary.is_absolute() else ROOT / args.dictionary
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "fitseason_energy_gram_manifest.json"
    try:
        import torch
        if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for exact energy Gram production")
        if args.chunk < 1 or args.chunk > 32:
            raise ValueError("chunk must be in [1,32]")
        for path in (basis / "fit_only_basis_manifest.json", support / "option_a_temporal_support_manifest.json", dictionary):
            if not path.is_file() or path.is_symlink():
                raise FileNotFoundError(path)
        bmeta = json.loads((basis / "fit_only_basis_manifest.json").read_text())
        smeta = json.loads((support / "option_a_temporal_support_manifest.json").read_text())
        if bmeta.get("status") != "FIT_ONLY_BASIS_READY" or bmeta.get("test_access") is not False:
            raise ValueError("fit-only basis is not ready")
        if smeta.get("status") != "OPTION_A_TEMPORAL_SUPPORT_READY" or smeta.get("test_access") is not False:
            raise ValueError("fit-only temporal support is not ready")
        qs = arr(basis / "Q_s.npy").astype(np.float64, copy=False)
        qt = arr(support / "Q_tau_fit.npy").astype(np.float64, copy=False)
        if qs.shape != (N, K) or qt.shape != (P, Q):
            raise ValueError(f"factor shape mismatch: Q_s={qs.shape}, Q_tau={qt.shape}")
        with np.load(dictionary, allow_pickle=False) as t:
            offsets, indices, signs, coded = (t["carrier_offsets"], t["carrier_indices"], t["carrier_signs"], t["coded_signs"])
        if indices.shape != (N * P,) or offsets.shape != (241,) or signs.shape != indices.shape:
            raise ValueError("fit carrier table dimensions are invalid")
        sensors = arr(basis / "sensor_indices.npy")
        sensor_mask = np.zeros(N, dtype=bool); sensor_mask[sensors] = True
        device = torch.device(args.device)
        qst = torch.as_tensor(qs, dtype=torch.float64, device=device)
        qtt = torch.as_tensor(qt, dtype=torch.float64, device=device)
        # Store low-rank projected coordinates on disk so memory remains below
        # the V100 limit while all coefficient cross-terms are retained.
        cpath = output / "temporal_coordinates.npy"
        spath = output / "spatial_coordinates.npy"
        c = np.lib.format.open_memmap(cpath, mode="w+", dtype=np.float64, shape=(N * Q, D))
        s = np.lib.format.open_memmap(spath, mode="w+", dtype=np.float64, shape=(P * K, D))
        for start in range(0, D, args.chunk):
            stop = min(D, start + args.chunk); width = stop - start
            raw = np.zeros((N * P, width), dtype=np.float64)
            for col in range(start, stop):
                bit = col if col < 240 else col - 240
                lo, hi = int(offsets[bit]), int(offsets[bit + 1])
                ix = indices[lo:hi].astype(np.int64, copy=False)
                val = signs[lo:hi].astype(np.float64, copy=False) * float(coded[bit])
                if col >= 240:
                    val = val * sensor_mask[ix // P]
                raw[ix, col - start] = val
            raw_t = torch.as_tensor(raw.reshape(N, P, width), dtype=torch.float64, device=device)
            # C[n,q,d] = sum_p B[n,p,d] Q_tau[p,q].
            ct = torch.einsum("npd,pq->nqd", raw_t, qtt).detach().cpu().numpy()
            c[:, start:stop] = ct.reshape(N * Q, width)
            # S[p,k,d] = sum_n Q_s[n,k] B[n,p,d].
            st = torch.matmul(qst.T, raw_t.reshape(N, P * width)).reshape(K, P, width).permute(1, 0, 2)
            s[:, start:stop] = st.detach().cpu().numpy().reshape(P * K, width)
            del raw_t, raw, ct, st
            torch.cuda.empty_cache()
            print(f"coordinates {stop}/{D}", flush=True)
        c.flush(); s.flush()
        # Raw carrier Gram: positions are partitioned by bit; the sensor copy
        # overlaps only its corresponding base family at sensor rows.
        g0 = np.zeros((D, D), dtype=np.float64)
        for bit in range(240):
            lo, hi = int(offsets[bit]), int(offsets[bit + 1])
            ix = indices[lo:hi].astype(np.int64, copy=False)
            sensor_count = int(np.count_nonzero(sensor_mask[ix // P]))
            g0[bit, bit] = hi - lo
            g0[240 + bit, 240 + bit] = sensor_count
            g0[bit, 240 + bit] = g0[240 + bit, bit] = sensor_count
        ct = torch.as_tensor(np.asarray(c), dtype=torch.float64, device=device)
        st = torch.as_tensor(np.asarray(s), dtype=torch.float64, device=device)
        gt = (ct.T @ ct).detach().cpu().numpy()
        gs = (st.T @ st).detach().cpu().numpy()
        del ct, st
        # R[q,k,d] = Q_s.T C[:,q,d].
        c_view = torch.as_tensor(np.asarray(c).reshape(N, Q, D), dtype=torch.float64, device=device)
        r = torch.matmul(qst.T, c_view.reshape(N, Q * D)).reshape(K, Q, D).permute(1, 0, 2)
        gr = (r.reshape(Q * K, D).T @ r.reshape(Q * K, D)).detach().cpu().numpy()
        gram = (g0 - gt - gs + gr)
        gram = (gram + gram.T) / 2.0
        if not np.isfinite(gram).all():
            raise ValueError("energy Gram is non-finite")
        mineig = float(np.linalg.eigvalsh(gram)[0])
        scale = max(1.0, float(np.linalg.norm(gram, 2)))
        if mineig < -1e-9 * scale:
            raise ValueError(f"energy Gram is indefinite: min eigenvalue {mineig}")
        gram[abs(gram) < 1e-12 * scale] = 0.0
        gpath = output / "energy_gram.npy"; np.save(gpath, gram)
        manifest = {
            "schema_version": "rp2_fitseason_energy_gram_v1", "status": "FIT_ONLY_ENERGY_GRAM_READY",
            "fit_indices": [0, 1253], "fit_pair_indices": [0, 1248], "test_access": False,
            "eval_source_opened": False, "candidate_generated": False, "solver_executed": False,
            "device": args.device, "chunk": args.chunk, "shape": list(gram.shape), "dtype": str(gram.dtype),
            "minimum_eigenvalue": mineig, "raw_energy_trace": float(np.trace(g0)),
            "basis_manifest_sha256": sha256(basis / "fit_only_basis_manifest.json"),
            "support_manifest_sha256": sha256(support / "option_a_temporal_support_manifest.json"),
            "dictionary_sha256": sha256(dictionary),
            "artifact": {"path": str(gpath.relative_to(ROOT)), "sha256": sha256(gpath)},
            "recipe": "exact B.TB - (B Q_tau).T(B Q_tau) - (Q_s.T B).T(Q_s.T B) + (Q_s.T B Q_tau).T(...)",
            "next_action": "Use this normalized only-after-division Gram in the new solver; do not import legacy full-Train energy matrices.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)), "min_eigenvalue": mineig}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {"schema_version": "rp2_fitseason_energy_gram_v1", "status": "BLOCKED_FIT_ONLY_ENERGY_GRAM",
                  "fit_indices": [0, 1253], "test_access": False, "eval_source_opened": False,
                  "candidate_generated": False, "solver_executed": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False)); return 2


if __name__ == "__main__":
    raise SystemExit(main())
