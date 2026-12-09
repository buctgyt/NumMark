#!/usr/bin/env python3
"""Materialize the private RP2-A fit/evaluation carrier tables.

This is a dictionary-only preparation step.  It consumes the fit-only spatial
and Option A temporal factors, uses the historical ``embed_001`` key only to
derive the keyed sparse carrier table, and never writes key material, SST
values, a candidate, or solver objects.  The output is explicitly marked as
development-only until the RP2-A solver and independent confirmation are run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.watermark.carrier import read_key
from src.watermark.rp2_da.fitseason_dictionary import build_fitseason_carrier_table

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
DEFAULT_SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DEFAULT_KEY = ROOT / "keys/watermark_v1.key"
DEFAULT_OUTPUT = ROOT / "results/rp2_independent_confirmation_v2/development/dictionary"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array(path: Path, *, shape: tuple[int, ...] | None = None, dtype: str | None = None) -> np.ndarray:
    value = np.load(path, allow_pickle=False)
    if shape is not None and value.shape != shape:
        raise ValueError(f"{path.name} has shape {value.shape}, expected {shape}")
    if dtype is not None and str(value.dtype) != dtype:
        raise TypeError(f"{path.name} has dtype {value.dtype}, expected {dtype}")
    return value


def _write_table(path: Path, table: tuple[np.ndarray, ...]) -> dict:
    names = ("carrier_offsets", "carrier_indices", "carrier_signs", "coded_signs")
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        **{name: np.asarray(value) for name, value in zip(names, table)},
    )
    temporary.replace(path)
    with np.load(path, allow_pickle=False) as loaded:
        files = {name: {"shape": list(loaded[name].shape), "dtype": str(loaded[name].dtype)} for name in names}
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "files": files}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    support = args.support if args.support.is_absolute() else ROOT / args.support
    key_path = args.key if args.key.is_absolute() else ROOT / args.key
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "fitseason_dictionary_manifest.json"
    try:
        if key_path.name != "watermark_v1.key":
            raise ValueError("development materialization requires the historical watermark_v1.key handle")
        basis_manifest = basis / "fit_only_basis_manifest.json"
        support_manifest = support / "option_a_temporal_support_manifest.json"
        for path in (basis_manifest, support_manifest, key_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        bmeta = json.loads(basis_manifest.read_text(encoding="utf-8"))
        smeta = json.loads(support_manifest.read_text(encoding="utf-8"))
        if bmeta.get("status") != "FIT_ONLY_BASIS_READY" or bmeta.get("test_access") is not False:
            raise ValueError("fit-only basis is not ready or declares Test access")
        if smeta.get("status") != "OPTION_A_TEMPORAL_SUPPORT_READY" or smeta.get("test_access") is not False:
            raise ValueError("Option A temporal support is not ready or declares Test access")
        q_s = _array(basis / "Q_s.npy", dtype="float64")
        sensors = _array(basis / "sensor_indices.npy", dtype="int64")
        q_tau_fit = _array(support / "Q_tau_fit.npy", dtype="float64")
        q_tau_eval = _array(support / "Q_tau_eval.npy", dtype="float64")
        j_fit = _array(support / "J_fit.npy", dtype="float64")
        j_eval = _array(support / "J_eval.npy", dtype="float64")
        fit_blocks = _array(support / "fit_block_ids.npy", dtype="int64")
        fit_locals = _array(support / "fit_local_ids.npy", dtype="int64")
        eval_blocks = _array(support / "eval_block_ids.npy", dtype="int64")
        eval_locals = _array(support / "eval_local_ids.npy", dtype="int64")
        n_points = int(q_s.shape[0])
        if q_s.ndim != 2 or q_s.shape[1] != 301 or sensors.shape != (100,):
            raise ValueError("RP2-A spatial basis must be (N,301) with 100 sensors")
        if j_fit.shape != (1253, 624) or q_tau_fit.shape[0] != 624:
            raise ValueError("fit temporal support has unexpected dimensions")
        if j_eval.shape != (364, 182) or q_tau_eval.shape[0] != 182:
            raise ValueError("evaluation temporal support has unexpected dimensions")
        if q_tau_fit.shape[1] != q_tau_eval.shape[1] or q_tau_fit.shape[1] > 26:
            raise ValueError("fit/evaluation seasonal ranks must match and be <= 26")
        if fit_blocks.shape != (624,) or eval_blocks.shape != (182,):
            raise ValueError("pair identity arrays have unexpected dimensions")
        if not np.array_equal(np.unique(fit_blocks), np.arange(24)) or not np.array_equal(np.unique(eval_blocks), np.arange(24, 31)):
            raise ValueError("pair block IDs must preserve the locked fit 0..23 and eval 24..30 identities")
        # The key is read only inside this process and is never placed in the
        # returned manifest or output files.
        key = read_key(str(key_path))
        fit_table = build_fitseason_carrier_table(key, fit_blocks, fit_locals, n_points=n_points)
        eval_table = build_fitseason_carrier_table(key, eval_blocks, eval_locals, n_points=n_points)
        fit_path = output / "carrier_fit_embed001.npz"
        eval_path = output / "carrier_eval_embed001.npz"
        files = {
            "fit": _write_table(fit_path, fit_table),
            "eval": _write_table(eval_path, eval_table),
        }
        manifest = {
            "schema_version": "rp2_fitseason_dictionary_v1",
            "status": "FITSEASON_PRIVATE_DICTIONARY_READY_DEVELOPMENT_ONLY",
            "method": "RP2-DA-OISST-FITSEASON-ROBUST-v1.82",
            "key_id": "embed_001",
            "key_material_written": False,
            "fit_only": True,
            "test_access": False,
            "candidate_generated": False,
            "solver_imported": False,
            "solver_executed": False,
            "dimensions": {"N": n_points, "M_fit": 1253, "M_eval": 364, "P_fit": 624, "P_eval": 182, "q": int(q_tau_fit.shape[1]), "k_plus_a": int(q_s.shape[1]), "r": int(sensors.size)},
            "factors": {
                "basis_manifest": {"path": str(basis_manifest.relative_to(ROOT)), "sha256": sha256(basis_manifest)},
                "support_manifest": {"path": str(support_manifest.relative_to(ROOT)), "sha256": sha256(support_manifest)},
            },
            "private_tables": files,
            "next_action": "Use only in the new RP2-A solver after the implementation lock; do not treat this development table as an independent result.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path.relative_to(ROOT)), "q": manifest["dimensions"]["q"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        manifest = {
            "schema_version": "rp2_fitseason_dictionary_v1",
            "status": "BLOCKED_FITSEASON_PRIVATE_DICTIONARY",
            "test_access": False,
            "candidate_generated": False,
            "solver_imported": False,
            "solver_executed": False,
            "blocker": f"{type(exc).__name__}: {exc}",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
