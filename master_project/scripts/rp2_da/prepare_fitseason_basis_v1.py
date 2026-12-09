#!/usr/bin/env python3
"""Prepare the fit-only spatial/task objects for RP2-A.

This command is deliberately one step before carrier/solver construction. It
uses only the frozen RP1 Original fit artifacts and the already generated
Option A temporal support. It writes a new RP2 namespace, never opens NetCDF,
never reads ``eval_anomalies.npy`` or Test, and never imports a solver.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original"
DEFAULT_SUPPORT = ROOT / "results/rp2_independent_confirmation_v2/option_a_temporal_support"
DEFAULT_OUTPUT = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
N, M_FIT, K, R = 44219, 1253, 300, 100


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def reject(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlinked dependency is forbidden: {path}")
    lowered = str(path).lower()
    if any(token in lowered for token in ("eval_anomalies", "/test", "validation", "phase7")):
        raise ValueError(f"Evaluation/Test/Phase7 dependency is forbidden: {path}")


def write_array(output: Path, name: str, value: np.ndarray) -> dict:
    path = output / name
    np.save(path, np.asarray(value))
    saved = np.load(path, mmap_mode="r", allow_pickle=False)
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "shape": list(saved.shape), "dtype": str(saved.dtype)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--support", type=Path, default=DEFAULT_SUPPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    support_dir = args.support if args.support.is_absolute() else ROOT / args.support
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "fit_only_basis_manifest.json"
    try:
        source_names = ("train_anomalies.npy", "Phi_300.npy", "singular_values.npy", "lat.npy", "ocean_indices.npy")
        source_paths = {name: source / name for name in source_names}
        for path in source_paths.values():
            reject(path)
            if not path.is_file():
                raise FileNotFoundError(path)
        support_manifest = support_dir / "option_a_temporal_support_manifest.json"
        reject(support_manifest)
        if not support_manifest.is_file():
            raise FileNotFoundError(support_manifest)
        support = json.loads(support_manifest.read_text(encoding="utf-8"))
        if support.get("status") != "OPTION_A_TEMPORAL_SUPPORT_READY" or support.get("test_access") is not False:
            raise ValueError("Option A temporal support is not ready or declares test access")
        q_tau = np.load(support_dir / "Q_tau_fit.npy", allow_pickle=False)
        j_fit = np.load(support_dir / "J_fit.npy", allow_pickle=False)
        if q_tau.shape[0] != 624 or q_tau.shape[1] > 26 or j_fit.shape != (M_FIT, 624):
            raise ValueError(f"unexpected Option A fit support shapes: Q_tau={q_tau.shape}, J={j_fit.shape}")

        x = np.load(source_paths["train_anomalies.npy"], mmap_mode="r", allow_pickle=False)
        u = np.load(source_paths["Phi_300.npy"], mmap_mode="r", allow_pickle=False)
        sigma_all = np.load(source_paths["singular_values.npy"], mmap_mode="r", allow_pickle=False)
        lat = np.load(source_paths["lat.npy"], allow_pickle=False)
        ocean_indices = np.load(source_paths["ocean_indices.npy"], allow_pickle=False).astype(np.int64, copy=False)
        if x.shape != (N, M_FIT) or u.shape != (N, K) or sigma_all.shape[0] < K:
            raise ValueError(f"unexpected fit shapes: X={x.shape}, U={u.shape}, sigma={sigma_all.shape}")
        if x.dtype != np.dtype("float64") or u.dtype != np.dtype("float64"):
            raise TypeError("fit X and U must be float64")
        sigma = np.asarray(sigma_all[:K], dtype=np.float64)
        if not np.isfinite(sigma).all() or np.any(sigma <= 0):
            raise ValueError("fit singular values must be positive and finite")
        if la.norm(np.asarray(u).T @ np.asarray(u) - np.eye(K), ord=2) > 1e-8:
            raise ValueError("fit U300 is not orthonormal")

        # CPQR and all normalizers are fit-only.  Area weighting follows the
        # frozen RP1 ocean row ordering.
        # This is the locked S-DEIM rule: CPQR is performed on the first
        # ``r=100`` POD modes, not on all 300 modes.  The previous prototype
        # used U300.T and would therefore define a different downstream task.
        _, _, pivot = la.qr(np.asarray(u)[:, :R].T, mode="economic", pivoting=True, check_finite=True)
        sensors = np.asarray(pivot[:R], dtype=np.int64)
        b = np.asarray(u)[sensors]
        b_pinv = la.pinv(b)
        z = la.null_space(b)
        if sensors.shape != (R,) or b.shape != (R, K) or z.shape != (K, K - R):
            raise ValueError("CPQR/kernel shapes are inconsistent")
        if la.norm(b @ z, ord=2) > 1e-8 or la.norm(z.T @ z - np.eye(K - R), ord=2) > 1e-8:
            raise ValueError("CPQR/kernel residual exceeds tolerance")
        area = np.cos(np.deg2rad(np.asarray(lat, dtype=np.float64)[ocean_indices // 360]))
        area /= la.norm(area)
        q_s = la.orth(np.column_stack((np.asarray(u), area)))
        if q_s.shape != (N, K + 1):
            raise ValueError(f"fit spatial protection basis has unexpected shape {q_s.shape}")
        coefficients = np.asarray(u).T @ np.asarray(x)
        sensor_obs = np.asarray(x)[sensors]
        kernel_targets = z.T @ coefficients

        def stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
            mean = values.mean(axis=1)
            std = values.std(axis=1, ddof=1)
            replace = (~np.isfinite(std)) | (std <= np.finfo(np.float64).eps)
            std = std.copy()
            std[replace] = 1.0
            return mean, std, int(replace.sum())

        input_mean, input_std, input_replaced = stats(sensor_obs)
        target_mean, target_std, target_replaced = stats(kernel_targets)
        arrays = {
            "U300.npy": np.asarray(u), "Sigma300.npy": sigma, "V_fit.npy": np.asarray(np.load(ROOT / "results/rp2_independent_confirmation_v2/fit_only_pod/V_fit_1253x300.npy", allow_pickle=False)),
            "Q_s.npy": q_s, "sensor_indices.npy": sensors, "B.npy": b, "B_pseudoinverse.npy": b_pinv,
            "Z.npy": z, "train_sensor_observations.npy": sensor_obs, "train_kernel_targets.npy": kernel_targets,
            "input_mean.npy": input_mean, "input_std.npy": input_std, "target_mean.npy": target_mean,
            "target_std.npy": target_std, "area_weights.npy": area,
        }
        files = {name: write_array(output, name, value) for name, value in arrays.items()}
        manifest = {
            "schema_version": "rp2_fitseason_basis_v1",
            "status": "FIT_ONLY_BASIS_READY",
            "fit_indices": [0, M_FIT], "fit_pair_indices": [0, 1248], "test_access": False,
            "dimensions": {"N": N, "M_fit": M_FIT, "P_fit": 624, "k": K, "r": R, "q_tau": int(q_tau.shape[1])},
            "recipe": "reuse frozen RP1 fit-only U300/Sigma and derive official CPQR(U[:, :100].T), Q_s, sensor and kernel normalizers on X_F only",
            "cpqr_rule": "scipy.linalg.qr(U300[:, :r].T, mode='economic', pivoting=True); first r pivots",
            "sign_gauge": "native exact_pod GESDD gauge inherited from RP1 Phi_300; no sign postprocessing",
            "support_manifest": {"path": str(support_manifest.relative_to(ROOT)), "sha256": sha256(support_manifest)},
            "source_files": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for name, path in source_paths.items()},
            "files": files,
            "normalization": {"ddof": 1, "input_std_fallback_count": input_replaced, "target_std_fallback_count": target_replaced},
            "solver_imported": False, "solver_executed": False, "candidate_generated": False,
            "next_action": "Assemble the new dimension-aware fit/eval carrier operators and register a solver contract; do not reuse the old 832-pair dictionary.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": manifest["status"], "output": str(manifest_path), "q_tau_fit": list(q_tau.shape)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        manifest = {"schema_version": "rp2_fitseason_basis_v1", "status": "BLOCKED_FIT_ONLY_BASIS", "fit_indices": [0, M_FIT], "test_access": False, "solver_imported": False, "solver_executed": False, "candidate_generated": False, "blocker": f"{type(exc).__name__}: {exc}"}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
