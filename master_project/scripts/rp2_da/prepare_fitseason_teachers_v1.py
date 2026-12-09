#!/usr/bin/env python3
"""Prepare the five fit-only RP2-A LSTM-SDEIM teachers.

The command has a cheap ``--check-only`` mode that validates the source hash,
fit scope, POD triplet and canonical RP1 CPQR map without importing PyTorch.
Training mode is intentionally CUDA-only and writes into a new RP2-A teacher
directory; it never opens the evaluation matrix or a NetCDF/Test source.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.watermark.rp2_da.fitseason_task import (
    ROOT,
    TEACHER_SEEDS,
    prepare_teachers,
)


DEFAULT_BASIS = ROOT / "results/rp2_independent_confirmation_v2/fit_only_basis"
DEFAULT_SOURCE = ROOT / "results/rp1_confirmation_v2/sdeim/original/train_anomalies.npy"
DEFAULT_OUTPUT = ROOT / "results/rp2_independent_confirmation_v2/fit_only_teachers"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", type=Path, default=DEFAULT_BASIS)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, action="append", dest="seeds")
    parser.add_argument("--epochs", type=int, choices=[300], default=300)
    parser.add_argument("--verbose-every", type=int, default=50)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    basis = args.basis if args.basis.is_absolute() else ROOT / args.basis
    source = args.source if args.source.is_absolute() else ROOT / args.source
    output = args.output if args.output.is_absolute() else ROOT / args.output
    seeds = tuple(args.seeds) if args.seeds else TEACHER_SEEDS
    manifest_path = output / ("fit_only_teacher_inputs_validation.json" if args.check_only
                              else "fit_only_teachers_manifest.json")
    output.mkdir(parents=True, exist_ok=True)
    if not args.check_only and manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("status") == "FIT_ONLY_TEACHERS_READY":
            print(json.dumps({"status": "EXISTING_TEACHERS_PRESERVED", "manifest": str(manifest_path)}))
            return 2
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    def save_progress(report):
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        report = prepare_teachers(
            basis, source, output, seeds=seeds, device=args.device,
            check_only=args.check_only, epochs=args.epochs, verbose_every=args.verbose_every,
            progress=save_progress,
        )
        report.update({
            "schema_version": "rp2_fitseason_teachers_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "basis_dir": str(basis.resolve().relative_to(ROOT)),
            "source_path": str(source.resolve().relative_to(ROOT)),
            "output_dir": str(output.resolve().relative_to(ROOT)),
            "test_access": False,
            "eval_source_opened": False,
            "cpu_fallback": False,
        })
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "manifest": str(manifest_path), "seeds": list(seeds)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report = {
            "schema_version": "rp2_fitseason_teachers_v1",
            "status": "BLOCKED_FIT_ONLY_TEACHER_PREPARATION",
            "blocker": f"{type(exc).__name__}: {exc}",
            "fit_indices": [0, 1253], "test_access": False,
            "eval_source_opened": False, "cpu_fallback": False,
            "basis_dir": str(basis.resolve()), "source_path": str(source.resolve()),
        }
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
