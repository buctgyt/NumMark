#!/usr/bin/env python3
"""Stage A: independent embedding, blind detection, null keys, and integrity metrics."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.carrier import read_key
from watermark.data import load_config, load_ocean_mask, ocean_flat_indices, resolve
from watermark.detect import detect_file
from watermark.embed import embed_file
from watermark.metrics import evaluate_integrity
from watermark.sweep import detect_file_with_block_decoding, lambda_label


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def deterministic_wrong_key(index: int) -> bytes:
    return hashlib.sha256(f"OISST-V1-LAMBDA-SWEEP-NULL-KEY-{index:03d}".encode()).digest()


def compact_wrong_detection(args: tuple) -> dict:
    candidate, key_index, ocean_idx, dataset_id, coded_bits, block_weeks, partial_min, sst_name = args
    result = detect_file(
        candidate, deterministic_wrong_key(key_index), ocean_idx, dataset_id,
        coded_bits, block_weeks, partial_min, sst_name,
    )
    return {name: result[name] for name in (
        "crc_pass", "payload_match", "coded_ber", "payload_ber", "confidence_z",
        "confidence", "mean_expected_signed_score", "mean_abs_score",
    )} | {"wrong_key_index": key_index}


def validate_reuse(sweep_cfg: dict) -> dict:
    expected = sweep_cfg["reuse_lambda_1e3"]
    files = {
        "config": Path(sweep_cfg["master_config"]),
        "key": Path(sweep_cfg["master_key"]),
        "watermarked": ROOT / "data/watermarked/oisst_train_watermarked_v1.nc",
        "metrics": ROOT / "results/watermark_v1_metrics.json",
        "detection": ROOT / "results/detection_watermarked.json",
    }
    checks = {name: {"path": str(path), "actual": sha256(path),
                     "expected": expected[f"{name}_sha256"]} for name, path in files.items()}
    for item in checks.values():
        item["match"] = item["actual"] == item["expected"]
    if not all(item["match"] for item in checks.values()):
        raise RuntimeError("lambda=1e-3 reuse checksum validation failed")
    return checks


def summarize_null(results: list[dict]) -> dict:
    z = np.asarray([item["confidence_z"] for item in results], dtype=np.float64)
    coded = np.asarray([item["coded_ber"] for item in results], dtype=np.float64)
    return {
        "wrong_key_count": len(results),
        "crc_pass_count": int(sum(item["crc_pass"] for item in results)),
        "payload_match_count": int(sum(item["payload_match"] for item in results)),
        "crc_false_positive_rate": float(np.mean([item["crc_pass"] for item in results])),
        "z_mean": float(z.mean()), "z_std": float(z.std(ddof=1)),
        "z_min": float(z.min()), "z_median": float(np.median(z)),
        "z_p95": float(np.quantile(z, 0.95)), "z_max": float(z.max()),
        "coded_ber_mean": float(coded.mean()), "coded_ber_std": float(coded.std(ddof=1)),
        "per_key": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/lambda_sweep.yaml"))
    args = parser.parse_args()
    sweep_cfg = yaml.safe_load(Path(args.config).read_text())
    wm_cfg, wm_root = load_config(sweep_cfg["master_config"])
    result_dir = Path(sweep_cfg["results_dir"])
    detail_dir = result_dir / "details"
    output_dir = Path(sweep_cfg["output_dir"])
    for directory in (result_dir, detail_dir, output_dir, Path(sweep_cfg["reports_dir"]), Path(sweep_cfg["figures_dir"])):
        directory.mkdir(parents=True, exist_ok=True)
    reuse_checks = validate_reuse(sweep_cfg)
    write_json(detail_dir / "lambda_1e-3_reuse_checks.json", reuse_checks)

    mask = load_ocean_mask(
        resolve(wm_root, wm_cfg["inputs"]["land_sea_mask"]),
        wm_cfg["inputs"]["mask_variable"], wm_cfg["inputs"]["ocean_mask_value"],
    )
    ocean_idx = ocean_flat_indices(mask)
    key = read_key(sweep_cfg["master_key"])
    original = Path(sweep_cfg["original_train"])
    dataset_id = int(wm_cfg["payload"]["dataset_id_hex"], 16)
    coded_bits = int(wm_cfg["payload"]["coded_bits"])
    block_weeks = int(wm_cfg["time"]["block_weeks"])
    partial_min = int(wm_cfg["time"]["partial_block_min_weeks"])
    sst_name = wm_cfg["inputs"]["sst_variable"]

    print("Original + correct key detailed detection", flush=True)
    original_detection = detect_file_with_block_decoding(
        original, key, ocean_idx, dataset_id, coded_bits, block_weeks, partial_min, sst_name
    )
    write_json(detail_dir / "original_correct_key.json", original_detection)

    rows = []
    for lam in [float(value) for value in sweep_cfg["lambdas"]]:
        label = lambda_label(lam)
        candidate = output_dir / f"oisst_train_wm_lambda_{label}.nc"
        print(f"lambda={label}: embedding", flush=True)
        if np.isclose(lam, 1e-3, rtol=0, atol=1e-15):
            source = ROOT / "data/watermarked/oisst_train_watermarked_v1.nc"
            if not candidate.exists():
                # Keep an independent directory entry and inode. A hard link
                # would make later accidental edits affect the frozen V1 file.
                shutil.copy2(source, candidate)
            if sha256(candidate) != reuse_checks["watermarked"]["actual"]:
                raise RuntimeError("Reused lambda=1e-3 candidate differs from frozen file")
            embedding = json.loads((ROOT / "results/full_embed.json").read_text())
            integrity = json.loads((ROOT / "results/watermark_v1_metrics.json").read_text())
            embedding_reused = True
            integrity_reused = True
        else:
            embedding = embed_file(
                original, candidate, key, ocean_idx, dataset_id, lam,
                float(wm_cfg["strength"]["max_abs_delta"]), block_weeks, partial_min,
                sst_name, int(wm_cfg["processing"]["compression_level"]),
            )
            integrity = evaluate_integrity(original, candidate, ocean_idx, sst_name)
            embedding_reused = False
            integrity_reused = False
        write_json(detail_dir / f"embedding_lambda_{label}.json", embedding)
        write_json(detail_dir / f"integrity_lambda_{label}.json", integrity)

        print(f"lambda={label}: correct-key full and per-block detection", flush=True)
        correct = detect_file_with_block_decoding(
            candidate, key, ocean_idx, dataset_id, coded_bits, block_weeks, partial_min, sst_name
        )
        write_json(detail_dir / f"detection_correct_lambda_{label}.json", correct)

        print(f"lambda={label}: {sweep_cfg['wrong_key_count']} deterministic wrong keys", flush=True)
        worker_args = [
            (str(candidate), index, ocean_idx, dataset_id, coded_bits, block_weeks, partial_min, sst_name)
            for index in range(int(sweep_cfg["wrong_key_count"]))
        ]
        started = time.perf_counter()
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(sweep_cfg["wrong_key_workers"])) as executor:
            wrong_results = list(executor.map(compact_wrong_detection, worker_args))
        null = summarize_null(wrong_results)
        null["elapsed_seconds"] = time.perf_counter() - started
        write_json(detail_dir / f"wrong_key_null_lambda_{label}.json", null)

        blocks = correct["per_block"]
        block_z = np.asarray([item["confidence_z"] for item in blocks])
        block_ber = np.asarray([item["coded_ber"] for item in blocks])
        perturb = integrity["perturbation"]
        weekly = integrity["weekly_global_ocean_mean_difference"]
        pairwise = integrity["pairwise_mean_preservation_error"]
        temporal = integrity["grid_point_temporal_mean_difference"]
        spectrum = integrity["temporal_power_spectrum"]
        rows.append({
            "lambda": lam, "lambda_label": label, "candidate": str(candidate),
            "candidate_sha256": sha256(candidate), "embedding_reused": embedding_reused,
            "integrity_reused": integrity_reused,
            "watermark_rmse": perturb["rmse"], "watermark_mae": perturb["mae"],
            "watermark_max_abs": perturb["max_abs"], "watermark_p99_abs": perturb["p99_abs"],
            "weekly_ocean_mean_rmse": weekly["rmse"], "weekly_ocean_mean_max_abs": weekly["max_abs"],
            "pairwise_mean_rmse": pairwise["rmse"], "pairwise_mean_max_abs": pairwise["max_abs"],
            "temporal_mean_rmse": temporal["rmse"], "temporal_mean_max_abs": temporal["max_abs"],
            "nyquist_relative_change": spectrum["nyquist_watermarked_relative_change"],
            "perturbation_nyquist_neighbor_ratio": spectrum["perturbation_nyquist_to_five_neighbor_median_ratio"],
            "obvious_two_week_artifact": spectrum["obvious_two_week_artifact"],
            "correct_crc_pass": correct["crc_pass"], "correct_payload_match": correct["payload_match"],
            "correct_coded_ber": correct["coded_ber"], "correct_payload_ber": correct["payload_ber"],
            "correct_z": correct["confidence_z"], "correct_confidence": correct["confidence"],
            "block_count": len(blocks),
            "block_crc_pass_rate": float(np.mean([item["crc_pass"] for item in blocks])),
            "block_zero_ber_rate": float(np.mean(block_ber == 0)),
            "block_success_rate": float(np.mean([
                item["crc_pass"] and item["payload_match"] for item in blocks
            ])),
            "block_coded_ber_mean": float(block_ber.mean()),
            "block_z_mean": float(block_z.mean()), "block_z_std": float(block_z.std(ddof=1)),
            "block_z_min": float(block_z.min()), "block_z_max": float(block_z.max()),
            "wrong_key_count": null["wrong_key_count"], "wrong_crc_pass_count": null["crc_pass_count"],
            "wrong_payload_match_count": null["payload_match_count"],
            "wrong_crc_false_positive_rate": null["crc_false_positive_rate"],
            "wrong_z_mean": null["z_mean"], "wrong_z_std": null["z_std"],
            "wrong_z_p95": null["z_p95"], "wrong_z_max": null["z_max"],
            "original_correct_crc_pass": original_detection["crc_pass"],
            "original_correct_coded_ber": original_detection["coded_ber"],
            "original_correct_z": original_detection["confidence_z"],
        })
        print({"lambda": label, "crc": correct["crc_pass"], "ber": correct["coded_ber"],
               "z": correct["confidence_z"], "block_success": rows[-1]["block_success_rate"],
               "wrong_crc": null["crc_pass_count"]}, flush=True)

    csv_path = result_dir / "watermark_screening.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(detail_dir / "stage_a_manifest.json", {
        "lambdas": [row["lambda"] for row in rows], "rows": rows,
        "master_config_sha256": sha256(Path(sweep_cfg["master_config"])),
        "master_key_sha256": sha256(Path(sweep_cfg["master_key"])),
        "original_train_sha256": sha256(original),
        "original_detection": original_detection,
    })
    print(f"Stage A complete: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
