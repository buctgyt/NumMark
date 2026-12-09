#!/usr/bin/env python3
"""Frozen-rule TA-QIM comparison on weeks [1253,1617).

Stages write separate results; existing experiment outputs are never replaced.
New-support Gram matrices are geometry only. Fit directions, feature metric,
dither, step, models and thresholds remain unchanged. Failed branches remain
in all descriptive tables and are never retuned.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from datetime import datetime, timezone

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "4"
import numpy as np
import torch

from scripts.rp2_da.generate_verify_task_qim_candidate_v1 import (
    ROOT, BASE, FIT_BASIS, SUPPORT, TASK_BASIS, DATASET_ID, BITS, RHO,
    sha256, dither_for, decode_record,
)
from scripts.rp2_da.prepare_task_qim_downstream_branches_v1 import field_metrics
from scripts.rp2_da.prepare_task_qim_sensor_null_v1 import (
    sensor_null_gram, project_qs_complement_to_sensor_null, sensor_null_adjoint_from_parts,
)
from scripts.rp2_da.task_qim_future_geometry_v1 import exact_dictionary_gram
from scripts.rp2_da.evaluate_task_qim_downstream_v1 import score_coefficients, ci95
from scripts.rp1 import evaluate_independent_sdeim_v1 as downstream
from scripts.rp1 import evaluate_independent_confirmation_v1 as science
from src.watermark.rp2_da.fitseason_dictionary import FitSeasonDictionaryOperator
from src.watermark.rp2_da.task_qim import QIMSpec, qim_embed_coefficients
from src.watermark.payload import encode_payload

START, STOP = 1253, 1617
FIT_COMPARISON = ROOT / "results/rp2_independent_confirmation_v2/downstream/task_qim_comparison"
OUT = ROOT / "results/rp2_independent_confirmation_v2/future_task_qim_comparison_v1"
ARRAYS = downstream.BASE / "original"
FORMAL = BASE / "task_qim_formal_candidate/ta_qim_formal_candidate_manifest.json"
REGISTRY = ROOT / "configs/rp1/rp1_confirmation_registry_v2.json"
ORDER = ("original", "ta_qim", "AK", "HGW", "task_off", "sensor_null", "random_direction")
LABELS = {"original": "Original", "ta_qim": "TA-QIM", "AK": "AK", "HGW": "HGW",
          "task_off": "Task-off", "sensor_null": "Sensor-null", "random_direction": "随机方向"}


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def require_new(path):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")


def checked(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"Frozen file changed: {path}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def policy(output):
    """Commit transfer and scoring rules before reading new host values."""
    require_new(output / "protocol.json")
    formal = read(FORMAL)
    controls = read(FIT_COMPARISON / "branch_manifest.json")
    sf = read(FIT_COMPARISON / "sensor_null_manifest.json")
    norms = BASE / "energy_gram/energy_gram_normalized.npy"
    paths = {
        "ta_qim_W": (TASK_BASIS / "W_task_qim.npy", formal["inputs"]["basis_sha256"]),
        "task_off_W": (ROOT / controls["branches"]["task_off"]["basis_path"], controls["branches"]["task_off"]["basis_sha256"]),
        "random_direction_W": (ROOT / controls["branches"]["random_direction"]["basis_path"], controls["branches"]["random_direction"]["basis_sha256"]),
        "sensor_null_W": (FIT_COMPARISON / "sensor_null_W.npy", sha256(FIT_COMPARISON / "sensor_null_W.npy")),
        "fit_E_normalized": (norms, formal["inputs"]["normalized_energy_sha256"]),
        "sensor_fit_E_normalized": (FIT_COMPARISON / "sensor_null_energy_normalized.npy", sha256(FIT_COMPARISON / "sensor_null_energy_normalized.npy")),
    }
    for name, (path, digest) in paths.items():
        checked(path, digest)
    if sf["status"] != "FIT_ONLY_SENSOR_NULL_QIM_READY":
        raise ValueError("Fit sensor-null is not ready")
    table_meta = read(BASE / "dictionary/fitseason_dictionary_manifest.json")
    table = ROOT / table_meta["private_tables"]["eval"]["path"]
    if sha256(table) != table_meta["private_tables"]["eval"]["sha256"]:
        raise ValueError("Pre-existing evaluation carrier table changed")
    fixed = read(REGISTRY)
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "fit_indices": [0, START], "eval_indices": [START, STOP], "test_access": False,
        "methods": list(ORDER), "embedding_slots": ["embed_001"], "model_seeds": list(range(10)),
        "step": formal["protocol"]["step"], "eta": formal["protocol"]["eta_qim"],
        "fit_dither_table_sha256": formal["inputs"]["table_sha256"],
        "eval_table": {"path": str(table.relative_to(ROOT)), "sha256": sha256(table)},
        "frozen_files": {k: {"path": str(p.relative_to(ROOT)), "sha256": h} for k, (p, h) in paths.items()},
        "formal_manifest_sha256": sha256(FORMAL), "fit_comparison_manifest_sha256": sha256(FIT_COMPARISON / "branch_manifest.json"),
        "feature_rule": "h_E=(D_E.T D_E)^-1 D_E.T X; u=W_F.T E_F_normalized h_E; delta_h=W_F*(QIM(u)-u). Decode with the same E_F and W_F. Never whiten W on evaluation geometry.",
        "sensor_null_rule": "Same fit W_null and fit feature Gram; D_null,E projects first 240 eval carriers off Q_s and sensors; only host least-squares Gram changes with geometry.",
        "new_support_energy": "Compute actual D_E perturbation RMS/max; fit energy bound is not asserted on evaluation support; no rescaling, retry or tuning.",
        "QIM_detection": "Exact 240 coded bits, ID and CRC; Original and twenty frozen wrong-dither configurations. Finite readback check, not calibrated aggregate-z false-positive evidence.",
        "native_baselines": "Reuse frozen RP1 embed_001 artifacts for these exact seven 52-week blocks; verify hashes against generation and detection records; blind AK and semi-blind HGW remain distinguished.",
        "burn_in": "Unchanged Original weeks [1203,1253) for all branches; watermark deployment begins at 1253.",
        "downstream_rule": "Paired 95% t CI within +/-0.005 AND Original RE seed SD <=0.005; otherwise insufficient unless CI wholly outside tolerance. Report output drift separately; no promotion of a secondary metric.",
        "science_thresholds": fixed["tasks"], "science_registry_sha256": sha256(REGISTRY),
        "event_reference": "Frozen retrospective Original-only 1991-2020 reference from RP1, includes evaluation years; not a prospective event forecast. Require positive and negative weeks and complete seasons.",
        "independence_scope": "Time-disjoint from model and TA direction fitting. The 2014-2020 interval was previously used by RP1; not a globally untouched research holdout.",
        "failure_policy": "Keep all requested rows, including physical/detection failures; no parameter retries. Missing evidence stays insufficient.",
        "script_sha256": sha256(Path(__file__)),
    }
    save(output / "protocol.json", record)
    return record


def eval_operator(protocol):
    meta = read(FIT_BASIS / "fit_only_basis_manifest.json")
    qs = checked(FIT_BASIS / "Q_s.npy", meta["files"]["Q_s.npy"]["sha256"])
    sensors = checked(FIT_BASIS / "sensor_indices.npy", meta["files"]["sensor_indices.npy"]["sha256"])
    support = read(SUPPORT / "option_a_temporal_support_manifest.json")
    qt = checked(SUPPORT / "Q_tau_eval.npy", support["files"]["Q_tau_eval.npy"]["sha256"])
    j = checked(SUPPORT / "J_eval.npy", support["files"]["J_eval.npy"]["sha256"])
    with np.load(ROOT / protocol["eval_table"]["path"], allow_pickle=False) as t:
        return FitSeasonDictionaryOperator(qs, qt, j, sensors, t["carrier_offsets"],
                                            t["carrier_indices"], t["carrier_signs"], t["coded_signs"])


def native_baselines(output, mean, ocean):
    detection_root = ROOT / "results/rp1_confirmation_v2/detection"
    integrity = read(detection_root / "artifact_integrity.json")
    records = read(detection_root / "detection_records.json")
    result = {}
    for short, method in (("AK", "AK"), ("HGW", "HGW-OISST-adapted")):
        matrix, provenance = downstream.candidate_matrix(method, "embed_001", ocean, mean)
        for block in provenance:
            for row in block["artifacts"].values():
                if integrity["after"].get(row["path"]) != row["sha256"]:
                    raise ValueError("Native baseline differs from already detected artifact")
        path = output / f"{short}_eval_anomalies.npy"
        np.save(path, matrix, allow_pickle=False)
        cases = {label: [r for r in rows if r["embedding_key_id"] == "embed_001"]
                 for label, rows in records[method].items()}
        rates = {}
        for label, rows in cases.items():
            if len(rows) != 14 or any(r["status"] != "valid" for r in rows):
                raise ValueError("Missing native detection units")
            rates[label] = {"accepted": sum(r["accepted"] for r in rows), "total": len(rows)}
        passes = all(v["accepted"] / v["total"] >= .95 if k == "positive" else v["accepted"] / v["total"] <= .05
                     for k, v in rates.items())
        result[short] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                         "source_artifacts": provenance, "detection": {"source": "reused exact-artifact RP1 detector records, hashes reverified", "rates": rates,
                         "records_path": str((detection_root / "detection_records.json").relative_to(ROOT)),
                         "records_sha256": sha256(detection_root / "detection_records.json"),
                         "mode": "blind" if short == "AK" else "semi-blind",
                         "observed_check_status": "满足" if passes else "不满足",
                         "cases": cases}, "payload_matching": False}
        print(f"native {short}: {rates}", flush=True)
    return result


def prepare(output):
    p = policy(output)
    op = eval_operator(p)
    print("[prepare] exact evaluation dictionary geometry, without SST values", flush=True)
    e = exact_dictionary_gram(op, progress=True)
    if np.linalg.eigvalsh(e)[0] <= 0:
        raise ValueError("Evaluation dictionary is rank deficient")
    rng = np.random.default_rng(20261012)
    geometry_checks = []
    for _ in range(2):
        v = rng.normal(size=480); applied = op.apply(v)
        error = float(np.linalg.norm(op.adjoint(applied) - e @ v) / np.linalg.norm(e @ v))
        if error > 1e-9:
            raise ValueError(f"Evaluation Gram/adjoint mismatch: {error}")
        geometry_checks.append(error)
    np.save(output / "eval_energy_raw.npy", e)
    print("[prepare] evaluation sensor map", flush=True)
    h = op.sensor_matrix()
    k_inverse = np.linalg.inv(np.eye(len(op.sensor_indices)) - op.Q_s[op.sensor_indices] @ op.Q_s[op.sensor_indices].T)
    enull = sensor_null_gram(e[:BITS, :BITS], h[:, :, :BITS], k_inverse)
    if np.linalg.eigvalsh(enull)[0] <= 0:
        raise ValueError("Evaluation sensor-null dictionary is rank deficient")
    np.save(output / "eval_sensor_null_energy_raw.npy", enull)
    frozen = read(downstream.BASE / "manifest.json")
    x = checked(ARRAYS / "eval_anomalies.npy", frozen["artifacts"][str((ARRAYS / "eval_anomalies.npy").relative_to(ROOT))])
    if x.shape != (44219, STOP - START):
        raise ValueError("Wrong evaluation shape")
    host = np.linalg.solve(e, op.adjoint(x))
    _, bits = encode_payload(DATASET_ID)
    spec = QIMSpec(p["step"], dither_for("embed_001", p["step"], p["fit_dither_table_sha256"]), BITS)
    def fit_value(key):
        row = p["frozen_files"][key]
        return checked(ROOT / row["path"], row["sha256"])
    efit = fit_value("fit_E_normalized")
    branches = {"original": {"path": str((ARRAYS / "eval_anomalies.npy").relative_to(ROOT)),
                              "sha256": sha256(ARRAYS / "eval_anomalies.npy"), "detection": {"observed_check_status": "不适用"}}}
    for name in ("ta_qim", "task_off", "sensor_null", "random_direction"):
        print(f"[prepare] embedding {name}, fixed fit W/step/dither", flush=True)
        sensor = name == "sensor_null"
        gram_fit = fit_value("sensor_fit_E_normalized") if sensor else efit
        w = fit_value(name + "_W")
        def adjoint(value):
            raw = op.adjoint(value)
            return sensor_null_adjoint_from_parts(raw[:BITS], value, op.Q_s, op.sensor_indices,
                                                  h[:, :, :BITS], k_inverse) if sensor else raw
        gram = enull if sensor else e
        current_host = np.linalg.solve(gram, adjoint(x)) if sensor else host
        embedded, _, _ = qim_embed_coefficients(current_host, gram_fit, w, bits, spec)
        coeff_delta = embedded - current_host
        delta = op.apply(np.r_[coeff_delta, np.zeros(BITS)] if sensor else coeff_delta)
        cleanup = None
        if sensor:
            delta = project_qs_complement_to_sensor_null(delta, op.Q_s, op.sensor_indices, k_inverse)
            cleanup = float(np.max(np.abs(delta[op.sensor_indices])))
            if cleanup > 1e-12:
                raise ValueError("Analytic sensor-null projection failed")
            delta[op.sensor_indices] = 0
        path = output / f"{name}_eval_anomalies.npy"
        np.save(path, np.asarray(x) + delta, allow_pickle=False)
        reopened = np.load(path, mmap_mode="r", allow_pickle=False)
        coefficients = np.linalg.solve(gram, adjoint(reopened))
        correct = decode_record(coefficients, gram_fit, w, spec, DATASET_ID)
        null = decode_record(current_host, gram_fit, w, spec, DATASET_ID)
        wrong = {f"wrong_{i:03d}": decode_record(coefficients, gram_fit, w,
                 QIMSpec(p["step"], dither_for(f"wrong_{i:03d}", p["step"], p["fit_dither_table_sha256"]), BITS), DATASET_ID)
                 for i in range(1, 21)}
        metrics = field_metrics(reopened, x, op.sensor_indices)
        passed = correct["accepted"] and not null["accepted"] and not any(r["accepted"] for r in wrong.values())
        actual_energy = float(coeff_delta @ gram @ coeff_delta)
        if not np.isclose(np.sum(delta ** 2), actual_energy, rtol=1e-8, atol=1e-12):
            raise ValueError("Actual perturbation energy differs from evaluation geometry")
        branches[name] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
            "shape": list(x.shape), "field_metrics": metrics,
            "physical_status": "满足" if metrics["rms_celsius"] <= .00105 + 1e-12 and metrics["max_abs_delta_celsius"] <= .01 + 1e-12 else "不满足",
            "sensor_numerical_cleanup_max": cleanup,
            "sensor_inputs_exact": bool(np.array_equal(x[op.sensor_indices], reopened[op.sensor_indices])),
            "fit_direction_unchanged": True, "actual_eval_energy": actual_energy,
            "spatial_projection_residual_fro": float(np.linalg.norm(op.Q_s.T @ delta)),
            "detection": {"correct_slot": correct, "original_null": null, "wrong_dither_slots": wrong,
                          "observed_check_status": "满足" if passed else "不满足", "calibrated_false_positive_claim": False}}
        print(f"[prepare] {name}: errors={correct['coded_bit_errors']}/240, RMS={metrics['rms_celsius']:.9g}, max={metrics['max_abs_delta_celsius']:.9g}", flush=True)
    mean = np.load(ARRAYS / "train_mean.npy")
    ocean = np.load(ARRAYS / "ocean_indices.npy")
    branches.update(native_baselines(output, mean, ocean))
    for name in ("AK", "HGW"):
        y = np.load(ROOT / branches[name]["path"], mmap_mode="r")
        branches[name]["field_metrics"] = field_metrics(y, x, op.sensor_indices)
    save(output / "candidate_manifest.json", {"status": "FUTURE_CANDIDATES_COMPLETE", "protocol_sha256": sha256(output / "protocol.json"),
         "eval_indices": [START, STOP], "test_access": False, "branches": branches,
         "geometry_adjoint_checks_relative_error": geometry_checks,
         "eval_energy_sha256": sha256(output / "eval_energy_raw.npy"),
         "script_sha256": sha256(Path(__file__))})


def checked_candidates(output):
    manifest = read(output / "candidate_manifest.json")
    if sha256(output / "protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("Experiment protocol changed")
    candidates = {name: checked(ROOT / row["path"], row["sha256"]) for name, row in manifest["branches"].items()}
    return manifest, candidates


def run_downstream(output):
    require_new(output / "downstream.json")
    manifest, candidates = checked_candidates(output)
    frozen = read(downstream.BASE / "manifest.json")
    tracked = {}
    # Validate used fit arrays/models and held-out arrays against the frozen RP1 preparation.
    needed = ["train_anomalies.npy", "eval_anomalies.npy", "Phi_300.npy", "B_pseudoinverse.npy", "Z.npy", "cpqr_sensor_indices.npy"]
    for name in needed:
        path = ARRAYS / name; rel = str(path.relative_to(ROOT))
        checked(path, frozen["artifacts"][rel]); tracked[rel] = sha256(path)
    for seed in range(10):
        for name in ("trained_lstm.pt", "input_mean.npy", "input_std.npy", "target_mean.npy", "target_std.npy"):
            path = downstream.BASE / f"paired_original/seed_{seed}" / name; rel = str(path.relative_to(ROOT))
            if sha256(path) != frozen["artifacts"][rel]:
                raise ValueError(f"Frozen model file changed: {rel}")
            tracked[rel] = sha256(path)
        state = torch.load(downstream.BASE / f"paired_original/seed_{seed}/trained_lstm.pt", map_location="cpu", weights_only=True)
        if state["fit_time_indices"] != [0, START] or state["seed"] != seed or state["branch"] != "original":
            raise ValueError("Model fitting overlaps evaluation")
    train = np.load(ARRAYS / "train_anomalies.npy", mmap_mode="r")
    phi, bplus, z, sensors = [np.load(ARRAYS / f"{name}.npy") for name in ("Phi_300", "B_pseudoinverse", "Z", "cpqr_sensor_indices")]
    if not np.array_equal(sensors, np.load(FIT_BASIS / "sensor_indices.npy")):
        raise ValueError("Different construction and evaluation sensors")
    models = downstream.load_models(downstream.BASE, train, sensors)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    results = {name: {"seed_rows": []} for name in ORDER}
    original = candidates["original"]
    for seed, model in models.items():
        def coefficients(y):
            inp = np.asarray(y[sensors])
            xi = downstream.denormalize(downstream.predict_with_burn_in(model["model"], model["burn"], downstream.normalize(inp, model["input_stats"])), model["target_stats"])
            return bplus @ inp + z @ xi
        baseline_coeff = coefficients(original)
        om = score_coefficients(phi, baseline_coeff, baseline_coeff, original)
        for name in ORDER:
            cm = score_coefficients(phi, coefficients(candidates[name]), baseline_coeff, original)
            row = {"seed": seed, **cm, **{f"delta_{m}": cm[m] - om[m] for m in ("RE", "RMSE", "MAE")}}
            if name in ("original", "sensor_null") and row["reconstruction_difference_max_abs"] != 0:
                raise ValueError("Original/sensor-null actual output identity failed")
            results[name]["seed_rows"].append(row)
            print(f"[downstream] seed={seed} {name}: dRE={row['delta_RE']:.8g}, output_RMS={cm['reconstruction_difference_RMS']:.8g}", flush=True)
        save(output / f"downstream_seed_{seed}.json", {n: results[n]["seed_rows"][-1] for n in ORDER})
    baseline_sd = float(np.std([r["RE"] for r in results["original"]["seed_rows"]], ddof=1))
    for name, result in results.items():
        rows = result["seed_rows"]
        a = {}
        for metric in ("RE", "RMSE", "MAE", "delta_RE", "delta_RMSE", "delta_MAE", "reconstruction_difference_RMS"):
            vals = [r[metric] for r in rows]
            a[metric + "_mean"] = float(np.mean(vals)); a[metric + "_ci95"] = ci95(vals)
        interval = a["delta_RE_ci95"]
        status = ("证据不足" if baseline_sd > .005 else "满足" if -.005 <= interval[0] and interval[1] <= .005
                  else "不满足" if interval[0] > .005 or interval[1] < -.005 else "证据不足")
        a.update({"status": status, "max_output_difference_all_seeds": max(r["reconstruction_difference_max_abs"] for r in rows),
                  "reference_margin": .005, "original_seed_sd": baseline_sd,
                  "strict_seed_sd_sensitivity_inside": bool(-min(.005, baseline_sd) <= interval[0] and interval[1] <= min(.005, baseline_sd))})
        weekly = np.asarray([r["weekly_RE"] for r in rows]) - np.asarray([r["weekly_RE"] for r in results["original"]["seed_rows"]])
        blocks = weekly.reshape(10, 7, 52).mean(axis=(0, 2))
        a["seven_time_block_mean_delta_RE"] = blocks.tolist(); a["time_block_descriptive_ci95"] = ci95(blocks)
        result["aggregate"] = a
    contrast = {}
    for name in ORDER:
        if name in ("original", "ta_qim"):
            continue
        ta, other = results["ta_qim"]["seed_rows"], results[name]["seed_rows"]
        dr = [abs(a["delta_RE"]) - abs(b["delta_RE"]) for a, b in zip(ta, other)]
        out = [a["reconstruction_difference_RMS"] - b["reconstruction_difference_RMS"] for a, b in zip(ta, other)]
        contrast[name] = {"absolute_RE_drift_difference_mean": float(np.mean(dr)), "absolute_RE_drift_difference_ci95": ci95(dr),
                          "output_RMS_difference_mean": float(np.mean(out)), "output_RMS_difference_ci95": ci95(out)}
    save(output / "downstream.json", {"status": "COMPLETE", "eval_indices": [START, STOP], "new_training": False,
        "time_disjoint_from_fit": True, "original_seed_sd": baseline_sd, "branches": results, "ta_vs_controls": contrast,
        "verified_input_hashes": tracked, "script_sha256": sha256(Path(__file__)),
        "inference_scope": "10 model seeds, one embedding instance and one fixed time interval; seeds are not independent datasets; seven adjacent blocks only descriptive"})


def run_science(output):
    require_new(output / "science.json")
    manifest, candidates = checked_candidates(output)
    registry = read(REGISTRY)
    if sha256(REGISTRY) != read(output / "protocol.json")["science_registry_sha256"]:
        raise ValueError("Science thresholds changed")
    source, lat, lon, dates = science.load_original()
    mask = science.ocean_mask(); ocean = np.load(ARRAYS / "ocean_indices.npy")
    mean = np.load(ARRAYS / "train_mean.npy")
    if not np.array_equal(np.flatnonzero(mask.ravel()), ocean):
        raise ValueError("Science/downstream ocean mapping mismatch")
    expected = source[START:STOP].reshape(STOP - START, -1)[:, ocean].T - mean[:, None]
    if not np.array_equal(expected, candidates["original"]):
        raise ValueError("Source-decoded evaluation field differs from model truth")
    sup = science.sup; sup.START, sup.STOP = START, STOP
    os = sup.regional_mean(source, lat, lon, (-5., 5.), (190., 240.))
    weeks = sup.iso_weeks(dates); clim = sup.weekly_climatology(os, weeks, dates, (1991, 2020))
    oa = sup.anomalies(os, weeks, clim)
    results = {}
    for name in ORDER:
        print(f"[science] {name}", flush=True)
        fields = source[START:STOP].copy()
        if name != "original":
            fields.reshape(STOP - START, -1)[:, ocean] = (candidates[name] + mean[:, None]).T
        fr = [sup.field_metrics(source[a:b], fields[a-START:b-START], lat, mask) for a, b in science.BLOCKS]
        cs = os.copy(); cs[START:STOP] = sup.regional_mean(fields, lat, lon, (-5., 5.), (190., 240.))
        ca = sup.anomalies(cs, weeks, clim)
        t2 = sup.index_metrics(os[START:STOP], cs[START:STOP], oa[START:STOP], ca[START:STOP], weeks[START:STOP])
        t3 = science.episode_details(sup.episode_metrics(oa, ca, dates, weeks), dates[START:STOP])
        t4 = sup.seasonal_metrics(oa[START:STOP], ca[START:STOP], dates[START:STOP])
        if t3["original_positive_support"] != 53 or t3["non_event_weeks_original"] != 311 or t4["complete_season_count"] != 27:
            raise ValueError("Changed event support or seasonal definition")
        tasks = science.classify(fr, t2, t3, t4, registry["tasks"])
        results[name] = {"tasks": tasks, "field_blocks": fr}
    save(output / "science.json", {"status": "COMPLETE", "eval_indices": [START, STOP],
        "eval_dates": [dates[START].isoformat(), dates[STOP-1].isoformat()], "branches": results,
        "Original_event_weeks": 53, "Original_non_event_weeks": 311, "Original_contiguous_events": 1, "complete_seasons": 27,
        "reference_scope": "Frozen RP1 retrospective Original 1991-2020 climatology and seasonal q90; includes eval years, no forecasting claim. First three rolling windows use Original predeployment context.",
        "source_sha256": sha256(ROOT / "data/processed/oisst_train_original.nc"),
        "science_registry_sha256": sha256(REGISTRY), "script_sha256": sha256(Path(__file__)),
        "helper_sha256": {str(Path(m.__file__).relative_to(ROOT)): sha256(Path(m.__file__)) for m in (science, sup)}})


def report(output):
    require_new(output / "summary.json")
    manifest, _ = checked_candidates(output)
    ds, sc = read(output / "downstream.json"), read(output / "science.json")
    rows = []
    for name in ORDER:
        tasks = sc["branches"][name]["tasks"]
        a = ds["branches"][name]["aggregate"]
        det = manifest["branches"][name]["detection"]["observed_check_status"]
        statuses = [t["status"] for t in tasks.values()] + [a["status"]]
        if name != "original":
            statuses += [det]
        scoped = "不满足" if "不满足" in statuses else "证据不足" if "证据不足" in statuses else "满足"
        row = {"method": name, "detection_readback": det,
               **{t: v["status"] for t, v in tasks.items()}, "T5_downstream": a["status"],
               "this_instance_observed_requirements": scoped,
               "RP2_full_research_requirements": "不适用" if name == "original" else "不满足" if scoped == "不满足" else "证据不足",
               "data_area_weighted_RMSE": tasks["T1"]["area_weighted_spatial_rmse_mean"],
               "data_max_abs_change": tasks["T1"]["absolute_error_max"],
               "RE": a["RE_mean"], "delta_RE": a["delta_RE_mean"],
               "output_difference_RMS": a["reconstruction_difference_RMS_mean"],
               "regional_anomaly_MAE": tasks["T2"]["regional_anomaly_mae"],
               "warm_state_disagreement": tasks["T2"]["warm_neutral_cold_state_disagreement"],
               "event_changed_weeks": tasks["T3"]["label_disagreement_count"],
               "seasonal_anomaly_MAE": tasks["T4"]["seasonal_anomaly_mae"]}
        rows.append(row)
    summary = {"status": "FUTURE_364_WEEK_COMPARISON_COMPLETE", "rows": rows,
        "all_required_profiles_evaluated": True, "eval_indices": [START, STOP], "new_training": False,
        "protocol_sha256": sha256(output / "protocol.json"), "candidate_manifest_sha256": sha256(output / "candidate_manifest.json"),
        "downstream_sha256": sha256(output / "downstream.json"), "science_sha256": sha256(output / "science.json"),
        "full_research_unresolved": ["Only embed_001; not the proposed 20 embedding-key panel",
          "QIM observed ID/CRC/bit/null readback checks do not complete aggregate null-calibrated z / independent false-positive target calibration",
          "One contiguous warm event; no population guarantee for unseen event types",
          "Novelty requires separately established primary increment over controls; endpoint preservation alone does not establish innovation"],
        "comparison_limits": ["AK/HGW use their original payloads and seven native 52-week blocks; QIM has one 240-bit message across 364 weeks",
          "Sensor-null uses a different dictionary; not a same-dictionary ablation",
          "Method construction and models were fit before week1253; RP1 had already used this evaluation interval, so not a globally untouched holdout"],
        "rp1_freeze_unchanged": True, "test_access": False}
    save(output / "summary.json", summary)
    with (output / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# RP2 后续 364 周完整比较", "", "已完成冻结规则下的七组评价；最终研究结论与本次有限样本结果分开报告。", "",
        "- 时间：2014-01-05 至 2020-12-20，索引 [1253,1617)。模型、方向及归一化只在此前数据上拟合；十个冻结模型未重新训练。",
        "- QIM 的 W、拟合期特征度量、step 与 dither 保持不变；新 Gram 只用于新载波下的宿主投影及实际能量计算。没有根据评价结果调参、缩放或重试。",
        "- AK/HGW 复用此区间已有正式文件，与其原检测记录逐文件核对 SHA256。本轮不是重新执行它们的检测器。HGW 按原半盲检测解释。",
        "- 科学标准沿用 RP1；暖事件有 53 周、非事件 311 周、1 个连续事件；只评价 27 个连续完整季节。事件参考为固定的回顾性气候平均与阈值，含评价年份，不是预报实验。",
        "", "| 方法 | 检测读回 | 场指标 | 区域周指数 | 暖事件 | 季节均值 | 下游任务 | 本实例已测条件 |",
        "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join([LABELS[r["method"]]] + [str(r[k]) for k in ("detection_readback", "T1", "T2", "T3", "T4", "T5_downstream", "this_instance_observed_requirements")]) + " |")
    lines += ["", "| 方法 | 数据改动：面积加权 RMSE °C | 最大单点改动 °C | 下游 RE | ΔRE | 重构输出变化 RMS °C |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| " + LABELS[r["method"]] + " | " + " | ".join(f"{r[k]:.9g}" for k in ("data_area_weighted_RMSE", "data_max_abs_change", "RE", "delta_RE", "output_difference_RMS")) + " |")
    lines += ["", f"Original RE 的十模型标准差：{ds['original_seed_sd']:.9g}；既定稳定性参考线为 0.005。配对 95% 区间须全部位于 ±0.005 内才能通过本次下游判断。",
              "", "## 结果解释", "", "检测读回列表示这一嵌入实例和已列出的有限对照；不代表完整误报率或抗伪造验证。场指标判断的是研究内 0.00105°C/0.01°C 预算，不是普遍科学安全阈值。", ""]
    contrast = ds["ta_vs_controls"]["task_off"]
    lines.append("TA-QIM−Task-off 的绝对 RE 变化差 95% 区间：" + str(contrast["absolute_RE_drift_difference_ci95"]) + "。负值有利于 TA-QIM；区间跨零则不支持主指标的额外优势。输出 RMS 变化差作为辅助量单独报告，不替换主指标。")
    lines += ["", "## 尚未满足的完整研究要求", ""] + ["- " + x for x in summary["full_research_unresolved"]]
    lines += ["", "## 复现与文件", "", "```bash", ".venv/bin/python -m scripts.rp2_da.confirm_task_qim_future_v1 --stage prepare",
              ".venv/bin/python -m scripts.rp2_da.confirm_task_qim_future_v1 --stage downstream",
              ".venv/bin/python -m scripts.rp2_da.confirm_task_qim_future_v1 --stage science",
              ".venv/bin/python -m scripts.rp2_da.confirm_task_qim_future_v1 --stage report", "```", "",
              "已有文件不会被覆盖。复现请使用新的 --output 目录。", "",
              f"[全部机器可读结果]({output / 'summary.json'}) · [CSV]({output / 'summary.csv'}) · [下游误差、输出变化及区间]({output / 'downstream.json'}) · [科学指标及事件标签]({output / 'science.json'}) · [参数与规则]({output / 'protocol.json'})", ""]
    (output / "report.md").write_text("\n".join(lines))
    print(json.dumps({"status": summary["status"], "results": rows}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--stage", required=True, choices=["prepare", "downstream", "science", "report"])
    args = parser.parse_args(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "downstream": run_downstream, "science": run_science, "report": report}[args.stage](output)


if __name__ == "__main__":
    main()
