"""Audit official UCI 350 data, freeze grouped splits and prepare a real-data pilot."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.common import dump, sha256
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.input_checks import check_constraints
from watermark.benchmark.tasks import Task, binary_metrics

RAW = ROOT / "data/raw/uci_credit_default_350"
PREPARED = ROOT / "data/processed/benchmark/D01_credit_default.csv"
OUT = ROOT / "reports/rp1_uci_oisst_pilot_v1"
CFG = ROOT / "configs/rp1/uci_oisst_pilot_v1"
SEED = 20261022
MONEY = ["LIMIT_BAL", *[f"BILL_AMT{i}" for i in range(1, 7)], *[f"PAY_AMT{i}" for i in range(1, 7)]]
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", *[f"PAY_{i}" for i in range(2, 7)]]


def grouped_split(features, labels, seed):
    """All identical predictors share a split, including conflicting targets."""
    groups = {}
    for i, row in enumerate(features):
        signature = hashlib.sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest()
        groups.setdefault(signature, []).append(i)
    strata = {"0": [], "1": [], "mixed": []}
    for signature, indices in groups.items():
        observed = np.unique(labels[indices])
        strata[str(int(observed[0])) if len(observed) == 1 else "mixed"].append(signature)
    assignment = {}
    for name, signatures in strata.items():
        signatures = sorted(signatures, key=lambda s: hashlib.sha256(f"{seed}/{name}/{s}".encode()).digest())
        a, b, c = [int(len(signatures) * v) for v in (.6, .7, .8)]
        for label, subset in zip(("train", "development", "calibration", "test"),
                                 (signatures[:a], signatures[a:b], signatures[b:c], signatures[c:])):
            assignment.update({s: label for s in subset})
    split = np.empty(len(features), dtype="U12")
    group_ids = np.empty(len(features), dtype="U64")
    for signature, indices in groups.items():
        split[indices], group_ids[indices] = assignment[signature], signature
    return split, group_ids, groups


def prepare():
    OUT.mkdir(parents=True, exist_ok=False)
    CFG.mkdir(parents=True, exist_ok=False)
    PREPARED.parent.mkdir(parents=True, exist_ok=True)
    if PREPARED.exists():
        raise FileExistsError(PREPARED)
    metadata = json.loads((RAW / "metadata.json").read_text())["data"]
    raw = pd.read_csv(RAW / "data.csv")
    expected = ["ID", *[f"X{i}" for i in range(1, 24)], "Y"]
    if raw.columns.tolist() != expected or raw.shape != (30000, 25):
        raise ValueError("Official source schema/size differs from registered UCI 350 version")
    if raw.isna().any().any() or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Missing/nonfinite raw values require a separate preprocessing decision")
    if not np.equal(raw.to_numpy(), np.rint(raw.to_numpy())).all() or not raw.ID.is_unique:
        raise ValueError("Integer precision or ID uniqueness check failed")
    if set(raw.Y.unique()) != {0, 1}:
        raise ValueError("Unexpected classification target")
    mapping = {v["name"]: v["description"] for v in metadata["variables"] if v["role"] == "Feature"}
    mapping["Y"] = "default.payment.next.month"
    data = raw.rename(columns=mapping)
    features = raw[[f"X{i}" for i in range(1, 24)]].to_numpy(dtype=np.int64)
    split, group_ids, groups = grouped_split(features, raw.Y.to_numpy(), SEED)
    data["benchmark_split"], data["benchmark_group"] = split, group_ids
    data.to_csv(PREPARED, index=False)
    with (OUT / "split_manifest.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "group_sha256", "split", "target"])
        writer.writerows(zip(raw.ID, group_ids, split, raw.Y))
    rules = {"LIMIT_BAL": {"min": 0, "strict_min": True, "integer": True},
             **{f"PAY_AMT{i}": {"min": 0, "integer": True} for i in range(1, 7)},
             **{f"BILL_AMT{i}": {"integer": True} for i in range(1, 7)}}
    source_record = {"source": metadata["repository_url"], "download_url": metadata["data_url"],
                     "retrieved_date_Asia_Shanghai": "2026-10-22", "doi": metadata["dataset_doi"],
                     "citation": "Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. DOI:10.24432/C55S3H",
                     "license": "CC BY 4.0", "license_source": metadata["repository_url"],
                     "raw_sha256": sha256(RAW / "data.csv"), "metadata_sha256": sha256(RAW / "metadata.json"),
                     "prepared_sha256": sha256(PREPARED), "mapping": mapping,
                     "changes": "Rename official X1..X23/Y headers; preserve every raw value and ID; append group/split only"}
    dump(OUT / "source.json", source_record)
    group_overlap = 0
    for indices in groups.values():
        group_overlap += len(np.unique(split[indices])) != 1
    summaries = {}
    for label in ("train", "development", "calibration", "test"):
        mask = split == label
        summaries[label] = {"rows": int(mask.sum()), "groups": len(np.unique(group_ids[mask])),
                            "class_0": int((raw.Y[mask] == 0).sum()), "class_1": int((raw.Y[mask] == 1).sum()),
                            "positive_rate": float(raw.Y[mask].mean())}
    ranges = {c: {"min": int(data[c].min()), "max": int(data[c].max()), "zero_count": int((data[c] == 0).sum()),
                   "negative_count": int((data[c] < 0).sum()), "observed_quantum": "integer NT dollars"} for c in MONEY}
    audit = {"status": "precheck_passed_with_registered_categories", "source": source_record,
             "rows": len(raw), "predictors": 23, "mutable_numeric_predictors": MONEY,
             "protected_numeric_predictors": ["AGE"], "protected_categorical_predictors": CATEGORICAL,
             "missing_values": 0, "unique_ID": True, "duplicate_predictor_extra_rows": len(raw) - len(groups),
             "duplicate_rows_excluding_ID": int(raw.drop(columns="ID").duplicated().sum()),
             "conflicting_target_groups": sum(len(np.unique(raw.Y.iloc[ix])) > 1 for ix in groups.values()),
             "group_split_overlap": int(group_overlap), "splits": summaries,
             "split_rule": "seeded hash ordering within pure-negative/pure-positive/mixed groups; approximate 60/10/10/20 by group count",
             "split_seed": SEED, "field_ranges": ranges,
             "categorical_values": {c: sorted(data[c].unique().tolist()) for c in CATEGORICAL},
             "unlisted_code_policy": "Preserve education 0/5/6, marriage 0 and repayment -2/0 as distinct categories; no guessed recoding",
             "negative_bill_policy": "Preserve observed negative statements; do not interpret them as missing",
             "input_constraints": rules, "train_test_entity_caveat": "ID unique; cannot establish whether different IDs represent related family accounts",
             "baseline_selection": "fixed L2=1 logistic regression, all 23 predictors; no test-driven model or parameter selection"}
    dump(OUT / "data_precheck.json", audit)
    (RAW / "README.md").write_text("# UCI 350 原始数据\n\nYeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. DOI:10.24432/C55S3H.\n\n官方入口：https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients\n\n官方CSV：https://archive.ics.uci.edu/static/public/350/data.csv\n\n许可证：CC BY 4.0（按UCI数据集页面）；下载日期：2026-10-22（Asia/Shanghai）。CSV及API元数据原始字节保留；映射和划分见 reports/rp1_uci_oisst_pilot_v1/source.json。\n")
    uci = {"id": "D01", "kind": "csv", "path": str(PREPARED.relative_to(ROOT)), "domain": "general",
           "axes": ["record", "attribute"], "source_role": "real_UCI_350_all_30000_rows_group_split",
           "columns": MONEY, "id_column": "ID", "label_column": "default.payment.next.month",
           "split_column": "benchmark_split", "protected_columns": [*CATEGORICAL, "AGE", "benchmark_group"],
           "task_context": {"numeric": ["AGE"], "categorical": CATEGORICAL},
           "value_constraints": rules, "encoding": {"dtype": "int64", "scale": 1},
           "task": {"kind": "binary_classification", "scenario": "T", "l2": 1., "optimizer_maxiter": 3000},
           "provenance_paths": [str((RAW / "data.csv").relative_to(ROOT)), str((RAW / "metadata.json").relative_to(ROOT)),
                                str((OUT / "source.json").relative_to(ROOT)), str((OUT / "data_precheck.json").relative_to(ROOT)),
                                str((OUT / "split_manifest.csv").relative_to(ROOT)), str(Path(__file__).resolve().relative_to(ROOT))],
           "methods": []}
    daily = copy.deepcopy(json.loads((ROOT / "configs/rp1/benchmark_stage3_v1/engineering_smoke.json").read_text())["datasets"][1])
    daily["id"] = "D04"
    daily["source_role"] = "real_OISST_reused_32cell_2014_block_not_new_independent_data"
    daily["value_constraints"] = {"*": {"min": -5., "max": 40.}}
    # Register parameters before any marked real-data evaluation. They are
    # illustrative original-unit configurations, not selected winners.
    candidates = [
        {"id": "ak", "name": "AK", "parameters": {"gamma": 1, "xi": 1, "quantum": 1.}},
        {"id": "qim", "name": "QIM", "parameters": {"strength": 1.}},
        {"id": "tabularmark", "name": "TabularMark", "parameters": {"p": 1., "nw": 1024, "k": 20}},
        {"id": "tabdrw", "name": "TAB-DRW", "parameters": {"fraction": .1, "attenuation": .1}},
        {"id": "hgw", "name": "HGW", "parameters": {"quantum": 1., "profile": "B"}},
    ]
    old_daily = daily["methods"]
    daily["methods"] = []
    for repeat in range(3):
        for p in candidates:
            uci["methods"].append(dict(copy.deepcopy(p), id=f"{p['id']}_r{repeat}", repeat=repeat,
                                       budget={"max_abs": 1.}))
        for p in old_daily:
            daily["methods"].append(dict(copy.deepcopy(p), id=f"{p['id']}_r{repeat}", repeat=repeat,
                                         budget={"max_abs": .03}))
    config = {"schema_version": 1, "protocol_mode": "engineering", "campaign_kind": "first_real_data_pilot",
              "seed": SEED, "message_hex": "52503150494c4f54", "null_calibration_families": 8,
              "null_test_families": 16, "matched_noise_control": True,
              "output_dir": "results/rp1_uci_oisst_pilot_v1", "datasets": [uci, daily]}
    dump(CFG / "protocol.json", config)
    write_baselines(config)


def write_baselines(config):
    """Can resume baseline computation after a logged solver-budget fix."""
    if (OUT / "baselines.json").exists():
        raise FileExistsError("Completed baselines must not be overwritten")
    baseline = {}
    for entry in config["datasets"]:
        data_obj = load_dataset(entry)
        task = Task(entry["task"], data_obj)
        validity = check_constraints(data_obj.values, data_obj.metadata["column_ids"], entry["value_constraints"])
        if not validity["valid"]:
            raise ValueError("Original constraints failed")
        result, arrays = task.evaluate(data_obj.values)
        baseline[entry["id"]] = {"task": result, "validity": validity, "source_sha256": data_obj.source_hash}
        if entry["id"] == "D01":
            prevalence = float(task.labels[task.train].mean())
            baseline["D01"].update(feature_count=len(task.feature_names) - 1, feature_names=task.feature_names,
                                    category_vocabulary=task.category_vocabulary,
                                    optimization_log=task.optimization_log,
                                    constant_probability_baseline=binary_metrics(task.labels[task.test], np.full(task.test.sum(), prevalence)),
                                    test_positive_rate=float(task.labels[task.test].mean()))
        with (OUT / (entry["id"] + "_baseline_arrays.npz")).open("xb") as f:
            np.savez_compressed(f, **arrays)
    dump(OUT / "baselines.json", baseline)
    dump(OUT / "protocol_lock.json", {"protocol_path": str((CFG / "protocol.json").relative_to(ROOT)),
         "sha256": sha256(CFG / "protocol.json"), "locked_before_marked_runs": True,
         "parameters_selected_using_test_outcomes": False,
         "note": "Candidate values fixed in preparation script; test baseline reported, no retuning. Detection remains conditional wrong-key diagnostics, not target 1% FPR."})
    print(json.dumps({"prepared": str(PREPARED), "D01_baseline": baseline["D01"]["task"]["original"],
                      "D01_dummy": baseline["D01"]["constant_probability_baseline"], "protocol": str(CFG / "protocol.json")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-baselines", action="store_true")
    args = parser.parse_args()
    if args.resume_baselines:
        write_baselines(json.loads((CFG / "protocol.json").read_text()))
    else:
        prepare()
