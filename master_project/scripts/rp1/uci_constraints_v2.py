"""UCI paired constraint adaptation with separately frozen detection calibration.

No model, parameter or method selection uses calibration/validation outcomes.
The v1 experiment and its implementation remain unchanged.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.common import dump, sha256, quality
from watermark.benchmark.constraint_adapter import project_integer_fields
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.detection_protocol import key_trials, freeze_threshold, summarize_validation
from watermark.benchmark.input_checks import check_constraints
from watermark.benchmark.methods import Method
from watermark.benchmark.runner import derive, root_key, detect_case, error_record, save_task
from watermark.benchmark.tasks import Task

OUT = ROOT / "results/rp1_uci_constraints_v2"
CFG = ROOT / "configs/rp1/uci_constraints_v2/protocol.json"
OLD = ROOT / "configs/rp1/uci_oisst_pilot_v1/protocol.json"


def read(path):
    return json.loads(Path(path).read_text())


def subset(data, mask):
    metadata = dict(data.metadata)
    for k in ("row_ids", "labels", "split", "task_numeric", "task_categorical"):
        if k in metadata:
            metadata[k] = metadata[k][mask]
    return replace(data, values=data.values[mask], metadata=metadata)


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    old = read(OLD)
    entry = old["datasets"][0]
    methods = [p for p in entry["methods"] if p["repeat"] == 0 and p["name"] != "HGW"]
    cfg = {"version": 2, "seed": 2026102301, "message_hex": old["message_hex"],
           "dataset": entry, "methods": methods, "variants": ["original", "projected"],
           "max_abs": 1., "calibration_families_per_repeat": 99, "validation_families_per_repeat": 199,
           "confidence": .95, "conditional_false_rate_target": .05,
           "phases": {"development": {"split": "development", "repeats": 1},
                      "calibration": {"split": "calibration", "repeats": 3},
                      "heldout_detection": {"split": "test", "repeats": 3},
                      "training_utility": {"split": "train", "repeats": 3}},
           "adaptation": "Round proposal to integer, then project to intersection of field constraints and original +/- 1. No extra Original at detection. May erase the watermark.",
           "threshold_rule": "Per method/variant max over all calibration null scores and correct-key unmarked controls; nextafter upward. Freeze before heldout/training evaluation.",
           "selection": "No hyperparameter selection. All v1 parameters reused; all paired results retained.",
           "prior_exposure": "Same fixed grouped UCI split as v1; test task scores historically examined. New embedding and wrong keys; not untouched new population data.",
           "not_included": {"HGW": "Existing implementation restricted to SST; retained as incompatible, not an omitted detection failure."},
           "formal_population_fpr_claim": False,
           "interval_reference": "https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm"}
    OUT.mkdir(parents=True, exist_ok=False)
    CFG.parent.mkdir(parents=True, exist_ok=False)
    dump(CFG, cfg)
    sources = [*sorted((ROOT / "src/watermark/benchmark").glob("*.py")), Path(__file__).resolve(),
               ROOT / "tests/test_benchmark_constraints_v2.py"]
    # Bind the legacy implementations used by these four wrappers as well.
    sources += [ROOT / p for p in ("SciWaterBench/owb/methods.py", "SciWaterBench/owb/payload.py",
                                   "SciWaterBench/owb/keys.py", "src/watermark/literature_v9.py",
                                   "scripts/rp1/tabularmark_v3.py")]
    sources = [p for p in sources if p.exists()]
    lock = {"configuration_sha256": sha256(CFG), "source_sha256": sha256(entry["path"]),
            "code": {str(p.relative_to(ROOT)): sha256(p) for p in sources},
            "frozen_before_any_v2_embedding": True, "v1_protocol_sha256": sha256(OLD)}
    dump(OUT / "execution_lock.json", lock)
    print(json.dumps({"prepared": True, "methods": len(methods), "phases": cfg["phases"]}), flush=True)


def locked_config():
    cfg = read(CFG)
    lock = read(OUT / "execution_lock.json")
    assert sha256(CFG) == lock["configuration_sha256"]
    assert sha256(cfg["dataset"]["path"]) == lock["source_sha256"]
    assert all(sha256(ROOT / p) == h for p, h in lock["code"].items()), "Frozen implementation changed"
    return cfg


def method_id(point, variant):
    return point["name"].lower().replace("-", "") + "_" + variant


def case_context(cfg, data, phase, point, repeat):
    mask = data.metadata["split"] == cfg["phases"][phase]["split"]
    selected = subset(data, mask)
    method = Method(point["name"], point["parameters"], selected, len(bytes.fromhex(cfg["message_hex"])))
    label = f"v2/{phase}/{point['name']}/r{repeat}"
    key = derive(root_key(cfg), label + "/embedding")
    return mask, selected, method, label, key


def run_phase(phase):
    cfg = locked_config()
    path = OUT / phase
    path.mkdir(exist_ok=False)
    if phase == "calibration":
        assert (OUT / "development/summary.json").exists()
    validation = phase in ("heldout_detection", "training_utility")
    thresholds = read(OUT / "thresholds.json") if validation else None
    if validation:
        assert sha256(OUT / "thresholds.json") == read(OUT / "threshold_lock.json")["sha256"]
    data = load_dataset(cfg["dataset"])
    assert check_constraints(data.values, data.metadata["column_ids"], cfg["dataset"]["value_constraints"])["valid"]
    task = Task(cfg["dataset"]["task"], data) if phase == "training_utility" else None
    if task:
        dump(path / "baseline.json", {"metrics": task.baseline, "optimizer": task.optimization_log})
    payload, root = bytes.fromhex(cfg["message_hex"]), root_key(cfg)
    records = []
    started = time.monotonic()
    for repeat in range(cfg["phases"][phase]["repeats"]):
        for point in cfg["methods"]:
            mask, selected, method, label, key = case_context(cfg, data, phase, point, repeat)
            proposal, side, embed_info = method.embed(selected.values, key, payload)
            for variant in cfg["variants"]:
                folder = path / f"{method_id(point, variant)}_r{repeat}"
                folder.mkdir()
                record = {"phase": phase, "method": point["name"], "variant": variant, "repeat": repeat,
                          "rows": int(mask.sum()), "folder": str(folder.relative_to(OUT)),
                          "base_implementation": method.capability["identity"],
                          "information_bits": method.information_bits,
                          "detector_original_access": method.capability["original_access"],
                          "key_sha256": __import__("hashlib").sha256(key).hexdigest()}
                try:
                    if variant == "projected":
                        y, projection = project_integer_fields(selected.values, proposal, selected.metadata["column_ids"],
                                                               cfg["dataset"]["value_constraints"], cfg["max_abs"])
                    else:
                        y, projection = proposal, {"identity": "unchanged_base_implementation"}
                    full = data.values.copy()
                    full[mask] = y
                    data.save(full, folder / "candidate.csv")
                    saved = data.read_candidate(folder / "candidate.csv")
                    assert np.array_equal(saved[~mask], data.values[~mask])
                    record.update(projection=projection, embedding=embed_info,
                                  candidate_sha256=sha256(folder / "candidate.csv"),
                                  side_bytes=len(json.dumps(side).encode()),
                                  detector_original_array_bytes=int(selected.values.nbytes) if method.capability["original_access"] else 0,
                                  quality=quality(selected.values, saved[mask]),
                                  input_validity=check_constraints(saved[mask], selected.metadata["column_ids"], cfg["dataset"]["value_constraints"]))
                    record["budget_pass"] = record["quality"]["max_abs"] <= cfg["max_abs"]
                    dump(folder / "side.json", side)
                    positive = detect_case(method, selected.values, saved[mask], side, key, payload)
                    unmarked = detect_case(method, selected.values, selected.values, side, key, payload)
                    record.update(positive=positive, unmarked_control=unmarked)
                    if phase != "development":
                        count = cfg["calibration_families_per_repeat"] if phase == "calibration" else cfg["validation_families_per_repeat"]
                        # Original/projected share keys for paired comparisons.
                        trials = key_trials(method, selected.values, saved[mask], side, payload, root, label + "/null", count)
                        dump(folder / "null_trials.json", trials)
                        if validation:
                            threshold = thresholds[method_id(point, variant)]["threshold"]
                            record["detection"] = summarize_validation(positive, unmarked, trials, threshold,
                                cfg["conditional_false_rate_target"], cfg["confidence"])
                    if task:
                        record["task"] = save_task(task, saved, folder)
                    record["status"] = "evaluated"
                except Exception as exc:
                    record.update(error_record(exc, "paired_evaluation"))
                dump(folder / "record.json", record)
                records.append(record)
                print(json.dumps({k:record[k] for k in ("phase", "method", "variant", "repeat", "status")}), flush=True)
    dump(path / "summary.json", {"records": records, "elapsed_seconds": time.monotonic() - started,
                                 "status_counts": dict(Counter(r["status"] for r in records))})
    if any(r["status"] != "evaluated" for r in records):
        raise RuntimeError("Evaluation errors retained; inspect before proceeding")
    if phase == "calibration":
        thresholds = {}
        for point in cfg["methods"]:
            for variant in cfg["variants"]:
                chosen = [r for r in records if r["method"] == point["name"] and r["variant"] == variant]
                enriched = [dict(r, null_trials=read(OUT / r["folder"] / "null_trials.json")) for r in chosen]
                thresholds[method_id(point, variant)] = {"threshold": freeze_threshold(enriched),
                    "calibration_records": [r["folder"] for r in chosen], "source_split": "calibration",
                    "null_key_families": len(chosen) * cfg["calibration_families_per_repeat"],
                    "rule": cfg["threshold_rule"]}
        dump(OUT / "thresholds.json", thresholds)
        dump(OUT / "threshold_lock.json", {"sha256": sha256(OUT / "thresholds.json"),
            "frozen_before_validation": not (OUT / "heldout_detection").exists() and not (OUT / "training_utility").exists(),
            "calibration_files": {str(p.relative_to(OUT)): sha256(p) for p in sorted(path.rglob("*.json"))}})


def report():
    cfg = locked_config()
    all_records = []
    for phase in cfg["phases"]:
        all_records.extend(read(OUT / phase / "summary.json")["records"])
    flat = []
    for r in all_records:
        d = r.get("detection", {})
        flat.append({"phase": r["phase"], "method": r["method"], "variant": r["variant"], "repeat": r["repeat"],
            "rows": r["rows"], "input_valid": r["input_validity"]["valid"], "violating_values": r["input_validity"]["violating_values"],
            "max_abs": r["quality"]["max_abs"], "rmse": r["quality"]["rmse"], "budget_pass": r["budget_pass"],
            "positive_accepted": d.get("positive_accepted"), "false_families": d.get("false_families"),
            "validation_families": d.get("families"), "conditional_upper95": d.get("conditional_rate_upper"),
            "detection_checks_pass": d.get("detection_checks_pass"),
            "auc_delta": r.get("task", {}).get("delta", {}).get("roc_auc"),
            "macro_f1_delta": r.get("task", {}).get("delta", {}).get("macro_f1"),
            "information_bits": r["information_bits"], "original_access": r["detector_original_access"],
            "original_array_bytes": r["detector_original_array_bytes"], "side_bytes": r["side_bytes"], "folder": r["folder"]})
    write_csv(OUT / "all_configurations.csv", flat)
    lines = ["# UCI检测协议与字段约束适配 v2", "", "## Material Passport", "",
        "academic-research-suite；真实UCI 350同一固定划分上的配对适配实验。配置、源码先锁定，检测阈值在校准记录上冻结；完整复算状态见verification.json。", "",
        "## 协议与适配", "",
        "保留v1原始数据与结果。4项兼容方法各比较原实现和整数约束投影版本，使用相同参数、密钥与记录；HGW当前SST实现仍不支持金额输入，不计为本轮检测失败。开发集仅核查接口，不搜索参数。", "",
        "投影版本将嵌入提案取整，限制在原值±1与字段范围的交集中：已付金额≥0、额度>0，负账单保持允许。它是显式适配变体，可能擦除水印；检测器不获得额外原始数据或位置掩码。两组均在保存回读后评价。", "",
        "校准集2,998条记录，3次嵌入，每次99组错误密钥；每组含同密钥的未标记与标记输入。每方法／变体阈值固定为全部校准负例及正确密钥未标记分数最大值的下一个浮点数。阈值冻结后不按测试结果修改。", "",
        "随后分别在测试集6,005条记录和训练集17,997条记录上做3次新嵌入，每次199组独立错误密钥验证；两组变体共享错误密钥用于配对。训练集成品重新训练固定逻辑回归，用同一原始测试集评价；测试集水印成品仅用于检测迁移验证，不污染训练用途评分。", "",
        "检测检查要求：正确密钥检出、正确密钥未标记不接受，且错误密钥组误接受率的单侧95%上界≤5%。上界采用[精确二项区间](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbino.htm)。5%是本轮工程检查目标，不是正式benchmark统一标准。199组零误接受的上界仍约1.49%，不能声称满足1%。", "",
        "概率区间仅针对固定成品、固定阈值下的独立伪随机错误密钥模型；不表示跨数据总体误报率，也不是所有配置同时满足的置信保证。测试记录在v1中已有用途评价，不能称为从未接触的外部数据。", ""]
    for phase, title in (("heldout_detection", "不同记录上的检测验证"), ("training_utility", "完整训练数据的检测与分类评价")):
        lines += ["## " + title, "", "下表均为3次嵌入；失败数可能重叠。输入合法和预算通过不代表任务可用。", "",
                  "| 方法／版本 | 输入合法 | 预算通过 | 正例检出 | 错误密钥误接受组／199（逐次） | 检测检查通过 | ΔAUC范围 |", "|---|---:|---:|---:|---|---:|---|"]
        for point in cfg["methods"]:
            for variant in cfg["variants"]:
                rows = [r for r in flat if r["phase"] == phase and r["method"] == point["name"] and r["variant"] == variant]
                delta = [r["auc_delta"] for r in rows if r["auc_delta"] is not None]
                span = f"{min(delta):.6g}…{max(delta):.6g}" if delta else "—"
                lines.append(f"| {point['name']}／{variant} | {sum(r['input_valid'] for r in rows)}/3 | {sum(r['budget_pass'] for r in rows)}/3 | {sum(r['positive_accepted'] for r in rows)}/3 | {[r['false_families'] for r in rows]} | {sum(r['detection_checks_pass'] for r in rows)}/3 | {span} |")
        lines.append("")
    lines += ["## 扩展方式与结论边界", "",
        "后续按数据结构批量扩展。每个数据集仍需登记来源、字段语义、精度、划分与任务基线；同类整数表格可复用本轮投影和检测接口，不能自动沿用金额字段规则或检测阈值。连续量、时间序列、网格需要对应适配与任务模块。方法不需要在所有数据上成功，失败须分清检测、约束、预算及实现边界。", "",
        "本轮不选择最优模型、不更新水印核心算法、不新增数据集，不声明通用科学可用性。适配后检测失败保留，不反复调整测试参数使其通过。", "",
        "- [冻结配置](../../configs/rp1/uci_constraints_v2/protocol.json)、[源码锁定](execution_lock.json)",
        "- [冻结阈值](thresholds.json)、[阈值锁定](threshold_lock.json)",
        "- [全配置主表](all_configurations.csv)、[复算](verification.json)",
        "- [v1报告](../../reports/rp1_uci_oisst_pilot_v1/pilot_report.md)", ""]
    (OUT / "report.md").write_text("\n".join(lines))
    dump(OUT / "manifest.json", {str(p.relative_to(OUT)): sha256(p) for p in sorted(OUT.rglob("*"))
                                if p.is_file() and p.name not in ("manifest.json", "verification.json")})
    print(json.dumps({"configurations": len(flat), "report": str(OUT / "report.md")}), flush=True)


def verify(full):
    cfg = locked_config()
    assert all(sha256(OUT / p) == h for p, h in read(OUT / "manifest.json").items())
    lock = read(OUT / "threshold_lock.json")
    assert sha256(OUT / "thresholds.json") == lock["sha256"] and lock["frozen_before_validation"]
    assert all(sha256(OUT / p) == h for p, h in lock["calibration_files"].items())
    thresholds = read(OUT / "thresholds.json")
    for entry in thresholds.values():
        cal = [dict(read(OUT / p / "record.json"), null_trials=read(OUT / p / "null_trials.json")) for p in entry["calibration_records"]]
        assert freeze_threshold(cal) == entry["threshold"]
    data = load_dataset(cfg["dataset"])
    payload, root = bytes.fromhex(cfg["message_hex"]), root_key(cfg)
    task = Task(cfg["dataset"]["task"], data)
    checked = 0
    for phase in cfg["phases"]:
        for r in read(OUT / phase / "summary.json")["records"]:
            point = next(p for p in cfg["methods"] if p["name"] == r["method"])
            mask, selected, method, label, key = case_context(cfg, data, phase, point, r["repeat"])
            folder = OUT / r["folder"]
            saved = data.read_candidate(folder / "candidate.csv")
            assert np.array_equal(saved[~mask], data.values[~mask])
            proposal, side, _ = method.embed(selected.values, key, payload)
            if r["variant"] == "projected":
                proposal, diag = project_integer_fields(selected.values, proposal, selected.metadata["column_ids"], cfg["dataset"]["value_constraints"], cfg["max_abs"])
                assert diag == r["projection"]
            assert np.array_equal(np.rint(proposal), saved[mask])
            assert quality(selected.values, saved[mask]) == r["quality"]
            assert check_constraints(saved[mask], selected.metadata["column_ids"], cfg["dataset"]["value_constraints"]) == r["input_validity"]
            assert detect_case(method, selected.values, saved[mask], side, key, payload) == r["positive"]
            assert detect_case(method, selected.values, selected.values, side, key, payload) == r["unmarked_control"]
            if phase != "development":
                trials = read(folder / "null_trials.json")
                if full:
                    n = cfg["calibration_families_per_repeat"] if phase == "calibration" else cfg["validation_families_per_repeat"]
                    assert key_trials(method, selected.values, saved[mask], side, payload, root, label + "/null", n) == trials
                if "detection" in r:
                    threshold = thresholds[method_id(point, r["variant"])]["threshold"]
                    assert summarize_validation(r["positive"], r["unmarked_control"], trials, threshold,
                        cfg["conditional_false_rate_target"], cfg["confidence"]) == r["detection"]
            if phase == "training_utility":
                metrics, arrays = task.evaluate(saved)
                assert metrics == r["task"]
                with np.load(folder / "task_arrays.npz") as f:
                    assert set(f.files) == set(arrays)
                    assert all(np.array_equal(f[k], arrays[k]) for k in arrays)
            checked += 1
            print(json.dumps({"verified": r["folder"]}), flush=True)
    dump(OUT / "verification.json", {"verified": True, "cases": checked, "full_null_trial_replay": full,
        "embedding_replay": True, "protected_fields_and_unselected_rows": True,
        "task_arrays_recomputed": 24, "thresholds_recomputed_and_locked": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "development", "calibration", "heldout_detection", "training_utility", "report", "verify"])
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.phase == "prepare": prepare()
    elif args.phase == "report": report()
    elif args.phase == "verify": verify(args.full)
    else: run_phase(args.phase)
