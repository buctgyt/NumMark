"""Reanalyse saved compatibility, timings and task outputs; no embedding/training.

Run from the repository root with .venv/bin/python. The Hydraulic score
decomposition is exact for the saved linear classifier, not a causal ablation.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.numerical_timeseries_v1 import sequence_features

OUT = ROOT / "reports/rp1_key_findings_analysis_v1"
SOURCES = {}


def track(path):
    path = ROOT / path
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_json(path):
    return json.loads(track(path).read_text())


def read_csv(path):
    with track(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def arrays(path):
    with np.load(track(path), allow_pickle=False) as f:
        return dict(f)


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    master = read_csv("reports/rp1_interface_uses_v1/three_experiments_master.csv")
    audit = {(r["dataset"], r["method"]): r for r in read_csv(
        "reports/rp1_coverage_reaudit_v1/coverage_audit.csv")}
    pending = []
    for r in master:
        if r["group"] != "zero_watermark" and r["status"] == "incompatible":
            a = audit[r["dataset"], r["method"]]
            pending.append({k: r[k] for k in ("dataset", "dataset_name", "method", "status")} |
                           {k: a[k] for k in ("audit_category", "audit_reason", "required_change",
                                             "implementation_sources", "evidence_level")})
    write_csv("compatibility_pending.csv", pending)
    zero = [{k: r[k] for k in ("dataset", "dataset_name", "method", "status",
            "experiment1_detected", "experiment1_evaluated", "negative_false_count",
            "negative_family_count", "other_accepts", "other_tests", "availability_reason",
            "source_records")} for r in master if r["group"] == "zero_watermark"]
    write_csv("zero_compatibility.csv", zero)

    cases = []
    for path in sorted((ROOT / "results/rp1_use_unified_v1/dem_transfer").glob("*/NSHGW/*/record.json")):
        r = read_json(path)
        cases.append(dict(case="NSHGW_DEM", input=r['tile'], repeat=r['repeat'],
            **r['embedding']['diagnostics'], score=r['positive']['score'], erased_bits=r['positive']['erased_bits'],
            threshold=r['detection_validation']['threshold'], positive_accepted=r['detection_validation']['positive_accepted'],
            source_record=str(path.relative_to(ROOT))))
    for did, method in [('D13','Shehab'), ('D21','Shehab'), ('D18','DEM-DCT'), ('D16','ECGMetadata')]:
        row = next(r for r in master if r['dataset']==did and r['method']==method)
        for source in json.loads(row['source_records']):
            r = read_json(source)
            cases.append(dict(case=did+'_'+method, input=did, repeat=r['repeat'],
                information_bits=r['information_bits'],score=r['positive']['score'],
                **r['validation'],source_record=source))
    for path in sorted((ROOT / 'results/rp1_zero_completion_v3/execution/D01/CuiXu2020-adapted/validation').glob('*/record.json')):
        r=read_json(path)
        cases.append(dict(case='CuiXu_Credit', input='D01',repeat=r['repeat'],
            **r['same_data']['diagnostics'],**r['validation'],source_record=str(path.relative_to(ROOT))))
    write_csv('compatibility_failure_cases.csv',cases)

    zero_tests=[]
    for path in sorted((ROOT/'results/rp1_zero_cluster_v1/zero').glob('*/*/record.json')):
        r=read_json(path)
        zero_tests.append({k:r[k] for k in ('method','repeat','dataset','negative_acceptances','numeric_rows','fields','scope')} |
                          dict(source_record=str(path.relative_to(ROOT))))
    write_csv('zero_additional_controls.csv',zero_tests)

    # A complete inventory prevents representative explanations being silently
    # extrapolated to every failed method/dataset pair.
    failure_inventory=[]
    for row in master:
        if (row['group']=='zero_watermark' or row['status'] not in ('complete','evaluated_including_failures')
                or int(row['experiment1_detected'])==int(row['experiment1_evaluated'])):
            continue
        observations=[]
        for source in json.loads(row['source_records']):
            r=read_json(source)
            positive=r.get('positive',{})
            validation=r.get('detection_validation',r.get('validation',{}))
            diag=r.get('diagnostics',{})
            observations.append(dict(source=source,
                positive={k:positive[k] for k in ('score','valid','erased_bits','payload_match') if k in positive},
                validation={k:validation[k] for k in ('threshold','positive_accepted','detection_checks_pass') if k in validation},
                diagnostics={k:diag[k] for k in ('eligible_groups','rejected_groups','selected_values','max_sweeps',
                    'uncovered_bits','covered_bits','valid_count','modified_values','selected_cells') if k in diag}))
        failure_inventory.append({k:row[k] for k in ('dataset','dataset_name','method','experiment1_detected',
            'experiment1_evaluated','information_bits','thresholds','actual_modified_fraction_range')} |
            dict(observations=observations,mechanism_status='Representative mechanisms analysed in section 6; others not causally diagnosed'))
    write_csv('detection_failure_inventory.csv',failure_inventory)

    cost = []
    failed_cost = []
    for path in sorted((ROOT / "results/rp1_cost_scale_v1/execution").glob("*/*/record.json")):
        r = read_json(path)
        if r["status"] != "complete":
            failed_cost.append({k: r.get(k) for k in ("method", "rows", "status", "reason", "failed_stage")})
            continue
        stages = defaultdict(list)
        for t in r["timings"]:
            stages[t["stage"]].append(t["wall_seconds"] * 1000)
        row = {k: r.get(k) for k in ("method", "rows", "kind", "information_bits",
                "modified_cells", "modified_fraction", "side_bytes", "parameters")}
        row["source_record"] = str(path.relative_to(ROOT))
        for stage, ts in stages.items():
            row[stage + "_median_ms"] = statistics.median(ts)
            row[stage + "_min_ms"] = min(ts)
            row[stage + "_max_ms"] = max(ts)
            row[stage + "_repeats"] = len(ts)
        for label, parts in [("embedding_total", ["embedding_initialization", "embedding", "projection"]),
                             ("detection_total", ["receiver_initialization", "detection"])]:
            if all(len(stages[k]) == 3 for k in parts):
                row[label + "_median_ms"] = statistics.median(
                    sum(stages[k][i] for k in parts) for i in range(3))
        diag = r.get("embedding_diagnostics", {})
        row["processing_counts"] = {k: diag[k] for k in ("key_cells", "valid_count", "iterations",
            "selected_rows", "eligible_groups", "rejected_groups", "repeated_bit_slots") if k in diag}
        cost.append(row)
    write_csv("cost_all_scales.csv", cost)
    write_csv("cost_execution_limits.csv", failed_cost)
    growth = []
    for method in sorted({r["method"] for r in cost}):
        points = sorted([r for r in cost if r["method"] == method], key=lambda r: r["rows"])
        a, b = points[0], points[-1]
        ek, dk = ("embedding", "detection") if a["kind"] == "direct" else ("registration", "verification")
        row = dict(method=method, kind=a["kind"], first_rows=a["rows"], last_rows=b["rows"],
                   input_growth=b["rows"] / a["rows"], information_bits=b["information_bits"])
        for label, stage in [("embed_or_register", ek), ("detect_or_verify", dk)]:
            assert all(p[stage + "_repeats"] == 3 for p in points)
            for prefix, r in [("first", a), ("last", b)]:
                row[prefix + "_" + label + "_ms"] = r[stage + "_median_ms"]
            row[label + "_growth"] = b[stage + "_median_ms"] / a[stage + "_median_ms"]
        row["first_processing_counts"] = a["processing_counts"]
        row["last_processing_counts"] = b["processing_counts"]
        row["first_source"] = a["source_record"]
        row["last_source"] = b["source_record"]
        growth.append(row)
    write_csv("cost_growth.csv", growth)

    tasks = []
    for r in master:
        if r["group"] == "zero_watermark" or r["status"] not in ("complete", "evaluated_including_failures"):
            continue
        raw, before, after = (np.array(json.loads(r[k]), dtype=float) for k in
                              ("raw_primary", "represented_primary", "watermarked_primary"))
        assert len(before) == len(after) == len(raw) == 3
        assert np.isfinite(raw).all() and np.isfinite(before).all() and np.isfinite(after).all()
        metric = r["experiment2_primary_metric"]
        row = {k: r[k] for k in ("dataset", "dataset_name", "method", "source_records",
            "experiment1_detected", "legacy_joint_check_passes", "actual_modified_fraction_range")}
        row.update(metric=metric, raw_values=raw.tolist(), represented_values=before.tolist(),
                   watermarked_values=after.tolist(), signed_changes=(after-before).tolist())
        if metric == "macro_f1":
            loss = (before-after)*100
            row.update(unit="F1 percentage points", deterioration_min=float(loss.min()),
                       deterioration_max=float(loss.max()), descriptive_screen=bool(loss.max() >= 1))
        elif metric.startswith("rmse") and np.all(before > 0):
            loss = (after-before)/before*100
            row.update(unit="relative RMSE percent", deterioration_min=float(loss.min()),
                       deterioration_max=float(loss.max()), descriptive_screen=bool(loss.max() >= 1))
        else:
            row.update(unit="native task output; no unified degradation threshold", descriptive_screen="not_applied")
        tasks.append(row)
    write_csv("primary_task_changes.csv", tasks)

    # Decompose Hydraulic classification-score changes using saved candidates.
    base = "results/rp1_scientific_expansion_v3/baselines/D15/validation/controls.npz"
    controls = arrays(base)
    data = arrays("data/derived/numerical_expansion_v1/hydraulic/prepared.npz")
    model = arrays("data/derived/numerical_expansion_v1/hydraulic/model.npz")
    original = controls["represented"]
    targets = data["target"][controls["indices"]]
    features0 = sequence_features(original)
    z0 = (features0-model["mean"])/model["scale"]
    scores0 = np.c_[np.ones(len(z0)), z0] @ model["weights"]
    pred0 = model["classes"][scores0.argmax(1)]
    assert np.array_equal(pred0, controls["represented_prediction"])
    assert np.array_equal(pred0, targets)
    families = ["mean", "std", "minimum", "maximum", "median", "q25", "q75", "rms",
                "mean_abs_time_difference", "std_time_difference", "autocorrelation",
                "spectral_band1", "spectral_band2", "spectral_band3", "spectral_band4", "cross_channel_covariance"]
    family_ids = np.repeat(np.arange(15), 4).tolist() + [15]*6
    family_ids = np.array(family_ids)
    details, contributions, feature_stats, recalls = [], [], [], []
    max_residual = 0.
    for method in ("Ontology-guided", "QIM", "Shehab", "MomentCorr", "AK", "HGW"):
        row = next(r for r in master if r["dataset"] == "D15" and r["method"] == method)
        for source in json.loads(row["source_records"]):
            r = read_json(source)
            folder = Path(source).parent
            saved = arrays(folder / "candidate.npz")
            index_lookup = {int(v): i for i, v in enumerate(controls["indices"])}
            assert all(int(v) in index_lookup for v in saved["indices"])
            positions = np.array([index_lookup[int(v)] for v in saved["indices"]])
            candidate = original.copy()
            candidate[positions] = saved["values"]
            features1 = sequence_features(candidate)
            z1 = (features1-model["mean"])/model["scale"]
            scores1 = np.c_[np.ones(len(z1)), z1] @ model["weights"]
            pred1 = model["classes"][scores1.argmax(1)]
            prediction = arrays(folder / "prediction.npz")["prediction"]
            assert np.array_equal(pred1, prediction)
            assert np.isfinite(candidate).all() and np.isfinite(features1).all() and np.isfinite(scores1).all()
            changed = pred1 != pred0
            true_index = scores0.argmax(1)
            rival = scores1.argmax(1)
            # Difference: (rival score - true score) after minus before.
            coef = model["weights"][1:, rival].T - model["weights"][1:, true_index].T
            parts = (z1-z0)*coef
            ix = np.arange(len(candidate))
            gap0 = scores0[ix, rival]-scores0[ix, true_index]
            gap1 = scores1[ix, rival]-scores1[ix, true_index]
            residual = np.max(abs(parts.sum(1)-(gap1-gap0)))
            max_residual = max(max_residual, float(residual))
            assert np.allclose(parts.sum(1), gap1-gap0, atol=1e-9, rtol=1e-9)
            cm = [[int(np.sum((targets == c) & (pred1 == d))) for d in model["classes"]] for c in model["classes"]]
            f1 = []
            for i, cl in enumerate(model["classes"]):
                tp=cm[i][i]; denom=sum(cm[i])+sum(line[i] for line in cm)
                f1.append(2*tp/denom if denom else 0.)
                recalls.append(dict(method=method, repeat=r["repeat"], class_label=int(cl), n=int(np.sum(targets==cl)),
                                    recall=float(np.mean(pred1[targets==cl]==cl)), changed=int(np.sum(changed & (targets==cl)))))
            macro_f1=float(np.mean(f1))
            assert np.isclose(macro_f1, r["task_metrics"]["macro_f1"])
            diff=candidate-original
            groups=[g for b in r.get("diagnostics",{}).get("blocks",[]) for g in b.get("groups",[]) if isinstance(g,dict)]
            details.append(dict(method=method, repeat=r["repeat"], samples=len(candidate), support_samples=len(positions),
                changed_labels=int(changed.sum()), macro_f1=macro_f1, accuracy=float(np.mean(pred1==targets)),
                confusion_matrix=cm, modified_fraction=float(np.mean(diff!=0)),
                modified_support_fraction=float(np.mean(diff[positions]!=0)),
                nrmse=r.get("watermark_normalized_rmse"), max_abs_value_change=float(abs(diff).max()),
                standardized_feature_change_p95=float(np.quantile(abs(z1-z0),.95)),
                standardized_feature_change_max=float(abs(z1-z0).max()),
                wrong_vs_true_gap_before_median=float(np.median(gap0[changed])) if changed.any() else None,
                wrong_vs_true_gap_after_median=float(np.median(gap1[changed])) if changed.any() else None,
                ontology_target_groups=len(groups) if method=="Ontology-guided" else None,
                ontology_unmet_groups=sum(not g['target_cell_met'] for g in groups) if method=="Ontology-guided" else None,
                finite_input_features_scores=True, source_record=source))
            for fi,family in enumerate(families):
                mask=family_ids==fi
                d=(z1-z0)[:,mask]
                feature_stats.append(dict(method=method, repeat=r['repeat'], family=family,
                    standardized_abs_change_mean=float(np.mean(abs(d))), standardized_abs_change_max=float(abs(d).max()),
                    original_feature_mean=float(features0[:,mask].mean()),watermarked_feature_mean=float(features1[:,mask].mean())))
                if changed.any():
                    v=parts[changed][:,mask].sum(1)
                    contributions.append(dict(method=method, repeat=r['repeat'], family=family,
                        changed_samples=int(changed.sum()), mean_signed_gap_contribution=float(v.mean()),
                        mean_absolute_gap_contribution=float(abs(v).mean())))
    write_csv("hydraulic_task_details.csv", details)
    write_csv("hydraulic_class_recalls.csv", recalls)
    write_csv("hydraulic_score_decomposition.csv", contributions)
    write_csv("hydraulic_feature_changes.csv", feature_stats)
    for source in ['configs/rp1/cost_scale_v1/protocol.json',
                   'src/watermark/benchmark/numerical_timeseries_v1.py',
                   'src/watermark/literature_v9.py','src/watermark/literature_v12.py',
                   'src/watermark/benchmark/coverage4_methods.py',
                   'src/watermark/benchmark/coverage3_methods.py',
                   'src/watermark/benchmark/image_payload_v1.py',
                   'src/watermark/benchmark/image_payload_v3.py',
                   'src/watermark/benchmark/image_payload_v4.py',
                   'src/watermark/benchmark/classic_numeric_v1.py',
                   'src/watermark/benchmark/zero_numeric_v2.py',
                   'src/watermark/benchmark/zero_numeric_v8.py',
                   'scripts/rp1/interface_expansion_v1.py']:
        track(source)
    track(Path(__file__))
    summary=dict(status="existing_results_reanalysed", master_rows=len(master), pending_direct=len(pending),
        pending_categories=dict(Counter(r['audit_category'] for r in pending)),
        direct_combinations_with_positive_failures=len(failure_inventory), zero_rows=len(zero),
        zero_status=dict(Counter(r['status'] for r in zero)), cost_methods=len(growth), cost_complete=len(cost),
        cost_failed=failed_cost, task_combinations=len(tasks), task_metric_counts=dict(Counter(r['metric'] for r in tasks)),
        screened_tasks=[{k:r[k] for k in ('dataset','method','metric','deterioration_max')} for r in tasks if r['descriptive_screen'] is True],
        screening_note="Post hoc descriptive screen: >=1 F1 percentage point or >=1% relative RMSE, not an applicability criterion",
        hydraulic_saved_candidates=len(details), hydraulic_prediction_checks=len(details),
        hydraulic_score_decomposition_max_abs_error=max_residual, new_embeddings=0,new_training=0,new_attacks=0,
        new_analysis="Saved-candidate feature recomputation and frozen linear classifier score decomposition",
        source_sha256=SOURCES)
    (OUT/'verification.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    index = '''# 兼容性、成本增长与任务退化分析数据

结论及解释见[RP1重要实验结论，第6节](../../docs/RP1_Key_Experimental_Findings.md)。本目录只重算已有结果；没有新增嵌入、训练或攻击。

| 文件 | 内容与统计单位 |
| --- | --- |
| [compatibility_pending.csv](compatibility_pending.csv) | 109个未覆盖组合的原因、下一步需要核查的前提、代码位置；不是109个实测失败 |
| [detection_failure_inventory.csv](detection_failure_inventory.csv) | 270个至少一次正例失败的组合，保留逐次分数、阈值及可用诊断；不代表全部已解释原因 |
| [compatibility_failure_cases.csv](compatibility_failure_cases.csv) | NSHGW/DEM、Shehab短消息、ERA5/DEM-DCT、ECGMetadata和Cui的逐次诊断 |
| [zero_compatibility.csv](zero_compatibility.csv) | 132个零水印组合，自身核验、负例和编码退化；负例字段按原表定义，不合并不同对照分母 |
| [zero_additional_controls.csv](zero_additional_controls.csv) | HAR六方法的18组补充不同内容核验；每组3个对照，登记范围各异 |
| [cost_all_scales.csv](cost_all_scales.csv) | 230个完成规模配置，核心函数和初始化等分阶段的计时中位数、最小/最大值 |
| [cost_growth.csv](cost_growth.csv) | 33种方法的起止规模、耗时增长及实际处理数量 |
| [cost_execution_limits.csv](cost_execution_limits.csv) | Shehab在1,024行输入上的容量失败；没有将失败耗时算为正常嵌入时间 |
| [primary_task_changes.csv](primary_task_changes.csv) | 639个组合的原始、表示后与水印后主指标，以及三次配对变化 |
| [hydraulic_task_details.csv](hydraulic_task_details.csv) | 6方法×3份成品：完整评分范围与嵌入范围、分类变化、扰动和分类分数 |
| [hydraulic_class_recalls.csv](hydraulic_class_recalls.csv) | 每次评价的逐类别条数、改变记录数及召回率 |
| [hydraulic_feature_changes.csv](hydraulic_feature_changes.csv) | 每组特征的均值与按训练特征标准差缩放的变化 |
| [hydraulic_score_decomposition.csv](hydraulic_score_decomposition.csv) | 对改类记录分解错误/正确类别分数差；正向和负向贡献均保留 |
| [verification.json](verification.json) | 来源SHA-256、统计数量、预测一致性与分数分解校验 |

## 完整成本端点表

单位ms；同一配置三次计时的中位数，三次不是独立水印凭据。数字仅属于Forest CoverType计时组。核心函数不包含单列的初始化、输入读取及约束修正；完整分阶段结果见CSV。有失真与零水印分别列出，同类仍须保留各方法消息量、辅助信息和处理位置数，不用该表作等功能排名。

'''
    for kind, title, left, right in [('direct','有失真实现','嵌入','检测'),('zero','零水印实现','注册','核验')]:
        index += f'### {title}\n\n| 方法 | 起止行数 | {left}小→大（ms） | 倍数 | {right}小→大（ms） | 倍数 |\n| --- | --- | --- | --- | --- | --- |\n'
        for r in sorted([g for g in growth if g['kind']==kind],key=lambda x:-x['last_embed_or_register_ms']):
            index += (f"| {r['method']} | {r['first_rows']:,}→{r['last_rows']:,} | "
                f"{r['first_embed_or_register_ms']:.3f}→{r['last_embed_or_register_ms']:.3f} | {r['embed_or_register_growth']:.2f} | "
                f"{r['first_detect_or_verify_ms']:.3f}→{r['last_detect_or_verify_ms']:.3f} | {r['detect_or_verify_growth']:.2f} |\n")
        index += '\n'
    index += '''## 计算方式和限制

从项目根目录运行`.venv/bin/python scripts/rp1/key_findings_analysis_v1.py`。

- 主任务筛查使用macro-F1下降至少1个百分点或RMSE增加至少1%；这是事后分析规则，不是用途容差或显著性标准。
- Hydraulic先复用相同169条评分记录；MomentCorr只有64条嵌入范围，补回未修改记录后再对照完整预测。修改比例同时提供两种分母。
- 分类分数分解使用保存的标准化参数和线性模型权重；不能将其当作独立特征干预实验。
- 耗时倍数是端点观察，不是渐近复杂度。Shehab起点为2,048行，输入增长32倍，其余为64倍。
- 原有记录和算法源码未被此脚本修改，全部来源哈希保存在verification.json。
'''
    (OUT/'README.md').write_text(index)
    print(json.dumps({k:v for k,v in summary.items() if k!='source_sha256'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
