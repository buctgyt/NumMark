"""Publish the verified supplemental task scores without replacing historical data."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import task_model_validation_v1 as run
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def main():
    verification = run.read(run.OUT/'verification.json')
    assert verification['passed']
    for p,h in verification['output_sha256'].items():
        assert run.sha(ROOT/p)==h,p
    run.check_inputs()
    summary = run.read(run.OUT/'summary.json')
    details = run.read(run.OUT/'details.json')
    methods = run.csvread(run.REPORT/'method_task_comparison.csv')
    oldrows = run.csvread(ROOT/run.read(run.CFG)['main_table_source'])
    lookup = {(r['dataset'],r['method']):r for r in methods}
    merged = []
    for row in oldrows:
        out = row.copy()
        new = lookup.get((row['dataset'],row['method']))
        if new is None:
            out['supplemental_task_status']='not_in_this_batch'
        else:
            out['supplemental_task_status']='reevaluated_existing_artifacts'
            for k in ['selected_model','comparison_group_id','condition_key','records',
                      'full_raw_macro_f1','full_represented_macro_f1','full_watermarked_macro_f1',
                      'full_new_label_changes','full_new_macro_f1_degradation','full_label_condition_switches',
                      'full_performance_condition_switches','full_new_labels_preserved','full_new_no_degradation',
                      'full_joint_detection_and_labels_preserved','full_sensitivity_passes',
                      'full_raw_zero_recall_classes','affected_raw_zero_recall_classes','affected_missing_true_classes',
                      'affected_raw_macro_f1','affected_represented_macro_f1','affected_watermarked_macro_f1',
                      'affected_new_macro_f1_degradation','affected_sensitivity_passes']:
                out['supplemental_'+k] = new[k]
            out['supplemental_interpretation'] = ('Historical columns retain the old task model; supplemental_ columns use the development-selected task model. '
                'Same validation split and watermark artifacts. Task-informed embedding was not refitted. No universal usability verdict.')
        merged.append(out)
    path = run.REPORT/'use_impact_main_table_with_task_models.csv'
    run.csvwrite(path,merged)
    reread = run.csvread(path)
    assert len(reread)==len(oldrows)==651
    assert sum(r['supplemental_task_status']=='reevaluated_existing_artifacts' for r in reread)==37
    assert all(all(r[k]==old[k] for k in old) for old,r in zip(oldrows,reread))

    # No new inference: stratify saved Gas validation predictions by their real batch IDs.
    a = run.dataset('D22')
    saved = dict(np.load(run.OUT/'baselines/D22/prediction.npz',allow_pickle=False))
    batch = np.array([int(v.split('/')[0].removeprefix('batch')) for v in a['row_ids'][saved['indices']]])
    batchrows = []
    for b in sorted(set(batch)):
        mask=batch==b
        y=saved['truth'][mask]
        r=dict(dataset='D22',batch=int(b),rows=int(mask.sum()),classes=a['classes'].tolist(),class_counts=[int(np.sum(y==c)) for c in a['classes']],
               scope='validation only; descriptive batch summary; all training classes retained in macro F1')
        for tag,col in [('old','old_prediction'),('new','prediction')]:
            p=saved[col][mask]
            r[tag+'_accuracy']=float(accuracy_score(y,p))
            r[tag+'_macro_f1']=float(f1_score(y,p,labels=a['classes'],average='macro',zero_division=0))
            r[tag+'_recall']=[float(np.mean(p[y==c]==c)) if np.any(y==c) else None for c in a['classes']]
        batchrows.append(r)
    run.csvwrite(run.REPORT/'gas_validation_batches.csv',batchrows)

    lines=['# Shuttle与Gas Sensor Drift：补充任务模型验证与成品重新评价', '',
        '## 执行与证据登记', '',
        '- 实验：`task-model-validation-v1`；状态：模型推理重放及独立指标复算通过。',
        '- 研究问题：原任务模型存在零召回类别时，补充模型是否改善任务能力，已有水印影响判定是否依赖任务模型？',
        '- 执行范围：2个数据集、6次候选训练、2个开发集选定模型；37个方法×数据集组合、111份历史水印成品、222个完整/受影响范围评分视图。',
        '- 原水印成品、检测阈值、检测结果、消息量和侧信息均复用；未新增嵌入、检测或攻击。此次仍使用已有验证集，不是独立数据复验。',
        '- 资料：本地数据、配置、模型和保存成品；没有向外部服务上传数据。自动化负责执行、指标复算和整理；实际用途容差没有新增或代填。',
        '', '## 先看结论', '',
        '**Shuttle的任务基线明显改善；Gas Sensor Drift的任务限制仍然存在。** 两个数据集的开发集都选中ExtraTrees，但这不意味着它在验证集上的所有指标都优于旧模型。', '',
        '| 数据集 | 原始数据准确率：旧→新 | 原始数据宏平均F1：旧→新 | 验证集零召回类别：旧→新 |',
        '|---|---:|---:|---|']
    for b in summary['baseline_comparison']:
        lines.append(f"| {b['dataset_name']} | {b['old_accuracy']:.6f} → {b['new_accuracy']:.6f} | {b['old_macro_f1']:.6f} → {b['new_macro_f1']:.6f} | {b['old_zero_recall_classes']} → {b['new_zero_recall_classes']} |")
    lines += ['',
        'Shuttle原先零召回的类别2、3、6、7，新召回率分别为92.31%、94.87%、50%、100%。类别6和7的验证样本分别只有4、2条，开发集各只有1条；改善不能当作少数类别稳定性已被充分验证。', '',
        'Gas的类别5（代码从0起，对应原始标签6）在新旧模型下召回率仍为0。新准确率反而从50.21%降为48.42%，宏平均F1仅从0.4506变为0.4538；不能描述成全面提升。该类训练样本79条、开发样本467条、验证样本719条，三个候选模型在开发集对该类的召回率也均为0。类别3召回率从2.40%升至31.78%，同时部分类别下降；本轮证据支持继续保留任务能力限制，尚不能单独归因于训练样本数量或时间漂移。', '',
        f"37个组合中，{summary['labels_condition_switched_pairs']}个至少有一次‘标签完全保持’判定随模型改变，{summary['performance_condition_switched_pairs']}个至少有一次‘宏平均F1不下降’判定改变；均来自Gas。这里统计的是条件判定切换，不是可用/不可用标签。", '',
        'Shuttle的19个组合在新旧模型下均未观察到水印引起的预测标签变化；但其中仅AK在已有检测协议下3/3通过，不能从任务不变推导其余方法有效。Gas新模型下HGW、Li2005-adapted、Medical-CP、SDHSW四项的三次记录均保持标签，其中只有前两项同时3/3检测通过。这三项跨数据集的联合通过配置具有不同消息量和比较条件，不能混合排名。', '',
        '## 评价设计', '',
        '1. 在运行前冻结协议和242项来源哈希。每个数据集仅比较3个固定配置：256棵树的ExtraTrees（balanced类别权重）以及标准化RBF-SVM（C=1、10；balanced类别权重）。',
        '2. 模型与标准化仅拟合split=0；用split=1的宏平均F1选择模型，精确并列按预先登记顺序。未使用校准集；选型后不重新拟合。开发集三种配置的结果完整保留。',
        '3. 两个数据集选型完成并保存模型哈希后，才计算新模型的验证集结果。Shuttle保留官方测试数据的既有划分；Gas保留训练批次1–5、开发批次6、校准批次7、验证批次8–10。重复组不跨划分。',
        '4. 同一新模型分别评价原始输入、表示后未嵌入输入、水印输入；报告表示影响、水印影响、总影响。Shuttle受保护的第1特征继续作为原任务输入，且未修改；Gas使用128维原数值特征。',
        '5. 完整验证范围和实际修改输入范围分别评分。宏平均F1始终使用训练集全部类别；局部范围缺失的类别、零召回类别单列，不能把局部F1当作所有类别能力的证据。',
        '6. 新旧模型只比较预测标签、准确率、宏平均F1及类别召回。旧概率变化记录保留，不把SVM决策值或树模型概率当成与旧概率相同的标尺。本轮未验证概率校准或概率值保持。',
        '7. 0、1、5个百分点的F1容差仅作敏感性场景；实际用途未登记容差，因此不赋予普遍可用/不可用结论。三次记录是同一数据划分上的三个水印重复，不是三个独立数据集。', '',
        '模型实现依据：[ExtraTrees官方文档](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html)、[SVC官方文档](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVC.html)。依赖固定在独立目录，历史环境未替换。', '',
        '## 全部37个组合', '',
        '标签变化均指“表示后未嵌入→水印”的预测标签变化数；每个列表对应r0、r1、r2。最大F1下降以百分点计，改善取0作为最大正向退化。检测列复用历史协议中的通过数，未重新校准。', '',
        '| 数据集 | 水印方法 | 检测通过/3 | 旧模型标签变化 | 新模型标签变化 | 最大F1下降：完整/受影响范围(pp) |',
        '|---|---|---:|---|---|---:|']
    for r in methods:
        f=max(0,max(json.loads(r['full_new_macro_f1_degradation'])))*100
        a_drop=max(0,max(json.loads(r['affected_new_macro_f1_degradation'])))*100
        lines.append(f"| {r['dataset']} | {r['method']} | {r['detection_pass']} | {r['full_old_label_changes']} | {r['full_new_label_changes']} | {f:.4f} / {a_drop:.4f} |")
    lines += ['',
        'Gas的GAHSW提供了一个有检测证据的模型敏感案例：旧模型三次都没有标签变化，新模型变化4、4、2条；r0完整范围F1下降0.0698个百分点，而受影响范围下降1.2025个百分点。该组合检测、字段和预算均3/3通过，因此任务差异不能仅靠检测失败解释。', '',
        'Gas全部组合在完整范围最大F1下降为0.0764个百分点，局部最大为1.3259个百分点（Ontology-guided的r1）。全局平均可能稀释局部影响。也有标签改变而准确率不变、或预测修正抵消预测损害的情况；逐次表同时保留损害数与修正数。', '',
        '## Gas验证批次诊断', '',
        '以下仅使用已保存预测分组，不新增训练或推理；各批次可能缺少类别，表中的宏平均F1仍按全部6类计算。不能将批次差异单独解释为漂移的因果效应。', '',
        '| 验证批次 | 样本数 | 准确率：旧→新 | 宏平均F1：旧→新 |',
        '|---|---:|---:|---:|']
    for r in batchrows:
        lines.append(f"| {r['batch']} | {r['rows']} | {r['old_accuracy']:.4f} → {r['new_accuracy']:.4f} | {r['old_macro_f1']:.4f} → {r['new_macro_f1']:.4f} |")
    lines += ['', '## 结论边界与后续安排', '',
        '- Shuttle可补充使用新模型作为更有判别能力的任务评价；旧模型保留为模型敏感性对照。极少数类的稳定性尚未证明。',
        '- Gas保留新旧两个固定模型的描述性结果，继续标注类别5能力不足。此次固定候选集没有解决该问题；没有在查看验证分数后继续调参或改选SVM。若后续研究需要该类结论，应单独设计基于训练/开发批次的类别学习与漂移处理验证，再冻结新的评价方案。',
        '- 任务知情的水印方法仍使用原任务模型生成的成品；本轮衡量已保存水印对另一个任务模型的影响，不是使用新模型重新优化水印后的最优性能。比较分组同时保留嵌入时模型与评价时模型身份。',
        '- 仅训练一个固定随机种子；不作训练稳定性置信区间或全体未来数据有效性声明。此轮对验证集的再分析不能代替新的独立验证。',
        '- 651行总表的原始字段逐单元保持不变；37行新增`supplemental_`列，其余614行标明不在本轮范围。旧任务质量标签针对旧模型；新模型限制查看补充列，避免覆盖历史证据。', '',
        '## 可复算交付与验证', '',
        '- [37组合比较主表](method_task_comparison.csv)；[合并后的651行用途主表](use_impact_main_table_with_task_models.csv)。',
        '- [6个开发集候选](development_candidates.csv)；[原始任务能力对比](task_baseline_comparison.csv)；[逐类别召回](class_recall_comparison.csv)。',
        '- [222个逐次评分视图](repeat_scope_comparison.csv)；[Gas分批次诊断](gas_validation_batches.csv)。',
        '- [冻结协议](../../configs/rp1/task_model_validation_v1/protocol.json)；[开发集选型记录](../../results/rp1_task_model_validation_v1/selection.json)。',
        '- [输入来源与环境](../../results/rp1_task_model_validation_v1/input_receipt.json)；[独立复核](../../results/rp1_task_model_validation_v1/verification.json)；[交付检查](../../results/rp1_task_model_validation_v1/delivery_check.json)。', '',
        '独立复核重放6个候选的开发集预测、2份完整原始预测、5份表示对照以及111份水印预测；另以完整输入推理检查两次局部拼接。共666组独立指标复算、666组配对变化检查通过，242项冻结来源未修改。', '',
        '计时说明：候选记录中的`fit_seconds`为拟合时间；`development_inference_seconds`实现上还包含模型/预测保存与指标整理，不能视作纯推理耗时。成品记录另有水印推理计时；控制预测有缓存，不将缓存复用计为独立运行。未进行跨硬件成本排名。', '',
        '运行入口：`scripts/rp1/task_model_validation_v1.py prepare|fit|evaluate`、`scripts/rp1/review_task_model_validation_v1.py`、`scripts/rp1/publish_task_model_validation_v1.py`。使用项目`.venv/bin/python`，固定`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。已有冻结目录拒绝重新prepare；不要覆盖本次结果。', '']
    (run.REPORT/'report.md').write_text('\n'.join(lines))

    docs=[ROOT/'CURRENT.md']+[ROOT/'docs'/n for n in ['RP1_Benchmark_Overview_Current.md','RP1_Applicability_Conditions_Current.md','RP1_Evaluation_Design_v1.md','RP1_Benchmark_Master_Plan.md']]
    for doc in docs:
        text=doc.read_text()
        text=re.sub(r'\n<!-- task-model-validation-v1 -->.*?<!-- /task-model-validation-v1 -->\n','\n',text,flags=re.S)
        title,body=text.split('\n',1)
        prefix='' if doc.name=='CURRENT.md' else '../'
        base=prefix+'reports/rp1_task_model_validation_v1/'
        banner=f'''
<!-- task-model-validation-v1 -->
**当前更新：Shuttle与Gas Sensor Drift的补充任务模型验证和水印成品重新评价完成。**

[本轮报告]({base}report.md) · [37组合新旧模型比较]({base}method_task_comparison.csv) · [651行用途主表（含补充模型列）]({base}use_impact_main_table_with_task_models.csv) · [逐类别召回]({base}class_recall_comparison.csv)

| 内容 | 本轮结果 |
|---|---|
| 模型选型 | 每数据集3个固定候选；仅训练/开发集选型，两者均选ExtraTrees |
| Shuttle | 原始宏平均F1 0.3255→0.9409；验证集4个零召回类别得到改善，极少数类别样本仍不足 |
| Gas Sensor Drift | 原始宏平均F1 0.4506→0.4538，准确率50.21%→48.42%；类别5仍零召回，限制尚未解决 |
| 成品重新评价 | Shuttle 19项＋Gas 18项，共111份成品、222个完整/局部评分视图 |
| 模型影响 | 14组合标签保持判定改变，11组合性能不下降判定改变；均来自Gas |
| 验证 | 111份成品预测重放、666组指标及666组配对变化复算通过；242项来源未修改 |

未新增水印嵌入或检测；原总表字段和检测条件保留，37行增加`supplemental_`列。仍使用原验证集，属于补充模型分析。任务知情水印仍用原模型生成；不能据此声称已按新模型重新优化。下方任务审查及历史记录中的零召回标签描述旧模型，新模型表现以上方报告为准。
<!-- /task-model-validation-v1 -->
'''
        doc.write_text(title+'\n'+banner+body)
    scopefile=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json'
    scope=run.read(scopefile)
    scope.update(task_model_validation_evidence=run.rel(run.REPORT/'report.md'),
                 task_model_validation_comparison=run.rel(run.REPORT/'method_task_comparison.csv'),
                 task_model_validation_selection=run.rel(run.OUT/'selection.json'),
                 use_impact_current_table=run.rel(path))
    run.write(scopefile,scope)
    # Write the delivery receipt before checking report links to it.
    run.write(run.OUT/'delivery_check.json',dict(passed=False,status='checking'))
    count=0
    for doc in docs+[run.REPORT/'report.md']:
        text=doc.read_text()
        if doc in docs:
            text=text.split('<!-- task-model-validation-v1 -->',1)[1].split('<!-- /task-model-validation-v1 -->',1)[0]
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if target.startswith(('http:','https:','#')):
                continue
            assert (doc.parent/target).exists(),(doc,target)
            count+=1
    artifacts=docs+[scopefile,Path(__file__)]+list(run.REPORT.glob('*'))
    run.write(run.OUT/'delivery_check.json',dict(passed=True,checked=run.now(),local_links_checked=count,
        source_fields_unchanged=True,main_rows=651,supplemental_rows=37,non_target_rows_unchanged=614,
        original_verification_sha256=run.sha(run.OUT/'verification.json'),
        artifact_sha256={run.rel(p):run.sha(p) for p in artifacts if p.is_file()}))
    print(json.dumps(dict(passed=True,main_rows=651,supplemental_rows=37,report=run.rel(run.REPORT/'report.md'))))


if __name__=='__main__':
    main()
