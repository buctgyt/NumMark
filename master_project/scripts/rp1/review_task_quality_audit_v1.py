"""Independent arithmetic/source review and publication of the saved-output task audit."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts.rp1 import task_quality_audit_v1 as a
u = a.u
OUT, REPORT = a.OUT, a.REPORT


def f1_independent(y, labels, classes):
    mapping = {c: i for i, c in enumerate(classes)}
    yi = np.array([mapping[v] for v in y]); pi = np.array([mapping[v] for v in labels])
    matrix = np.bincount(yi * len(classes) + pi, minlength=len(classes) ** 2).reshape(len(classes), -1)
    den = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * matrix.diagonal(), den, out=np.zeros(len(classes)), where=den > 0)
    return float(f1.mean()), matrix


def verify():
    receipt = u.read(OUT / 'source_receipt.json'); counts = Counter()
    for p, sha in receipt['files'].items():
        assert u.sha(ROOT / p) == sha, p
        counts['source_hashes'] += 1
    assert u.sha(a.CFG) == receipt['protocol_sha256']
    assert u.sha(OUT / 'details.json') == receipt['details_sha256']
    details = u.read(OUT / 'details.json')
    normalized = {(r['dataset'], r['method'], r['repeat']): r for r in u.read(u.OUT / 'details.json')}
    assert len(details) == len(normalized) == 1266
    for did in u.NAMES:
        b = u.read(OUT / 'baselines' / (did + '.json'))
        d = u.data(did); pred = u.full_raw(did); y = d['truth']
        train = (d['split'] == 0) & d.get('eligible', True)
        if did in ('D09', 'D10'):
            ix = d['task_target_indices']; train = ix[d['split'][ix] == 0]
        yt = d['target'][train]
        if did in u.CLASS:
            classes = d['classes']; lab = u.labels(did, pred)
            f1, cm = f1_independent(y, lab, classes)
            np.testing.assert_allclose(f1, b['original_primary'], rtol=0, atol=1e-14)
            assert cm.sum(0).tolist() == b['raw_metrics']['predicted_counts']
            assert cm.sum(1).tolist() == b['raw_metrics']['true_counts']
            chosen = max(classes, key=lambda c: int(np.count_nonzero(yt == c)))
            refs = b['simple_references']['training_majority']
            assert chosen == refs['selected_label']
            baseline_f1, _ = f1_independent(y, np.full(y.shape, chosen), classes)
            np.testing.assert_allclose(refs['macro_f1'], baseline_f1, rtol=0, atol=1e-14)
            counts['independent_classification_baselines'] += 1
        elif did == 'D20':
            refs = b['simple_references']['training_prior']; prior = yt.astype(float).sum(0) / len(yt)
            with np.load(u.cover.directory(did)/'model.npz') as model:
                threshold=model['prior_threshold']
            lab = np.broadcast_to(prior >= threshold, y.shape)
            tp = ((y == 1) & lab).sum(0); den = y.sum(0) + lab.sum(0)
            val = np.divide(2 * tp, den, out=np.zeros(len(den)), where=den > 0).mean()
            np.testing.assert_allclose(val, refs['macro_f1'], rtol=0, atol=1e-14)
            # Independently recover the stored constant threshold from development targets only.
            dev = d['target'][(d['split']==1)&d['eligible']]
            choices=np.arange(.05,.951,.05)
            for j in range(dev.shape[1]):
                positives=int(dev[:,j].sum()); scores=[]
                for cutoff in choices:
                    guessed=len(dev) if prior[j]>=cutoff else 0
                    tp=positives if guessed else 0
                    scores.append(2*tp/max(positives+guessed,1))
                assert threshold[j]==choices[np.argmax(scores)]
            counts['independent_multilabel_baselines'] += 1
        elif did == 'D04':
            assert b['raw_metrics']['event_cell_days'] == np.count_nonzero(y[..., 0])
            assert b['task_kind'] == 'deterministic_scientific_diagnostic'
            counts['event_definition_scope_checks'] += 1
        else:
            mean = np.sum(yt.astype(float), axis=0) / len(yt)
            e = (y.astype(float) - mean).ravel()
            rmse = float(np.sqrt(np.dot(e, e) / len(e)))
            np.testing.assert_allclose(rmse, b['simple_references']['training_mean']['rmse'], rtol=1e-12)
            counts['independent_regression_baselines'] += 1
        counts['datasets_checked'] += 1
    threshold_cache = {}
    for r in details:
        did, method = r['dataset'], r['method']; key = (did, method)
        n = normalized[(did, method, r['repeat'])]; con = r['contract']
        rec = u.read(ROOT / con['record']); validation = rec.get('validation', rec.get('detection_validation'))
        assert r['affected']['scored_records'] == n['affected_scored_samples']
        if key not in threshold_cache:
            scores = []
            for path in con['calibration_records']:
                c = u.read(ROOT / path)
                assert c['phase'] == 'calibration' and c['dataset'] == did
                for ck in ('unmarked_control', 'unmarked', 'other_data'):
                    if ck in c: scores.append(c[ck]['score'])
                scores.extend(t['score'] for t in c['null_trials'])
            assert len(con['calibration_records']) == 3
            threshold_cache[key] = float(np.nextafter(max(scores), np.inf))
        assert threshold_cache[key] == validation['threshold'], (did, method, 'threshold mismatch')
        assert con['threshold'] == validation['threshold']
        assert con['condition_key']['information_bits'] == rec['information_bits']
        if method == 'Medical-CP':
            assert con['access'] == 'original_equivalent_side_information'
        if method == 'ECGMetadata':
            assert con['condition_key']['credential'] == 'secret_key'
            assert con['access'] == 'original_derived_magnitude_statistics'
        counts['validation_and_calibration_bindings'] += 1
        if did in u.CLASS and r['repeat'] == 0:
            d = u.data(did); pred = u.full_raw(did)
            ctrl = a.control_summary(n['control_record']); mask = u.affected_mask(did, ctrl['indices'])
            labels = u.labels(did, pred[mask]); y = d['truth'][mask]
            f1, cm = f1_independent(y, labels, d['classes'])
            np.testing.assert_allclose(f1, r['affected']['macro_f1'], atol=1e-14, rtol=0)
            assert cm.diagonal().tolist() == r['affected']['correct_counts']
            counts['independent_affected_classification_checks'] += 1
    rows = u.csvread(REPORT / 'comparison_eligibility.csv')
    groups = defaultdict(list)
    for r in rows: groups[r['comparison_group_id']].append(r)
    for g, rr in groups.items():
        assert len({r['condition_key'] for r in rr}) == 1, g
        assert len({r['dataset'] for r in rr}) == 1
        assert all(int(r['peer_method_count']) == len(rr) for r in rr)
    augmented = u.csvread(REPORT / 'use_impact_main_table_audited.csv')
    before = u.csvread(u.REPORT / 'use_impact_main_table.csv')
    assert len(augmented) == len(before) == 651
    # New columns may extend interpretation, but all original measurements and decisions are preserved.
    for old, new in zip(before, augmented):
        for k, v in old.items(): assert new[k] == v, (old['dataset'], old['method'], k)
    for row in augmented:
        if row['group'] == 'zero_watermark':
            assert row['comparison_status'] == 'zero_watermark_separate_protocol'
    # Semantic tests: no scientific acceptance threshold; absent classes and zero recall remain explicit.
    s = a.class_stats(np.array([0, 0, 1]), np.zeros(3, int), np.array([0, 1, 2]))
    assert s['missing_true_classes'] == [2] and s['zero_recall_present_classes'] == [1]
    assert s['macro_f1'] != s['present_class_macro_f1']
    counts['semantic_edge_cases'] = 1
    counts['matched_condition_groups_checked'] = len(groups)
    counts['original_main_rows_preserved'] = len(before)
    verdict = dict(passed=True, verification_status='VERIFIED_FOR_SAVED_OUTPUT_ARITHMETIC_AND_METADATA',
                   scope='not a new experiment, external replication, best-model certificate or scientific utility certification',
                   counts=dict(counts), details_sha256=u.sha(OUT/'details.json'),
                   main_table_sha256=u.sha(REPORT/'use_impact_main_table_audited.csv'), reviewer_sha256=u.sha(Path(__file__)))
    u.write(OUT / 'verification.json', verdict)
    print(json.dumps(verdict, ensure_ascii=False), flush=True)


def publish():
    ver = u.read(OUT/'verification.json'); assert ver['passed']
    assert ver['details_sha256'] == u.sha(OUT/'details.json')
    s = u.read(OUT/'summary.json'); s['verification_status'] = ver['verification_status']; u.write(OUT/'summary.json', s)
    baselines = [u.read(OUT/'baselines'/f'{did}.json') for did in u.NAMES]
    rows = u.csvread(REPORT/'comparison_eligibility.csv')
    flagged = [r for r in rows if json.loads(r['affected_scope_limitations'])]
    flags = Counter(f for r in flagged for f in json.loads(r['affected_scope_limitations']))
    lines = ['# 21数据集任务基线与比较条件审查', '',
             '**已完成：原始任务审查、422组合比较条件分组、必要证据补算和缺失元数据修复。**', '',
             '[651行审查后用途主表](use_impact_main_table_audited.csv) · [21数据集基线表](task_baseline_quality.csv) · [422组合比较资格](comparison_eligibility.csv) · [分组清单](comparison_groups.csv)', '',
             '原始实验结果保留不变。补齐多数类/训练先验、训练均值和持久性参照，均不从验证集选择参数。PTB-XL常数参照采用其既有的开发集冻结阈值，而非套用任务模型阈值。所有判定是描述性诊断；没有把简单基线优势升级为模型充分性、科学可用性或统计显著性证明。', '',
             '## 1. 原始任务审查', '',
             '九个单标签分类模型和一个多标签模型的宏F1均优于本次固定的训练集常数参照；十个回归/重建任务RMSE均优于训练均值参照，其中五个时序预测任务也优于按既有输入定义的持久性预测。没有发现全局恒定分类器，也没有训练评分行交叉；登记为独立分组的重复记录、受试者、患者及设备配置组未发现训练/验证交叉。该检查不是全部原始数据泄漏的证明。', '',
             '| 数据集 | 评分记录数 | 原始主指标 | 简单参照 | 关键限制 |', '|---|---:|---:|---|---|']
    chinese = {'D04':'事件与DHW计算，不能称为预报；同一评分年的格点相关',
               'D07':'4条验证轨迹；网格点与帧不能当独立重复',
               'D12':'类别2/3/6/7召回为0；高准确率不代表各类别表现良好',
               'D22':'类别5召回为0（当前0基编码）；保留真实批次漂移条件'}
    for b in baselines:
        did=b['dataset']; ref=b['simple_references']; metric=b['primary_metric']; value=b['original_primary']
        if did=='D04': baseline_text='原始事件定义参照'; number='不适用'
        else:
            number=f'{metric}={value:.4f}'
            rk='training_majority' if 'training_majority' in ref else 'training_prior' if 'training_prior' in ref else 'training_mean'
            name={'training_majority':'训练多数类','training_prior':'训练先验','training_mean':'训练均值'}[rk]
            baseline_text=f"{name}：{ref[rk][metric]:.4f}"
            if 'persistence' in ref: baseline_text+=f"；持久性：{ref['persistence']['rmse']:.4f}"
        lines.append(f"| {did} {b['dataset_name']} | {b['split_check']['scored_validation_records']} | {number} | {baseline_text} | {chinese.get(did,'未触发本次检查的全局退化条件；仍限当前模型和划分')} |")
    lines += ['', '宏F1与RMSE具有不同方向；各数据集的RMSE单位不同，不能跨表直接排序。训练均值是简单下限参照，不是要求每个任务只能使用线性模型。HIGGS等任务的原始能力仍较弱，超过简单参照不代表已达到领域最佳水平。', '',
              f"受影响评分范围中，**{len(flagged)}个组合**存在类别缺失或零召回，已逐组合标注。它们的变化量仍有效，但‘输出不变’不能独立支撑广泛的用途保持结论。具体数量（可重叠）：`{dict(flags)}`。", '',
              '## 2. 哪些结果可以比较', '',
              f"422个已评价组合分为{s['comparison_groups']}组；其中{s['comparison_status']['same_condition_group']}个组合至少有一个同条件方法可比较，{s['comparison_status']['separate_condition_no_matched_peer']}个暂时没有匹配方法，单列结果。没有未解析的比较条件。分组不意味着任务证据充分，必须同时阅读基线和局部评分限制。", '',
              '共同条件包括：同一数据/任务模型/评分位置、相同允许修改位置与表示、相同预算、功能与消息量、原始参考/侧信息/用途知情条件、凭据类型和负例协议。不同方法的阈值数值不强求相同，但均核对其由各自三份校准记录计算。不同输入支持、59/199负例族、公共消息与密钥负例不合并。', '',
              '测得的实际扰动、检测失败和侧信息字节数保留为结果，不为得到好排名而删去。相同预算上限不代表实际扰动相等；要做相近扰动比较仍需已有参数曲线支持。不同方法的密钥重复不当作逐样本配对或独立数据重复。流程总耗时不用于跨实现计算效率排名；原始参考与模型等额外资产的成本也需另计。', '',
              '## 3. 本轮修复及未新增的工作', '',
              f"完成{s['metadata_repairs']}条元数据修复，见[修复清单](metadata_repairs.csv)：补入能力合同中已有但统一主表未显示的分组；显式登记Medical-CP的标签知情与原始数据等价侧信息、ECGMetadata的原始幅度统计依赖；从冻结父协议恢复Shehab 2048行配置的表示和预算。", '',
              '补齐逐类别计数、召回盲点、局部评分覆盖和简单参照，修复的是评价证据缺失。Shuttle与Gas Sensor的低召回是模型局限，不是已经证实的程序错误；本轮保留原固定模型与失败记录，不在验证集上调参或选择替代模型。七个零水印编码退化仍是预检状态，未冒充实际核验。', '',
              '**新嵌入0、训练0、任务模型推理0、攻击0。** 复用1266份记录，原651行的全部原始字段和值保持一致，仅追加审查字段。旧版检测结论不替换为另一个负例协议的结论。', '',
              '## 4. 后续实验只针对明确缺口', '',
              '1. 若要支持Shuttle全部类别或Gas Sensor全部气体类别的用途保持，先在训练/开发数据上选定能识别这些类别的任务基线，再冻结并建立独立验证；当前结果继续作为旧模型敏感性证据。不能因某模型让水印显得更好而选它。',
              '2. 对同条件组内准备主张的代表配置，用未参与选择的数据窗口/实体验证结论。没有匹配方法的137个配置，只有在确需直接比较时才补共同支持配置，不将所有差异补成全笛卡尔积。',
              '3. PDEBench的证据若要推广到新轨迹，需要新轨迹验证；OISST的事件诊断若要推广为预测用途，需要另建预测任务。当前两类结论不越界。', '',
              '## 复算与证据', '',
              '[协议](../../configs/rp1/task_quality_audit_v1/protocol.json) · [来源哈希](../../results/rp1_task_quality_audit_v1/source_receipt.json) · [独立复核](../../results/rp1_task_quality_audit_v1/verification.json) · [统计](../../results/rp1_task_quality_audit_v1/summary.json)', '',
              '使用项目`.venv`运行`scripts/rp1/task_quality_audit_v1.py run`，随后运行`scripts/rp1/review_task_quality_audit_v1.py verify`和`publish`。均只读原实验并生成审查产物。', '',
              '## Material Passport', '',
              '模式：run + validate；证据：冻结数值成品、已有预测、训练划分、能力合同和检测校准记录；核查范围：保存输出的算术、元数据与条件一致性。本轮不作总体显著性、领域认证或外部独立复现声明。统计解释核查覆盖：因果归因、显著性/实际意义混淆、重复独立性、多重比较、选择偏差、模型假设、效应方向、缺失数据、样本范围、零结果解释、跨范围推广；未计算p值或推断置信区间。']
    (REPORT/'report.md').write_text('\n'.join(lines)+'\n')
    print('PUBLISHED', s, flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['verify','publish']); args=p.parse_args()
    (verify if args.action=='verify' else publish)()
