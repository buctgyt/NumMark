"""Update current entry points and check the task-impact delivery without model runs."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / 'reports/rp1_use_impact_v1'
OUT = ROOT / 'results/rp1_use_impact_v1'


def read_rows(name):
    with (REPORT / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    summary = json.loads((OUT / 'summary.json').read_text())
    assert json.loads((OUT / 'verification.json').read_text())['passed']
    rows = read_rows('use_impact_main_table.csv')
    direct = read_rows('direct_main_table.csv')
    zero = read_rows('zero_main_table.csv')
    datasets = read_rows('dataset_summary.csv')
    views = read_rows('repeat_scope_details.csv')
    details = json.loads((OUT / 'details.json').read_text())
    assert len(rows) == 651 and len(direct) == 546 and len(zero) == 105
    assert len({(r['dataset'], r['method'], r['group']) for r in rows}) == 651
    assert len({r['dataset'] for r in rows}) == len(datasets) == 21
    assert len({r['method'] for r in direct}) == 26
    assert len({r['method'] for r in zero}) == 5
    assert len(details) == 1266 and len(views) == 2532
    repeats = Counter((r['dataset'], r['method']) for r in details)
    assert len(repeats) == 422 and set(repeats.values()) == {3}
    scopes = Counter((r['dataset'], r['method'], r['repeat']) for r in views)
    assert len(scopes) == 1266 and set(scopes.values()) == {2}
    for r in views:
        assert int(r['scored_samples']) > 0
        assert (ROOT / r['source_record']).is_file(), r['source_record']
    assert sum(int(r['evaluated_direct']) for r in datasets) == 422
    assert sum(int(r['incompatible_direct']) for r in datasets) == 124
    assert sum(int(r['zero_evaluated']) for r in datasets) == 98
    assert all(summary[k] == 0 for k in ['new_embeddings', 'new_training', 'new_task_model_runs', 'new_robustness_runs'])

    note = ('检测口径说明：此表沿用每份任务结果原有的基础检测协议；'
            'Hydraulic的14项检测3/3来自这些历史记录。此前攻击批次的同凭据参考'
            '得到12项3/3，使用的负例条件不同，两者不能合并或替换。'
            '最新攻击证据仍见[Hydraulic联合报告](../rp1_hydraulic_joint_v3/report.md)。')
    report_path = REPORT / 'report.md'
    report = report_path.read_text()
    marker = '<!-- use-impact-detection-scope -->'
    if marker not in report:
        report += '\n' + marker + '\n' + note + '\n'
        report_path.write_text(report)

    current = '''# 当前数值数据水印 benchmark

**2026-10-24：已完成21数据集的“用途影响与条件判定主表”。**

[本轮报告](reports/rp1_use_impact_v1/report.md) · [651行统一主表](reports/rp1_use_impact_v1/use_impact_main_table.csv) · [21数据集摘要](reports/rp1_use_impact_v1/dataset_summary.csv)

| 内容 | 当前状态 |
|---|---|
| 数据与方法 | 21数值数据源；26项直接嵌入＋5项零水印 |
| 直接覆盖 | 546组合＝422已评价（含失败）＋124结构不兼容 |
| 零水印覆盖 | 105组合＝98已评价（含失败）＋7编码退化预检；独立分组 |
| 任务结果 | 复用1266份验证记录，统一原始、表示后未水印、水印对照 |
| 评分范围 | 全评分范围＋按输入依赖确定的受影响范围，共2532个视图 |
| 条件判定 | 字段与预算检查、结果保持、性能退化及容差敏感性分别登记 |
| 必要补算 | 63份局部预测补齐全范围；未新增嵌入、训练、模型推理或攻击 |
| 复核 | 10125项历史分数核对；独立公式复核及条件判定复核通过 |

本轮发现13份记录的准确率不变但预测标签改变。因此，同时报告任务性能和逐输出变化；不把“分数变化”直接判为不可用，也不把“分数不变”视为结果完全保持。精确保持与0/1/5%等容差是可选比较场景，实际用途没有登记容差时不赋予普遍可用/不可用标签。

- [条件登记](reports/rp1_use_impact_v1/condition_registry.csv) · [2532个逐次评分视图](reports/rp1_use_impact_v1/repeat_scope_details.csv) · [必要证据补齐](reports/rp1_use_impact_v1/evidence_completion.csv)
- [统计](results/rp1_use_impact_v1/summary.json) · [算术与来源复核](results/rp1_use_impact_v1/verification.json) · [交付检查](results/rp1_use_impact_v1/delivery_check.json)
- [研究总览](docs/RP1_Benchmark_Overview_Current.md) · [适用条件](docs/RP1_Applicability_Conditions_Current.md) · [评价设计](docs/RP1_Evaluation_Design_v1.md) · [架构](docs/Project_Architecture_Current_v6.md)

常规鲁棒性仍仅在Hydraulic评价：[联合报告](reports/rp1_hydraulic_joint_v3/report.md)、[500配置攻击表](reports/rp1_hydraulic_joint_v3/attack_joint_main_table.csv)、[69条同凭据未处理参考](reports/rp1_hydraulic_joint_v3/unprocessed_reference.csv)。1500条攻击记录保留，零水印不做鲁棒性。本轮任务表保留历史基础检测口径；Hydraulic任务记录的14项检测3/3与同凭据参考的12项3/3负例条件不同，不能直接混用。

范围为通用/科学数值表、真实序列与数值时空网格，排除图像、音视频、模型权重与生成数据水印。覆盖指已准备的数值子集、字段和窗口，并非全部原始数据逐方法处理。不同消息量、辅助信息、检测协议与输入范围不直接混合排名。Kamran2013整体适配待补；Hamadou2011已撤出。论文和系统暂缓。

历史：[常规攻击v2](reports/rp1_hydraulic_attacks_v2/report.md)、[零水印覆盖与精度诊断](reports/rp1_zero_robust_completion_v1/report.md)、[覆盖与规模实验](reports/rp1_coverage_scale_v1/report.md)、[CoverType初批](reports/rp1_covertype_expansion_v1/report.md)、[综述核查](reports/rp1_rani2022_coverage_audit_v1/report.md)。冻结结果保留。
'''
    (ROOT / 'CURRENT.md').write_text(current)
    documents = [ROOT / 'CURRENT.md', report_path]
    for name in ['RP1_Benchmark_Overview_Current.md', 'RP1_Applicability_Conditions_Current.md', 'RP1_Evaluation_Design_v1.md']:
        path = ROOT / 'docs' / name
        text = path.read_text()
        text = re.sub(r'\n<!-- use-impact-v1 -->.*?<!-- /use-impact-v1 -->\n', '\n', text, flags=re.S)
        title, body = text.split('\n', 1)
        banner = '''
<!-- use-impact-v1 -->
当前更新（2026-10-24）：21数据集的用途影响与条件判定已统一。主表651行，直接嵌入422个已评价组合复用1266份验证结果，提供2532个全范围/受影响范围评分视图；124不兼容组合、98已评价零水印及7编码退化预检分开登记。63份局部预测补齐全范围，未新增模型运行。

结果观察、原字段/预算要求、可选容差场景和实际用途标准分别登记。没有登记实际用途容差时不判定普遍可用/不可用；精确保持不是默认要求。原始、表示后未水印、水印对照分别报告，分类标签与概率变化分开。历史检测协议保留，不与Hydraulic最新同凭据参考混合。

[最新报告](../reports/rp1_use_impact_v1/report.md) · [统一主表](../reports/rp1_use_impact_v1/use_impact_main_table.csv) · [21数据集摘要](../reports/rp1_use_impact_v1/dataset_summary.csv) · [条件登记](../reports/rp1_use_impact_v1/condition_registry.csv)

以下保留先前批次记录；最新任务影响与条件判定以以上入口为准。
<!-- /use-impact-v1 -->
'''
        path.write_text(title + '\n' + banner + body)
        documents.append(path)
    config = ROOT / 'configs/rp1/numerical_scope_v4/method_scope.json'
    scope = json.loads(config.read_text())
    scope.update(use_impact_evidence='reports/rp1_use_impact_v1/report.md',
                 use_impact_current_table='reports/rp1_use_impact_v1/use_impact_main_table.csv',
                 use_impact_summary='results/rp1_use_impact_v1/summary.json')
    write_json(config, scope)

    # The receipt itself is linked by CURRENT, so create its destination before link checks.
    receipt = OUT / 'delivery_check.json'
    write_json(receipt, {'passed': False, 'status': 'checking'})
    link_count = 0
    for doc in documents:
        for target in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
            if target.startswith(('http:', 'https:', '#', 'mailto:')):
                continue
            target = target.split('#', 1)[0].strip('<>')
            assert (doc.parent / target).exists(), (str(doc), target)
            link_count += 1
    artifacts = sorted(REPORT.glob('*')) + documents + [config, Path(__file__), OUT/'summary.json', OUT/'verification.json', OUT/'computation_receipt.json', OUT/'zero_reuse_receipt.json']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in artifacts if p.is_file()}
    write_json(receipt, {'passed': True, 'main_rows': len(rows), 'datasets': len(datasets),
                        'validation_records': len(details), 'scoring_views': len(views),
                        'local_document_links_checked': link_count,
                        'no_new_model_or_embedding_runs': True, 'artifact_sha256': hashes})
    print(json.dumps({'passed': True, 'main_rows': len(rows), 'datasets': len(datasets),
                      'local_document_links_checked': link_count}, ensure_ascii=False))


if __name__ == '__main__':
    main()
