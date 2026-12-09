"""Publish verified task audit to current indexes; keep frozen historical evidence intact."""
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_task_quality_audit_v1'
REPORT=ROOT/'reports/rp1_task_quality_audit_v1'


def main():
    verification=json.loads((OUT/'verification.json').read_text())
    assert verification['passed']
    assert hashlib.sha256((REPORT/'use_impact_main_table_audited.csv').read_bytes()).hexdigest()==verification['main_table_sha256']
    docs=[ROOT/'CURRENT.md']+[ROOT/'docs'/n for n in ['RP1_Benchmark_Overview_Current.md','RP1_Applicability_Conditions_Current.md','RP1_Evaluation_Design_v1.md','RP1_Benchmark_Master_Plan.md']]
    for path in docs:
        old=path.read_text()
        old=re.sub(r'\n<!-- task-quality-audit-v1 -->.*?<!-- /task-quality-audit-v1 -->\n','\n',old,flags=re.S)
        title,body=old.split('\n',1)
        prefix='' if path.name=='CURRENT.md' else '../'
        root=prefix+'reports/rp1_task_quality_audit_v1/'
        banner=f'''
<!-- task-quality-audit-v1 -->
**当前更新：21数据集任务基线审查、比较条件筛选与必要元数据修复已完成。**

[本轮报告]({root}report.md) · [651行审查后用途主表]({root}use_impact_main_table_audited.csv) · [21项任务基线]({root}task_baseline_quality.csv) · [422组合比较资格]({root}comparison_eligibility.csv)

| 审查内容 | 完成结果 |
|---|---|
| 原始任务 | 9个单标签分类、1个多标签分类、10个回归/重建均优于训练集简单参照；5个时序预测也优于对应持久性参照；OISST按事件诊断单列 |
| 明确限制 | Shuttle有4类、Gas Sensor有1类召回为0；PDEBench仅4条验证轨迹；64个组合的局部评分存在类别/预测/参照限制 |
| 可比较结果 | 422已评价组合分188组；285个有同条件方法可比较，137个单列；检测失败仍保留，不按结果筛选 |
| 实际修复 | 补齐51条比较元数据，包括用途知情、原始数据等价侧信息、ECG原始幅度统计以及Shehab容量配置预算 |
| 验证 | 核查{verification['counts']['source_hashes']}项来源哈希、1266条验证的校准阈值绑定；原651行测量与判定字段不变 |
| 新实验 | 无新嵌入、重训、任务模型推理或攻击 |

超过简单参照仅说明具有基本任务能力，不是领域最佳模型或用途可用性证明。同条件分组与任务证据充分程度分列；不同消息量、输入支持和负例协议不混合排名。低召回属于现有固定模型的局限，本轮未在验证集上选择替代模型。

以下保留之前批次记录；最新任务审查与比较资格以上方入口为准。
<!-- /task-quality-audit-v1 -->
'''
        path.write_text(title+'\n'+banner+body)
    path=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json'
    scope=json.loads(path.read_text())
    scope.update(task_quality_audit_evidence='reports/rp1_task_quality_audit_v1/report.md',
                 task_quality_audit_main_table='reports/rp1_task_quality_audit_v1/use_impact_main_table_audited.csv',
                 current_comparison_eligibility='reports/rp1_task_quality_audit_v1/comparison_eligibility.csv',
                 use_impact_current_table='reports/rp1_task_quality_audit_v1/use_impact_main_table_audited.csv')
    path.write_text(json.dumps(scope,ensure_ascii=False,indent=2)+'\n')
    # Check newly introduced links only; older documents contain retained historical anchors.
    count=0
    for doc in docs+[REPORT/'report.md']:
        text=doc.read_text()
        if doc in docs:
            text=text.split('<!-- task-quality-audit-v1 -->',1)[1].split('<!-- /task-quality-audit-v1 -->',1)[0]
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if target.startswith(('https:','http:','#')): continue
            assert (doc.parent/target).exists(), (str(doc),target)
            count+=1
    artifacts=docs+[path,Path(__file__),OUT/'summary.json',OUT/'verification.json']+list(REPORT.iterdir())
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts if p.is_file()}
    receipt=dict(passed=True,local_links_checked=count,artifacts_sha256=hashes,
                 historical_experiments_modified=False,main_rows=651)
    (OUT/'delivery_check.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(passed=True,local_links_checked=count,main_rows=651)))


if __name__=='__main__': main()
