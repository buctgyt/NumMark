"""Update current entry points and validate joins, links and delivery hashes."""
from pathlib import Path
from collections import Counter
import json,re,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import review_hydraulic_joint_v3 as review
read,write,sha=review.read,review.write,review.sha
OUT,REPORT=review.OUT,review.REPORT

def main():
    s=read(OUT/'summary.json')
    assert read(OUT/'verification.json')['passed'] and read(OUT/'reference_verification.json')['passed']
    table=review.csvread(REPORT/'attack_joint_main_table.csv');details=review.csvread(REPORT/'attack_joint_details.csv')
    index=review.csvread(REPORT/'applicability_index.csv');refs=review.csvread(REPORT/'unprocessed_reference.csv')
    assert len(table)==500 and len(details)==1500 and len(index)==651 and len(refs)==69
    assert len({(r['dataset'],r['method']) for r in index})==651
    assert {r['dataset'] for r in details}=={'D15'}
    assert sum(r['negative_cohort_matched']=='False' for r in details)==69
    assert Counter(r['evidence_batch'] for r in details)=={'v2_conventional':1380,'v3_low_strength':120}
    grouped={}
    for r in details:grouped.setdefault((r['method'],r['attack'],r['level']),[]).append(r)
    for p in table:
        rr=grouped[(p['method'],p['attack'],p['level'])]
        assert int(p['detection_pass'])==sum(r['detection_pass']=='True' for r in rr)
        assert int(p['baseline_pass'])==sum(r['baseline_detection_pass']=='True' for r in rr)
    current='''# 当前数值数据水印 benchmark

**2026-10-24：已完成检测—消息恢复—任务影响联合评价、低强度边界补充，以及同凭据未处理参考核查。**

[本轮综合报告](reports/rp1_hydraulic_joint_v3/report.md) · [651行全项目适用条件索引](reports/rp1_hydraulic_joint_v3/applicability_index.csv) · [联合曲线](reports/rp1_hydraulic_joint_v3/joint_curves.png)

| 内容 | 当前状态 |
|---|---|
| 数据与方法 | 21数值数据源；26项直接嵌入＋5项零水印 |
| 直接覆盖 | 546组合＝422已评价（含失败）＋124结构不兼容；未评价0 |
| 零水印覆盖 | 105组合＝98已评价（含失败）＋7已知编码退化预检；未评价0 |
| 常规攻击 | 仅Hydraulic；23兼容方法，原1380条四类攻击记录保留 |
| 本轮攻击补充 | 5代表方法×更新/置零×0.01/0.05/0.1/0.5%×3重复＝120条 |
| 本轮对照与核查 | 108次未水印任务预检；69条同凭据未处理检测参考 |
| 联合主表 | 500配置、1500条攻击记录；69条未处理参考另列，不计入攻击数 |
| 参考检测 | 同凭据参考12方法3/3、AK/SelfID为2/3、9方法0/3；189删除记录接收器不支持 |
| 复用 | 无新增嵌入、无重训；2q/4q保留补充诊断；零水印不做鲁棒性 |

- [546组合直接嵌入总表](reports/rp1_hydraulic_joint_v3/direct_current_main_table.csv) · [105组合零水印总表](reports/rp1_hydraulic_joint_v3/zero_current_main_table.csv)
- [500配置攻击联合主表](reports/rp1_hydraulic_joint_v3/attack_joint_main_table.csv) · [1500条逐次记录](reports/rp1_hydraulic_joint_v3/attack_joint_details.csv) · [69条未处理参考](reports/rp1_hydraulic_joint_v3/unprocessed_reference.csv)
- [统计](results/rp1_hydraulic_joint_v3/summary.json) · [实验复核](results/rp1_hydraulic_joint_v3/verification.json) · [同凭据参考复核](results/rp1_hydraulic_joint_v3/reference_verification.json)
- [研究总览](docs/RP1_Benchmark_Overview_Current.md) · [适用条件](docs/RP1_Applicability_Conditions_Current.md) · [评价设计](docs/RP1_Evaluation_Design_v1.md) · [架构](docs/Project_Architecture_Current_v6.md)

本轮核心发现：强攻击使固定分类器预测趋于单一类别，31.95%与0%由两组标签组成不同决定；低强度补充揭示“检测/恢复成功但有额外任务变化”和“任务额外变化较小但检测失败”的不同情况。同攻击对照相同不等于相对原始任务保持。69条旧50%删除记录保留历史负例协议并显式标记，不能冒充同负例实验。

范围为通用/科学数值表、真实序列与数值时空网格，排除图像、音视频、模型权重与生成数据水印。零水印独立分组。覆盖不等于全量数据逐方法处理；本轮没有增加覆盖数量。不同消息量、辅助信息、负例协议和169/64周期范围不直接混合排名。Kamran2013整体适配待补；Hamadou2011已撤出。论文和系统暂缓。

历史：[常规攻击v2](reports/rp1_hydraulic_attacks_v2/report.md)、[零水印覆盖与精度诊断](reports/rp1_zero_robust_completion_v1/report.md)、[覆盖与规模实验](reports/rp1_coverage_scale_v1/report.md)、[CoverType初批](reports/rp1_covertype_expansion_v1/report.md)、[综述核查](reports/rp1_rani2022_coverage_audit_v1/report.md)。历史冻结结果保留。
'''
    (ROOT/'CURRENT.md').write_text(current)
    banner='''
<!-- hydraulic-joint-v3 -->
当前更新（2026-10-24）：已完成120条低强度补充、108次任务对照预检与69条同凭据未处理参考。当前攻击联合表为500配置/1500条记录；覆盖规模保持21数据源、26直接＋5零水印。检测、完整消息与任务变化分列；两种输入规模不混合排名。

[本轮报告](../reports/rp1_hydraulic_joint_v3/report.md) · [全项目651行索引](../reports/rp1_hydraulic_joint_v3/applicability_index.csv) · [攻击联合主表](../reports/rp1_hydraulic_joint_v3/attack_joint_main_table.csv)。以下早期协议和结果保留为历史条件，新联合解释以本轮报告为准。
<!-- /hydraulic-joint-v3 -->
'''
    docs=[]
    for name in ('RP1_Benchmark_Overview_Current.md','RP1_Evaluation_Design_v1.md','RP1_Applicability_Conditions_Current.md'):
        path=ROOT/'docs'/name;txt=path.read_text()
        txt=re.sub(r'\n<!-- hydraulic-joint-v3 -->.*?<!-- /hydraulic-joint-v3 -->\n','\n',txt,flags=re.S)
        txt=txt.replace('最新执行：Hydraulic单数据集常规攻击主实验已完成','前批执行：Hydraulic单数据集常规攻击主实验已完成')
        head,rest=txt.split('\n',1);path.write_text(head+'\n'+banner+rest);docs.append(path)
    scope=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json';obj=read(scope)
    obj['robustness_joint_evidence']=review.rel(REPORT/'report.md')
    obj['robustness_joint_summary']=s
    obj['applicability_current_table']=review.rel(REPORT/'applicability_index.csv')
    obj['robustness_completion_policy']='Only Hydraulic; conventional v2 retained, low-strength update/zero supplement and matched59-credential unprocessed reference added. q2/q4 supplemental; zero robustness excluded. Reused50% deletion keeps its historical negative protocol.'
    write(scope,obj)
    broken=[]
    for doc in [ROOT/'CURRENT.md',REPORT/'report.md']+docs:
        for href in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if href.startswith(('http:','https:','#')):continue
            if not (doc.parent/href.split('#')[0]).exists():broken.append((review.rel(doc),href))
    assert not broken,broken
    files=[p for p in REPORT.iterdir() if p.is_file()]+[ROOT/'CURRENT.md',scope]+docs
    write(OUT/'delivery_check.json',dict(passed=True,profiles=500,attack_records=1500,reference_records=69,
        applicability_rows=651,links_checked=True,joined_counts_verified=True,
        artifacts={review.rel(p):sha(p) for p in files},publisher_sha256=sha(Path(__file__))))
    print('DELIVERY_VERIFIED',len(files),'files',flush=True)

if __name__=='__main__':main()
