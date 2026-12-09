"""Update only current navigation; preserve frozen scientific assets and system implementation."""
from pathlib import Path
import json,hashlib
ROOT=Path.cwd();OUT=ROOT/'results/rp1_generation_controls_v17'
prior=json.loads((OUT/'concurrent_navigation_changes.json').read_text())['preupdate_sha256']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in prior.items():assert sha(ROOT/name)==h,('Concurrent navigation change',name)
texts={name:(ROOT/name).read_text() for name in prior}
def once(name,old,new):
    assert texts[name].count(old)==1,(name,old[:90],texts[name].count(old))
    texts[name]=texts[name].replace(old,new,1)
once('README.md','## 从哪里开始\n','## 从哪里开始\n\n- **当前对照与结论：**[v17生成未标记对照](results/rp1_generation_controls_v17/report.md)、[全方法证据综合](results/rp1_generation_controls_v17/benchmark/report.md)。新增4712份未标记对照；整理23种观测方法的763份既有成品，区分自然波动、额外差异和生成质量。系统按用户决定暂缓后续开发。\n')
texts['README.md']=texts['README.md'].replace('[最新进度](results/rp1_boundary_validation_v14/literature_progress.csv)','[最新进度](results/rp1_generation_controls_v17/benchmark/literature33_status.csv)').replace('当前顺序见v16与研究路线','当前顺序见v17与研究路线')
once('docs/README.md','并推进水印系统。','本轮只推进RP1研究证据。')
once('docs/README.md','| 要解决的问题 | 文档 |','2026-10-20已完成[v17对照与综合](RP1_Control_and_Benchmark_Synthesis_v17.0.md)：新增4712份未标记对照；用现有结果整理23种方法的条件结论，不新增观测嵌入或固定重建。\n\n| 要解决的问题 | 文档 |')
once('docs/README.md','|---|---|\n','|---|---|\n| 当前生成自然波动与全方法研究结论 | [v17说明](RP1_Control_and_Benchmark_Synthesis_v17.0.md)、[对照报告](../results/rp1_generation_controls_v17/report.md)、[综合报告](../results/rp1_generation_controls_v17/benchmark/report.md) |\n')
once('results/README.md','| 同成品检测与科学用途联结（最新） |','| 未标记对照与现有全方法综合（最新） | [rp1_generation_controls_v17](rp1_generation_controls_v17/README.md)：4712份新未标记C、独立参照／子表敏感性；23方法763份既有成品、3052用途、1012重建证据综合 |\n| 同成品检测与科学用途联结 |')
texts['docs/Project_Architecture.md']+='\n## v17未标记对照与全方法证据综合\n\n[结果目录](../results/rp1_generation_controls_v17/README.md)中runs/保存4712组新C科学数组与来源，44份原生C留存；旧U/M和检测以哈希关联。benchmark/保存23种观测方法的条件、用途、固定重建和33项状态索引，未复制原成品或新增观测实验。figures/保存PNG/PDF，navigation_before/保存本轮导航前快照。\n\n运行、统计和综合分别为[generation_controls_v17.py](../scripts/rp1/generation_controls_v17.py)、[report_generation_controls_v17.py](../scripts/rp1/report_generation_controls_v17.py)、[synthesize_benchmark_v17.py](../scripts/rp1/synthesize_benchmark_v17.py)；[协议说明](RP1_Control_and_Benchmark_Synthesis_v17.0.md)与[核验](../results/rp1_generation_controls_v17/verification.json)限定样本单位、比较条件和外推范围。现有系统实现保留，本轮只推进RP1研究。\n'
once('docs/RP1_Research_Overview.md','版本：3.20','版本：3.21')
once('docs/RP1_Research_Overview.md','优先统一契约与只读证据导入，分别登记结果导入、已登记实验复算和新输入运行能力；系统通用接口仍待实现，不作为独立新算法贡献。','已有[系统实施记录v0.2](Watermark_System_Implementation_v0.2.md)登记契约、证据导入及代表样例复算；方法操作、独立检测和新输入仍待接入。本轮只推进RP1研究，系统实现不作为独立新算法贡献。')
once('docs/RP1_Research_Overview.md','### 数据的共同特征与支持边界','生成分支的比较补充[v17独立未标记对照协议](RP1_Control_and_Benchmark_Synthesis_v17.0.md)：原U/M配对结果保持、相对独立参照C的分布差异、生成器本身质量分别解释；不将自然波动用作业务容差。当前全方法证据入口为[v17综合报告](../results/rp1_generation_controls_v17/benchmark/report.md)，原v7报告保留历史身份。\n\n### 数据的共同特征与支持边界')
texts['docs/RP1_Research_Overview.md']=texts['docs/RP1_Research_Overview.md'].replace('[33项进度](../results/rp1_boundary_validation_v14/literature_progress.csv)','[33项进度](../results/rp1_generation_controls_v17/benchmark/literature33_status.csv)').replace('当前[统一适用性报告](../results/rp1_evidence_synthesis_v7/report.md)','历史[统一适用性报告v7](../results/rp1_evidence_synthesis_v7/report.md)')
name='docs/RP1_Experimental_Results_Overview.md'
once(name,'最后更新：2026-10-19（Asia/Shanghai）。版本：1.27','最后更新：2026-10-20（Asia/Shanghai）。版本：1.28')
section="""## 最新：生成未标记对照与全方法结论 v17

已完成[对照报告](../results/rp1_generation_controls_v17/report.md)、[全方法综合](../results/rp1_generation_controls_v17/benchmark/report.md)和[协议说明](RP1_Control_and_Benchmark_Synthesis_v17.0.md)。新增4712份未标记C，覆盖全部v16旧U/M对；无新加水印嵌入、模型训练或检测校准。主比较为共享独立参照的D(M,C)−D(U,C)，原D(U,M)及旧用途判定保留。

| 热带地点2的已测配置 | MHW额外分布距离均值及逐项95%区间（天） | 解释 |
|---|---|---|
| MUSE m4 | 0.038 [−0.052, 0.141] | 接近0但不证明等价；自然表波动与旧科学距离同时解释 |
| TableMark gap1，原16身份 | −0.002 [−0.021, 0.017] | 地点2差异小；地点3为0.298 [0.180, 0.419]，不能统一判无影响 |
| TabWak clone2 | 2.211 [2.046, 2.399] | 相对独立参照仍有额外差异，检测不足继续保留 |
| TimeWak h8 | 0.922 [0.762, 1.096] | 固定生成器下仍有额外差异，原生行数与其他三项不同 |

“天”是年度天数W1和逐日发生比例L1最大值的距离单位，不等于事件移动天数；区间未作多配置同时保证。完整72用途、504指标、180子表与576容差对照全部保存。地点2的年度MHW未标记W1在四分之一子表均增大；子表不是新嵌入或小表检测验证。生成器质量仍需独立判断，自然波动不成为接受阈值。

现有观测证据综合覆盖全部23种、763成品、3052用途、1012固定重建；开发264、冻结选择后测试219、补充验证280分别保存。173条比较条件与692条用途汇总保留载荷、信息访问、预算、成本和缺失依据；1012条连续重建的未指定默认判定仍为空。33项维持23观测＋4生成＋1TIN＋5机制待查。

[核验](../results/rp1_generation_controls_v17/verification.json)全量检查4712三元组与6512地点结果；44份新C重生成和44对旧U/M科学重放一致，5项测试通过，9482份旧清单非导航文件未变。系统后续开发暂缓；下一步优先组织论文主张与证据，再按生成器时间结构等明确缺口设计补充验证。

## 同成品检测与科学用途联结 v16"""
once(name,'## 最新：同成品检测与科学用途联结 v16',section)
# The v16 next-step sentence is retained as historical context, with completion explicitly marked.
texts[name]=texts[name].replace('下一步优先增加无水印—无水印对照','v16当时提出的下一步：增加无水印—无水印对照')
name='docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md'
once(name,'内容版本1.19','内容版本1.20')
old='下一步优先补无水印—无水印对照与生成质量诊断，解释自然生成波动、表大小和时间尺度偏差；保留检测不足的失败对照，不在本批测试上继续调参。'
new='[v17未标记对照与证据综合](RP1_Control_and_Benchmark_Synthesis_v17.0.md)已新增4712份未标记C，区分独立表波动与额外分布差异；同时整理全部23种的763份成品、3052用途、1012固定重建。当前优先把条件结论、机制案例与边界组织为论文主表；生成器时间结构质量另按明确主张设计开发验证，5项机制缺口保留。系统后续开发暂缓。'
once(name,old,new)
texts[name]=texts[name].replace('Version Label: rp1_objective_route_v1.17','Version Label: rp1_objective_route_v1.20').replace('Updated: 2026-10-19','Updated: 2026-10-20')
texts[name]=texts[name].replace('同成品科学联结由[v16报告](RP1_Generation_Usefulness_Linkage_v16.0.md)更新','同成品科学联结由[v16报告](RP1_Generation_Usefulness_Linkage_v16.0.md)、独立对照与全方法结论由[v17报告](RP1_Control_and_Benchmark_Synthesis_v17.0.md)更新')
texts[name]=texts[name].replace('v16已全量联结；补无水印—无水印生成波动对照和质量诊断，新的检测／模型改动另立开发与验证批次','v17已完成全量未标记对照与子表敏感性；优先整理条件主张，生成器时间质量与新的模型／检测改动另立开发验证')
lines=texts[name].splitlines()
for i,line in enumerate(lines):
    if line.startswith('| 系统真实需求与实现（5）'):
        lines[i]='| 系统真实需求与实现（5） | 有来源的需求与可使用研究资产 | [实施记录v0.2](Watermark_System_Implementation_v0.2.md)已有契约、证据目录及三个代表样例复算 | 方法操作、独立检测与新输入待接入，业务需求仍待核实 | 系统状态由专门记录维护，本轮只整理RP1研究证据 |'
    if line.startswith('| **当前优先：自然生成波动与质量诊断**'):
        lines[i]='| **已完成：未标记对照及现有证据综合v17** | 4712份新C、独立参照、年度指标子表敏感性；全23方法条件与用途表 | [对照报告](../results/rp1_generation_controls_v17/report.md)、[综合报告](../results/rp1_generation_controls_v17/benchmark/report.md)；不新增观测嵌入，不把自然波动当容差 |\n| **当前优先：研究结论与缺口驱动验证** | 将六条主张、全方法主表、阈值／时间案例和生成边界组织成论文结果；生成器质量另行设计验证 | 先明确希望支持的科学主张，再确定训练种子／年份数量；五项机制证据继续按原队列查证 |'
    if line.startswith('| **系统S0—S5**'):
        lines[i]='| **系统S0—S5：本轮不推进** | 既有契约、证据目录与代表样例复算保留；方法操作／独立核验待接入 | 系统状态见[实施记录v0.2](Watermark_System_Implementation_v0.2.md)，本轮无系统开发 |'
texts[name]='\n'.join(lines)+'\n'
texts[name]=texts[name].replace('当前实施顺序已由上表及v14／v15／v16落实情况更新','当前实施顺序已由上表及v14—v17落实情况更新')
texts[name]=texts[name].replace('当前优先解释自然生成波动与生成质量差异，5项来源缺口另行保留。','v17已增加独立未标记对照和子表分析，并整理全方法证据；当前优先组织论文结论，生成器质量与5项来源缺口分别保留。')
obj=json.loads(texts['configs/project_layout.json'])
obj['updated']='2026-10-20'
obj['current_experiments'].append(dict(id='rp1_generation_controls_v17',runner='scripts/rp1/generation_controls_v17.py',
 configuration='configs/rp1/generation_controls_v17/protocol.json',results='results/rp1_generation_controls_v17',
 report='results/rp1_generation_controls_v17/report.md',verification='results/rp1_generation_controls_v17/verification.json',
 synthesis_runner='scripts/rp1/synthesize_benchmark_v17.py',benchmark_synthesis='results/rp1_generation_controls_v17/benchmark/report.md',
 experimental_identity='4712 new unmarked controls only;old marked/detection immutable;observational synthesis reuses 763 artifacts/1012 reconstructions'))
texts['configs/project_layout.json']=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
name='configs/rp1/rp1_current_baseline_scope.json';obj=json.loads(texts[name])
obj['updated']='2026-10-20';obj['current_generation_controls_results']='results/rp1_generation_controls_v17'
obj['current_generation_controls_protocol']='configs/rp1/generation_controls_v17/protocol.json'
obj['current_benchmark_synthesis']='results/rp1_generation_controls_v17/benchmark'
obj['independent_branches_status']['progress']='results/rp1_generation_controls_v17/benchmark/literature33_status.csv'
obj['independent_branches_status']['generation_scientific_controls']='results/rp1_generation_controls_v17/summary.json'
assert len(obj['active_methods'])==23
texts[name]=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
changes={}
for name,h in prior.items():assert sha(ROOT/name)==h,('Concurrent change before write',name)
for name,text in texts.items():
    p=ROOT/name;p.write_text(text);changes[name]=dict(before_sha256=prior[name],after_sha256=sha(p))
(OUT/'navigation_changes.json').write_text(json.dumps(dict(updated='2026-10-20',scope='Only research navigation;existing system implementation preserved',files=changes),ensure_ascii=False,indent=2)+'\n')
print('UPDATED',len(changes),'navigation files')
