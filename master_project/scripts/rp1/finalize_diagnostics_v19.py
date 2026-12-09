"""Publish checked v19 navigation and bounded delivery manifest, preserving prior evidence."""
import json,re,shutil
from pathlib import Path
import diagnostics_v19 as d
from diagnostics_v19 import ROOT,OUT,read,dump,sha
def patch():
    for name in ['verification_G1.json','verification_G2.json','verification_sources.json']:
        assert read(OUT/name)['status']=='VERIFIED'
    docs='RP1_Temporal_and_POD_Diagnostics_v19.0.md'
    changes={}
    def change(name,transform):
        p=ROOT/name;before=p.read_text();after=transform(before)
        assert after!=before,name
        backup=OUT/'navigation_before'/name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,backup)
        p.write_text(after);changes[name]=dict(before_sha256=sha(backup),after_sha256=sha(p))
    change('README.md',lambda x:x.replace('## 从哪里开始\n','## 从哪里开始\n\n- **最新补充分析已完成：**[v19时间结构与共同位置评分](docs/'+docs+')、[结果报告](results/rp1_temporal_pod_diagnostics_v19/report.md)。全量4,712组生成三元组诊断与121份固定POD成品对照完成；原始模型和检测不变，无新增独立样本。\n',1))
    change('docs/README.md',lambda x:x.replace('当前推进顺序为S3完整窗口案例与同成品报告；新输入、嵌入和独立核验仍待接入。','上述为系统历史实施状态；后续系统开发按用户决定暂缓，当前推进RP1研究。新输入、嵌入和独立核验仍待接入。').replace('|---|---|\n','|---|---|\n| 查看最新生成时间/事件诊断与POD共同评分对照 | [v19说明]('+docs+')、[完整结果](../results/rp1_temporal_pod_diagnostics_v19/report.md)、[论文增补表](../results/rp1_temporal_pod_diagnostics_v19/paper/README.md) |\n',1))
    change('results/README.md',lambda x:x.replace('|---|---|\n','|---|---|\n| 最新生成时间/事件与POD共同评分分析 | [v19结果](rp1_temporal_pod_diagnostics_v19/report.md)：全4,712组三元组诊断、121份成品共同位置对照；无新增独立样本 |\n',1).replace('未标记对照与现有全方法综合（最新科学对照）','未标记对照与现有全方法综合（v17原科学对照）'))
    change('docs/Project_Architecture.md',lambda x:x+'\n## v19 时间结构与共同评分补充分析\n\n'
        '入口为['+docs+']('+docs+')；结果位于[results/rp1_temporal_pod_diagnostics_v19](../results/rp1_temporal_pod_diagnostics_v19/report.md)。'
        'generation/保存全量旧成品重放的时间与事件诊断；pod/保存固定POD的共同位置评分；paper/与figures/用于论文增补；旧原生数据没有重复保存。'
        '执行、汇总、绘图、核验代码为scripts/rp1中的diagnostics_v19.py及同版本前缀脚本，冻结配置位于configs/rp1/temporal_pod_diagnostics_v19/protocol.json。\n')
    change('docs/RP1_Research_Overview.md',lambda x:x.replace('版本：3.22','版本：3.23').replace('版本3.22','版本3.23')+
        '\n### v19：C4/C5的证据缺口补充已完成\n\n'
        '[G1/G2结果]('+docs+')覆盖全部4,712组既有生成三元组，以及121份成品的363条固定POD结果。'
        '生成端分别分析U/C已有的时间与事件差异和M附加变化；重建端在共同评分位置与权重下保留全部配对结果。'
        '共同位置分析发现部分比较方向会改变，三者27格点交集只作局部诊断。原模型、检测与独立样本数不变。'
        '下一步将此证据纳入C4/C5论文表述；跨训练种子、新年份、跨领域与业务适用性仍按相应证据缺口单独安排。\n')
    intro='## 最新补充分析：时间结构、事件质量与共同评分位置 v19\n\n'
    intro+='[v19说明]('+docs+')与[完整报告](../results/rp1_temporal_pod_diagnostics_v19/report.md)落实原G1/G2。4,712组U/M/C全部原生哈希一致，补算时间相关、季节项分解与完整事件分布；40条真实地点—年度记录仅作气候背景。121份成品的363条固定POD结果复算一致，新增1,815条评分、1,089条配对对照。\n\n'
    intro+='统一评分位置后仍存在观测条件差异，但部分比较方向反转。2022年随机seed11与块缺测的108格点共同评分中，27/81份成品的输出RMS关系相对各自评分区发生反转；这是异质配置覆盖计数，不是优越性概率。27格点三者交集仅支持局部解释。无新增训练、独立嵌入或检测校准。\n\n'
    change('docs/RP1_Experimental_Results_Overview.md',lambda x:x.replace('版本：1.29','版本：1.30').replace('## 最新论文材料：',intro+'## 论文材料：',1).replace('补充计划尚未执行。优先G1生成器时间质量诊断和G2共同评分支持分析；后者输入预检发现三掩膜共同隐藏格点仅27，不能当全海域证据。','v18阶段补充计划尚未执行；其中G1/G2已由上方v19完成。三掩膜共同隐藏格点仅27，仍不能当全海域证据。'))
    old='补充计划与输入预检已登记，未运行补充实验。当前优先G1生成器时间质量诊断、G2共同评分支持分析；5项机制缺口继续按来源推进。'
    new='补充计划与输入预检已登记。[v19时间/事件与共同评分分析]('+docs+')已完成G1/G2：全4,712组生成三元组、121份固定POD成品均纳入。当前优先将新增证据写入C4/C5结果与讨论；G3资料缺口及5项机制缺口继续按来源推进，跨训练/新年份只在需要更强主张时另定协议。'
    change('docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md',lambda x:x.replace('内容版本1.21','内容版本1.22').replace('rp1_objective_route_v1.21','rp1_objective_route_v1.22').replace(old,new).replace('v18已形成论文主表/主张/边界；先做G1现有生成质量诊断与G2共同支持分析，新的模型／检测改动另立开发验证','v19已完成G1/G2；将时间/事件质量和共同位置对照并入C4/C5，新的模型／检测改动另立开发验证').replace('| **当前优先：G1/G2缺口分析** | 生成器时间质量诊断、POD共同评分支持敏感性；G3补误差来源，G5查核心机制 | 先冻结分析对象/支持集；27格点交集不外推全海域。G4训练种子/年份和G6新领域仅在扩大主张时启动 |','| **G1/G2已完成，当前并入论文C4/C5** | v19全生成诊断与POD共同位置对照已核验；G3补误差来源，G5查核心机制 | 保留27格点局部边界和真实气候期差异；G4训练种子/年份和G6新领域仅在扩大主张时启动 |').replace('v18已完成论文主表与案例组织，当前优先G1/G2具体缺口分析，5项机制来源继续查证。','v18已完成论文主表与案例组织，v19已完成G1/G2具体缺口分析；当前将C4/C5新增证据写入论文，5项机制来源继续查证。').replace('重建方面，后续若要进一步归因不同掩膜结果，应先固定共同评分支持集以区分观测变化与评分区域变化；这属于证据缺口驱动的候选对照，尚未执行。','重建方面，v19已在固定共同评分位置下完成配对对照，区分观测条件与评分区域变化；其27格点三者交集仍只作局部诊断，不能据此推全海域排名。')+
        '\n## v19后的当前执行顺序\n\n'
        'G1/G2已完成计算、全量覆盖与核验，不再作为尚未启动项。先将v19时间/事件和共同评分表纳入C4/C5论文结果、反论点与适用边界；G3公开资料来源缺口单独补齐。'
        '若要提高到跨训练或新年份稳定性结论，再按G4先定目标和独立验证规模；不以自动增加重复替代明确主张。系统后续开发继续暂缓。\n')
    change('docs/RP1_Paper_Results_and_Validation_Plan_v18.0.md',lambda x:x.replace('## Material Passport', '后续执行状态：原计划中的G1/G2已由[v19补充分析](RP1_Temporal_and_POD_Diagnostics_v19.0.md)完成。以下v18实验计数与计划保留当时状态；新增证据见v19，不回写冻结表格。\n\n## Material Passport',1))
    def layout(x):
        data=json.loads(x);data['updated']='2026-10-20'
        data.setdefault('current_experiments',[]).append(dict(id='rp1_temporal_pod_diagnostics_v19',runner='scripts/rp1/diagnostics_v19.py',
            configuration='configs/rp1/temporal_pod_diagnostics_v19/protocol.json',results='results/rp1_temporal_pod_diagnostics_v19',
            report='results/rp1_temporal_pod_diagnostics_v19/report.md',detection_identity='Existing v13-v17 results;all4712triplets and121PODproducts;new analysis only,no new independent trials'))
        return json.dumps(data,ensure_ascii=False,indent=2)+'\n'
    change('configs/project_layout.json',layout)
    dump(OUT/'navigation_changes.json',changes)
    return changes
def delivery():
    dump(OUT/'delivery_check.json',dict(status='CHECKING',created_utc=d.now()))
    nav=read(OUT/'navigation_changes.json')
    # Only new local links are gate-checked; legacy navigation is kept intact.
    pages=[OUT/'report.md',OUT/'README.md',OUT/'paper/README.md',ROOT/'docs/RP1_Temporal_and_POD_Diagnostics_v19.0.md']
    targets=[];missing=[]
    for p in pages:
        for url in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in url or url.startswith('#'):continue
            f=(p.parent/url.split('#')[0]).resolve();targets.append(str(f))
            if not f.exists():missing.append(dict(page=str(p),link=url))
    assert not missing,missing
    files=[p for p in OUT.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(OUT).parts and p.name not in ['delivery_manifest.json','delivery_check.json']]
    files += list((ROOT/'scripts/rp1').glob('*diagnostics_v19.py'))+[ROOT/'configs/rp1/temporal_pod_diagnostics_v19/protocol.json',pages[-1]]
    files += [ROOT/name for name in nav]
    files=list(dict.fromkeys(files))
    manifest={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    dump(OUT/'delivery_manifest.json',dict(created_utc=d.now(),files=manifest))
    dump(OUT/'delivery_check.json',dict(status='VERIFIED',files=len(files),bytes=sum(v['bytes'] for v in manifest.values()),
        local_links_checked=len(targets),missing_links=0,source_files=read(OUT/'verification_sources.json')['unchanged_source_files'],
        G1_physical_triplets=4712,G2_products=121,G2_common_support_score_rows=1815,new_independent_trials=0,
        new_training=0,new_detection_calibration=0,manifest_sha256=sha(OUT/'delivery_manifest.json')))
    print('DELIVERED',len(files),'files',flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['navigation','delivery']);args=p.parse_args()
    if args.stage=='navigation':patch()
    else:delivery()
