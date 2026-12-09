"""Three-experiment synthesis from saved evidence. No model/embedding/detector calls.

Run with the existing llm Python environment (numpy and matplotlib).
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv, json, hashlib, math, statistics, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from overall_task_presentation_v1 import render_task_sections, write_condition_analysis
from matplotlib.colors import SymLogNorm

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_overall_comparison_v1'
DOC=ROOT/'docs/RP1_Three_Core_Experiments_Overall_Analysis.md'
MANIFEST={}

def read(p):
    p=ROOT/p; MANIFEST[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def rows(p):return list(csv.DictReader(read(p).open(encoding='utf-8-sig')))
def jread(p):return json.loads(read(p).read_text())
def write(name,rr):
    fields=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in rr:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def num(x):
    try:return float(x) if math.isfinite(float(x)) else None
    except (TypeError,ValueError):return None
def median(xs):return statistics.median(xs) if xs else None
def f(x,d=5):return f'{float(x):.{d}g}' if num(x) is not None else '—'
def rng(xs,scale=1):
    return f'{f(min(xs)*scale)}—{f(max(xs)*scale)}' if xs else '—'
def table(headers,rr):
    def esc(x):return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(esc(x) for x in r)+' |\n' for r in rr)+'\n'
def plot_save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def qualify(r):return r['native_accept_all']=='True' and r['constraints_all']=='True'
def qualified_message(r):return qualify(r) and r['payload_mode']=='provided_payload' and num(r['ber_max'])==0

def build():
    OUT.mkdir(exist_ok=True,parents=True)
    c=rows('reports/rp1_selection_guide_v2/all_method_dataset_evidence.csv')
    caps=rows('reports/rp1_selection_guide_v2/method_function_audit.csv')
    cap={r['method']:r for r in caps};methods=list(cap)
    direct=[m for m in methods if cap[m]['modifies_data']=='True']
    message=[m for m in direct if cap[m]['payload_mode']=='provided_payload']
    presence=[m for m in direct if m not in message]
    ds=sorted({r['dataset'] for r in c});names={r['dataset']:r['dataset_name'] for r in c}
    primary=[r for r in c if int(r['native_records'])]
    assert len(c)==880 and len(primary)==639 and len(message)==29 and len(presence)==5
    base={(r['dataset'],r['method']):r for r in c}
    q=[r for r in primary if qualify(r)]
    qm=[r for r in q if qualified_message(r)]
    manifest_v2=jread('reports/rp1_selection_guide_v2/source_manifest.json')
    # Check source evidence used in this report against the previous source manifest.
    verified_records=0
    for r in primary:
        for path in json.loads(r['source_records']):
            p=read(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest_v2[path],path
            verified_records+=1
    native=rows('reports/rp1_selection_guide_v2/native_verification_records.csv')
    costs=rows('reports/rp1_selection_guide_v2/cost_profiles.csv')
    cost_summary=rows('reports/rp1_selection_guide_v2/cost_summary.csv')
    attacks=rows('reports/rp1_selection_guide_v2/robustness_native.csv')
    protocol=jread('configs/rp1/covertype_robustness_repeated_v2/protocol.json')
    attack_baselines=[]
    for m,credentials in protocol['eligible'].items():
        for credential in credentials:
            path=f'results/rp1_covertype_robustness_v1/execution/{m}/none/0/r{credential}/record.json'
            rr=jread(path)
            attack_baselines.append(dict(method=m,credential=credential,ber=num(rr['positive'].get('message_ber')),
                information_bits=rr['information_bits'],coded_bits=rr['coded_bits'],side_bytes=rr['side_bytes'],
                parameters=rr['method_parameters'],source_record=path,original_gate=rr['validation']['detection_checks_pass']))
    write('experiment3_baselines.csv',attack_baselines)
    science=rows('reports/rp1_selection_guide_v2/scientific_evidence_index.csv')
    science_coverage=rows('reports/rp1_experiment2_systematic_v1/scientific_coverage.csv')
    supplemental=rows('reports/rp1_selection_guide_v2/supplementary_use_index.csv')
    zeros=rows('reports/rp1_selection_guide_v2/zero_scenarios.csv')
    stats_sources=rows('reports/rp1_experiment2_systematic_v1/statistics_source_availability.csv')
    rep=rows('reports/rp1_metrics_presentation_v2/representative_validation.csv')
    rep_attacks=rows('reports/rp1_metrics_presentation_v2/representative_attacks.csv')
    stages=rows('reports/rp1_core_findings_v1/budget_stages_rechecked.csv')
    mapping=rows('reports/rp1_core_findings_v1/receiver_ber_recalculation.csv')
    pairs=rows('reports/rp1_core_findings_v1/message_pair_comparisons.csv')
    resources=jread('reports/rp1_core_findings_v1/resource_profiles.json')
    for path in ['docs/RP1_Experiment2_Systematic_Analysis.md','docs/RP1_Core_Findings_and_Benchmark_Value.md','docs/RP1_Three_Core_Experiments_Hierarchy.md']:read(path)
    # Experiment 1. Counts are input coverage, not probabilities from credential repeats.
    method_table=[]
    for m in direct:
        rr=[r for r in primary if r['method']==m];bb=[float(r['ber_mean']) for r in rr if num(r['ber_mean']) is not None]
        method_table.append(dict(method=m,function=cap[m]['payload_mode'],evaluated_datasets=len(rr),not_evaluated=22-len(rr),
            native_rule_satisfied_datasets=sum(r['native_accept_all']=='True' for r in rr),
            partial_native_datasets=sum(r['native_accept_any']=='True' and r['native_accept_all']!='True' for r in rr),
            constraint_failed_datasets=sum(r['constraints_all']!='True' for r in rr),
            complete_message_datasets=sum(num(r['ber_max'])==0 for r in rr) if m in message else '',
            ber_mean_dataset_median=median(bb),ber_mean_dataset_min=min(bb) if bb else None,ber_mean_dataset_max=max(bb) if bb else None,
            reference_access=sorted({r['reference_access'] for r in rr}),information_bits=sorted({r['information_bits'] for r in rr}),
            implementation_limits=cap[m]['implementation_limits']))
    write('experiment1_methods.csv',method_table)
    write('all_combinations.csv',c)
    ledger=[]
    for d in ds:
        rr=[r for r in primary if r['dataset']==d]
        ledger.append(dict(dataset=d,name=names[d],evaluated=len(rr),not_evaluated=34-len(rr),
            native_and_constraints=sum(qualify(r) for r in rr),complete_message_and_constraints=sum(qualified_message(r) for r in rr),
            no_native_accept=sum(r['native_accept_any']!='True' for r in rr),
            native_mixed=sum(r['native_accept_any']=='True' and r['native_accept_all']!='True' for r in rr),
            native_all_constraints_failed=sum(r['native_accept_all']=='True' and r['constraints_all']!='True' for r in rr)))
    write('dataset_coverage.csv',ledger)
    # Quantitative BER overview: every observed message configuration, including failures.
    arr=np.full((len(message),len(ds)),np.nan)
    for i,m in enumerate(message):
        for k,d in enumerate(ds):
            v=num(base[(d,m)]['ber_mean'])
            if v is not None:arr[i,k]=100*v
    fig,ax=plt.subplots(figsize=(14,11));cm=plt.get_cmap('viridis').copy();cm.set_bad('#ddd')
    im=ax.imshow(np.ma.masked_invalid(arr),vmin=0,vmax=100,cmap=cm,aspect='auto')
    ax.set(xticks=range(len(ds)),xticklabels=ds,yticks=range(len(message)),yticklabels=message,title='Observed message BER (%) — NA in gray; not a pooled ranking')
    ax.tick_params(axis='y',labelsize=8);ax.tick_params(axis='x',labelsize=8)
    fig.colorbar(im,ax=ax,label='Mean BER over saved credentials (%)',shrink=.7)
    fig.tight_layout();plot_save(fig,'experiment1_ber')
    # Cost: all measured methods drawn separately by their common-condition group.
    last=[r for r in cost_summary if r.get('cost_status')=='observed']
    groups=defaultdict(list)
    for r in last:groups[r['cost_group']].append(r['method'])
    group_labels={g:f'C{i+1:02d}' for i,g in enumerate(sorted(groups))}
    fig,axs=plt.subplots(len(groups),2,figsize=(13,3.3*len(groups)),squeeze=False)
    for i,(g,mm) in enumerate(sorted(groups.items())):
        for m in mm:
            rr=sorted([r for r in costs if r['method']==m and r['status']=='complete'],key=lambda r:int(r['rows']))
            for col,field in enumerate(['embed_or_register_ms','detect_or_verify_ms']):
                axs[i,col].plot([int(r['rows']) for r in rr],[float(r[field]) for r in rr],'.-',label=m,linewidth=1)
        for col in range(2):
            axs[i,col].set(xscale='log',yscale='log',xlabel='Input rows',ylabel='Time (ms)',title=f'Group {group_labels[g]}: '+('embedding/registration' if col==0 else 'detection/verification'))
            axs[i,col].grid(alpha=.2)
        axs[i,1].legend(fontsize=6,ncol=2)
    fig.tight_layout();plot_save(fig,'experiment1_cost_groups')
    # Experiment 2. Evaluate absolute sizes and units; retain all qualification failures separately.
    per_task=[]
    for d,metric in sorted({(r['dataset'],r['task_metric']) for r in primary}):
        rr=[r for r in primary if r['dataset']==d and r['task_metric']==metric];qq=[r for r in rr if qualify(r)]
        raw=[v for r in qq for v in json.loads(r['represented_task']) if num(v) is not None]
        losses=[float(r['loss_max']) for r in qq]
        per_task.append(dict(dataset=d,name=names[d],metric=metric,loss_unit=rr[0]['loss_unit'],evaluated=len(rr),qualified=len(qq),
            complete_message_subset=sum(qualified_message(r) for r in qq),represented_baseline_min=min(raw) if raw else None,represented_baseline_max=max(raw) if raw else None,
            worst_saved_credential_loss_median=median(losses),loss_min=min(losses) if losses else None,loss_max=max(losses) if losses else None,
            historical_checks_not_all_satisfied=sum(r['historical_correctness_concern']=='True' for r in qq)))
    write('experiment2_dataset_tasks.csv',per_task)
    sensitivity=[]
    for cohort,ss in [('native_and_constraints',q),('plus_complete_message',qm),('plus_historical_checks',[r for r in q if r['historical_correctness_concern']!='True'])]:
        for family,rr in [('classification',[r for r in ss if r['task_metric']=='macro_f1']),('rmse',[r for r in ss if r['task_metric'].startswith('rmse')])]:
            for t in [0,.01,.1,1]:
                n=sum(float(r['loss_max'])<=t+1e-12 for r in rr)
                sensitivity.append(dict(cohort=cohort,task_family=family,threshold=t,unit='F1 percentage points' if family=='classification' else 'relative RMSE increase percent',configurations=len(rr),within=n,within_percent=100*n/len(rr) if rr else None,
                    interpretation='descriptive threshold, NOT a usability standard'))
    write('experiment2_sensitivity.csv',sensitivity)
    method_use=[]
    for m in direct:
        rr=[r for r in q if r['method']==m]
        for family,ss in [('classification',[r for r in rr if r['task_metric']=='macro_f1']),('rmse',[r for r in rr if r['task_metric'].startswith('rmse')]),('scientific',[r for r in rr if not r['task_metric'].startswith('rmse') and r['task_metric']!='macro_f1'])]:
            vv=[float(r['loss_max']) for r in ss]
            method_use.append(dict(method=m,family=family,qualified_datasets=len(ss),datasets=[r['dataset'] for r in ss],
                median_loss=median(vv) if family!='scientific' else None,min_loss=min(vv) if vv and family!='scientific' else None,max_loss=max(vv) if vv and family!='scientific' else None,
                unit='F1 percentage points' if family=='classification' else 'relative RMSE increase percent' if family=='rmse' else 'separate native units',
                source_combinations=[dict(dataset=r['dataset'],condition_group=r['condition_group'],metric=r['task_metric'],loss_max=r['loss_max'],ber_max=r['ber_max']) for r in ss]))
    write('experiment2_methods.csv',method_use)
    # Heatmaps show observation differences, not average ranks across disjoint inputs.
    for family,metricfilter,unit in [('classification',lambda r:r['task_metric']=='macro_f1','F1 loss (percentage points)'),('regression',lambda r:r['task_metric'].startswith('rmse'),'Relative RMSE increase (%)')]:
        dd=sorted({r['dataset'] for r in primary if metricfilter(r)});a=np.full((len(direct),len(dd)),np.nan)
        for i,m in enumerate(direct):
            for k,d in enumerate(dd):
                rr=base[(d,m)]
                if qualify(rr) and metricfilter(rr):a[i,k]=float(rr['loss_max'])
        extent=max(.001,np.nanmax(np.abs(a)));fig,ax=plt.subplots(figsize=(10,12))
        cm=plt.get_cmap('RdBu_r').copy();cm.set_bad('#999999')
        im=ax.imshow(np.ma.masked_invalid(a),aspect='auto',cmap=cm,norm=SymLogNorm(linthresh=.001,vmin=-extent,vmax=extent))
        ax.set(xticks=range(len(dd)),xticklabels=dd,yticks=range(len(direct)),yticklabels=direct,title='Native-rule + constraint-qualified configurations\nGray = excluded or not measured; separate comparison groups')
        ax.set_xticks(np.arange(len(dd)+1)-.5,minor=True);ax.set_yticks(np.arange(len(direct)+1)-.5,minor=True)
        ax.grid(which='minor',color='#cccccc',linewidth=.35);ax.tick_params(which='minor',bottom=False,left=False)
        ax.tick_params(axis='y',labelsize=8);fig.colorbar(im,ax=ax,label=unit+'; worst saved credential',shrink=.6)
        fig.tight_layout();plot_save(fig,'experiment2_'+family)
    # Science retains scope, provenance and all underlying metric fields. No aggregate scientific score.
    sc=[]
    for x in science_coverage:
        rr=[r for r in science if r['dataset']==x['dataset']]
        sc.append(dict(dataset=x['dataset'],name=x['dataset_name'],methods=len({r['method'] for r in rr}),metric_rows=len(rr),
            exact_primary_source_rows=sum(r['exact_primary_record_match']=='True' for r in rr),
            distinct_metrics=len({r['metric'] for r in rr}),original_coverage=x['methods'],
            source='reports/rp1_selection_guide_v2/scientific_evidence_index.csv',
            caveat='same dataset is not enough for joint watermark-science qualification; exact source/scope required'))
    write('experiment2_scientific_coverage.csv',sc)
    from overall_science_tables_v1 import build as build_science_tables
    read('scripts/rp1/overall_science_tables_v1.py')
    build_science_tables(science,names,OUT,write,num,rng,table)
    write('experiment2_supplemental_index.csv',supplemental)
    # Experiment 3: retain every registered method, including non-entry and unsupported attacks.
    attack_coverage=[]
    for m in direct:
        rr=[r for r in attacks if r['method']==m]
        status='repeated_curves_available' if rr else 'baseline_not_qualified' if m in protocol['baseline_ineligible'] else 'not_in_Forest_panel'
        attack_coverage.append(dict(method=m,status=status,eligible_credentials=len(protocol['eligible'].get(m,[])),
            attacks=sorted({r['attack'] for r in rr}),unsupported_attacks=['delete','multifaceted'] if m in ['Farfoura-PEE','Medical-CP','SCPW','SDHSW','WATERMILL'] else [],
            interpretation='baseline gate follows original frozen protocol; absence is not BER=0 or proof of universal incompatibility'))
    write('experiment3_coverage.csv',attack_coverage)
    write('experiment3_curves.csv',attacks)
    write('experiment3_parameters.csv',rep_attacks)
    write('representative_configurations.csv',rep)
    bm=[m for m in message if any(r['method']==m for r in attacks)]
    fig,axs=plt.subplots(4,4,figsize=(16,12),sharex=True,sharey=True)
    colors=dict(delete='#0072B2',update='#D55E00',replace='#009E73',zero='#CC79A7')
    for ax,m in zip(axs.flat,bm):
        for op,color in colors.items():
            rr=sorted([r for r in attacks if r['method']==m and r['attack']==op],key=lambda r:int(r['level']))
            if rr:
                xx=[int(r['level']) for r in rr]
                baseline=statistics.mean(r['ber'] for r in attack_baselines if r['method']==m)
                ax.plot([0]+xx,[100*baseline]+[100*float(r['ber_mean']) for r in rr],'.-',color=color,label=op,linewidth=1.2)
                ax.fill_between(xx,[100*float(r['ber_q10']) for r in rr],[100*float(r['ber_q90']) for r in rr],color=color,alpha=.08)
        ax.set(title=m,ylim=(-2,102),xticks=[0,10,50,90]);ax.grid(alpha=.2)
    for ax in list(axs.flat)[len(bm):]:ax.axis('off')
    handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[13].legend(handles,labels,loc='center',fontsize=12)
    fig.supxlabel('Attack strength (% of original records)',y=.01);fig.supylabel('Message BER (%)')
    fig.suptitle('Forest: all 13 message methods with qualified repeated-attack evidence\nBands: 10–90% quantiles; missing curves are unsupported, not zero error',fontsize=12)
    fig.tight_layout(rect=[.02,.04,1,.94]);plot_save(fig,'experiment3_all_ber')
    # Parameter comparisons use the same A/B records; show variation separately, not pooled with formal curves.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    config_order=[('ATBaM-adapted','1'),('ATBaM-adapted','4'),('QIM','2'),('QIM','10')]
    for i,(m,p) in enumerate(config_order):
        rr=[r for r in rep_attacks if r['method']==m and r['parameter']==p and r['level']=='50']
        for ax,op in zip(axs,['delete','update']):
            sub=[r for r in rr if r['attack']==op]
            for r in sub:
                ax.scatter(float(r['task_loss_pp_mean']),100*float(r['ber_mean']),marker='o' if r['stage']=='validation_A' else '^',color=plt.get_cmap('tab10')(i),label=m+'/'+p if r['stage']=='validation_A' else None)
            ax.set(title='50% '+op,xlabel='F1 loss vs equally attacked clean input (pp)',ylabel='Message BER (%)');ax.grid(alpha=.2)
    axs[1].legend(fontsize=8);fig.tight_layout();plot_save(fig,'experiment3_parameters')
    # Source-backed explanations remain separate from the global comparison.
    explanations=[
        dict(id='E1',finding='部分当前适配的预算处理会破坏原本可恢复的编码',evidence='Forest HGW/NSHGW/SCPW A/B: proposal BER=0, rounded BER=0; saved BER increases',level='same-input processing-stage diagnosis',boundary='does not show that every native parameter fails under the budget',source='reports/rp1_core_findings_v1/budget_stages_rechecked.csv'),
        dict(id='E2',finding='实际修改范围和辅助信息是低扰动比较的重要条件',evidence='HGW/NSHGW lower NRMSE and modified fraction than QIM in 22 same-input contrasts; complete-message subsets 10/14',level='cross-dataset descriptive comparison',boundary='parameters, redundancy and side information co-vary; not a causal effect of sparsity alone',source='reports/rp1_core_findings_v1/resource_profiles.json'),
        dict(id='E3',finding='参数调整可以改变用途结果，默认参数差异不是方法固有差异',evidence='Hydraulic A QIM 10 vs 2: BER=0 both; F1 loss 9.5pp vs 0; B no loss both',level='paired parameter comparison on two inputs',boundary='does not prove lower strength is best for every operation or dataset',source='reports/rp1_metrics_presentation_v2/representative_validation.csv'),
        dict(id='E4',finding='不同记录定位方式解释了重排与重写ID下的不同恢复结果',evidence='QIM/2 shuffle BER50/43.75%; ATBaM/1 rewrite IDs BER62.5/50%; opposite operations preserve recovery',level='controlled operation contrast plus saved decoder diagnosis',boundary='current QIM and ATBaM adapters and two Forest inputs; not all implementations',source='reports/rp1_core_findings_v1/receiver_ber_recalculation.csv'),
        dict(id='E5',finding='同一用途的不同输出需要分别检查',evidence='OISST HGW and NSHGW A/B preserve MHW membership; event category and DHW changes differ',level='paired saved-output comparison',boundary='not evidence that all scientific tasks are more sensitive than classification',source='reports/rp1_core_findings_v1/representative_rechecked.csv')]
    write('supported_explanations.csv',explanations)
    summary=dict(methods=40,datasets=22,registered=880,primary=639,message_pairs=529,native_only_pairs=110,
        qualified=len(q),qualified_exact_message=len(qm),task_family_counts=dict(Counter('classification' if r['task_metric']=='macro_f1' else 'rmse' if r['task_metric'].startswith('rmse') else 'scientific' for r in q)),
        cost_methods=len(last),cost_complete=sum(r['status']=='complete' for r in costs),cost_groups=len(groups),
        science_methods_datasets=len({(r['dataset'],r['method']) for r in science}),science_datasets=len(sc),
        science_source_matched=sum(r['exact_primary_record_match']=='True' for r in science),
        attack_methods=len(bm)+1,attack_points=len(attacks),attack_observations=sum(int(r['observations']) for r in attacks),
        attack_nonentry=Counter(r['status'] for r in attack_coverage),
        statistics_files_currently_available=sum((ROOT/r['statistics_file']).is_file() for r in stats_sources),
        verified_primary_records=verified_records,new_embeddings=0,new_training=0,new_attacks=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    render(locals())
    write_condition_analysis(ROOT,locals())
    read('scripts/rp1/overall_comparison_v1.py')
    read('scripts/rp1/overall_task_presentation_v1.py')
    (OUT/'source_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def render(v):
    globals_for_report=v
    # Keep report rendering in a separate function so all numbers come from computed tables.
    c=v['c'];primary=v['primary'];q=v['q'];caps=v['caps'];cap=v['cap'];methods=v['methods'];direct=v['direct'];message=v['message'];presence=v['presence'];names=v['names']
    mt=v['method_table'];ledger=v['ledger'];cost_summary=v['cost_summary'];costs=v['costs'];sc=v['sc'];attacks=v['attacks'];rep_attacks=v['rep_attacks'];rep=v['rep'];zeros=v['zeros'];stages=v['stages'];mapping=v['mapping'];summary=v['summary']
    def fig(name,alt):return f'![{alt}](../reports/rp1_overall_comparison_v1/{name}.png)\n\n'
    text='''# RP1：三个核心实验的整体比较与已有证据支持的解释

日期：2026-11-01。用途：导师汇报与后续论文实验分析。先展示整体差异，再解释条件。本轮不扩大方法、数据集和实验类别，不新增嵌入、模型训练、检测调用或攻击。

**研究目标：在明确输入、参数、功能与评价条件下，为数值型数据所有者选择水印方法及参数提供实验依据。** 本报告覆盖现有研究范围；实验结果尚缺失的部分明确列出，不以局部案例替代全范围比较。

## 1. 先看整体情况

| 核心实验 | 当前总体结果 | 对使用者的意义 |
|---|---|---|
| 一：兼容性与计算成本 | 40项实现、22个数据集；有失真639个组合有实测，109个未评价。消息恢复差异明显，存在原生核验通过但消息并未完整恢复的配置；33项方法有正式规模计时 | 先确认功能和输入前提，再比较相同条件下的成本；不能按未评价或辅助文件大小简单排除方法 |
| 二：数据用途影响 | 按本报告定义，362个配置满足原生正凭据核验和字段预算条件。分类与RMSE任务中，大多数已测变化很小；少数配置有明显分类下降，科学计算输出仍需单列 | 保留检测结果与用途变化两个维度；数值误差、分类分数和科学输出分别回答不同问题 |
| 三：鲁棒性与参数权衡 | Forest重复攻击包含14项方法，其中13项有消息BER；不同操作下的方法差异明显。参数收益也依赖操作类型 | 对删除、更新、置零等具体操作分别选择；不能由未攻击结果或单一强度推出总体鲁棒性 |

这里的40项是适配实现，不宣称原论文全系统完全复现。三个实验使用不同输入或配置时分开报告；只有相同成品、相同参数的结果才支持联合判断。

### 1.1 统一阅读口径

- **原生核验条件满足**：已有三份凭据分别通过各自已冻结的正凭据核验规则；只用于描述当前输入，不是对新数据的成功概率。不同历史规则保留在明细中。
- **完整消息恢复**：另检查各份成品的消息BER均为0，仅适用于接收独立指定消息的实现。AK等仍有水印检测能力，不因没有消息BER而判失败。
- **用途分析主集合**：原生核验条件满足且字段、预算检查均满足。消息BER仍随结果保留，并额外给出完整消息子集的敏感性。历史负例与其他检查未新增，保留附录；本集合不等于所有权验证已完全可靠。
- BER、任务变化、科学量误差为主要效果指标；表中的数量是覆盖范围。三份凭据不作为三个独立数据集。
- 所有平均值、中位数和图用于描述已有配置。跨不同输入、消息量和辅助信息条件不作总排名，也不对重叠两两对照计算显著性。

旧实验二报告使用“完整历史检查通过”集合，得到260个满足约束的配置；本报告正凭据核验加约束集合为362个。**这是分析口径不同，不是新实验提升了成功数量。** 同时保留更严格集合敏感性，避免隐藏差异。

完整数据集名称、来源和任务定义见[研究层级表](RP1_Three_Core_Experiments_Hierarchy.md)，40项实现说明见[功能核查](RP1_All_Method_Function_Audit_v2.md)。

### 1.2 全部22个数据集的评价范围

'''
    text+=table(['ID／数据集','有失真已评价','未评价','核验＋约束满足','其中完整消息配置'],[[r['dataset']+' '+r['name'],r['evaluated'],r['not_evaluated'],r['native_and_constraints'],r['complete_message_and_constraints']] for r in ledger])
    text+='''## 2. 实验一：兼容性与计算成本

### 2.1 全部有失真方法的总体表现

消息型29项对应529个已测组合；其余5项对应110个组合。下表的BER先对同一配置凭据求均值，再列跨已测数据集的中位数及范围；**覆盖不同、参数不同，不能按中位数直接排名。** “完整消息”不代表原生核验与字段检查也全部满足，这些条件在明细中分别保存。

'''
    text+=table(['方法','已测数据集','核验条件满足','完整消息数据集','平均BER中位数［范围］%','字段／预算未满足'],[[r['method'],r['evaluated_datasets'],r['native_rule_satisfied_datasets'],r['complete_message_datasets'] if r['function']=='provided_payload' else '不适用',f(r['ber_mean_dataset_median']*100)+' ['+rng([r['ber_mean_dataset_min'],r['ber_mean_dataset_max']],100)+']' if r['ber_mean_dataset_median'] is not None else '使用原生分数',r['constraint_failed_datasets']] for r in mt])
    text+=fig('experiment1_ber','全部消息型配置的BER矩阵')
    text+='就当前已测消息配置而言，QIM在20个输入、Gort在19个输入上完整恢复消息，显示出较广的恢复覆盖；DEM-DCT在已测4个输入上完整恢复，但其范围较窄，不能与前两者直接比较覆盖比例。ATBaM在22个输入上满足原生核验规则，但仅14个输入达到完整消息恢复，说明两项功能要求会给出不同结论。上述数量尚未加入字段约束筛选，不能直接作为推荐名单。\n\n'
    pn=[]
    for m in presence:
        rr=[r for r in v['native'] if r['method']==m]
        pn.append([m,rng([float(r['native_score']) for r in rr]),rng([float(r['frozen_threshold']) for r in rr]),rng([float(r['score_minus_threshold']) for r in rr])])
    text+=table(['无独立消息接口的方法','全部已测原生分数范围','对应冻结阈值范围','逐记录分数减阈值范围'],pn)
    text+='这些检测器的分数定义不同，只能结合各自阈值和核验规则解释；分数减阈值也不跨方法排名。某些历史规则还检查声明有效性，因此阈值差为正不必然等于全部核验条件满足。\n\n'
    text+='''**可以得出的整体结论：** 相同方法在不同输入上的恢复误差存在明显变化，方法覆盖和恢复能力需要分开看。五项无独立消息接口的方法中，AK在22个当前输入上均满足原生核验规则，B2Mark为2个、PKF为1个；TabularMark和MomentCorr没有当前输入在全部保存凭据上满足该规则。这是当前参数和实现的结果，不能解释成算法普遍无效。

具体失败原因不能从BER大小直接推断。109个未评价组合中，74个登记为表示／接口适配候选，35个仍需机制核查。它们保留为未评价，未填成BER=0或算法失败。[全880组合及条件](../reports/rp1_overall_comparison_v1/all_combinations.csv)

### 2.2 六项零水印单独呈现

输入不改变与核验有效是两项不同结果。下表的原值核验只覆盖已登记输入，不代表不同内容一定可区分；不新增零水印鲁棒性实验。

'''
    zz=[]
    for a in caps:
        if a['modifies_data']!='False':continue
        rr=[r for r in zeros if r['method']==a['method']];valid=[r for r in rr if 'degenera' not in r['status']]
        sizes=[float(n) for r in valid for n in json.loads(r['certificate_bytes'] or '[]') if num(n) is not None]
        zz.append([a['method'],a['application_goal'],len(valid),len(rr)-len(valid),sum(r['input_unchanged']=='True' for r in valid),sum(r['same_accepted_all']=='True' for r in valid),rng(sizes)])
    text+=table(['方法','核验目标','已评价','编码退化','输入不变数据集','原值核验满足数据集','证书字节范围'],zz)
    text+='''BC2009的8项编码退化是已知编码限制；其中即使存在原值匹配记录，也不重新归为有效核验。证书大小与登记范围不同，不能脱离范围比较。具体内容区分与历史反例见[零水印结果](../reports/rp1_selection_guide_v2/zero_scenarios.csv)。

### 2.3 全方法计算成本

正式规模实验使用Forest同一数值输入设置，从1,024到65,536行、10个数值字段；Shehab的1,024行容量不足，其增长起点为2,048行。共231个配置，230个完成。时间为保存计时的中位数，单位ms；初始化、辅助信息等见明细，不能将核心调用时间当作总使用成本。

按功能、消息量、原始信息访问、同一输入与预算分组，**组内比较，组间分别报告**。同组仍需保留原生冗余、实际处理范围等差异。七项无正式规模计时，不借用其他数据或方法填补。

'''
    access_names={'no_original_reference':'不访问原始参考数组','original_reference':'需要原始数组','original_equivalent_side_information':'需要原值等价辅助信息','four_private_original_center_vectors':'需要4个原始中心向量'}
    group_defs=[]
    for g,label in v['group_labels'].items():
        r=next(x for x in costs if x['comparable_cost_group']==g)
        group_defs.append([label,'零水印' if r['kind']=='zero' else '修改数值',r['information_bits'],access_names.get(r['reference_access'],r['reference_access']),len(v['groups'][g])])
    text+=table(['成本组','输入修改方式','信息位数','接收端主要条件','方法数'],group_defs)
    text+='0信息位表示没有独立消息接口，不代表没有水印；零水印组的信息位数指外部消息。零水印证书可能包含原始派生信息，因此其“不访问原始参考数组”也不等于没有原始信息开销。\n\n'
    text+=table(['方法','最大完成行数','嵌入／注册ms','检测／核验ms','嵌入增长倍数','条件组'],[[r['method'],r.get('last_rows') or '未测',f(r.get('embed_or_register_ms')),f(r.get('detect_or_verify_ms')),f(r.get('embed_growth')),v['group_labels'].get(r.get('cost_group'),'—')] for r in cost_summary])
    text+=fig('experiment1_cost_groups','全部已测方法按条件组的成本曲线')
    text+='''**整体差异及解释：** AK与ATBaM在64倍行数增长下，嵌入耗时分别约增长63.00倍与60.82倍；HGW约1.48倍，但其处理位置有16,384个数值上限。HGW的平缓曲线不能被解释成“处理全部数据仍几乎不增加成本”。同样，最大规模下NSHGW嵌入约5,547.90ms、检测约76.92ms，说明嵌入和检测阶段的成本可能明显不对称。这里只报告观测扩展性，不证明渐近复杂度。

所有方法的处理诊断、辅助信息、原始参考数据大小和计时范围保留在[成本逐配置表](../reports/rp1_selection_guide_v2/cost_profiles.csv)。成本配置与用途主表不是相同成品，不作直接联合合格判断。

## 3. 实验二：数据用途影响

'''
    text+=render_task_sections(primary,OUT)
    text+=fig('experiment2_classification','全部方法在分类任务上的变化')+fig('experiment2_regression','全部方法在RMSE任务上的变化')
    text+='''图中色阶使用对称对数刻度，以同时显示微小变化和明显下降；灰色表示未测或未进入本集合，不表示任务变化为0。图只显示输入条件下的结果，不提供跨不同条件组排名。

全部34项方法按任务类型的数值范围见[方法用途汇总](../reports/rp1_overall_comparison_v1/experiment2_methods.csv)。原模型质量也影响解释：Shuttle原macro-F1约0.32550，补充模型约0.94087；Gas原模型约0.45058，补充后约0.45377。原模型上任务不变，不等于高质量模型上也保持；补充模型另行保存，不混入上述固定模型主表。

### 3.3 科学计算与信号评价：全部12个数据集

当前科学指标包含358个不同的方法—数据集组合。评价数量和量纲不一致，因此不计算跨科学任务总分。完整指标保存值共有22,574行，其中11,906行能直接对应主任务的同一记录；其余范围、补充输入或汇总必须分别核对，不能自动继承主任务水印结果。

'''
    descriptions={
        'D04':('MHW成员／类别／连续事件；DHW累计量','QIM主输入成员变化约1.64%；HGW为0。累计量还需单独检查'),
        'D07':('固定POD重建；速度、散度、旋度','QIM速度变化RMSE约0.00175；不等于完整方程残差或守恒检验'),
        'D09':('采样分钟分表外电量','QIM电量变化RMSE约0.109 Wh；不是全天累计'),
        'D10':('完整日均值、峰值与时间','QIM最早峰时间变化16—21天；共同唯一峰条件下仅0—2天'),
        'D13':('水灰比、水胶比','QIM水胶比变化RMSE约0.00114—0.00130；不自动视为核验成功配置'),
        'D14':('合向量、主频、频谱','QIM分类评分改善，同时655—681个窗口主频输出变化'),
        'D18':('温度时间增量、相邻网格差、气压','QIM温度增量变化RMSE约0.058 K；部分旧诊断包含表示变化'),
        'D19':('流量统计、分位数、高低流量与连续事件','QIM窗口均值变化RMSE约0.003 mm/day；连续事件是另一范围'),
        'D20':('波形、差分、导联关系、固定峰与间隔','QIM分类标签可保持，II导联62—69条记录的峰序列仍变化'),
        'D21':('表达排序、Top-20集合、聚类','QIM分类F1不变，但11—14条嵌入范围记录的Top-20集合变化'),
        'D22':('标准化响应、通道排序、跨批次差异','QIM标准化响应变化RMSE约0.0058；不是原始气体波形'),
        'D25':('共同内部位置坡度、坡向','QIM坡度变化RMSE约1.03—1.05°；NSHGW约0.227—0.241°')}
    text+=table(['数据集','方法数','评价内容','已有代表结果及限制'],[[r['dataset']+' '+r['name'],r['methods'],*descriptions[r['dataset']]] for r in sc])
    text+='''上表代表值沿用[已核查实验二报告](RP1_Experiment2_Systematic_Analysis.md)及保存指标，只用于解释指标含义，不是全部方法的排名。[科学计算全方法分组阅读表](../reports/rp1_overall_comparison_v1/scientific_grouped_results.md)按指标、范围、对照和来源展示可读数值，并标出所选列缺数值的方法。全指标、单位和来源见[科学指标明细](../reports/rp1_selection_guide_v2/scientific_evidence_index.csv)及[覆盖表](../reports/rp1_overall_comparison_v1/experiment2_scientific_coverage.csv)。不同统计范围的数值不重新混合平均。

**整体结论：** 分类评分保持并不能替代波形、频谱、排序、累计量或事件结果的保持；但也没有证据把这些不同量纲的变化概括为“科学任务普遍更敏感”。有无实际影响还要依据具体用途要求。

### 3.4 数据统计量与补充任务：已有内容和缺口都保留

逐字段均值、方差曾有登记，但当前22份压缩统计明细文件均不可用。本轮不能据旧文字给出可信的全方法统计量排名，也不伪装成已经重新计算。该部分目前可报告的明确结论是**证据明细缺失**；主任务原始记录仍在，不能因此认定主任务结果失效。如果导师要求统计量成为主要比较依据，再从已有成品补算指定范围，无需重嵌入。

重新训练、异常检测、聚类、补充模型、连续事件和独立输入共544条补充用途证据全部保留在[补充评价目录](../reports/rp1_overall_comparison_v1/experiment2_supplemental_index.csv)。固定模型与重新训练分开：前者改变推理输入，后者改变训练数据后在干净测试集评价；两者不能合并计算任务保持率。旧来源表失效但原JSON仍在的情况按证据等级标注，未将所有摘要冒充已重算结果。

## 4. 实验三：鲁棒性与参数权衡

### 4.1 先说明哪些方法实际进入攻击评价

Forest正式重复攻击采用512行、10个可修改数值字段。原27项方法中，14项有攻击前符合原协议的凭据，共34组；13项未进入。另7项当前实现不在该Forest面板内，6项零水印不执行本项目鲁棒性实验。入选条件保留原协议，不因本轮展示调整重新筛选。

删除、更新、替换、置零的强度为原始记录比例，取10、30、50、70、90%；每组凭据每档使用30组配对攻击随机种子。更新使用开发集数值并保留ID；替换连同ID和标签替换；删除保留剩余ID；置零修改选中记录的可修改字段。复合攻击另有配比，不与单类强度混同。

'''
    text+=table(['方法','当前攻击状态','缺失／不支持操作'],[[r['method'],{'repeated_curves_available':'已有重复攻击结果','baseline_not_qualified':'原攻击前条件未满足','not_in_Forest_panel':'未纳入Forest面板'}[r['status']],','.join(r['unsupported_attacks']) or '—'] for r in v['attack_coverage']])
    text+='''五项方法的删除及含删除复合攻击因当前接收端位置／辅助信息对应不支持而没有曲线，未填成BER=100%或0。实际21,900条攻击记录形成300个方法—攻击—强度点；另外3,600条计划观察标为不支持。没有把这些方法从覆盖表中删除。

### 4.2 全部已测消息方法的BER曲线与固定强度对照

'''
    text+=fig('experiment3_all_ber','Forest全部13项消息方法的攻击强度与BER')
    text+='''曲线连接实测均值，不进行平滑或单调拟合；阴影是已存攻击结果的10%—90%分位范围，不是置信区间。以下50%强度便于横向阅读，不能代替整条曲线。方法的原生容量、辅助信息和攻击前误码不同，分母均是各自指定消息，不能宣称完全等冗余排名。

'''
    def ap(m,op,lev=50):return next((r for r in attacks if r['method']==m and r['attack']==op and int(r['level'])==lev),None)
    text+=table(['方法','攻击前平均BER%','删除BER%','更新BER%','替换BER%','置零BER%'],[[m,f(statistics.mean(r['ber'] for r in v['attack_baselines'] if r['method']==m)*100)]+[f(float(ap(m,op)['ber_mean'])*100) if ap(m,op) and ap(m,op)['ber_mean'] else '不支持' for op in ['delete','update','replace','zero']] for m in v['bm']])
    text+='曲线额外显示0%攻击前均值。部分方法入选时已有非零消息BER，例如SDHSW；其攻击后总误码不能全部归因于攻击。原始信息位数、编码位数、辅助信息和参数见[攻击前比较条件](../reports/rp1_overall_comparison_v1/experiment3_baselines.csv)。\n\n'
    text+='''**整体差异：** 当前配置中，QIM在50%更新下平均BER约6.42%，删除下约50.54%；ATBaM在同两类操作下约14.30%和4.06%。因此，这两项配置的相对表现随操作改变。Gort在50%删除、更新和置零下分别约0.57%、3.44%、0.57%，是这批配置中值得进一步比较的低误码候选，但未完成全部成本与用途同配置联合验证，不能据此宣布总体最佳。

AK没有独立消息BER，使用已保存的原生检测分数。50%强度下四类单攻击的平均分数均高于阈值2.2981；90%强度下删除、更新、替换、置零平均分数分别约3.291、1.305、1.217、0.969。其[原生曲线](../reports/rp1_selection_guide_v2/ak_native_robustness.png)与消息曲线分别解释，不能把分数大小跨方法排名。这些结果都条件于原协议选中的凭据和固定Forest输入。

### 4.3 参数与用途联合对照

下面为另一批Forest A/B输入上的已有代表实验；只在其内部比较，不与上面的正式曲线合并均值。ATBaM间隔4在攻击前已经有消息错误，必须带着这个事实解释攻击后结果。

'''
    pt=[]
    for m,p in [('ATBaM-adapted','1'),('ATBaM-adapted','4'),('QIM','2'),('QIM','10')]:
        rr=[r for r in rep if r['dataset']=='D24' and r['method']==m and r['parameter']==p]
        aa=[r for r in rep_attacks if r['method']==m and r['parameter']==p and r['level']=='50']
        pt.append([m+'/'+p,rng([float(r['ber']) for r in rr],100),rng([float(r['nrmse']) for r in rr]),rng([float(r['f1_loss_pp']) for r in rr]),rng([float(r['ber_mean']) for r in aa if r['attack']=='delete'],100),rng([float(r['ber_mean']) for r in aa if r['attack']=='update'],100)])
    text+=table(['配置','攻击前BER%','NRMSE','攻击前F1下降百分点','50%删除BER%','50%更新BER%'],pt)
    text+=fig('experiment3_parameters','同配置的攻击后BER与任务变化')
    text+='''图中圆点／三角分别为A/B输入；F1下降对照是施加相同操作的无水印输入，不能与未攻击原始F1混比。参数对照说明：当前QIM强度2相对10同时降低任务影响，并未在所测更新场景失去优势；删除场景二者都接近高误码。ATBaM间隔4降低NRMSE，但降低了消息覆盖与抗删除表现。这些具体结果不支持“强度越高鲁棒性必然越好”或“间隔越大必然更适用”。

## 5. 从整体差异中选出的、已有证据充分的解释

第二步已经开始：从整体差异中选择会影响方法或参数选择的问题，优先分析预算处理、记录对应关系与参数影响。详细证据、反例和最小后续动作见[条件解释分析](RP1_Condition_Explanation_Analysis.md)。以下保留已有解释概览，区分直接对照和跨数据集关联。

'''
    text+=table(['解释','支持证据','证据范围／不能推广到哪里'],[
        ['预算处理可能破坏编码关系','Forest HGW、NSHGW、SCPW的原生提案及舍入后BER为0，预算处理后出现17.19%—34.38%的错误','阶段记录直接定位当前适配处理步骤；不证明原算法所有参数都无法满足预算'],
        ['低扰动优势伴随实际修改范围和辅助信息差异','HGW、NSHGW在22个共同输入对照中均比QIM修改更少、NRMSE更低；两者均完整恢复子集分别10与14个数据集','跨数据集描述性证据；参数、冗余和辅助信息同时变化，不证明单一因素因果'],
        ['默认参数的用途劣势可被合理参数改变','Hydraulic A输入QIM强度10与2均BER=0，F1下降分别9.5与0个百分点；B输入两者均无下降','同输入参数对照；不证明低强度在全部攻击或数据上更优'],
        ['接收端位置对应方式解释操作下的恢复差异','QIM/2重排后BER50%、43.75%；ATBaM/1重排保持、重写ID后62.5%、50%；已有映射恢复诊断','指定Forest输入和当前适配；额外位置资料有条件和成本，不是免费改进'],
        ['一个计算输出保持不能替代另一个输出保持','OISST A/B中HGW和NSHGW均保持MHW成员，但事件类别与DHW变化不同；其他信号任务也有不同输出变化','是多个输出的直接观察；没有统一用途阈值，不写成整体科学不可用']])
    text+='''详细差值、反例与来源：[核心发现原报告](RP1_Core_Findings_and_Benchmark_Value.md)、[本轮解释登记](../reports/rp1_overall_comparison_v1/supported_explanations.csv)。成本中的处理上限解释由实现和保存诊断支持；尚无函数级耗时分解，因此不将其扩写为全部耗时差异的唯一原因。

## 6. 明天可以汇报什么，仍缺什么

可以明确汇报：

1. **已经具备全范围比较基础。** 现有方法在兼容性、用途变化和攻击操作下呈现不同适用条件，未评价与失败已分开。
2. **用途影响的主要结果是有量级区别的。** 多数满足当前前置条件的固定任务变化较小，明显分类下降集中于少数配置；科学输出不能由分类或全局误差代替。
3. **选择必须绑定配置和使用条件。** 预算处理、参数、修改范围、辅助信息及记录对应关系，都已有可以改变比较结果的具体证据。

不能宣称：已经找到全局最佳水印算法；所有适配完整复现原文；所有任务均有公认可用阈值；Forest攻击代表所有数值数据；选择指南已在全范围证明优于简单策略。

### 最小后续清单（解释分析已启动，尚未新增实验）

| 优先级 | 缺口 | 为什么可能改变结论 | 最小处理 |
|---|---|---|---|
| P0 | 拟进入最终选择表的配置，其用途、成本和攻击并非全部同配置 | 分别较好不意味着同一配置能同时满足需求 | 先匹配已有记录，仅对最终候选补缺失项目 |
| P0 | 参数与适配限制仍影响部分方法比较 | 默认配置劣势可能被合理调参消除；外部预算可能破坏编码 | 只为核心比较补有明确原生参数依据的共同条件对照 |
| P1 | 统计量原始明细目前缺失 | 无法支持全方法均值／方差保持排名 | 如保留为主结果，从已有成品补算，避免新嵌入 |
| P1 | 主张推广范围超过当前固定输入或Forest结构 | 同源A/B不是独立领域验证 | 按导师认可的核心结论决定少量验证；不默认扩大攻击范围 |

本轮“第一步完成”指现有三类实验已经形成完整范围的汇总与解释入口，**不表示缺失的实验数据已恢复或所有组合均已测完**。本报告与CSV、图表及复核记录对应，不再要求读者跨多个旧版本自行拼接主结果。
'''
    DOC.write_text(text)
    (OUT/'README.md').write_text('# 三个核心实验整体比较\n\n[直接阅读报告](../../docs/RP1_Three_Core_Experiments_Overall_Analysis.md)。\n\n全部CSV保留输入、方法和分析集合；图表不用于异质任务总排名。`source_manifest.json`记录本轮所用来源哈希。使用已有matplotlib环境复算：\n\n```bash\nMPLCONFIGDIR=/tmp/rp1_overall_mpl /home/gaoyutao/miniconda3/envs/llm/bin/python scripts/rp1/overall_comparison_v1.py\n```\n\n本脚本只读既有实验，不调用嵌入、检测、训练或攻击。\n')

if __name__=='__main__':build()
