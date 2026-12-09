#!/usr/bin/env python3
"""Descriptive figures from frozen RP1 results; never embeds or trains."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rp1_empirical_mpl')
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_empirical_figures_v1'
OUT.mkdir(parents=True, exist_ok=True)
(OUT/'verification.json').write_text('{"status": "RUNNING"}\n')
SOURCES = {
    'conditions': 'reports/rp1_conditional_analysis_v1/experiment1_all_conditions.csv',
    'zero': 'reports/rp1_conditional_analysis_v1/experiment1_zero_conditions.csv',
    'catalog': 'reports/rp1_selection_tables_v3/owner_methods.csv',
    'tasks': 'reports/rp1_selection_tables_v3/user_results.csv',
    'science': 'reports/rp1_experiment2_defined_results_v1/summaries.csv',
    'attacks': 'reports/rp1_fair_validation_v1/attack_summary.csv',
    'observations': 'reports/rp1_fair_validation_v1/attack_observations.csv',
    'baseline': 'reports/rp1_fair_validation_v1/validation_results.csv',
}
def read(name):
    with (ROOT / SOURCES[name]).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

def num(r, k):
    return float(r[k])

def passed(r):
    return r['native_accept_all'] == 'True' and r['constraints_all'] == 'True'

def complete(r):
    return passed(r) and num(r, 'ber_max') == 0

def save(fig, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'{name}.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)

for weight in ['Regular', 'Bold']:
    font_manager.fontManager.addfont(str(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf'))
plt.rcParams.update({'font.family': 'Noto Sans SC', 'font.size': 10,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42,
                     'svg.fonttype': 'path', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold'})

all_rows, zeros, catalog, tasks, science = [read(x) for x in ['conditions', 'zero', 'catalog', 'tasks', 'science']]
datasets = sorted({r['dataset'] for r in all_rows})
names = {r['dataset']: r['dataset_name'] for r in all_rows}
names['D25'] = 'DEM'
order = [r['method'] for r in catalog]
message_methods = [m for m in order if any(r['method'] == m and r['function'] in ['message', 'recipient_fingerprint'] for r in all_rows)]
lookup = {(r['method'], r['dataset']): r for r in all_rows}
assert len(lookup) == 880 and len(message_methods) == 29
checks = {}

# 1: all registered configurations; no ranking and no unmeasured-as-zero.
matrix = np.full((len(message_methods), len(datasets)), np.nan)
heat_rows = []
fig, ax = plt.subplots(figsize=(19, 14))
for i, method in enumerate(message_methods):
    for j, dataset in enumerate(datasets):
        r = lookup[method, dataset]
        measured = r['ber_mean'] != ''
        if measured:
            matrix[i, j] = 100 * num(r, 'ber_mean')
        heat_rows.append({**r, 'plot_measured': measured, 'plot_ber_percent': matrix[i,j] if measured else '',
                          'plot_native_and_constraints_pass': passed(r) if measured else ''})
cmap = plt.get_cmap('YlOrRd').copy()
cmap.set_bad('#e1e5e9')
im = ax.imshow(matrix, vmin=0, vmax=100, cmap=cmap, aspect='auto')
for i, method in enumerate(message_methods):
    for j, dataset in enumerate(datasets):
        v = matrix[i,j]
        if np.isfinite(v):
            label = '0' if v == 0 else ('<0.1' if v < .1 else f'{v:.1f}')
            ax.text(j, i, label, ha='center', va='center', fontsize=7, color='white' if v > 58 else '#18202a')
            if not passed(lookup[method, dataset]):
                ax.text(j+.32, i-.20, '×', fontsize=8, ha='center')
ax.set_xticks(range(len(datasets)), [f'{d} {names[d]}' for d in datasets], rotation=55, ha='right')
ax.set_yticks(range(len(message_methods)), message_methods)
ax.set_title('整体结果：消息恢复 BER（%）\n29 项消息／指纹方法 × 22 个数据集；保留各方法已登记参数', pad=16)
fig.colorbar(im, ax=ax, shrink=.65, label='BER（%，越低越好）')
fig.text(.12, .015, '灰色：未评价；×：至少一次原生核验或字段／预算检查未通过。数字为已有重复的平均值。\n此图描述覆盖与差异；各列包含不同消息量和辅助信息，不能直接据此形成全局排名。', fontsize=10)
fig.subplots_adjust(bottom=.22, left=.22, right=.91, top=.92)
save(fig, '01a_overall_ber_heatmap')
write('01a_overall_ber_data', heat_rows)
assert np.isfinite(matrix).sum() == 529
checks['heatmap_message_measured'] = int(np.isfinite(matrix).sum())

presence = [m for m in order if any(r['method']==m and r['function']=='presence' for r in all_rows)]
zero_methods = [r['method'] for r in catalog if r['kind']=='zero']
assert len(presence) == 5 and len(zero_methods) == 6
zero_lookup = {(r['method'],r['dataset']):r for r in zeros}
fig, axes = plt.subplots(2, 1, figsize=(19, 9), gridspec_kw={'height_ratios':[5,6]})
state_rows=[]
colors=['#e1e5e9','#d97765','#56a89b','#e3b852']
cm=ListedColormap(colors)
for ax, methods, zero in zip(axes,[presence,zero_methods],[False,True]):
    arr=np.zeros((len(methods),len(datasets)))
    for i,m in enumerate(methods):
        for j,d in enumerate(datasets):
            r=zero_lookup[m,d] if zero else lookup[m,d]
            if zero:
                s=3 if 'degenera' in r['status'] else (2 if r['same_accepted_all']=='True' else 1)
            else:
                s=2 if passed(r) else 1
            arr[i,j]=s
            state_rows.append({**r,'plot_verification_type':'原值核验' if zero else '原生核验与约束', 'plot_state':s})
    ax.imshow(arr,cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),aspect='auto')
    ax.set_yticks(range(len(methods)),methods)
    ax.set_xticks(range(len(datasets)),[f'{d} {names[d]}' for d in datasets],rotation=55,ha='right')
    ax.set_title('零水印：原值核验（不代表内容区分能力）' if zero else '未输出独立消息 BER 的方法：原生核验与约束')
axes[0].set_xticklabels([])
fig.legend(handles=[Patch(facecolor=colors[2],label='全部已有重复通过'),Patch(facecolor=colors[1],label='至少一次未通过'),Patch(facecolor=colors[3],label='编码退化')],loc='lower center',ncol=3,bbox_to_anchor=(.58,.005))
fig.subplots_adjust(left=.22,bottom=.22,hspace=.2,top=.94)
save(fig,'01b_native_zero_verification_heatmap')
write('01b_verification_data',state_rows)

# 2: maximal common-input comparison group per dataset; averages on intersection.
selected=[]
selection=[]
for d in datasets:
    groups=defaultdict(list)
    for r in tasks:
        if r['dataset']==d and r['task_metric'] in ['macro_f1','rmse'] and r['function']=='message' and r['information_bits']=='64' and r['reference_access']=='no_original_reference':
            groups[r['display_group']].append(r)
    if not groups:
        continue
    g=sorted(groups,key=lambda x:(-len(groups[x]),x))[0]
    rs=groups[g]
    assert len({r['conditions'] for r in rs})==1
    for r in rs:
        assert complete(r)==(r['candidate']=='True')
        before,after=num(r,'task_before_mean'),num(r,'task_after_mean')
        expected=100*(before-after) if r['task_metric']=='macro_f1' else 100*(after-before)/before
        assert np.isclose(expected,num(r,'loss_mean'),atol=1e-7), (d,r['method'],expected,r['loss_mean'])
    selected.extend(rs)
    selection.append({'dataset':d,'dataset_name':names[d],'group':g,'methods':len(rs),'metric':rs[0]['task_metric'],
                      'selection_rule':'largest group with message=64 bits and no original reference; ties by group ID',
                      'comparison_limit':'shared input/model/scoring/budget; actual modification, redundancy and side information differ'})
write('02_selected_groups',selection)
write('02_task_data',[{**r,'plot_complete_message_and_constraints':complete(r)} for r in selected])
method_order=['QIM','Sion','WATERMILL','Shehab','NSHGW','SDHSW','Farfoura-PEE','GAHSW','SCPW','HGW']
palette=['#c44e52','#4c72b0','#55a868','#dd8452','#8172b2','#64b5cd','#937860','#8c9e37','#da8bc3','#4f6673']
color=dict(zip(method_order,palette))
avg_rows=[]
for metric,filename,title,unit in [('macro_f1','02a_classification_task_bars','分类任务：Macro-F1 下降','F1 下降（百分点）'),('rmse','02b_regression_task_bars','回归与重建：RMSE 相对增加','RMSE 增加（%）')]:
    rs=[r for r in selected if r['task_metric']==metric]
    ds=sorted({r['dataset'] for r in rs})
    assert len(ds)==10
    common=set.intersection(*[{r['method'] for r in rs if r['dataset']==d} for d in ds])
    assert len(common)==9
    fig,axes=plt.subplots(3,4,figsize=(23,15))
    for ax,d in zip(axes.flat,ds):
        subset={r['method']:r for r in rs if r['dataset']==d}
        methods=[m for m in method_order if m in subset]
        vals=[num(subset[m],'loss_mean') for m in methods]
        errors=np.array([[max(0,num(subset[m],'loss_mean')-num(subset[m],'loss_min')) for m in methods],
                         [max(0,num(subset[m],'loss_max')-num(subset[m],'loss_mean')) for m in methods]])
        bars=ax.bar(range(len(methods)),vals,color=[color[m] for m in methods],yerr=errors,capsize=2,error_kw={'lw':.8})
        for m,bar in zip(methods,bars):
            if not complete(subset[m]):
                bar.set_hatch('///');bar.set_edgecolor('#333333');bar.set_linewidth(.5)
                ax.plot(bar.get_x()+bar.get_width()/2,bar.get_height(),marker='x',color='#333333',ms=4,ls='',zorder=4)
        ax.axhline(0,color='#333333',lw=.7)
        ax.set_xticks(range(len(methods)),methods,rotation=65,ha='right',fontsize=9)
        ax.set_title(f'{d} {names[d]} · {subset[methods[0]]["display_group"]}',fontsize=12)
        ax.set_ylabel(unit,fontsize=9)
        ax.grid(axis='y',alpha=.18)
        ax.margins(y=.18)
    ax=axes.flat[10]
    methods=[m for m in method_order if m in common]
    means=[]
    for m in methods:
        mr=[r for r in rs if r['method']==m]
        value=float(np.mean([num(r,'loss_mean') for r in mr]));means.append(value)
        avg_rows.append({'metric':metric,'method':m,'dataset_count':len(ds),'datasets':json.dumps(ds),'mean_change':value,
                         'complete_message_datasets':sum(complete(r) for r in mr),'weight':'equal per dataset; includes unsuccessful watermark configurations'})
    bars=ax.bar(range(len(methods)),means,color=[color[m] for m in methods])
    for bar in bars: bar.set_hatch('..');bar.set_edgecolor('#333');bar.set_linewidth(.4)
    ax.axhline(0,color='#333',lw=.7)
    ax.set_xticks(range(len(methods)),methods,rotation=65,ha='right',fontsize=9)
    ax.set_title('Avg：共同 9 项方法 × 10 个数据集',fontsize=12)
    ax.set_ylabel(unit,fontsize=9);ax.grid(axis='y',alpha=.18)
    axes.flat[11].axis('off')
    axes.flat[11].text(0,.92,'阅读方式\n\n正值：任务指标变差；负值：指标提高。\n误差线：已有重复的最小—最大值，非置信区间。\n斜线与 ×：原生核验、约束或完整消息恢复\n未全部满足（零高度柱也用 × 标记）。\n\n各小图单独设定纵轴范围，请读取刻度。\nAvg 对共同数据集等权平均，包含失败配置；\n不能单独用来推荐方法。\n\n同组保持输入、模型、评分范围和预算一致；\n编码冗余、实际修改量、辅助信息仍有差异。',va='top',fontsize=11,linespacing=1.6)
    fig.suptitle(title+'\n每个数据集采用方法数最多的 64-bit 共同输入条件组',fontsize=18,y=.995)
    fig.tight_layout(rect=[0,0,1,.96],h_pad=2.5,w_pad=2)
    save(fig,filename)
write('02_common_dataset_averages',avg_rows)
checks['task_groups']=len(selection)
checks['task_configurations']=len(selected)

# 3: matched task/signal scope; no pooled correlation or causal fit.
fig,axes=plt.subplots(2,2,figsize=(15,11))
scatter_rows=[]
panels=[('D15',None,None,'Hydraulic：数值扰动与分类变化'),('D14',None,None,'HAR：数值扰动与分类变化'),
        ('D14','E2-40','full_validation_numeric','HAR：分类变化与加速度频谱变化'),('D20','E2-33','full_validation','PTB-XL：分类变化与波形变化')]
for ax,(d,definition,scope,title) in zip(axes.flat,panels):
    for r in [r for r in selected if r['dataset']==d]:
        m=r['method']
        if definition:
            matches=[s for s in science if s['dataset']==d and s['method']==m and s['definition_id']==definition and s['scope']==scope]
            assert len(matches)==1,(d,m,matches)
            s=matches[0]
            assert r['display_group'] in json.loads(s['primary_groups'])
            assert set(json.loads(s['scoring_n']))==({'2947'} if d=='D14' else {'2158'})
            x,y=num(r,'loss_mean'),num(s,'change_mean')
        else:
            s={};x,y=num(r,'nrmse_mean'),num(r,'loss_mean')
        ax.scatter(x,y,s=75,facecolors=color[m] if complete(r) else 'none',edgecolors=color[m],linewidths=1.6,zorder=3)
        if m in ['QIM','Shehab','HGW']:
            offset=(5,7 if m!='Shehab' else -14)
            if d=='D15' and m=='Shehab':
                offset=(-55,12)
            ax.annotate(m,(x,y),xytext=offset,textcoords='offset points',fontsize=9)
        scatter_rows.append({**r,'plot_panel':title,'plot_x':x,'plot_y':y,'plot_complete':complete(r),
                             'science_definition':definition or '', 'science_scope':scope or '',
                             'science_scoring_n':s.get('scoring_n',''),'science_sources':s.get('sources','')})
    ax.set_title(title,fontsize=13)
    ax.grid(alpha=.2)
    if definition:
        ax.set_xlabel('Macro-F1 下降（百分点）')
        ax.set_ylabel('频谱 TV 距离（无量纲，对称对数轴）' if d=='D14' else '波形 RMSE（mV，对称对数轴）')
        ax.set_yscale('symlog',linthresh=1e-6)
        ax.axvline(0,color='#555',lw=.6)
    else:
        ax.set_xlabel('输入 NRMSE（按字段标准差归一化，对称对数轴）')
        ax.set_xscale('symlog',linthresh=1e-6)
        ax.set_ylabel('Macro-F1 下降（百分点）');ax.axhline(0,color='#555',lw=.6)
    ax.margins(x=.15,y=.2)
handles=[Line2D([],[],marker='o',ls='',color=color[m],label=m) for m in method_order]
fig.legend(handles=handles,loc='lower center',ncol=5,bbox_to_anchor=(.5,.035),fontsize=10)
fig.text(.12,.012,'实心：完整消息、原生核验与约束均满足；空心：至少一项未满足。每点为既有重复均值；未拟合跨数据集回归线。',fontsize=10)
fig.tight_layout(rect=[0,.13,1,1],h_pad=3)
save(fig,'03_metric_relationship_scatter')
write('03_metric_relationship_data',scatter_rows)
assert len(scatter_rows)==40

# 4: same Forest configurations and paired attacked-clean references.
attacks=read('attacks');obs=read('observations')
baseline=[r for r in read('baseline') if r['dataset']=='D24' and r['method'] in ['QIM','ATBaM-adapted']]
assert len(baseline)==8 and len(attacks)==32 and len(obs)==960
base={(r['method'],r['parameter'],r['stage']):r for r in baseline}
keys=['method','parameter','stage','attack','level']
obs_groups=defaultdict(list)
for r in obs:
    obs_groups[tuple(r[k] for k in keys)].append(r)
for r in attacks:
    rr=obs_groups[tuple(r[k] for k in keys)]
    assert len(rr)==30 and len({v['seed'] for v in rr})==30
    for metric in ['ber','task_loss_pp']:
        assert np.isclose(np.mean([num(v,metric) for v in rr]),num(r,metric+'_mean'))
    for q in [10,90]:
        assert np.isclose(np.percentile([num(v,'ber') for v in rr],q),num(r,f'ber_q{q}'))
    for v in rr:
        assert np.isclose(100*(num(v,'clean_f1')-num(v,'marked_f1')),num(v,'task_loss_pp'))
for method in ['QIM','ATBaM-adapted']:
    for stage in ['validation_A','validation_B']:
        rr=[r for r in baseline if r['method']==method and r['stage']==stage]
        assert len({r['input_sha256'] for r in rr})==1 and len({r['payload_sha256'] for r in rr})==1
        assert {r['information_bits'] for r in rr}=={'64'}
paired_groups=defaultdict(list)
for r in obs:
    paired_groups[tuple(r[k] for k in ['stage','attack','level','seed'])].append(r)
for rr in paired_groups.values():
    # Attack-table input_sha256 hashes attacked *watermarked* values (ym),
    # unlike validation_results' hash of the original input file.
    assert len(rr)==4 and len({r['retained_rows'] for r in rr})==1
    assert np.allclose([num(r,'clean_f1') for r in rr],num(rr[0],'clean_f1'))
write('04_parameter_attack_data',attacks)
write('04_parameter_baseline_data',baseline)
# Export observation columns used in figures, without unrelated negative-control fields.
write('04_parameter_observations',[{**{k:r[k] for k in keys+['seed','ber','clean_f1','marked_f1','task_loss_pp']},
                                    'attacked_watermarked_values_sha256':r['input_sha256']} for r in obs])
checks['paired_attack_observations_verified']=len(obs)
checks['parameter_summary_means_verified']=len(attacks)
param_colors={'QIM':{'2':'#3976af','10':'#d76a43'},'ATBaM-adapted':{'1':'#3976af','4':'#d76a43'}}
param_names={'QIM':'strength','ATBaM-adapted':'gamma'}
fig,axes=plt.subplots(2,2,figsize=(14,10))
for i,m in enumerate(['QIM','ATBaM-adapted']):
    for j,attack in enumerate(['delete','update']):
        ax=axes[i,j]
        for param,col in param_colors[m].items():
            for stage,ls,marker in [('validation_A','-','o'),('validation_B','--','s')]:
                rr=sorted([r for r in attacks if r['method']==m and r['parameter']==param and r['stage']==stage and r['attack']==attack],key=lambda r:num(r,'level'))
                b=base[m,param,stage]
                xs=[0]+[num(r,'level') for r in rr];ys=[100*num(b,'ber')]+[100*num(r,'ber_mean') for r in rr]
                ax.plot(xs,ys,color=col,ls=ls,marker=marker,label=f'{param_names[m]}={param} · {stage[-1]}')
                ax.fill_between(xs[1:],[100*num(r,'ber_q10') for r in rr],[100*num(r,'ber_q90') for r in rr],color=col,alpha=.09)
        ax.set_title(m+' · '+('删除记录' if attack=='delete' else '更新数值'))
        ax.set_xlabel('攻击强度（选中记录比例，%）');ax.set_ylabel('BER（%）');ax.set_xticks([0,10,50]);ax.set_ylim(-2,65);ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2)
fig.suptitle('Forest CoverType：参数与攻击强度\n512 行 × 10 个数值字段，64-bit 消息；两个独立验证输入 A / B',fontsize=16)
fig.text(.10,.015,'0% 为同配置未攻击结果；10% / 50% 为 30 个配对攻击随机种子的均值，色带为第 10—90 百分位（非置信区间）。\n连线只连接已测点，不做平滑拟合。ATBaM gamma=4 在攻击前已有恢复错误；QIM 与 ATBaM 编码长度分别为 240 / 64 bit。',fontsize=10)
fig.tight_layout(rect=[0,.085,1,.93],h_pad=2)
save(fig,'04a_parameter_robustness_curves')

fig,axes=plt.subplots(2,2,figsize=(14,10))
for i,m in enumerate(['QIM','ATBaM-adapted']):
    for j,attack in enumerate(['delete','update']):
        ax=axes[i,j]
        for stage,marker in [('validation_A','o'),('validation_B','s')]:
            for level,size in [('10',70),('50',150)]:
                rr=[r for r in attacks if r['method']==m and r['stage']==stage and r['attack']==attack and r['level']==level]
                ax.plot([num(r,'task_loss_pp_mean') for r in rr],[100*num(r,'ber_mean') for r in rr],color='#bbb',lw=.8,zorder=1)
                for r in rr:
                    ax.scatter(num(r,'task_loss_pp_mean'),100*num(r,'ber_mean'),s=size,marker=marker,color=param_colors[m][r['parameter']],edgecolors='black',lw=.5,zorder=2)
        ax.set_title(m+' · '+('删除记录' if attack=='delete' else '更新数值'))
        ax.set_xlabel('相对同样受攻击原数据的 F1 下降（百分点）');ax.set_ylabel('BER（%）');ax.grid(alpha=.2);ax.axvline(0,color='#777',lw=.6);ax.margins(.2)
        ax.legend(handles=[Patch(facecolor=c,label=f'{param_names[m]}={p}') for p,c in param_colors[m].items()],fontsize=9)
fig.suptitle('Forest CoverType：恢复错误与任务变化的联合比较\n左下表示本图两个指标较低；仅在同方法、同输入、同攻击强度内比较参数',fontsize=16)
fig.legend(handles=[Line2D([],[],ls='',marker='o',color='#777',label='输入 A'),Line2D([],[],ls='',marker='s',color='#777',label='输入 B'),Line2D([],[],ls='',marker='o',markersize=6,color='#777',label='10% 攻击'),Line2D([],[],ls='',marker='o',markersize=10,color='#777',label='50% 攻击')],loc='lower center',bbox_to_anchor=(.5,.025),ncol=4)
fig.text(.12,.008,'每点为 30 个配对攻击随机种子的均值；灰线只连接同输入、同攻击强度的两个参数。含攻击前即未完整恢复的诊断配置。',fontsize=9)
fig.tight_layout(rect=[0,.09,1,.92],h_pad=2)
save(fig,'04b_parameter_task_tradeoff')

manifest={k:{'path':v,'sha256':hashlib.sha256((ROOT/v).read_bytes()).hexdigest()} for k,v in SOURCES.items()}
manifest['script']={'path':str(Path(__file__).relative_to(ROOT)),'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
checks.update({'status':'PASS','new_embedding_runs':0,'new_training_runs':0,'figures':7,'formats':['png','pdf','svg'],
               'checks':['BER measured/missing distinction','zero native acceptance source','task formula agreement','identical registered conditions within task panel','common-dataset averages','science scope and group match','raw paired attack mean reproduction','fixed baseline input and message hashes']})
(OUT/'verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(checks,ensure_ascii=False,indent=2))
