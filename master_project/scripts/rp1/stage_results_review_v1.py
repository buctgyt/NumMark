"""Audit existing results, expand tables, and assemble a result report (no PPT).

New Shehab measurements are produced by shehab_parameter_extension_v2.py;
this script only reads those outputs when available.
"""
from pathlib import Path
import os, sys, json, hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_stage_results_review_v1'; OUT.mkdir(parents=True,exist_ok=True)
FIG=OUT/'figures'; FIG.mkdir(exist_ok=True)
DOC=ROOT/'docs'
BASE=ROOT/'reports/rp1_conditional_comparison_v3'
SOURCES={}; CHECKS={}
sys.path.append(str(ROOT/'artifacts/scientific_grid_plot_deps'))
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_review_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
for weight in ['Regular','Bold']:
    font_manager.fontManager.addfont(ROOT/f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')
plt.rcParams.update({'font.family':'Noto Sans SC','font.size':11,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})

def track(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def read(p):return json.loads(track(p).read_text())
def csv(p):return pd.read_csv(track(p),low_memory=False)
def save(name,df):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def short(x):return x.replace('-numeric-adapted','').replace('-relational-adapted','').replace('-BCH-core-adapted','-BCH').replace('-cluster-adapted','-cluster').replace('-adapted','')
def fmt(x):
    if x is None or (not isinstance(x,(str,list,dict)) and pd.isna(x)):return '—'
    if isinstance(x,(list,dict)):return json.dumps(x,ensure_ascii=False)
    if isinstance(x,(float,np.floating)):return f'{x:.7g}'
    return str(x).replace('|','/').replace('\n',' ')
def md(df):return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in df.itertuples(index=False,name=None))+'\n'
def image(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def shape_label(x):return '×'.join(map(str,json.loads(x)))

task=csv(BASE/'experiment2_task_all.csv')
compat=csv(BASE/'experiment1_compatibility_all.csv')
oldranks=csv(BASE/'figure_task_ranks_raw.csv')
oldmeans=csv(BASE/'task_mean_ranks.csv')
names=task[['dataset','dataset_name']].drop_duplicates().set_index('dataset').dataset_name.to_dict()
cfg_index={(x['dataset'],x['method']):x for x in read('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']}
cc=csv('reports/rp1_minimum_budget_v1/configuration_comparison.csv').set_index(['dataset','method'])
records={}; stat_repeats=[];field_rows=[];rna=[]

for r in task.itertuples():
    rec=read(r.source);records[r.dataset,r.method]=rec
    assert cc.loc[(r.dataset,r.method),'selected_BER_max']==0
    assert [v['saved_product'] for v in rec['checks']]==[v['saved_product'] for v in cfg_index[r.dataset,r.method]['configurations']]
    for check in rec['checks']:
        sd=np.asarray(check['distortion']['training_std'],float)
        for scope,key in [('嵌入输入','input_statistics'),('完整验证范围','validation_statistics')]:
            if not check.get(key):continue
            st=[x for x in check[key] if x['comparison']=='watermark']
            assert len(st)==len(sd) and np.all(sd>0)
            rm=np.asarray([x['rmse'] for x in st]);counts=np.asarray([x['count'] for x in st])
            assert (counts==counts[0]).all()
            nr=float(np.sqrt(np.mean((rm/sd)**2)))
            totals=[x for x in check[key] if x['comparison']=='total']
            reps=[x for x in check[key] if x['comparison']=='representation']
            total_rm=np.asarray([x['rmse'] for x in totals]);rep_rm=np.asarray([x['rmse'] for x in reps])
            total_nr=float(np.sqrt(np.mean((total_rm/sd)**2)))
            rep_nr=float(np.sqrt(np.mean((rep_rm/sd)**2)))
            if scope=='嵌入输入':np.testing.assert_allclose(total_nr,check['distortion']['nrmse'],rtol=1e-10,atol=1e-15)
            row=dict(dataset=r.dataset,dataset_name=r.dataset_name,method=r.method,
                     repeat=check['repeat'],scope=scope,input_shape=r.input_shape,message_bits=r.message_bits,
                     scalar_rows_per_field=int(counts[0]),fields=len(st),BER=0,
                     MSE=float(np.mean(rm**2)),RMSE=float(np.sqrt(np.mean(rm**2))),NRMSE=nr,
                     total_NRMSE=total_nr,representation_NRMSE=rep_nr,total_MSE=float(np.mean(total_rm**2)),
                     mean_shift_scaled=float(np.mean(np.abs([x['mean_change'] for x in st])/sd)),
                     variance_shift_scaled=float(np.mean(np.abs([x['variance_change'] for x in st])/sd**2)),
                     modified_percent=100*float(np.mean([x['modified_fraction'] for x in st])),
                     group_id=r.group_id,parameter_summary=r.parameter_summary,modified_fields=r.modified_fields,
                     source=r.source)
            stat_repeats.append(row)
            for frame in [st,totals,reps]:
                for j,s in enumerate(frame):
                    field_rows.append(dict(dataset=r.dataset,method=r.method,repeat=check['repeat'],scope=scope,
                                           training_std=sd[j],source=r.source,**s))
        if r.dataset=='D21':
            s=check['science']['watermark'];t=check['task']['watermark']
            n=s['top20_overlap']['n'];assert n==120
            rna.append(dict(method=r.method,repeat=check['repeat'],group_id=r.group_id,
                            input_shape=r.input_shape,message_bits=r.message_bits,n_scored=n,BER=0,
                            macro_f1_before=t['reference_metrics']['macro_f1'],macro_f1_after=t['marked_metrics']['macro_f1'],
                            accuracy_before=t['reference_metrics']['accuracy'],accuracy_after=t['marked_metrics']['accuracy'],
                            top20_loss_percent=100*(1-s['top20_overlap']['mean']),
                            top20_changed_records=s['top20_overlap']['different_records'],
                            spearman_loss=s['spearman_rank']['mean_deviation'],source=r.source))

sr=pd.DataFrame(stat_repeats); save('statistics_repeats',sr)
sf=pd.DataFrame(field_rows);save('statistics_by_field',sf)
num=['MSE','RMSE','NRMSE','total_NRMSE','representation_NRMSE','total_MSE','mean_shift_scaled','variance_shift_scaled','modified_percent']
keys=['dataset','dataset_name','method','scope']
stats=sr.groupby(keys)[num].mean().reset_index()
stats=stats.merge(sr.drop_duplicates(keys)[keys+['input_shape','message_bits','scalar_rows_per_field','fields','BER','group_id','parameter_summary','modified_fields','source']],on=keys,validate='one_to_one')
save('statistics_all_configurations',stats)
assert len(stats[stats.scope=='嵌入输入'])==529
CHECKS['statistics_current_configurations']=529
CHECKS['statistics_current_saved_products']=len(task)*3
CHECKS['total_NRMSE_recomputed_matches_records']=True
sin=sr[sr.scope=='嵌入输入']
diff=sin[~np.isclose(sin.NRMSE,sin.total_NRMSE,rtol=1e-10,atol=1e-15)]
save('representation_vs_watermark_distortion',diff)
CHECKS['watermark_vs_total_NRMSE_different_products']=len(diff)
CHECKS['watermark_vs_total_NRMSE_different_configurations']=len(diff[['dataset','method']].drop_duplicates())

# One point in the old scatter represents one entire method-specific configuration.
af=csv('reports/rp1_stage_results_preview_v2/02_forest_distortion_robustness.csv')
fp=task[(task.dataset=='D24')&task.method.isin(af.method)].copy()
fp=fp.merge(af[['method','MSE','modified_percent','BER']],on='method',suffixes=('_clean','_update50'))
fp=fp.sort_values('BER_update50'); save('forest_parameters_and_distortion',fp)

# Independently reproduce ranks from full precision task results.
rankrows=[]
for (panel,did,metric),g in oldranks.groupby(['panel','dataset','metric']):
    v=task[(task.dataset==did)&task.method.isin(g.method)].set_index('method')
    assert len(v)==len(g) and v.group_id.nunique()==1
    values=v.loc[g.method,'task_change'].to_numpy()
    np.testing.assert_allclose(values,g.raw_change,rtol=1e-12,atol=1e-14)
    ranks=pd.Series(values).rank(method='average').to_numpy()
    np.testing.assert_array_equal(ranks,g['rank'].to_numpy())
    for row,rank in zip(g.to_dict('records'),ranks):rankrows.append(dict(**row,recomputed_rank=rank,dataset_name=names[did]))
rd=pd.DataFrame(rankrows);save('rank_recalculation',rd)
av=rd.groupby(['panel','method','metric']).recomputed_rank.mean()
for r in oldmeans.itertuples():np.testing.assert_allclose(av.loc[r.panel,r.method,r.metric],r.mean_rank,atol=1e-12)
CHECKS['all_previous_panel_ranks_reproduced']=True
panels=read('reports/rp1_utility_score_v1/panels.json')
block_rows=[]
for p in panels[:2]:
    for met,kind in [('macro_f1_drop_pp','分类'),('rmse_relative_increase_percent','回归与预测')]:
        g=rd[(rd.panel==p['panel'])&(rd.metric==met)]
        ds=list(g.dataset.drop_duplicates());ms=p['methods']
        block_rows.append(dict(old_id=p['panel'],name=f'{len(ms)}种方法在{len(ds)}个数据集上的{kind}结果',
                               metric=met,datasets='、'.join(names[d] for d in ds),methods='、'.join(short(m) for m in ms)))
blocks=pd.DataFrame(block_rows);save('named_comparison_scopes',blocks)
pclass=rd[(rd.panel=='P01')&(rd.metric=='macro_f1_drop_pp')]
pcraw=pclass.pivot(index='method',columns='dataset_name',values='raw_change')
pcrank=pclass.pivot(index='method',columns='dataset_name',values='recomputed_rank')
save('eight_methods_six_classification_raw',pcraw.reset_index())
save('eight_methods_six_classification_ranks',pcrank.reset_index())

# Complete ML results, not just two common-method panels.
ml=task[task.primary_metric.isin(['macro_f1_drop_pp','rmse_relative_increase_percent'])].copy()
ml['evaluation_name']=np.where(ml.primary_metric=='macro_f1_drop_pp','分类','回归／预测／固定重建')
save('all_machine_learning_results',ml)
mltext=['# 全部机器学习任务结果\n\n当前保存后BER=0配置；按数据集、实际输入和消息长度分别展示。无跨条件总排名。\n\n']
for (d,name),g in ml.groupby(['dataset','dataset_name'],sort=True):
    mltext.append(f'## {name}\n\n')
    for gid,s in g.groupby('group_id',sort=False):
        r=s.iloc[0];s=s.sort_values(['task_change','method'])
        mltext.append(f'### 输入 {shape_label(r.input_shape)}；消息 {int(r.message_bits)} 位；{len(s)}种方法\n\n')
        if r.primary_metric=='macro_f1_drop_pp':
            cols=['method','macro_f1_before','macro_f1_after','task_change','accuracy_before','accuracy_after']
            lab=['方法','原macro-F1','水印macro-F1','F1下降/百分点','原Accuracy','水印Accuracy']
        else:
            cols=['method','rmse_before','rmse_after','task_change']
            lab=['方法','原RMSE','水印RMSE','RMSE增幅/%']
        v=s[cols].copy();v['method']=v.method.map(short);v.columns=lab;mltext.append(md(v)+'\n')
mltext.append('完整参数、修改字段、输入哈希与评分范围见[机器可读完整结果](../reports/rp1_stage_results_review_v1/all_machine_learning_results.csv)。\n')
(DOC/'RP1_Stage_All_ML_Results.md').write_text(''.join(mltext))

# RNA message configurations: all 22, not only largest 12-method group.
rr=pd.DataFrame(rna);save('rnaseq_current_repeats',rr)
rna_summary=rr.groupby('method').agg(top20_loss_percent=('top20_loss_percent','mean'),
  top20_min=('top20_loss_percent','min'),top20_max=('top20_loss_percent','max'),
  changed_records_mean=('top20_changed_records','mean'),spearman_loss=('spearman_loss','mean'),
  macro_f1_before=('macro_f1_before','mean'),macro_f1_after=('macro_f1_after','mean'),
  accuracy_before=('accuracy_before','mean'),accuracy_after=('accuracy_after','mean')).reset_index()
rna_summary=rna_summary.merge(rr.drop_duplicates('method')[['method','group_id','input_shape','message_bits','n_scored','BER','source']],on='method')
rna_summary['F1_drop_pp']=100*(rna_summary.macro_f1_before-rna_summary.macro_f1_after)
assert len(rna_summary)==22 and (rna_summary.F1_drop_pp==0).all()
save('rnaseq_all_current_methods',rna_summary)

# Read retained per-record outputs for the five native detection methods.
presence=csv('reports/rp1_experiment2_systematic_v1/presence_historical_results.csv')
pr=presence[presence.dataset=='D21']
scfg=read('configs/rp1/scientific_existing_v1/protocol.json')
native_rows=[]
for r in pr.itertuples():
    jobs=[j for j in scfg['jobs'] if j['dataset']=='D21' and j['method']==r.method]
    assert {j['record'] for j in jobs}==set(json.loads(r.source_records))
    for j in jobs:
        cand=track(j['candidate']);assert SOURCES[str(cand.relative_to(ROOT))]==j['candidate_sha256']
        path=track(f"results/rp1_scientific_existing_v1/per_record/D21/{r.method}/r{j['repeat']}.npz")
        with np.load(path,allow_pickle=True) as z:
            a=z['represented_top20'];b=z['watermarked_top20']
            overlap=(a[:,:,None]==b[:,None,:]).any(axis=2).sum(axis=1)/20
            np.testing.assert_array_equal(overlap,z['watermark__top20_overlap'])
            native_rows.append(dict(method=r.method,repeat=j['repeat'],n_scored=len(overlap),
                                    top20_loss_percent=100*np.mean(1-overlap),
                                    top20_changed_records=int(np.sum(overlap!=1)),
                                    spearman_loss=float(np.mean(1-z['watermark__spearman_rank'])),
                                    F1_drop_pp=r.task_change_mean,native_all_pass=r.native_accept_all,
                                    source=j['record'],science_source=str(path.relative_to(ROOT)),
                                    support_records=int(z['embedding_support'].sum())))
nr=pd.DataFrame(native_rows);save('rnaseq_native_science_rechecked',nr)
ns=nr.groupby('method').agg(top20_loss_percent=('top20_loss_percent','mean'),
                           top20_min=('top20_loss_percent','min'),top20_max=('top20_loss_percent','max'),
                           changed_records_mean=('top20_changed_records','mean'),spearman_loss=('spearman_loss','mean'),
                           native_all_pass=('native_all_pass','all'),F1_drop_pp=('F1_drop_pp','mean'),
                           support_records=('support_records','first')).reset_index()
save('rnaseq_native_science_summary',ns)
zero=csv('reports/rp1_experiment2_systematic_v1/zero_input_integrity.csv')
zr=zero[zero.dataset=='D21'].copy();save('rnaseq_zero_status',zr)
inc=compat[(compat.dataset=='D21')&(compat.status=='input_incompatible')].copy();save('rnaseq_incompatible',inc)
assert len(rna_summary)+len(ns)+len(zr)+len(inc)==40
CHECKS['RNA_current_methods']=22;CHECKS['RNA_native_methods_science_rechecked']=5
CHECKS['RNA_all_registered_methods_accounted']=40
CHECKS['new_embedding_in_this_script']=0

# Full statistics tables: both scopes retained in CSV; readable body uses embedding input.
stattext=['# 当前可恢复配置：全部数值与统计量结果\n\n29种消息方法、22个数据集、529个组合。以下均为保存后BER=0的当前配置，三份固定消息/密钥成品的均值。水印增量比较表示对照与水印成品；总变化比较原始数据与水印成品。统计范围为实际嵌入输入。\n\n',
          'NRMSE按训练字段标准差归一化；均值变化为平均 |Δμ|/σ训练，方差变化为平均 |Δv|/σ训练²。原单位的逐字段均值、方差、RMSE及完整验证范围统计见[CSV](../reports/rp1_stage_results_review_v1/statistics_by_field.csv)。不同输入/位数分组展示，不做混合排名。\n\n']
for (d,name),g in stats[stats.scope=='嵌入输入'].groupby(['dataset','dataset_name']):
    stattext.append(f'## {name}：{len(g)}种当前可恢复方法\n\n')
    g=g.sort_values(['input_shape','message_bits','NRMSE','method'])
    v=g[['method','input_shape','message_bits','NRMSE','total_NRMSE','mean_shift_scaled','variance_shift_scaled','modified_percent']].copy()
    v['method']=v.method.map(short);v['input_shape']=v.input_shape.map(shape_label)
    v.columns=['方法','实际输入形状','消息位数','NRMSE水印增量','NRMSE总变化','标准化均值变化','标准化方差变化','修改单元/%']
    stattext.append(md(v)+'\n')
    excluded=compat[(compat.dataset==d)&(compat.status=='input_incompatible')]
    stattext.append('当前输入不兼容：'+('、'.join(excluded.method.map(short)) or '无')+'。\n\n')
stattext.append('另外5种原生检测方法及6种零水印不混入这批BER=0消息配置；核验记录见[完整登记](../reports/rp1_stage_results_preview_v2/01_all_methods_actual_compatibility.csv)。零水印输入未变不能替代其核验成功。\n')
(DOC/'RP1_Stage_All_Statistics_Results.md').write_text(''.join(stattext))

# Figures show real changes; panel IDs are not experiment names.
har=task[(task.dataset=='D14')&task.method.isin(pcraw.index)].sort_values(['task_change','method'])
fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
ax.barh([short(m) for m in har.method],har.task_change,color='#2875a8');ax.invert_yaxis()
for i,v in enumerate(har.task_change):ax.text(v+.001,i,f'{v:.6f}',va='center')
ax.set_xlim(0,.073);ax.set_xlabel('macro-F1下降 / 百分点');ax.set_title('8种方法：只有HAR出现分类分数差异；其余5个共同数据集均无变化')
image(fig,'classification_actual_difference')
fig,ax=plt.subplots(figsize=(11,8),layout='constrained')
rs=rna_summary.sort_values(['top20_loss_percent','method']);labels=[f'{short(r.method)}  [{shape_label(r.input_shape)}，{r.message_bits}位]' for r in rs.itertuples()]
ax.barh(labels,rs.top20_loss_percent,color='#c66a2b');ax.invert_yaxis()
for i,v in enumerate(rs.top20_loss_percent):ax.text(v+.025,i,f'{v:.4f}',va='center',fontsize=9)
ax.set_xlim(0,2.85);ax.set_xlabel('Top20集合损失 / %');ax.set_title('RNA-Seq全部22种当前可恢复方法：分类F1与Accuracy均不变\n输入规模与消息长度列于方法后；本图展示全覆盖，不作跨条件公平排名')
image(fig,'rnaseq_all_current_methods')

# Report is assembled after the Shehab extension finishes; other outputs are ready now.
forest_stats=stats[(stats.dataset=='D24')&(stats.scope=='嵌入输入')]
report=['# 已取得的阶段性成果：结果核查与补充报告\n\n更新：2026-11-06。只整理实验结果，不制作或修改PPT。结构参考研究目标与技术路线；数值取自实际实验记录。\n\n',
r'''## 本轮修正了什么

| 原展示问题 | 核查结果与修正 |
|---|---|
| MSE—BER散点看不出控制参数 | 每点是一个方法的既定配置，MSE是输出而非统一输入参数；补齐15种方法的实际参数、字段、修改比例及攻击条件 |
| Shehab只有两个参数点 | 复用0.25、0.5；补0.3125、0.375、0.4375，固定输入、消息及其他参数，比较5类攻击与任务变化 |
| 统计量只有15种方法 | 原图仅是Forest同一512条、64位组；扩展到29种消息方法的全部529个当前成功组合，同时给出逐字段原始统计量 |
| P01/P02与平均排名难理解 | 不再将内部编号作为实验名称；列出实际方法、数据集、原始得分与变化，并独立复算全部平均排名 |
| RNA-Seq只展示12种方法 | 展开22种当前消息配置，补5种原生检测方法的科学结果；6种零水印、7种输入不兼容方法也全部登记 |

## 一、MSE由什么控制？原散点图实际比较了什么？

**MSE不是本实验直接设置的参数，而是嵌入后的实测数值误差。原图比较不同方法的既定成功配置，并不是同一方法的参数变化曲线。**

设表示对照为X，水印数据为W，共N个数值单元，δ=W−X，则

$$\mathrm{MSE}=\frac1N\sum_{i=1}^N\delta_i^2
=p_{\mathrm{modified}}\;\mathrm{mean}_{\delta_i\ne0}(\delta_i^2).$$

它由两个直接因素决定：**修改了多少数值单元，以及每个被修改单元变化多大**。算法强度、修改预算、低位数、选取字段、记录选择间隔、消息长度及冗余均可能影响这两项。相同参数值在不同方法中没有统一含义，也没有一个所有方法通用的“MSE参数”。

原图固定Forest的512条×10个数值字段、64位消息和50%供体更新，横坐标是攻击前MSE，纵坐标是攻击后BER。输入、消息和攻击相同，实际修改字段、预算和辅助信息保留各方法的成功配置；因此它回答“这些现有配置的失真与恢复表现如何”，不回答“相同扰动预算下哪个算法最强”。

### 1.1 原图全部15种方法的参数与结果

''']
v=fp[['method','parameter_summary','modified_fields','MSE','modified_percent','BER_update50']].copy();v['method']=v.method.map(short)
v.columns=['方法','实际参数（含固定条件）','实际修改字段','攻击前MSE','修改单元/%','50%更新BER'];report.append(md(v))
report.append(r'''
表中QIM的`strength`控制量化强度；SCPW的`residual_fraction`控制残差修改；位操作方法的`epsilon`、`xi`、`lsb_range`等控制可用位位置；`gamma`控制记录选择。这里展示的是本地适配参数，不把某个通用字段名误当每种方法都实际使用的幅度控制。

**修改结论：**方法比较保留“失真—鲁棒性”表；参数权衡改为同一方法中“参数值→MSE/NRMSE、攻击BER、任务变化”的配对结果。Forest的原始MSE混合10个字段的单位，只作同一数据表的描述；同时保留按字段标准差归一化的NRMSE，不跨数据集比较原始MSE。

## 二、Shehab：参数含义与新增实验

原来的0.25与0.5只支持两个配置之间的差异，不能判断中间是否单调，更不能据此定位最佳参数。两点也没有覆盖分区数、搜索迭代等其他参数的组合。

本轮只改变`budget_training_sd_fraction`（记为f）：每个可修改数值在优化阶段满足

$$|w_i-x_i|\le f\,\sigma_{\mathrm{train}},$$

并同时受到字段上下界限制。字段为`Horizontal_Distance_To_Roadways`，训练标准差约1560.825；f=0.25与0.5的提议修改上限分别约390.206、780.413。它是逐值修改上限，**不表示MSE等于0.25/0.5，也不表示修改25%/50%的记录**。保存采用整数舍入，实际保存误差及最大改变量另列。

固定8192条输入、64位消息、相同3份消息/密钥、256个密钥哈希分区、最小分区10条、最多64轮搜索、sigmoid_alpha=8、c=0.75、字段与保存规则。每个新增参数保存后核验BER；五类攻击均采用10%、30%、50%、70%、90%强度和原有30个随机种子。原模型保持不变，任务在原87151条验证记录上评分。

这里是一次单参数分析；其他参数组合并未被称为已验证。是否需要再研究分区数等参数，应由这次曲线是否仍无法解释恢复差异决定。

<!-- SHEHAB_RESULTS -->

## 三、统计量为什么只有15种方法？是否在BER=0条件下？

**是。原图的15种方法均来自保存后无攻击BER=0的当前配置。** 15只是Forest“同一512条输入、64位消息”组的方法数，既不是整个项目的方法数，也不是Forest的全部兼容方法。原图的统计量计算在这512条×10字段上，不是整个Forest数据集；也不是经过攻击的数据。

本轮已复算当前29种消息方法、22个数据集的529个成功组合，涵盖1587份已有成品。对原始数据的总NRMSE与原记录逐项一致。每个组合均保留嵌入输入和完整验证范围两种统计范围（原记录存在该范围时）；这两种范围不能混用。

**额外核清了一处容易混淆的口径：**原`distortion.nrmse`字段在当前用途记录中计算的是“原始数据→水印数据”的总变化；`input_statistics.watermark`记录的是“表示对照→水印数据”的嵌入增量。本报告同时列出两者，不能把二者直接混写为同一个NRMSE。原Forest图的这15种配置中两者一致，不影响该图数值；其他数据集可能因量化/保存产生差异。

### 3.1 指标定义

| 指标 | 计算方法 | 含义 |
|---|---|---|
| 每字段RMSE | sqrt(mean((W_j−X_j)²)) | 原字段单位下的逐值变化 |
| NRMSE | sqrt(mean_j(RMSE_j² / σ训练,j²)) | 按训练标准差统一字段尺度 |
| 标准化均值变化 | mean_j(\|μW,j−μX,j\| / σ训练,j) | 字段均值的变化；不是原始均值 |
| 标准化方差变化 | mean_j(\|vW,j−vX,j\| / σ训练,j²) | 字段方差的变化；不是原始方差 |
| 实际修改比例 | 改变的数值单元数 / 输入数值单元总数 | 修改范围；并非处理行数 |

X为使用相同表示及保存规则但未嵌入水印的对照；W为水印成品。主表先逐份计算再汇总三个既有成品。所有原单位下的均值、方差及前后值均在逐字段CSV中保留。

### 3.2 Forest全部当前消息配置

''')
v=forest_stats[['method','input_shape','message_bits','NRMSE','total_NRMSE','mean_shift_scaled','variance_shift_scaled','modified_percent']].sort_values(['input_shape','message_bits','NRMSE']).copy();v['method']=v.method.map(short);v['input_shape']=v.input_shape.map(shape_label)
v.columns=['方法','输入形状','消息位数','NRMSE水印增量','NRMSE总变化','标准化均值变化','标准化方差变化','修改单元/%'];report.append(md(v))
report.append(r'''
其余21个数据集的完整表见[全部529个组合的统计量](RP1_Stage_All_Statistics_Results.md)。原图未包含的其他Forest配置主要是输入规模、消息长度不同；它们现已列出，但不强行混为同条件排名。5种原生检测方法使用自己的核验规则，6种零水印保留输入不变及核验状态，不把它们伪装成“64位消息BER=0”。

## 四、分类与回归：取消P01/P02名称，核清4.33和5.00

P01/P02只是内部选择“共同方法、共同数据集”的编号。组之间方法数和数据集不同，所以它们不能合成一个总体排名。它们也不是两种新的分类实验。

### 4.1 原四幅图的实际范围

''')
v=blocks[['name','datasets','methods']].copy();v.columns=['比较名称','数据集','方法'];report.append(md(v))
report.append(r'''
### 4.2 8种方法、6个分类数据集：实际F1变化

下表单位为macro-F1下降百分点；0表示当前固定模型的得分保持。

''')
v=pcraw.reset_index();v['method']=v.method.map(short);v=v.rename(columns={'method':'方法'});report.append(md(v))
report.append(r'''
**计算没有错，但平均名次的展示不合适。** 其中五个数据集的八种方法都相同，使用平均并列排名时，均得到(1+…+8)/8=4.5。HAR上六种方法并列前六，名次均为3.5；ATBaM与Gort并列第七、第八，名次均为7.5。因此：

- 六种方法的平均名次＝(5×4.5＋3.5)/6＝4.3333。
- ATBaM与Gort的平均名次＝(5×4.5＋7.5)/6＝5.0000。

这个0.6667的名次差主要来自一个数据集上约0.055897个百分点的F1下降，不能解释为六个数据集上持续存在明显优势。其余五个数据集应直接报告“结果相同”。

![分类实际差异](../reports/rp1_stage_results_review_v1/figures/classification_actual_difference.png)

本轮独立复算了原9个共同方法组的逐数据集排名和平均排名，均与原结果一致。后续主要展示“原始得分→水印后得分→变化量”；只有明确共同方法、共同数据集时，平均排名才作为辅助。

[全部分类、回归、预测与固定重建的逐数据集结果](RP1_Stage_All_ML_Results.md)覆盖当前所有对应配置，不再只展示两个组。

## 五、RNA-Seq：从12种扩展为全部方法登记

原12种只是“801×512输入、64位消息”的一个完整可比组。当前RNA-Seq有22种消息方法的成功配置，不同方法使用的输入规模和消息长度不同。**本轮将22种全部展示，另外5种原生检测方法、6种零水印、7种不兼容方法分别列出，总计40种。**

科学评分固定在120条验证样本、512个已选表达字段。对每条样本取表达值最大的20个字段，采用固定并列处理，计算：

$$L_{20}=\frac{100}{120}\sum_{i=1}^{120}\left(1-\frac{|T_{20}(X_i)\cap T_{20}(W_i)|}{20}\right).$$

它是平均Top20成员损失比例，不是“多少样本的Top20发生变化”，也不是全部基因排序损失。后两类信息分别通过变化样本数和Spearman排序差异补充。该结果只覆盖已选512字段，不声称覆盖原RNA-Seq的所有基因。

### 5.1 全部22种当前消息方法

以下全部保存后BER=0；macro-F1均为约0.992924，Accuracy均为约0.991667，前后均未改变。表按输入和消息条件分组后按Top20损失排序；不同条件间仅展示实际变化。

''')
v=rna_summary.sort_values(['input_shape','message_bits','top20_loss_percent','method'])[['method','input_shape','message_bits','F1_drop_pp','top20_loss_percent','changed_records_mean','spearman_loss']].copy();v['method']=v.method.map(short);v['input_shape']=v.input_shape.map(shape_label)
v.columns=['方法','输入形状','消息位数','F1下降/百分点','Top20集合损失/%','Top20改变样本数/均值','1−Spearman/均值'];report.append(md(v))
report.append('''
![RNA全部当前方法](../reports/rp1_stage_results_review_v1/figures/rnaseq_all_current_methods.png)

### 5.2 另外5种原生检测方法

直接读取其原成品对应的15份逐样本科学结果，并由保存的Top20集合重新求交集，结果与记录一致。它们使用原生检测规则，不套用任意消息的BER。以下是各自既有配置，不能用当前22种方法的重新选定参数替代。

''')
v=ns[['method','native_all_pass','support_records','F1_drop_pp','top20_loss_percent','top20_min','top20_max']].copy();v.native_all_pass=v.native_all_pass.map({True:'全部已测配置通过',False:'存在核验失败'});v.columns=['方法','原生核验状态','输入记录数','F1下降/百分点','Top20集合损失/%','最小/%','最大/%'];report.append(md(v))
report.append('''
### 5.3 零水印与不兼容方法

''')
v=zr[['method','status','input_unchanged','same_accepted_all']].copy();v['method']=v.method.map(short);v['status']=np.where(v.status.str.contains('degenera'),'本地编码退化','已有核验结果')
v['input_unchanged']=v.input_unchanged.map({True:'是',False:'未形成有效配置'})
v['same_accepted_all']=v.same_accepted_all.map({True:'是',False:'未通过'})
v.columns=['零水印方法','配置状态','已证实输入未变','原数据核验均通过'];report.append(md(v))
report.append('\n输入未变且核验通过的5种零水印，其确定性Top20计算也保持不变；这是由输入一致推出的结果，不伪报为新增嵌入实验。BC2009-int64在RNA-Seq上编码退化，不能当作有效核验配置。\n\n')
v=inc[['method','reason']].copy();v.method=v.method.map(short)
reason_cn={'RCV':'需要有顺序的原始数值时间序列，RNA-Seq样本表不满足',
           'ST-Mark':'需要真实二维空间坐标',
           'Energy-frequency-NN':'需要有顺序的观测序列，不能将样本行号当时间',
           'Dataset-DWT':'需要数值时间序列，不能将样本行号当时间',
           'DEM-DCT':'需要真实二维空间坐标',
           'SensorStream':'需要时间序列及至少10个极值的历史记录',
           'ECGMetadata':'需要完整ECG记录及其频域/统计结构'}
v['reason']=[reason_cn.get(m,r) for m,r in zip(v.method,v.reason)]
v.columns=['不兼容方法','登记原因'];report.append(md(v))
positive=int((rna_summary.top20_loss_percent>1e-12).sum())
report.append(f'''\n**完整覆盖后的结论：**22种当前消息配置的分类得分均保持，但{positive}种出现Top20集合变化，{22-positive}种的Top20集合损失为0。需要保留表达集合时，应先在满足消息量、输入范围及核验要求的配置中比较集合损失；不能仅按分类F1筛选。Top20为0也不等于完整排序为0，可继续查看本表的Spearman差异。

## 六、交付与证据

- [全范围统计量](RP1_Stage_All_Statistics_Results.md)：529个当前成功组合；[逐字段原始值CSV](../reports/rp1_stage_results_review_v1/statistics_by_field.csv)。
- [全部机器学习结果](RP1_Stage_All_ML_Results.md)：按真实数据集、输入、消息条件列出全部方法。
- [RNA-Seq当前全部方法CSV](../reports/rp1_stage_results_review_v1/rnaseq_all_current_methods.csv)、[5种原生方法科学核查](../reports/rp1_stage_results_review_v1/rnaseq_native_science_rechecked.csv)。
- [原排名复算](../reports/rp1_stage_results_review_v1/rank_recalculation.csv)、[源文件对应关系](../reports/rp1_stage_results_review_v1/sources.json)。

本报告中的“结果相同”“BER=0”均限定于已登记输入、模型及配置。新增加的实验仅用于Shehab参数点，其余工作是复用和核查现有结果。
''')
text=''.join(report)
extension=ROOT/'reports/rp1_shehab_parameter_extension_v2/report_section.md'
if extension.exists():
    ps=csv(extension.parent/'parameter_summary.csv').sort_values('parameter')
    ats=csv(extension.parent/'attack_summary.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    axes[0].plot(ps.parameter,ps.nrmse,'o-',color='#2875a8')
    axes[0].set_ylabel('NRMSE');axes[0].set_title('数值变化')
    axes[1].plot(ps.parameter,ps.macro_f1_drop_pp,'o-',color='#c66a2b')
    axes[1].set_ylabel('macro-F1下降 / 百分点');axes[1].set_title('完整验证集上的分类变化')
    for name,label in [('delete','删除'),('update','更新'),('replace','替换'),('zero','置零'),('multifaceted','复合攻击')]:
        g=ats[(ats.attack==name)&(ats.level==50)].sort_values('parameter')
        axes[2].plot(g.parameter,100*g.mean_ber,'o-',label=label)
    axes[2].set_ylabel('攻击后BER / %');axes[2].set_title('50%攻击强度');axes[2].legend(fontsize=9)
    for ax in axes:
        ax.set_xticks(ps.parameter);ax.tick_params(axis='x',labelrotation=30)
        ax.set_xlabel('允许修改上限 / 训练标准差（f）');ax.grid(alpha=.2)
    fig.suptitle('Shehab：相同输入、64位消息和其他参数；全部配置无攻击BER=0')
    image(fig,'shehab_parameter_response')
    section=track(extension).read_text().replace('## Shehab 参数补实验：从两个端点扩展为区间内五点','### 2.1 五点实测结果')
    section=section.replace('![五点参数在五类攻击和五种强度下的BER]',
        '![参数值与数值变化、分类变化、攻击BER](../reports/rp1_stage_results_review_v1/figures/shehab_parameter_response.png)\n\n![五点参数在五类攻击和五种强度下的BER]')
    text=text.replace('<!-- SHEHAB_RESULTS -->',section)
    CHECKS['shehab_supplement_incorporated']=True
else:
    text=text.replace('<!-- SHEHAB_RESULTS -->','新增参数实验正在执行，完成后本节写入实测结果。')
    CHECKS['shehab_supplement_incorporated']=False
(DOC/'RP1_Stage_Results_Review_and_Supplement.md').write_text(text)
(OUT/'sources.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
(OUT/'verification.json').write_text(json.dumps(CHECKS,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(CHECKS,ensure_ascii=False,indent=2))
print(DOC/'RP1_Stage_Results_Review_and_Supplement.md')
