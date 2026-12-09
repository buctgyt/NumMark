#!/usr/bin/env python3
"""Full E2 figures, evidence-based failure audit, and parameter-on-x plots.

Reads existing result tables and records. The only replay is a separate,
explicitly scoped script: empirical_v2_qim_audit.py.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_empirical_mpl')
import csv, hashlib, html, json, math, textwrap
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_empirical_figures_v2'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'verification.json').write_text('{"status":"RUNNING"}\n')
sources={}
def tracked(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p
    sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def read(p):
    with tracked(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def js(p):return json.loads(tracked(p).read_text())
def write(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def f(r,k):return float(r[k])
def fmt(v):
    if v is None or not np.isfinite(v):return 'NA'
    if v==0:return '0'
    if abs(v)<.001 or abs(v)>=10000:return f'{v:.2e}'
    return f'{v:.4g}'
def short(m):return m.replace('-numeric-adapted','').replace('-relational-adapted','-relational').replace('-cluster-adapted','-cluster').replace('-adapted','')
def grp(r):
    gs=json.loads(r.get('primary_groups','[]'))
    return ','.join(gs) if gs else '独立条件'

for w in ['Regular','Bold']:
    font_manager.fontManager.addfont(str(ROOT/f'artifacts/ppt_background/assets/NotoSansSC-{w}.ttf'))
plt.rcParams.update({'font.family':'Noto Sans SC','font.size':9,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'path'})
tasks=read('reports/rp1_selection_tables_v3/user_results.csv')
science=read('reports/rp1_experiment2_defined_results_v1/summaries.csv')
stats=read('reports/rp1_experiment2_defined_results_v1/statistics_summary.csv')
definitions=read('reports/rp1_experiment2_metric_definitions/metric_definitions.csv')
catalog=read('reports/rp1_selection_tables_v3/owner_methods.csv')
dev=read('reports/rp1_fair_validation_v1/development_candidates.csv')
val=read('reports/rp1_fair_validation_v1/validation_results.csv')
methods=[x['method'] for x in catalog if x['kind']=='modifying']
datasets=sorted({x['dataset'] for x in tasks})
names={x['dataset']:x['dataset_name'] for x in tasks};names['D25']='DEM'
task_lookup={(x['dataset'],x['method']):x for x in tasks}
assert len(task_lookup)==639 and len(science)==2236 and len(stats)==48196
figures=[];coverage=defaultdict(set);plotted_science=set();primary_seen=set()
books={k:PdfPages(OUT/f'{k}.pdf') for k in ['01_primary_tasks','02_statistics','03_scientific','04_other_tasks','05_parameters','06_failure_audit']}

def save(fig,name,title,book,ids=()):
    fig.savefig(OUT/f'{name}.png',dpi=170,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{name}.svg',bbox_inches='tight',facecolor='white')
    books[book].savefig(fig,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    figures.append(dict(name=name,title=title,book=book,definitions=list(ids)))
    for i in ids:coverage[i].add(name)
    print('FIGURE',name,flush=True)

def matrix(rows,columns,title,name,book,ids=(),subtitle='',signed=False):
    """Literal value matrix, no hidden metric mixing or global score/rank."""
    ms=[m for m in methods if any(r['method']==m for r in rows)]
    cols=[c[0] for c in columns];lookup={(r['method'],r['col']):r for r in rows}
    assert len(lookup)==len(rows),(name,'duplicate cells')
    fig,ax=plt.subplots(figsize=(max(10,4.5+1.55*len(cols)),max(4,2.4+.39*len(ms))))
    ax.set_xlim(-.5,len(cols)-.5);ax.set_ylim(len(ms)-.5,-.5)
    for i in range(len(ms)):
        ax.axhspan(i-.5,i+.5,color='#f0f3f5' if i%2==0 else 'white',zorder=0)
    for j in range(len(cols)+1):ax.axvline(j-.5,color='#d3d9df',lw=.6)
    for i,m in enumerate(ms):
        for j,c in enumerate(cols):
            r=lookup.get((m,c))
            if r is None:
                ax.text(j,i,'—',ha='center',va='center',color='#b4bbc1');continue
            value=r['value'];label=fmt(value)
            note=r.get('tag','')
            color=('#ac3438' if value>0 else '#246ca2') if signed and np.isfinite(value) and value!=0 else '#172936'
            ax.text(j,i-.065 if note else i,label,ha='center',va='center',fontsize=9,color=color)
            if note:ax.text(j,i+.23,note,ha='center',va='center',fontsize=5.9,color='#586572')
    ax.set_yticks(range(len(ms)),[short(m) for m in ms],fontsize=9)
    ax.set_xticks(range(len(cols)),[x[1] for x in columns],fontsize=8)
    ax.xaxis.tick_top();ax.tick_params(axis='both',length=0,pad=8)
    for s in ax.spines.values():s.set_visible(False)
    ax.set_title(title,fontsize=14,pad=65)
    fig.text(.03,.012,subtitle,fontsize=8,va='bottom')
    fig.subplots_adjust(left=min(.30,3.3/fig.get_figwidth()),right=.985,top=.83,bottom=.12)
    save(fig,name,title,book,ids)

# All fixed-model results: none removed for nonzero BER or different message size.
primary_export=[]
for metric,stem,title in [('macro_f1','classification','分类：Macro-F1 下降（百分点）'),('rmse','regression','回归／预测／重建：RMSE 相对增加（%）')]:
    rs=[x for x in tasks if x['task_metric']==metric or (metric=='rmse' and x['task_metric'] in ['rmse_K','rmse_Wh'])]
    ds=sorted({x['dataset'] for x in rs})
    rows=[]
    ids=[]
    for r in rs:
        value=f(r,'loss_mean');before=f(r,'task_before_mean');after=f(r,'task_after_mean')
        expected=100*(before-after) if metric=='macro_f1' else 100*(after-before)/before
        assert np.isclose(value,expected,atol=1e-7)
        rows.append(dict(method=r['method'],col=r['dataset'],value=value,tag=r['display_group']))
        primary_seen.add((r['dataset'],r['method']))
        primary_export.append({**r,'figure':f'primary_{stem}'})
    for d in ds:
        ids += [x['definition_id'] for x in definitions if x['section'].startswith('3.') and x['use'].startswith(d+' ')]
    matrix(rows,[(d,d+'\n'+names[d]) for d in ds],title,f'primary_{stem}','01_primary_tasks',ids,
           '每格为已有结果的均值；下方 U 编号连接比较条件。同列不同 U 组不构成资源完全相同的排名。\n正值为退化，负值为改善；0 是实测无变化，— 是未评价。BER、消息量、输入、修改比例及全部条件保留在 primary_results.csv。',signed=True)
write('primary_results',tasks)

# Quantitative overview: all ML rows, including exact zeros and observed ranges.
ml=[r for r in tasks if r['task_metric'] in ['macro_f1','rmse','rmse_K','rmse_Wh']]
ml_ds=sorted({r['dataset'] for r in ml})
for page in range(math.ceil(len(ml_ds)/4)):
    fig,axes=plt.subplots(1,4,figsize=(21,13.5),squeeze=False)
    ids=[]
    for ax,d in zip(axes[0],ml_ds[page*4:(page+1)*4]):
        rr=[next(r for r in ml if r['dataset']==d and r['method']==m) for m in methods if any(r['dataset']==d and r['method']==m for r in ml)]
        for i,r in enumerate(rr):
            x=f(r,'loss_mean');lo=f(r,'loss_min');hi=f(r,'loss_max')
            color='#747d87' if not r['ber_mean'] else '#cb6b2f' if f(r,'ber_max')>0 else '#276ba0'
            ax.errorbar(x,i,xerr=[[max(0,x-lo)],[max(0,hi-x)]],fmt='o',markersize=4,color=color,elinewidth=1.2,capsize=2)
        ax.axvline(0,color='#777',lw=.8,ls='--');ax.set_ylim(len(rr)-.5,-.5)
        ax.set_yticks(range(len(rr)),[short(r['method']) for r in rr],fontsize=8)
        ax.set_title(d+' '+names[d],fontsize=12)
        ax.set_xlabel('Macro-F1 下降（百分点）' if rr[0]['task_metric']=='macro_f1' else 'RMSE 相对增加（%）')
        ax.grid(axis='x',alpha=.2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis='x',style='sci',scilimits=(-3,3),useOffset=False)
        ids.extend(x['definition_id'] for x in definitions if x['section'].startswith('3.') and x['use'].startswith(d+' '))
    fig.suptitle('固定模型任务变化：全部已评价方法 · '+str(page+1),fontsize=17)
    fig.text(.03,.015,'点＝已有结果均值；横线＝已有重复最小至最大值，不是置信区间。正值为退化，负值为改善。\n蓝＝已有消息 BER 均为零；橙＝存在非零 BER；灰＝当前记录不提供消息 BER。不同输入、消息量及辅助信息不相同，比较条件见数值矩阵与 CSV。',fontsize=10)
    fig.tight_layout(rect=[0,.065,1,.96],w_pad=2.8)
    save(fig,'primary_task_dots_'+str(page+1),'固定模型任务变化点图 · '+str(page+1),'01_primary_tasks',ids)

# Statistics: all fields retained, summaries standardized only for display.
# Undefined zero-variance denominators are explicit; original units are not mixed.
norm_fields=[];agg=defaultdict(list)
for r in stats:
    v=f(r,'variance_before');assert v>=0
    scope='完整验证' if r['scope'] in ['full_validation_numeric','entire_numeric_validation'] else '可修改范围'
    nm=f(r,'mean_abs_change')/math.sqrt(v) if v>0 else math.nan
    nv=f(r,'variance_abs_change')/v if v>0 else math.nan
    nr={**r,'display_scope':scope,'mean_change_in_baseline_sd':nm if np.isfinite(nm) else '',
        'variance_relative_abs_change':nv if np.isfinite(nv) else '',
        'normalization_status':'defined' if v>0 else 'zero_baseline_variance',
        'zero_variance_field_changed':v==0 and (f(r,'mean_abs_change')>0 or f(r,'variance_abs_change')>0)}
    norm_fields.append(nr);agg[r['dataset'],r['method'],scope].append(nr)
assert len(agg)==639*2
stat_rows=[]
for (d,m,s),rr in agg.items():
    out=dict(dataset=d,method=m,scope=s,fields=len(rr),undefined_fields=sum(x['normalization_status']!='defined' for x in rr),
             zero_variance_changed_fields=sum(x['zero_variance_field_changed'] for x in rr),
             primary_group=task_lookup[d,m]['display_group'])
    for metric in ['mean_change_in_baseline_sd','variance_relative_abs_change']:
        valid=[x for x in rr if x[metric]!='']
        if valid:
            most=max(valid,key=lambda x:x[metric]);out[metric+'_max']=most[metric];out[metric+'_median']=float(np.median([x[metric] for x in valid]));out[metric+'_max_field']=most['field']
        else:out[metric+'_max']=math.nan;out[metric+'_median']=math.nan;out[metric+'_max_field']=''
    stat_rows.append(out)
write('statistics_field_values',norm_fields);write('statistics_dataset_summaries',stat_rows)
for scope,stag in [('完整验证','full'),('可修改范围','support')]:
    for metric,key,definition,label in [('mean','mean_change_in_baseline_sd_max','E2-23','均值变化：字段最大 |Δμ| / σ0'),('variance','variance_relative_abs_change_max','E2-24','方差变化：字段最大 |Δv| / v0')]:
        for page,ds in enumerate([datasets[:11],datasets[11:]],1):
            rr=[dict(method=r['method'],col=r['dataset'],value=r[key],tag=r['primary_group']+(' · NA字段' if r['undefined_fields'] else '')) for r in stat_rows if r['scope']==scope and r['dataset'] in ds]
            matrix(rr,[(d,d+'\n'+names[d]) for d in ds],label+' · '+scope,f'statistics_{metric}_{stag}_{page}','02_statistics',[definition],
                   '这是便于比较不同单位字段的辅助显示量，不替代逐字段绝对变化，也不是可用标准。每格取定义有效字段的最大值，字段中位数、原单位结果另存 CSV。\nσ0、v0来自该字段无水印对照；零方差字段不加小常数，标 NA 并保留其原单位变化。不同 U 组分开解释。')

# Science and other tasks: retain every summary, each scope/initialization/seed.
scope_alias={'full_validation_numeric':'完整验证','full_validation':'完整验证','all_complete_validation_days':'完整站点日','all_complete_days':'完整站点日',
             'embedding_support':'可修改范围','support_touched_complete_days':'受修改站点日','all_interior':'内部网格','共同完整评分集合':'完整评分',
             '连续验证日期':'连续日期','完整正常＋异常验证记录':'正常＋异常','正常验证记录（FPR分母）':'正常记录'}
titles={25:'MHW成员变化',26:'DHW变化RMSE',27:'速度大小变化RMSE',28:'散度变化RMSE',29:'温度时间差分',30:'温度空间差分',31:'32日流量累计',32:'高流量事件成员变化',33:'波形RMSE',34:'时间差分RMSE',35:'QRS序列变化',36:'坡度变化RMSE',37:'坡向圆周RMSE',38:'Top-20集合损失',39:'加速度合向量RMSE',40:'频谱TV距离',41:'分表外电量RMSE',42:'水胶比RMSE',43:'响应结构RMSE',44:'日均污染物RMSE',45:'日峰值时间集合损失',46:'异常AP下降',47:'误报率FPR增加',48:'固定中心ARI下降',49:'重新聚类ARI下降',50:'聚类划分ARI损失',51:'重新训练F1下降',52:'重新训练RMSE增加'}
science_export=[]
for index,r in enumerate(science):
    assert r['comparison']=='X0→Xw'
    n=int(r['definition_id'].split('-')[1]);sc=scope_alias.get(r['scope'],r['scope'])
    detail=''
    if n==35:detail=r['metric'].split('__')[0]
    if n in [44,45]:detail=r['metric'].split('__')[0]
    if r['condition']:detail+=' '+r['condition'].replace('干净测试集；模型随机种子=','seed=').replace('固定训练中心；120个验证样本','固定中心').replace('已有成品；完整169条验证记录','原成品').replace('station=','流域')
    col=(r['definition_id'],detail.strip(),sc)
    groups=json.loads(r['primary_groups'])
    tag=','.join(groups) if groups else '见条件表'
    if n==37:tag+=' · N不同'
    if n==47 and json.loads(r['normal_in_support']) and all(str(x)=='0' for x in json.loads(r['normal_in_support'])):tag+=' · 正常未覆盖'
    rr={**r,'source_row':index,'column_key':json.dumps(col,ensure_ascii=False),'display_scope':sc,'tag':tag,'column_detail':detail.strip()}
    science_export.append(rr)
    assert f(r,'change_min')-1e-9<=f(r,'change_mean')<=f(r,'change_max')+1e-9
for d in sorted({x['dataset'] for x in science_export}):
    for category in ['science','other']:
        rs=[x for x in science_export if x['dataset']==d and ((int(x['definition_id'][3:])<=45)==(category=='science'))]
        if not rs:continue
        keys=sorted({x['column_key'] for x in rs},key=lambda k:(json.loads(k)[2] in ['可修改范围','受修改站点日'],json.loads(k)[0],json.loads(k)[1],json.loads(k)[2]))
        for page in range(math.ceil(len(keys)/8)):
            kk=keys[page*8:(page+1)*8];subset=[r for r in rs if r['column_key'] in kk]
            columns=[]
            for k in kk:
                r=next(x for x in subset if x['column_key']==k);n=int(r['definition_id'][3:]);detail=r['column_detail']
                if len(detail)>18:detail=detail[:18]+'…'
                label=r['definition_id']+' '+titles[n]+'\n'+(detail+'\n' if detail else '')+r['display_scope']+'\n('+r['unit']+')'
                columns.append((k,label))
            out=[dict(method=r['method'],col=r['column_key'],value=f(r,'change_mean'),tag=r['tag']) for r in subset]
            ids=sorted({r['definition_id'] for r in subset})
            name=f'{category}_{d}_{page+1}'
            matrix(out,columns,f'{d} {names[d]}：'+('科学计算与信号指标' if category=='science' else '异常检测／聚类／重新训练'),name,
                   '03_scientific' if category=='science' else '04_other_tasks',ids,
                   '数值为已有重复均值，各列保留独立用途、单位、评分范围和条件；不同列不求总分，0 不隐藏。U 编号连接主任务比较条件。\n初始化、模型种子和流域分别显示；完整条件、原始值、变化范围、评分数量、BER及来源见 scientific_and_other_results.csv。',signed=category=='other')
            for r in subset:
                plotted_science.add(r['source_row']);r['figure']=name
                if r['definition_id'] in ['E2-25','E2-36']:primary_seen.add((r['dataset'],r['method']))
coverage['E2-03']=set(coverage['E2-25']);coverage['E2-22']=set(coverage['E2-36'])
for r in science_export:
    t=task_lookup.get((r['dataset'],r['method']))
    if t and t['display_group'] in json.loads(r['primary_groups']):
        r.update(primary_ber_percent=100*f(t,'ber_mean') if t['ber_mean'] else '',information_bits=t['information_bits'],parameters=t['parameters'],comparison_conditions=t['conditions'])
    else:r.update(primary_ber_percent='',information_bits='',parameters='',comparison_conditions='独立输入；不拼接主任务BER，见sources')
write('scientific_and_other_results',science_export)
assert len(plotted_science)==2236 and primary_seen==set(task_lookup)

# Failure audit: decode output measures, never arbitrary match-score conversions.
audit=[]
for table in [dev,val]:
    for r in table:
        record=js(r['source']);info=int(r['information_bits'])
        for stage,key in [('原生嵌入','native_proposal_detection'),('取整','rounded_unbounded_detection'),('预算处理及保存','positive')]:
            p=record[key];ber=float(p['message_ber']);erased=sum(v not in [0,1] for v in p.get('bits',[]))
            mismatch=int(round(ber*info));assert mismatch>=erased
            diag=record['diagnostics']
            audit.append(dict(dataset=r['dataset'],method=r['method'],parameter=r['parameter'],input_stage=r['stage'],process_stage=stage,
                              ber_percent=100*ber,erasure_percent=100*erased/info,wrong_decoded_bit_percent=100*(mismatch-erased)/info,
                              missing_positions=p.get('missing_bits',''),tied_positions=p.get('tied_observed_bits',''),
                              uncovered_message_positions=diag.get('uncovered_message_positions',''),
                              projection_changed_cells=record['budget_projection_changed_cells'],source=r['source']))
replay=read('reports/rp1_empirical_figures_v2/qim_shuttle_stage_replay.csv')
for r in replay:
    audit.append(dict(dataset='D12',method='QIM',parameter='10',input_stage='historical_r'+r['repeat'],process_stage=r['stage'],
                      ber_percent=100*f(r,'ber'),erasure_percent=100*f(r,'erased_bits')/64,
                      wrong_decoded_bit_percent=100*(f(r,'ber')-f(r,'erased_bits')/64),
                      projection_changed_cells=r['projection_changed_cells'],source=r['source'],
                      candidate_exactly_matches_saved=r['candidate_exactly_matches_saved']))
write('failure_stage_results',audit)
diag_rows=[]
for d,m in [('D14','Sion'),('D14','Shehab'),('D20','ECGMetadata')]:
    t=task_lookup[d,m]
    for path in json.loads(t['source_records']):
        rec=js(path);pos=rec['positive'];diag=rec['diagnostics'];parts=diag.get('partitions',[])
        bits=pos.get('bits',[]);info=len(bits)
        diag_rows.append(dict(dataset=d,method=m,source=path,ber_percent=100*float(pos['message_ber']),
                              erased_bit_percent=100*sum(x not in [0,1] for x in bits)/info if info else '',
                              skipped_subsets=diag.get('skipped_subsets',''),subsets=diag.get('subsets',''),
                              partitions=len(parts),nonconverged_partitions=sum(not x.get('converged',False) for x in parts),
                              search_sweeps=json.dumps(sorted({x.get('sweeps') for x in parts})),
                              raw_native_valid=pos.get('valid',''),historical_accept=t['native_accept_all'],
                              explanation=('有限搜索跳过子集，存在未恢复位；不能据此推定原论文算法失败' if m=='Sion' else '分区优化达到两轮搜索上限且未收敛；当前受限适配结果' if m=='Shehab' else '消息BER为零；历史接受条件不是消息恢复误码，须分开报告')))
write('failure_diagnostics',diag_rows)
inventory=[]
for r in tasks:
    if r['ber_mean'] and f(r,'ber_max')>0:
        supported=(r['dataset'],r['method']) in [('D12','QIM'),('D14','Sion'),('D14','Shehab')]
        inventory.append({k:r[k] for k in ['dataset','method','parameters','information_bits','ber_mean','ber_min','ber_max','source_records']}|{'cause_status':'本轮定位，见诊断表' if supported else '本轮未逐项定位；不可从代表案例外推'})
write('unattacked_nonzero_ber_inventory',inventory)

# A concrete before/after-stage figure, not run-pass counts.
fig,axes=plt.subplots(1,3,figsize=(16,4.7))
for ax,m in zip(axes,['HGW','NSHGW','SCPW']):
    for stage,marker in [('validation_A','o'),('validation_B','s')]:
        rs=[x for x in audit if x['dataset']=='D24' and x['method']==m and x['input_stage']==stage]
        param=sorted({x['parameter'] for x in rs},key=float if m=='SCPW' else str)[0]
        rs=[x for x in rs if x['parameter']==param]
        ax.plot(range(3),[x['ber_percent'] for x in rs],marker=marker,label=stage[-1]+' / '+param)
    ax.set_xticks(range(3),['原生嵌入','取整','预算处理\n及保存']);ax.set_ylabel('BER（%）');ax.set_title('Forest · '+m);ax.grid(alpha=.2);ax.legend(title='输入 / 参数',fontsize=8)
fig.suptitle('未攻击恢复错误定位：比较同一配置的处理阶段',fontsize=15)
fig.tight_layout(rect=[0,0,1,.93]);save(fig,'failure_budget_stages','未攻击恢复错误：阶段定位','06_failure_audit')

# Parameter is the x-axis; exploration and independent validation are separate.
parameter_export=[]
for method,parameter_name in [('QIM','strength'),('ATBaM-adapted','gamma'),('SCPW','residual_fraction')]:
    fig,axes=plt.subplots(3,4,figsize=(17,10))
    for i,d in enumerate(['D15','D04','D24']):
        ds=[r for r in dev if r['method']==method and r['dataset']==d]
        assert len(ds)==3
        inputs={r['input_sha256'] for r in ds};messages={r['payload_sha256'] for r in ds}
        assert len(inputs)==1 and len(messages)==1
        configs=[('ber','BER（%）',100),('changed_fraction','实际修改数值比例（%）',100),('nrmse','输入 NRMSE',1),
                 ('mhw_changed_fraction','MHW 成员变化（%）',100) if d=='D04' else ('task_loss_pp','Macro-F1 下降（百分点）',1)]
        for j,(key,label,scale) in enumerate(configs):
            ax=axes[i,j]
            for stage,tab,col,ls,mark in [('development',dev,'#286da8','-','o'),('validation_A',val,'#db713d','--','s'),('validation_B',val,'#4a9866',':','^')]:
                rr=sorted([r for r in tab if r['method']==method and r['dataset']==d and r['stage']==stage],key=lambda r:f(r,'parameter'))
                if not rr:continue
                ax.plot([f(r,'parameter') for r in rr],[scale*f(r,key) for r in rr],color=col,ls=ls,marker=mark,
                        label={'development':'参数探索输入','validation_A':'独立验证 A','validation_B':'独立验证 B'}[stage])
                if j==0:
                    for r in rr:
                        parameter_export.append({k:r[k] for k in ['dataset','method','parameter','stage','ber','nrmse','changed_fraction','task_loss_pp','mhw_changed_fraction','dhw_rmse','information_bits','coded_bits','input_sha256','payload_sha256','source']})
            ax.set_xticks(sorted(f(r,'parameter') for r in ds));ax.set_xlabel(parameter_name);ax.set_ylabel(label);ax.grid(alpha=.2)
            if key!='task_loss_pp':ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useOffset=False)
            ax.set_title(names[d]+' · '+label,fontsize=10)
            if i==0 and j==0:ax.legend(fontsize=8)
    fig.suptitle(method+'：参数值 → 指标变化',fontsize=17)
    fig.text(.05,.012,'不同线表示不同输入，不合并为重复。独立验证只画实际保存的参数点；缺少中间档不补点、不作平滑拟合。全部为未攻击数据。',fontsize=9)
    fig.tight_layout(rect=[0,.045,1,.95],h_pad=1.8)
    save(fig,'parameter_'+method.replace('-adapted',''),method+'：参数敏感性','05_parameters')
write('parameter_results',parameter_export)

# Existing attack observations, with parameter (not attack strength) on x.
attack_rows=read('reports/rp1_fair_validation_v1/attack_summary.csv')
attack_obs=read('reports/rp1_fair_validation_v1/attack_observations.csv')
attack_keys=['method','parameter','stage','attack','level']
attack_groups=defaultdict(list)
for r in attack_obs:attack_groups[tuple(r[k] for k in attack_keys)].append(r)
attack_export=[]
for r in attack_rows:
    oo=attack_groups[tuple(r[k] for k in attack_keys)]
    for metric in ['ber','task_loss_pp']:
        assert np.isclose(np.mean([f(x,metric) for x in oo]),f(r,metric+'_mean'))
    for x in oo:assert np.isclose(100*(f(x,'clean_f1')-f(x,'marked_f1')),f(x,'task_loss_pp'))
    attack_export.append({k:r[k] for k in attack_keys+['ber_mean','ber_q10','ber_q90','clean_f1_mean','marked_f1_mean','task_loss_pp_mean']}|
                         {'task_loss_pp_q10':float(np.percentile([f(x,'task_loss_pp') for x in oo],10)),
                          'task_loss_pp_q90':float(np.percentile([f(x,'task_loss_pp') for x in oo],90))})
for method,paramname in [('QIM','strength'),('ATBaM-adapted','gamma')]:
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for i,stage in enumerate(['validation_A','validation_B']):
        baseline=[r for r in val if r['dataset']=='D24' and r['method']==method and r['stage']==stage]
        assert len({r['input_sha256'] for r in baseline})==1 and len({r['payload_sha256'] for r in baseline})==1
        for j,(metric,label,scale) in enumerate([('ber','攻击后 BER（%）',100),('task_loss_pp','相对同样受攻击对照的 F1 下降（百分点）',1)]):
            ax=axes[i,j]
            for attack,color in [('delete','#296fa7'),('update','#bc6735')]:
                for level,ls,mark in [('10','-','o'),('50','--','s')]:
                    rr=sorted([r for r in attack_export if r['method']==method and r['stage']==stage and r['attack']==attack and r['level']==level],key=lambda r:f(r,'parameter'))
                    assert len(rr)==2
                    xx=[f(r,'parameter') for r in rr]
                    yy=[scale*f(r,metric+'_mean') for r in rr]
                    qq=metric if metric=='ber' else 'task_loss_pp'
                    ax.plot(xx,yy,color=color,ls=ls,marker=mark,label=('删除记录' if attack=='delete' else '更新数值')+' '+level+'%')
                    ax.fill_between(xx,[scale*f(r,qq+'_q10') for r in rr],[scale*f(r,qq+'_q90') for r in rr],color=color,alpha=.09)
            ax.set_xticks(sorted(f(r,'parameter') for r in baseline));ax.set_xlabel(paramname);ax.set_ylabel(label)
            ax.set_title('Forest 独立验证 '+stage[-1]);ax.grid(alpha=.2)
            if metric=='ber':ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if i==0 and j==0:ax.legend(fontsize=8)
    fig.suptitle(short(method)+'：固定攻击条件下，参数值 → 恢复与任务变化',fontsize=16)
    fig.text(.04,.015,'点＝已有攻击结果均值；阴影＝攻击随机性产生的第10—90百分位范围，不是置信区间。只有两个已测参数点，连线仅帮助阅读。\n任务对照：同一种攻击、同一攻击位置和强度处理后的无水印数据；A、B是不同输入。本图不代表全部攻击类型或全部方法。',fontsize=9)
    fig.tight_layout(rect=[0,.065,1,.95])
    save(fig,'parameter_attacks_'+method.replace('-adapted',''),short(method)+'：固定攻击下的参数比较','05_parameters')
write('parameter_attack_results',attack_export)

# Exact coverage ledger: 52 definition entries are not 52 independent tasks.
ledger=[]
for r in definitions:
    id=r['definition_id'];assert coverage[id],('unplotted definition',id)
    ledger.append({**r,'figures':json.dumps(sorted(coverage[id]),ensure_ascii=False),'coverage_status':'已有结果已绘图；不表示所有方法均有该用途实验'})
write('definition_figure_coverage',ledger)
for b in books.values():b.close()
tracked(Path(__file__))
tracked('scripts/rp1/empirical_v2_qim_audit.py')
(OUT/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
(OUT/'figure_index.json').write_text(json.dumps(figures,ensure_ascii=False,indent=2)+'\n')

# Offline gallery with lazy-loaded figures; no remote data or dependencies.
sections=[]
booknames={'01_primary_tasks':'固定模型任务','02_statistics':'均值与方差保持','03_scientific':'科学计算与信号指标','04_other_tasks':'异常检测、聚类与重新训练','05_parameters':'参数敏感性','06_failure_audit':'未攻击恢复失败核查'}
for book in booknames:
    cards=''.join(f'<details><summary>{html.escape(r["title"])} · {r["name"]}</summary><a href="{r["name"]}.svg">矢量图 SVG</a><img loading="lazy" src="{r["name"]}.png" alt="{html.escape(r["title"])}"></details>' for r in figures if r['book']==book)
    sections.append(f'<section><h2>{booknames[book]}</h2><a href="{book}.pdf">打开本部分 PDF</a>{cards}</section>')
page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>RP1 完整结果图</title><style>body{font:16px/1.6 sans-serif;max-width:1500px;margin:32px auto;padding:0 20px;color:#182936}h1,h2{color:#111}details{border:1px solid #ccd5df;margin:12px 0;padding:12px}summary{cursor:pointer;font-weight:bold}img{display:block;max-width:100%;height:auto}a{color:#17659b}</style><h1>RP1：实验二完整结果图与参数分析</h1><p>全部52条指标定义均有对应图；条目存在交叉，不代表52个独立实验。0保留，未评价记—；不同条件组不可直接作算法排名。生成于2026-11-02。</p><p><a href="definition_figure_coverage.csv">指标—图片对应表</a> · <a href="scientific_and_other_results.csv">科学与其他任务数值</a> · <a href="primary_results.csv">全部主任务与比较条件</a> · <a href="statistics_field_values.csv">逐字段统计量</a></p>'+''.join(sections)+'</html>'
(OUT/'index.html').write_text(page)
verification=dict(status='PASS',primary_combinations_covered=len(primary_seen),science_and_other_summaries_plotted=len(plotted_science),
                  field_summaries_retained=len(norm_fields),statistics_combinations=len(agg)//2,definitions_covered=len(ledger),
                  figures=len(figures),new_inputs=0,new_parameter_configurations=0,new_training_runs=0,
                  historical_embedding_stage_replays=3,parameter_methods=['QIM','ATBaM-adapted','SCPW'],
                  verification_scope='读取既有结果并核对覆盖、公式、条件；仅Shuttle/QIM补做分阶段复算且数组完全匹配；不是重跑所有原实验')
(OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(verification,ensure_ascii=False,indent=2))
