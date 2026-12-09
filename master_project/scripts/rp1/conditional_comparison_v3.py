"""Three complete comparison tables and conditional empirical analysis.

Read existing frozen results only. No embedding, training, attack, or selector
competition. Run with .venv/bin/python scripts/rp1/conditional_comparison_v3.py.
"""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_conditional_comparison_mpl')
sys.path.append(str(ROOT/'artifacts/scientific_grid_plot_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT=ROOT/'reports/rp1_conditional_comparison_v3'
FIG=OUT/'figures';DOC=ROOT/'docs'
SOURCES={};PARAMS={};RECORDS={};CHECKS={}
def tracked(path):
    p=ROOT/path if not Path(path).is_absolute() else Path(path)
    SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def js(path):return json.loads(tracked(path).read_text())
def csv(path):return pd.read_csv(tracked(path),low_memory=False)
def save(name,df):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def dump(name,obj):(OUT/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def fmt(x):
    if isinstance(x,(list,dict)):return json.dumps(x,ensure_ascii=False)
    if x is None or pd.isna(x):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.7g}'
    return str(x).replace('|','/').replace('\n',' ')
def md(frame):
    return '| '+' | '.join(frame.columns)+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'
def short(n):
    return n.replace('-numeric-adapted','').replace('-relational-adapted','').replace('-BCH-core-adapted','-BCH').replace('-cluster-adapted','-cluster').replace('-adapted','').replace('Ontology-guided','Ontology')
def param_text(r):
    pars={}
    for node in r['parameters']:
        for k,v in node.get('p',{}).items():
            if k=='selected_original_columns':
                pars['fields']=f'{len(v)} columns'
            elif isinstance(v,(int,float,bool)) or (isinstance(v,str) and len(v)<30):pars[k]=v
    text='; '.join(f'{k}={v}' for k,v in pars.items())
    return text or '固定配置；见完整参数'
def source_record(d,m):
    k=(d,m)
    if k not in RECORDS:
        r=js(f'results/rp1_recovery_evaluation_v1/uses/{d}/{m}/record.json');RECORDS[k]=r
        PARAMS[d+'/'+m]=dict(parameters=r['parameters'],input_shape=r['input_shape'],input_sha256=r['input_sha256'],
          export_policy=r['export_policy'],message_bits=r['message_bits'],source=f'results/rp1_recovery_evaluation_v1/uses/{d}/{m}/record.json')
    return RECORDS[k]
def figure_save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=190,bbox_inches='tight')
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)

def experiment1(cf):
    coverage=csv('reports/rp1_core_review_v2/all_methods_configuration_coverage.csv')
    save('experiment1_compatibility_all',coverage)
    cost=csv('reports/rp1_recovery_evaluation_v1/cost_comparison.csv')
    protocol=js('configs/rp1/recovery_evaluation_v1/cost.json')
    rows=[]
    for r in cost.to_dict('records'):
        folder='native' if pd.isna(r['scale_rows']) else str(int(r['scale_rows']))
        details=[js(f'results/rp1_recovery_evaluation_v1/cost/{r["dataset"]}/{r["method"]}/{folder}/r{i}.json') for i in range(3)]
        assert all(x['input_sha256']==r['input_sha256'] and x['message_bits']==r['message_bits'] for x in details)
        assert all(x['parameters']==details[0]['parameters'] for x in details)
        for op in ['embed','extract']:
            np.testing.assert_allclose(np.median([x[op+'_seconds'] for x in details]),r[op+'_seconds_median'],rtol=1e-10)
        ref=source_record(r['dataset'],r['method'])
        assert details[0]['parameters']==ref['parameters']
        r.update(parameter_summary=param_text(ref),parameters_json=json.dumps(ref['parameters'],ensure_ascii=False),
                 export_policy=ref['export_policy'],original_required=ref['original_required'],
                 sample_type='native' if folder=='native' else 'scale',threads=protocol['threads'],cpu_model=protocol['cpu_model'],
                 timing_scope=protocol['timing'],source=f'results/rp1_recovery_evaluation_v1/cost/{r["dataset"]}/{r["method"]}/{folder}',
                 recovery_qualified=r['ber_max']==0)
        r['erased_bits_max']=max(x['erased_bits'] for x in details)
        r['distortion_NRMSE_mean']=np.mean([x['distortion']['nrmse'] for x in details])
        r['modified_fraction_mean']=np.mean([x['distortion']['modified_fraction'] for x in details])
        r['effective_groups']=details[0]['diagnostics'].get('nonempty_groups',np.nan)
        for op in ['embed','extract']:
            for stat in ['median','min','max']:r[f'{op}_ms_{stat}']=1000*r[f'{op}_seconds_{stat}']
        rows.append(r)
    t=pd.DataFrame(rows)
    groups={k:f'C{i+1:02d}' for i,k in enumerate(sorted(set(zip(t.dataset,t.input_sha256,t.message_bits,t.sample_type))))}
    t['comparison_group']=[groups[k] for k in zip(t.dataset,t.input_sha256,t.message_bits,t.sample_type)]
    for op in ['embed','extract']:
        t[op+'_rank']=np.nan
        for _,g in t[t.recovery_qualified].groupby('comparison_group'):
            if len(g)>1:t.loc[g.index,op+'_rank']=g[op+'_ms_median'].rank(method='min')
    save('experiment1_cost_all',t)
    text=['# 实验一完整比较表：兼容性与计算成本\n\n',
      '当前29种消息／指纹方法在22个数据集上有529个BER=0配置、109个不兼容组合。另11种原生核验方法保留其独立接口，BER不适用。以下成本为29种消息方法的当前配置，不能代表原生核验方法的成本。\n\n',
      '[全部880项兼容性登记](../reports/rp1_conditional_comparison_v3/experiment1_compatibility_all.csv) · [完整参数与成功点表](RP1_Compatibility_Configuration_Table.md) · [49项成本CSV](../reports/rp1_conditional_comparison_v3/experiment1_cost_all.csv)\n\n',
      '兼容性表中的成功参数是已测试的离散点，不是连续保证区间。成本按相同输入指纹、消息长度、硬件和计时方式分组。修改字段、辅助信息及参数差异在组内保留，比较的是各方法当前可恢复配置，不声称扰动完全相同。\n\n',
      f'计时环境：{protocol["cpu_model"]}，单线程、串行、固定CPU；每项3次独立进程计时。主时间仅包含嵌入或提取，构造、导出、内存序列化、进程峰值内存另列CSV，不包含磁盘I/O。用中位数排序，最小—最大值显示计时波动。\n\n']
    for gid,g in t.groupby('comparison_group'):
        g=g.sort_values(['embed_rank','method']);r=g.iloc[0]
        text += [f'## {gid}：{r.dataset}，{int(r.input_rows)}条，{int(r.message_bits)} bit，{r.sample_type}\n\n',
          f'输入形状：`{r.input_shape}`；共同输入SHA256：`{r.input_sha256}`。BER不为0的耗时仍展示，但不进入成功配置排名。\n\n',
          md(g[['method','ber_max','embed_rank','embed_ms_median','embed_ms_min','embed_ms_max','extract_rank','extract_ms_median','side_bytes','parameter_summary','export_policy']].rename(columns={
          'method':'方法ID','ber_max':'最大BER','embed_rank':'嵌入名次','embed_ms_median':'嵌入中位/ms','embed_ms_min':'嵌入最小/ms','embed_ms_max':'嵌入最大/ms','extract_rank':'提取名次','extract_ms_median':'提取中位/ms','side_bytes':'辅助信息/字节','parameter_summary':'参数简写','export_policy':'导出方式'})),'\n']
    text+=['## 方法名称与范围\n\n[论文显示名称映射](../reports/rp1_core_conclusions_v1/baseline_display_names.csv)。表内保留实现ID，避免将本地适配误写为原论文完全复现。\n']
    (DOC/'RP1_Conditional_Comparison_Experiment1.md').write_text(''.join(text))
    return t,coverage

def experiment2(cf):
    audit=csv('reports/rp1_utility_framework_v1/comparison_audit.csv')
    purpose=csv('reports/rp1_utility_score_v1/purpose_values.csv')
    local=csv('reports/rp1_utility_score_v1/omission_scoring_scope_all.csv')
    rows=[]
    for r in cf.to_dict('records'):
        rec=source_record(r['dataset'],r['method'])
        assert rec['message_bits']==r['message_bits']
        vals=[x['task']['watermark']['primary'] for x in rec['checks']]
        np.testing.assert_allclose(np.mean(vals),r['task_change'],rtol=1e-9,atol=1e-12)
        r['parameter_summary']=param_text(rec)
        r['parameters_json']=json.dumps(rec['parameters'],ensure_ascii=False)
        for metric in ['accuracy','macro_f1','rmse']:
            for which,alias in [('reference_metrics','before'),('marked_metrics','after')]:
                v=[x['task']['watermark'].get(which,{}).get(metric,np.nan) for x in rec['checks']]
                r[metric+'_'+alias]=np.mean(v)
        r['accuracy_drop_pp']=100*(r['accuracy_before']-r['accuracy_after'])
        r['prediction_change_rmse']=np.mean([x['task']['watermark'].get('prediction_change_rmse',np.nan) for x in rec['checks']])
        rows.append(r)
    task=pd.DataFrame(rows).merge(audit[['dataset','method','input_sha256','indices_sha256','reference_sha256']],on=['dataset','method'],validate='one_to_one')
    task['task_rank']=task.groupby('group_id').task_change.rank(method='min')
    task.loc[task.groupby('group_id').method.transform('size')<2,'task_rank']=np.nan
    scope=local[['dataset','method','input_scoring_records','input_coverage_percent','input_task_rmse_increase_percent','full_label_change_percent','input_label_change_percent','modified_label_change_percent']]
    task=task.merge(scope,on=['dataset','method'],how='left',validate='one_to_one')
    save('experiment2_task_all',task)
    extras=['parameter_summary','parameters_json','input_sha256','indices_sha256','reference_sha256']
    purpose=purpose.merge(task[['dataset','method']+extras],on=['dataset','method'],validate='many_to_one')
    purpose['rank']=purpose.groupby(['group_id','purpose']).signed_change.rank(method='min')
    purpose.loc[purpose.groupby(['group_id','purpose']).method.transform('size')<2,'rank']=np.nan
    save('experiment2_purposes_all',purpose)
    save('experiment2_local_scope_all',local)
    # Per-group completeness covers singleton results without pretending a rank.
    manifest=[]
    text=['# 实验二完整比较表：数据用途影响\n\n',
      '覆盖29种消息／指纹方法、22个数据集、529个当前BER=0配置。按共同输入、消息量、对照数据、模型及评分范围分组；不按全矩阵直接排总名次。各方法采用当前已验证恢复参数，辅助信息和允许修改字段不同，均另列。\n\n',
      '[529项任务与参数原始值](../reports/rp1_conditional_comparison_v3/experiment2_task_all.csv) · [958项用途主指标与参数](../reports/rp1_conditional_comparison_v3/experiment2_purposes_all.csv) · [局部评分全部结果](../reports/rp1_conditional_comparison_v3/experiment2_local_scope_all.csv) · [完整参数JSON](../reports/rp1_conditional_comparison_v3/configuration_parameters.json)\n\n',
      '任务列保留带符号变化，并按变化从小到大排列。宏F1下降单位为百分点；预测RMSE增幅单位为%；科学计算使用各自单位。负值表示当前模型得分改善，不代表原数据得到普遍改善。并列不强行分胜负；只有一种方法的组只报告数值。\n\n',
      '对照X0为当前数值表示转换后的数据；Xw为保存后的水印数据。主变化比较Xw与X0，CSV同时保留表示转换变化及相对原始数据的总变化。原始F1／RMSE为各次结果平均；RMSE相对增幅是逐次计算后平均。重复范围是消息／密钥变化范围，不是统计置信区间。\n\n',
      '## 指标范围\n\n主表每个现有用途选一个主指标，不把所有中间统计量都加权。科学计算列覆盖已有19项主用途；52项定义中的重复定义、解释指标和补充用途分别处理。完整现有科学数值、异常检测、重新聚类与补充模型结果均可从以下原始表查看，不能误认为未纳入主图就未评价：\n\n',
      '- [完整科学计算逐次结果](../reports/rp1_recovery_evaluation_v1/scientific_metrics.csv)\n- [补充指标](../reports/rp1_recovery_evaluation_v1/supplementary_metrics.csv) · [补充模型、峰值与重新聚类](../reports/rp1_recovery_evaluation_v1/supplementary_models_peaks_clusters.csv)\n- [52项用途定义及当前配置适用状态](../reports/rp1_utility_framework_v1/metric_mapping.csv)：历史训练用途、CAMELS事件等不混入当前配置排名。\n\n']
    for (d,gid),g in task.groupby(['dataset','group_id']):
        g=g.sort_values(['task_rank','method']);r=g.iloc[0]
        for key in ['input_sha256','indices_sha256','reference_sha256','message_bits','scored_entries','primary_metric']:assert g[key].nunique(dropna=False)==1,(gid,key)
        manifest.append(dict(dataset=d,group=gid,methods=len(g),members=';'.join(g.method),input_shape=r.input_shape,message_bits=r.message_bits,scored_entries=r.scored_entries,input_sha256=r.input_sha256,reference_sha256=r.reference_sha256))
        text += [f'## {d} {r.dataset_name} · 组 `{gid}`\n\n',
         f'全部{len(g)}种符合共同输入条件的方法；形状`{r.input_shape}`，消息{int(r.message_bits)} bit，评分输出数{int(r.scored_entries)}。主指标：`{r.primary_metric}`。\n\n',
         md(g[['method','task_rank','task_change','task_min','task_max','macro_f1_before','macro_f1_after','rmse_before','rmse_after','accuracy_drop_pp','nrmse_full','modified_fraction_full','side_bytes_mean','parameter_summary']].rename(columns={
          'method':'方法ID','task_rank':'组内名次','task_change':'主指标变化均值','task_min':'变化最小','task_max':'变化最大','macro_f1_before':'对照F1','macro_f1_after':'水印F1','rmse_before':'对照RMSE','rmse_after':'水印RMSE','accuracy_drop_pp':'Accuracy下降/百分点','nrmse_full':'数值NRMSE','modified_fraction_full':'全体修改比例','side_bytes_mean':'辅助信息/字节','parameter_summary':'参数简写'})),'\n',
         md(g[['method','permitted_columns','modified_fields','export_policy','original_required']].rename(columns={'method':'方法ID','permitted_columns':'允许修改字段','modified_fields':'实际修改字段','export_policy':'导出方式','original_required':'需原始数据'})),'\n']
        sci=purpose[(purpose.group_id==gid)&(purpose.family=='SCI')]
        for (pid,label,unit),sg in sci.groupby(['purpose','label','unit']):
            text += [f'**{pid}：{label}，单位：{unit}，越小变化越小。**\n\n',
             md(sg.sort_values(['rank','method'])[['method','rank','signed_change','value_min','value_max']].rename(columns={'method':'方法ID','rank':'本用途名次','signed_change':'变化均值','value_min':'变化最小','value_max':'变化最大'})),'\n']
        if g.input_task_rmse_increase_percent.notna().any() or g.input_label_change_percent.notna().any():
            text += ['**局部评分补充：** 相关记录由输入／时间窗口依赖确定；实际修改记录由方法决定，不能当作各方法共同测试集。\n\n',md(g[['method','input_scoring_records','input_coverage_percent','input_task_rmse_increase_percent','full_label_change_percent','input_label_change_percent','modified_label_change_percent']].rename(columns={'method':'方法ID','input_scoring_records':'相关评分记录','input_coverage_percent':'相关记录占比/%','input_task_rmse_increase_percent':'相关记录RMSE增幅/%','full_label_change_percent':'全体类别变化/%','input_label_change_percent':'相关记录类别变化/%','modified_label_change_percent':'修改记录类别变化/%'})),'\n']
    save('experiment2_groups',pd.DataFrame(manifest))
    (DOC/'RP1_Conditional_Comparison_Experiment2.md').write_text(''.join(text))
    return task,purpose

def experiment3(task):
    robust=csv('reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
    details=csv('reports/rp1_recovery_evaluation_v1/robustness_details.csv')
    unsupported=csv('reports/rp1_recovery_evaluation_v1/robustness_unsupported.csv')
    cfgs=js('configs/rp1/minimum_budget_v1/selected_configurations.json')
    lookup={(r['dataset'],r['method']):r for r in cfgs['configurations']}
    table=[];configs=[]
    for (method,variant),g in robust.groupby(['method','configuration']):
        reg=lookup['D24',method];rec=source_record('D24',method)
        checks=rec['checks'];kind='task' if variant=='selected' else 'upper_task'
        values=[x[kind]['watermark']['primary'] for x in checks]
        assert len(values)==3
        sub=details[(details.method==method)&(details.configuration==variant)]
        assert sub.input_sha256.nunique()==1 and sub.message_bits.nunique()==1
        value=reg['selected_value'] if variant=='selected' else reg['baseline_value']
        reference=task[(task.dataset=='D24')&(task.method==method)].iloc[0]
        params=json.loads(reference.parameters_json)
        if variant=='upper':
            # Original full parameter list is explicitly recovered from the
            # successful upper configuration, never replaced by lower params.
            upper=js(f'results/rp1_minimum_budget_v1/pairs/D24/{method}/audit.json')
            params=upper['baseline_parameters']
            assert upper['baseline_value']==value
        cfg=dict(method=method,configuration=variant,parameter=reg['parameter'],parameter_value=value,
          parameters_json=json.dumps(params,ensure_ascii=False),parameter_summary=param_text({'parameters':params}),
          input_sha256=sub.input_sha256.iloc[0],input_rows=int(g.input_rows.iloc[0]),message_bits=int(g.message_bits.iloc[0]),
          clean_task_F1_drop_pp=np.mean(values),clean_task_min_pp=min(values),clean_task_max_pp=max(values),
          export_policy=rec['export_policy'],original_required=rec['original_required'],source=f'results/rp1_recovery_evaluation_v1/robustness/{method}/record.json')
        # Explicit distortion values from the existing paired budget audit.
        budget=csv('reports/rp1_minimum_budget_v1/configuration_comparison.csv')
        b=budget[(budget.dataset=='D24')&(budget.method==method)].iloc[0]
        cfg['NRMSE']=b['selected_NRMSE_mean' if variant=='selected' else 'baseline_NRMSE_mean']
        configs.append(cfg)
        for row in g.to_dict('records'):
            rr=sub[(sub.attack==row['attack'])&(sub.level==row['level'])]
            assert len(rr)==row['observations']
            np.testing.assert_allclose(rr.ber.mean(),row['BER_mean'],rtol=1e-9,atol=1e-12,equal_nan=True)
            table.append(dict(row,**{k:v for k,v in cfg.items() if k not in row},attack_status='evaluated'))
    out=pd.DataFrame(table);cc=pd.DataFrame(configs)
    # Group by identical input and message, not merely dataset name or row count.
    out['comparison_group']=out.input_sha256.str[:12]+'-b'+out.message_bits.astype(str)
    out['BER_rank']=np.nan
    for _,g in out[(out.configuration=='selected')&(out.decoder_failure_fraction==0)].groupby(['comparison_group','attack','level']):
        if len(g)>1:out.loc[g.index,'BER_rank']=g.BER_mean.rank(method='min')
    save('experiment3_attacks_all',out);save('experiment3_parameters_all',cc);save('experiment3_unsupported',unsupported)
    text=['# 实验三完整比较表：Forest鲁棒性与参数代价\n\n',
      '[全部攻击结果及参数CSV](../reports/rp1_conditional_comparison_v3/experiment3_attacks_all.csv) · [全部配置的扰动与无攻击任务变化](../reports/rp1_conditional_comparison_v3/experiment3_parameters_all.csv) · [接口不支持项](../reports/rp1_conditional_comparison_v3/experiment3_unsupported.csv)\n\n',
      '只比较Forest。按共同输入指纹、记录数、消息长度分组；SelfID为32位，与64位方法分开。selected为当前成功配置，upper为此前成功的较高参数；只在同一方法内解释参数变化，不将不同方法的参数值当作统一预算。\n\n',
      '攻击强度按原始记录比例定义：删除压缩记录；更新复制开发期供体的10个数值字段，保留原ID及标签；替换同时更换整条记录、ID及标签；置零将10个数值字段设为0；组合攻击按已登记比例执行。相同输入使用配对攻击位置。完整定义见[固定攻击协议](../configs/rp1/recovery_evaluation_v1/robustness.json)。\n\n',
      'BER均值来自3份既有成品、每份30个攻击随机种子。解码异常率单列，不将异常默认为BER=0或1；有异常的配置不进入完整恢复排名。无攻击任务下降采用完整固定评分范围；攻击后配对任务下降只使用攻击种子0，比较受到相同攻击的对照与水印数据，二者不能混为同一指标。\n\n',
      '## 全部已测参数的用途代价\n\n',md(cc[['method','configuration','input_rows','parameter','parameter_value','NRMSE','clean_task_F1_drop_pp','clean_task_min_pp','clean_task_max_pp','parameter_summary']].rename(columns={'method':'方法ID','configuration':'配置','input_rows':'记录数','parameter':'参数','parameter_value':'参数值','NRMSE':'数值NRMSE','clean_task_F1_drop_pp':'无攻击F1下降/百分点','clean_task_min_pp':'最小','clean_task_max_pp':'最大','parameter_summary':'参数简写'})),'\n']
    for (gid,attack,level),g in out.groupby(['comparison_group','attack','level']):
        g=g.sort_values(['BER_rank','BER_mean','method','configuration']);r=g.iloc[0]
        text += [f'## {gid} · {int(r.input_rows)}条 · {int(r.message_bits)} bit · {attack} {level}%\n\n',
         md(g[['method','configuration','parameter_value','BER_rank','BER_mean','BER_min','BER_max','decoder_failure_fraction','erasure_fraction_mean','clean_task_F1_drop_pp','task_macro_f1_drop_pp_seed0_mean']].rename(columns={'method':'方法ID','configuration':'配置','parameter_value':'参数值','BER_rank':'当前配置名次','BER_mean':'平均BER','BER_min':'最小BER','BER_max':'最大BER','decoder_failure_fraction':'解码异常率','erasure_fraction_mean':'擦除位比例','clean_task_F1_drop_pp':'无攻击F1下降/百分点','task_macro_f1_drop_pp_seed0_mean':'攻击后配对F1下降/百分点'})),'\n']
    text += ['## 不支持的攻击接口（不是BER=0）\n\n',md(unsupported[['method','input_rows','message_bits','configuration','attack','reason']].drop_duplicates()),'\n']
    (DOC/'RP1_Conditional_Comparison_Experiment3.md').write_text(''.join(text))
    return out,cc

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9']
def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.labelsize':10,'legend.fontsize':9,'pdf.fonttype':42,'svg.fonttype':'none'})

def draw_cost(cost):
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    g=cost[cost.sample_type=='scale']
    for i,(m,x) in enumerate(g.groupby('method')):
        x=x.sort_values('scale_rows')
        for ax,op in zip(axes,['embed','extract']):
            y=x[op+'_ms_median'].to_numpy();low=x[op+'_ms_min'].to_numpy();high=x[op+'_ms_max'].to_numpy()
            ax.errorbar(x.scale_rows,y,yerr=[y-low,high-y],marker='o',capsize=3,color=COLORS[i],label=short(m),lw=1.6)
            bad=x.ber_max!=0
            ax.scatter(x.loc[bad,'scale_rows'],x.loc[bad,op+'_ms_median'],s=120,facecolor='white',edgecolor='crimson',marker='X',zorder=8)
            ax.set_xscale('log',base=2);ax.set_xticks([512,2048,8192],['512','2,048','8,192']);ax.set_yscale('log')
            ax.set_xlabel('Input records');ax.set_ylabel('Time (ms, log scale)');ax.grid(alpha=.18,which='both')
            ax.set_title('Embedding' if op=='embed' else 'Extraction')
    axes[0].legend(loc='upper left',ncol=1)
    fig.suptitle('Forest | 64-bit messages | fixed method parameters\nMedian and observed timing range; red X: DCT at 512 records has BER=0.75',fontsize=12)
    figure_save(fig,'01_cost_vs_scale')

def rank_data(task):
    panels=js('reports/rp1_utility_score_v1/panels.json');records=[]
    for p in panels:
        for metric in ['macro_f1_drop_pp','rmse_relative_increase_percent']:
            q=task[task.dataset.isin(p['datasets'])&task.method.isin(p['methods'])&(task.primary_metric==metric)].copy()
            if q.empty:continue
            for d,g in q.groupby('dataset'):
                assert set(g.method)==set(p['methods']) and g.group_id.nunique()==1
                ranks=g.task_change.rank(method='average')
                for i,r in g.iterrows():records.append(dict(panel=p['panel'],dataset=d,method=r.method,metric=metric,rank=ranks.loc[i],raw_change=r.task_change,group_id=r.group_id))
    frame=pd.DataFrame(records);save('figure_task_ranks_raw',frame)
    avg=frame.groupby(['panel','metric','method']).agg(mean_rank=('rank','mean'),datasets=('dataset','nunique'),minimum_raw_change=('raw_change','min'),maximum_raw_change=('raw_change','max')).reset_index()
    save('task_mean_ranks',avg)
    return frame,avg

def rank_plot(raw,avg,panels):
    fig,axes=plt.subplots(len(panels),2,figsize=(13,4.4*len(panels)),squeeze=False,layout='constrained')
    for ri,panel in enumerate(panels):
        for ci,metric in enumerate(['macro_f1_drop_pp','rmse_relative_increase_percent']):
            ax=axes[ri,ci];s=avg[(avg.panel==panel)&(avg.metric==metric)].sort_values(['mean_rank','method'])
            if s.empty:ax.set_visible(False);continue
            for j,r in enumerate(s.itertuples()):
                q=raw[(raw.panel==panel)&(raw.metric==metric)&(raw.method==r.method)].sort_values('dataset')
                ax.scatter(q['rank'],j+np.linspace(-.14,.14,len(q)),s=14,color='#b5c6d4',alpha=.8)
                ax.scatter(r.mean_rank,j,s=48,color=COLORS[ci],zorder=3)
                ax.annotate(f'{r.mean_rank:.2f}',(r.mean_rank,j),xytext=(5,4),textcoords='offset points',fontsize=8)
            ax.set_yticks(range(len(s)),[short(x) for x in s.method]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
            ax.set_xlim(.5,len(s)+.8);ax.set_xlabel('Mean within-dataset rank (lower is better)')
            ax.set_title(f'{panel}: '+('classification' if ci==0 else 'regression / prediction')+f' | {int(s.datasets.iloc[0])} datasets')
    fig.suptitle('Fixed common-method panels | dots: individual datasets; dark dots: mean rank\nRanking uses signed task change; tiny differences can change ranks. Read raw values with ranks.',fontsize=11)
    return fig

def draw_purposes(task,purpose):
    raw,avg=rank_data(task)
    figure_save(rank_plot(raw,avg,['P01','P02']),'02_task_mean_ranks')
    with PdfPages(FIG/'02_all_panels_task_ranks.pdf') as pdf:
        for panel in avg.panel.unique():
            fig=rank_plot(raw,avg,[panel]);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    examples=[('D21','E2-38','e8ffc35474ec9cfe','RNA-Seq','Top20 set loss (%)'),
              ('D14','E2-40','2107b10e6eb54cba','HAR','Acceleration spectrum TV')]
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained');data=[]
    for row,(d,pid,gid,title,label) in enumerate(examples):
        s=purpose[(purpose.dataset==d)&(purpose.purpose==pid)&(purpose.group_id==gid)].sort_values(['signed_change','method'])
        assert len(s)==len(task[(task.dataset==d)&(task.group_id==gid)])
        for col,(value,low,high,xlabel) in enumerate([('task_change','task_min','task_max','Macro-F1 drop (percentage points)'),('signed_change','value_min','value_max',label)]):
            ax=axes[row,col];y=np.arange(len(s));v=s[value].to_numpy()
            ax.errorbar(v,y,xerr=[np.maximum(0,v-s[low].to_numpy()),np.maximum(0,s[high].to_numpy()-v)],fmt='o',color=COLORS[col],capsize=2,ms=4)
            ax.set_yticks(y,[short(m) for m in s.method]);ax.invert_yaxis();ax.axvline(0,color='gray',lw=.7);ax.grid(axis='x',alpha=.2)
            ax.set_xlabel(xlabel);ax.set_title(f'{title} | same {len(s)} methods')
            if row==1:ax.set_xscale('symlog',linthresh=.001 if col==0 else .0001)
            if row==1 and col==1:ax.set_xlim(-.00001,float(s[high].max())*1.2)
            if row==0 and col==0:ax.set_xlim(-.02,.02);ax.text(.95,.93,'All F1 changes = 0',transform=ax.transAxes,ha='right',fontsize=10)
        data.append(s)
    fig.suptitle('Same input, message length and reference within each row\nWhiskers: observed range across three saved products; zero change is retained',fontsize=11)
    figure_save(fig,'03_model_and_science_differences');save('figure_model_science_data',pd.concat(data))
    # Direct evidence for the distortion-versus-purpose finding: retain every
    # method of each shared-input group, not just the selected reversal pair.
    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained');data=[]
    for row,d in enumerate(['D16','D03']):
        z=task[task.dataset==d];gid=z.loc[z.method=='GAHSW','group_id'].iloc[0]
        z=z[z.group_id==gid].sort_values(['nrmse_full','method']);data.append(z)
        for col,value in enumerate(['nrmse_full','task_change']):
            ax=axes[row,col];y=np.arange(len(z));ax.plot(z[value],y,'o',color=COLORS[col],ms=5)
            ax.set_yticks(y,[short(m) for m in z.method]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
            ax.set_title(z.dataset_name.iloc[0]+f' | all {len(z)} methods in group',fontsize=11)
            ax.set_xlabel('Input NRMSE (log scale)' if col==0 else 'Prediction RMSE increase (%)\nsymlog: linear near zero')
            if col==0:ax.set_xscale('log')
            else:
                ax.set_xscale('symlog',linthresh=.001);ax.axvline(0,color='gray',lw=.7)
                ax.set_xlim(min(-.0001,float(z[value].min())*1.3),max(.0001,float(z[value].max())*1.3))
    fig.suptitle('Numerical distortion and task change need not have the same ordering\nRows ordered by NRMSE; identical method order on both sides; parameter/field differences retained in tables',fontsize=11)
    figure_save(fig,'02b_distortion_and_task_order');save('figure_distortion_task_data',pd.concat(data))
    # Local/full scoring: all methods of the largest shared-input group in each dataset.
    fig,axes=plt.subplots(1,3,figsize=(16,6),layout='constrained');used=[]
    for ax,d in zip(axes,['D10','D18','D19']):
        z=task[task.dataset==d];gid=z.groupby('group_id').size().idxmax();z=z[z.group_id==gid].sort_values(['task_change','method'])
        y=np.arange(len(z));ax.plot(z.task_change,y,'o',color=COLORS[0],label='All scored outputs',ms=4)
        ax.plot(z.input_task_rmse_increase_percent,y,'s',color=COLORS[1],label='Input-related outputs',ms=4)
        for j,r in enumerate(z.itertuples()):ax.plot([r.task_change,r.input_task_rmse_increase_percent],[j,j],color='#bbbbbb',zorder=0)
        ax.set_yticks(y,[short(m) for m in z.method]);ax.invert_yaxis();ax.set_xscale('symlog',linthresh=.001);ax.grid(axis='x',alpha=.2)
        values=z[['task_change','input_task_rmse_increase_percent']].to_numpy()
        ax.set_xlim(min(-.0001,float(np.nanmin(values))*1.3),max(.0001,float(np.nanmax(values))*1.3))
        ax.set_xlabel('Prediction RMSE increase (%)\nsymlog: linear near zero');ax.set_title(z.dataset_name.iloc[0]+f' | {len(z)} methods');used.append(z)
    axes[0].legend(loc='lower right',fontsize=8);fig.suptitle('Scoring scope changes the measured effect | fixed paired reference for each scope',fontsize=12)
    figure_save(fig,'04_full_and_local_task_change');save('figure_scoring_scope_data',pd.concat(used))

def draw_attacks(attacks,configs):
    methods=['Sion','Shehab','SCPW'];types=['delete','update','replace','zero','multifaceted']
    labels={'delete':'Deletion','update':'Update','replace':'Replacement','zero':'Zeroing','multifaceted':'Combined'}
    fig,axes=plt.subplots(3,3,figsize=(15,11),layout='constrained')
    for ri,method in enumerate(methods):
        c=configs[configs.method==method].sort_values('parameter_value');a=attacks[(attacks.method==method)&(attacks.level==50)]
        assert len(c)==2
        ax=axes[ri,0]
        for j,attack in enumerate(types):
            x=a[a.attack==attack].sort_values('parameter_value')
            if not x.empty:ax.plot(x.parameter_value,x.BER_mean,'o-',label=labels[attack],color=COLORS[j],ms=5,lw=1.5)
        ax.set_ylabel('Mean BER at 50% attack');ax.set_ylim(-.025,1.025);ax.legend(fontsize=8,ncol=2)
        axes[ri,1].plot(c.parameter_value,c.NRMSE,'o-',color=COLORS[0]);axes[ri,1].set_ylabel('Input NRMSE')
        axes[ri,1].set_ylim(0,float(c.NRMSE.max())*1.15)
        axes[ri,1].ticklabel_format(axis='y',style='sci',scilimits=(-3,4))
        v=c.clean_task_F1_drop_pp.to_numpy();lo=c.clean_task_min_pp.to_numpy();hi=c.clean_task_max_pp.to_numpy()
        axes[ri,2].errorbar(c.parameter_value,v,yerr=[v-lo,hi-v],fmt='o-',color=COLORS[1],capsize=3)
        axes[ri,2].set_ylabel('No-attack macro-F1 drop (pp)');axes[ri,2].axhline(0,color='gray',lw=.7)
        for ax in axes[ri]:
            ax.set_xticks(c.parameter_value,[f'{v:g}' for v in c.parameter_value]);ax.set_xlabel(c.parameter.iloc[0]);ax.grid(alpha=.2)
            ax.set_title(f'{method} | {int(c.input_rows.iloc[0]):,} records | 64 bit',fontsize=10)
    fig.suptitle('Parameter value -> recovery, distortion and task change\nTwo tested values per method; line segments are not fitted curves. SCPW deletion/combined: unsupported.',fontsize=12)
    figure_save(fig,'05_parameter_attack_task_tradeoffs')
    # Complete main shared-input group at one stated attack strength.
    g=attacks[(attacks.configuration=='selected')&(attacks.level==50)&(attacks.input_rows==512)&(attacks.message_bits==64)]
    assert g.comparison_group.nunique()==1
    order=sorted(g.method.unique());fig,axes=plt.subplots(1,5,figsize=(17,7),sharey=True,layout='constrained')
    for ax,attack in zip(axes,types):
        s=g[g.attack==attack].set_index('method')
        for j,m in enumerate(order):
            if m not in s.index:ax.text(.5,j,'NA',ha='center',va='center',color='#999999',fontsize=8);continue
            r=s.loc[m];color='crimson' if r.decoder_failure_fraction>0 else COLORS[0]
            ax.errorbar(r.BER_mean,j,xerr=[[max(0,r.BER_mean-r.BER_min)],[max(0,r.BER_max-r.BER_mean)]],fmt='o',ms=4,capsize=2,color=color)
        ax.set_xlim(-.03,1.03);ax.grid(axis='x',alpha=.2);ax.set_xlabel('BER');ax.set_title(labels[attack],fontsize=10)
    axes[0].set_yticks(range(len(order)),[short(m) for m in order]);axes[0].invert_yaxis()
    fig.suptitle('Forest | same 512 records, 64 bit | 50% record attacks\nAll 15 current configurations; NA = unsupported; red = decoder exceptions (BER conditional on returned values)',fontsize=11)
    figure_save(fig,'06_forest_attack_comparison')
    # Complete attack curves are separate pages, grouped by identical inputs.
    with PdfPages(FIG/'06_all_attack_strength_curves.pdf') as pdf:
        for (gid,attack),s in attacks[attacks.attack!='none'].groupby(['comparison_group','attack']):
            methods=sorted(s.method.unique());ncols=4;nrows=(len(methods)+3)//4
            fig,axs=plt.subplots(nrows,ncols,figsize=(13,2.6*nrows),squeeze=False,layout='constrained')
            for ax,m in zip(axs.ravel(),methods):
                q=s[s.method==m]
                for ci,(variant,z) in enumerate(q.groupby('configuration')):
                    z=z.sort_values('level');ax.plot(z.level,z.BER_mean,'o-',color=COLORS[ci],ms=3,label=variant)
                    ax.fill_between(z.level,z.BER_min,z.BER_max,color=COLORS[ci],alpha=.12)
                if q.configuration.nunique()>1:ax.legend(fontsize=7)
                ax.set_ylim(-.02,1.02);ax.set_title(short(m),fontsize=9);ax.set_xlabel('Attack strength (%)');ax.set_ylabel('BER');ax.grid(alpha=.15)
                if q.decoder_failure_fraction.max()>0:ax.text(.03,.93,'Exceptions: see table',color='crimson',transform=ax.transAxes,fontsize=7)
            for ax in axs.ravel()[len(methods):]:ax.set_visible(False)
            fig.suptitle(f'Forest | {int(s.input_rows.iloc[0])} records | {int(s.message_bits.iloc[0])} bit | {attack} | group {gid}\nMeasured points only; shaded area = observed min-max',fontsize=11)
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig)

def findings(cost,task,purpose,attacks,configs):
    pairs=csv('reports/rp1_utility_score_v1/omission_distortion_all_pairs.csv')
    assert pairs.same_restricted_conditions.all()
    save('distortion_task_pairs_complete',pairs)
    inv=pairs[pairs.relation=='reverse'];cond=[]
    for (d,gid,pid),g in purpose[purpose.family=='SCI'].groupby(['dataset','group_id','purpose']):
        if len(g)<2:continue
        z=g[np.abs(g.task_change)<1e-12]
        cond.append(dict(dataset=d,group_id=gid,purpose=pid,science_label=g.label.iloc[0],unit=g.unit.iloc[0],
            methods=len(g),zero_task_methods=len(z),zero_task_science_min=z.signed_change.min() if len(z) else np.nan,
            zero_task_science_max=z.signed_change.max() if len(z) else np.nan,
            zero_task_science_varies=bool(len(z)>1 and z.signed_change.max()-z.signed_change.min()>1e-12)))
    support=pd.DataFrame(cond);save('model_science_condition_support',support)
    growth=[]
    for method,g in cost[cost.sample_type=='scale'].groupby('method'):
        q=g.set_index('input_rows')
        growth.append(dict(method=method,input_multiplier=16,embed_time_multiplier=q.loc[8192,'embed_ms_median']/q.loc[512,'embed_ms_median'],
           extract_time_multiplier=q.loc[8192,'extract_ms_median']/q.loc[512,'extract_ms_median'],BER_512=q.loc[512,'ber_max'],BER_8192=q.loc[8192,'ber_max']))
    save('scale_growth_observed',pd.DataFrame(growth))
    conclusions=[
      dict(id='C1',experiment='实验一',condition='Forest、64位消息、固定本地参数，输入从512增至8192条',
       difference='512条的成功配置中ATBaM嵌入5.626 ms，QIM为34.809 ms；8192条时QIM为49.664 ms，ATBaM为65.886 ms。QIM提取在三个规模均最快。DCT在512条时BER=0.75，2048及8192条为0。',
       cost='输入扩大16倍，QIM嵌入时间约1.43倍；其余5种约11.59—15.90倍。DCT平均分组大小固定32，512条只有16组，48个消息位没有恢复；2048条有64组，才覆盖64位。三个规模不能证明渐近复杂度。',
       advice='小批量嵌入优先比较ATBaM等成功配置；本次较大批量或提取优先场景可优先比较QIM。先排除容量不足，再排序成本。',
       scope='6种方法、3个规模；只解释同机器核心计时。QIM提取始终最快是保留的稳定结果，无需制造排名反转。',figure='01_cost_vs_scale',evidence='experiment1_cost_all.csv'),
      dict(id='C2',experiment='实验二',condition='共同输入、消息、对照及限制条件下，用数值NRMSE代替用途评分',
       difference=f'{len(pairs)}个已匹配方法对中，{len(inv)}对数值误差与主用途退化方向相反，涉及{inv.dataset.nunique()}个数据集；{int((pairs.relation=="agree").sum())}对方向一致，{int((pairs.relation=="tie").sum())}对在至少一个指标上并列。Appliances中GAHSW/NSHGW的NRMSE为0.004325/0.014960，预测RMSE变化为+0.009526%/−0.059216%。',
       cost='大部分反序差异很小；Bike中GAHSW与SCPW的任务退化差仅约0.01527个百分点，重复范围重叠。不能把每次名次反转都称为实际损害。',
       advice='NRMSE用于说明改了多少，实际用途指标用于排序。用途差距很小时保留多个候选，再比较辅助信息、时间和攻击BER，不靠微小名次差直接排除方法。',
       scope='方法对是描述性比较，不是625个独立试验；包括方向一致与并列反例。图保留示例输入组全部方法；只有满足更严格字段／原始数据访问条件的方法对进入625对统计。完整原始表不依赖综合得分。',figure='02b_distortion_and_task_order',evidence='distortion_task_pairs_complete.csv'),
      dict(id='C3',experiment='实验二',condition='同一输入上，用户除分类还使用表达排序或信号频谱',
       difference='RNA-Seq同组12种方法的宏F1均不变，Top20集合损失却为0%—2.375%；其中Sion 2.375%、Ontology 2.125%、Zhang 0.166667%，其余9种为0%。HAR同组12种方法中，Sion频谱TV为0但F1下降0.032452个百分点；SCPW的F1略改善，频谱TV仍为0.027843。',
       cost='按模型评分或按科学输出保持会得到不同顺序；不能把某个科学指标没有变化解释为所有用途保持。辅助信息和修改字段见完整组表。',
       advice='只分类时，保留分类并列配置；还需要Top20表达集合时优先比较该集合损失为0的9种配置。信号分析同时检查频谱及实际分类结果。',
       scope='图展示两个比较组的全部方法，完整表包含其余组及PTB-XL等科学用途。Top20损失不是全部基因排序损失，分类不变也不保证其他模型不变。',figure='03_model_and_science_differences',evidence='figure_model_science_data.csv'),
      dict(id='C4',experiment='实验二',condition='只修改一批记录，但任务在全部记录或时间窗口上评分',
       difference='Ontology在Beijing、ERA5、CAMELS的全体RMSE增幅为24.203%、58.5794%、0.0370869%；相关记录上分别为36.3746%、117.831%、0.503037%。',
       cost='评分范围改变差异大小；局部数据的原始误差分母也不同，不能把局部增幅减全体增幅全部归因于稀释。',
       advice='整份数据发布看全体结果；逐批发布或窗口预测，同时看这批输入影响到的预测结果。按自己的使用范围比较方法。',
       scope='三组图均保留全部共同条件方法。HGW、NSHGW、QIM在Forest实际修改记录上的类别变化仍为0，说明局部评价并不必然揭示大变化。',figure='04_full_and_local_task_change',evidence='figure_scoring_scope_data.csv'),
      dict(id='C5',experiment='实验三',condition='Forest相同512条、64位消息，发布后可能出现不同类型记录攻击',
       difference='50%更新下，GAHSW、SCPW、QIM、NSHGW、HGW的BER分别约0.02934、0.05017、0.14861、0.35156、0.50365。GAHSW与SCPW嵌入约497.1与48.9 ms。完整图表同时展示该组全部15种方法和5种攻击。',
       cost='较强抗更新能力可能需要更多嵌入时间和辅助信息；GAHSW不能满足Forest被修改记录类别完全不变的要求。部分方法没有删除后记录重映射接口。',
       advice='经常更新时优先比较该攻击下BER较低的方法，再按时间、辅助信息及任务要求筛选；不要用未支持的删除接口结果作为成功证据。',
       scope='仅针对已定义供体更新和攻击强度；不同攻击分别看表，不给所有攻击一个总冠军。存在解码异常时同时看异常率，不能只按返回值BER排序。',figure='06_forest_attack_comparison',evidence='experiment3_attacks_all.csv'),
      dict(id='C6',experiment='实验三',condition='相同方法、输入和消息，提高已测恢复参数',
       difference='Shehab 0.25→0.5时，50%删除BER 0.10260→0.03177，更新0.48698→0.32309，置零0.72240→0.86979；无攻击F1下降0.02184→0.59558个百分点。SCPW 0.00075→0.001时，更新BER仅0.05017→0.04948，F1均保持。',
       cost='Shehab的NRMSE 0.07401→0.13870；更多数值修改没有带来所有攻击下的改善。SCPW存在差距很小的反例；Sion的两点也完整报告。',
       advice='更新为主且接受任务代价时再考虑Shehab较高参数；置零为主时保留较低参数。差距很小的参数对不宣称明显收益。',
       scope='三种方法各两个成功参数；图横轴是实际参数值。线段仅连接测量点，不是连续最优曲线。SCPW不支持删除／组合攻击。',figure='05_parameter_attack_task_tradeoffs',evidence='experiment3_parameters_all.csv')]
    con=pd.DataFrame(conclusions);save('empirical_conclusions',con)
    summary=dict(methods=task.method.nunique(),datasets=task.dataset.nunique(),successful_configurations=len(task),
       task_comparison_groups=task.group_id.nunique(),multi_method_groups=int((task.groupby('group_id').size()>1).sum()),
       purpose_rows=len(purpose),cost_rows=len(cost),cost_methods=cost.method.nunique(),scale_methods=cost[cost.sample_type=='scale'].method.nunique(),
       attack_rows=len(attacks),attack_methods=attacks.method.nunique(),parameter_pair_methods=3,
       reverse_pairs=len(inv),matched_pairs=len(pairs),model_science_varied_groups=int(support.zero_task_science_varies.sum()),
       new_embeddings=0,new_training=0,new_attacks=0,new_parameter_searches=0,
       main_experiment='conditional comparisons of watermark methods, not automatic selector competition')
    dump('summary',summary)
    text=['# RP1 三个核心实验：完整比较与条件性结论\n\n更新：2026-11-04。\n\n',
      '**研究目标：为数值型数据所有者提供水印方法及参数的选择依据；benchmark具备对其他数值数据集的扩展能力。** 本轮沿着“评价可能遗漏什么 → 统一比较条件 → 方法及参数差异 → 使用建议”分析。推荐策略是否优于固定方法不作为核心实验。\n\n',
      '## 1. 三张完整比较表\n\n',
      '| 实验 | 完整结果 | 本轮覆盖 |\n|---|---|---|\n',
      '| 一：兼容性与计算成本 | [完整表一](RP1_Conditional_Comparison_Experiment1.md) | 40种接口的880项兼容性登记；29种消息方法的49项计时，含6种方法的3个输入规模。原生核验方法不套用BER |\n',
      f'| 二：数据用途影响 | [完整表二](RP1_Conditional_Comparison_Experiment2.md) | 529个当前成功配置，{summary["task_comparison_groups"]}个输入／消息／评分条件组；{summary["multi_method_groups"]}组含多种方法。958项用途主指标，每组保留全部符合条件的方法 |\n',
      '| 三：鲁棒性与参数代价 | [完整表三](RP1_Conditional_Comparison_Experiment3.md) | Forest 22种方法、25个配置、570项方法—配置—攻击—强度结果；3种方法有成对参数。接口不支持与解码异常另列 |\n\n',
      '三张表均附原始数值、参数、输入规模、消息量、辅助条件或来源。不同条件组分别排序；只有一种方法的组保留数值，不声称最优。成本表中的“原生规模”指当前登记输入大小，不代表原论文原样复现。\n\n',
      '**没有新增嵌入、训练、攻击或参数搜索。** 所有结论使用现有成功配置及其对应结果；Sion较高参数的任务结果也已从原记录补入，无需重新训练或嵌入。没有发现必须新增实验才能支持下列限定结论的缺口。\n\n',
      '## 2. 总体任务排序\n\n',
      '以下展示两个覆盖较大的共同方法组，分类与回归分别排序。每个点来自同一组内的比较，不将不同组的名次直接合并。负向任务变化（当前模型得分改善）保留，因此本图与将改善截为0的旧“退化量排名”定义不同。全部9组及原始值见附件。\n\n',
      '![共同方法组的任务名次](../reports/rp1_conditional_comparison_v3/figures/02_task_mean_ranks.png)\n\n',
      '## 3. 六条经验结论\n\n']
    for r in conclusions:
        text += [f'### {r["id"]} · {r["experiment"]}\n\n',
          md(pd.DataFrame({'内容':['条件','方法差异及大小','参数或成本代价','选择建议','支持范围与反例'],
                          '结果':[r['condition'],r['difference'],r['cost'],r['advice'],r['scope']]})),
          f'\n[完整支撑数据](../reports/rp1_conditional_comparison_v3/{r["evidence"]})\n\n',
          f'![{r["id"]}对应结果图](../reports/rp1_conditional_comparison_v3/figures/{r["figure"]}.png)\n\n']
    text += ['## 4. 为什么这些结果能用于选择\n\n',
      '| 用户需要知道 | 对应依据 |\n|---|---|\n',
      '| 输入能否支持指定消息？处理大表是否太慢？ | 兼容性配置表、C1规模曲线；先确认BER，再比较相同规模耗时 |\n',
      '| 我的模型或科学计算会改变多少？ | 实验二完整组表；C2检查数值误差能否代替用途，C3按实际用途分别比较，C4明确评分范围 |\n',
      '| 数据会被更新或删除，选择哪个方法和参数？ | 实验三分攻击表、C5方法差异、C6参数与任务代价 |\n\n',
      '“用途影响小”的配置不自动成为抗攻击首选；“BER低”的参数也不自动满足用途要求。用户可以先按自己的必要条件缩小候选，再看具体差值和代价，不需要先接受一个统一综合分。\n\n',
      '## 5. 图的阅读方式与完整附件\n\n',
      '- 图1为核心时间，误差线为实测最小—最大；失败点保留但不参与成功排名。三个规模只支持观测趋势，不作渐近复杂度证明。\n',
      '- 图2固定共同方法及数据集，按每个数据集的任务变化排名，再计算平均名次；浅点为各数据集名次。小差异可能改变名次，应结合[原始数值表](RP1_Conditional_Comparison_Experiment2.md)。[全部9个分组的排名图PDF](../reports/rp1_conditional_comparison_v3/figures/02_all_panels_task_ranks.pdf)。\n',
      '- 图3、图4为原指标变化，symlog坐标在零附近线性、远离零对数，不把极小值画成大的绝对损失。图3误差线为三个成品的范围，不是置信区间。\n',
      '- 图5横轴是真实参数值，BER、扰动和无攻击任务结果分别显示；只有两个点，不外推未测参数。\n',
      '- 图6展示相同512条输入的全部15种方法；NA与解码异常不能当作BER=0。[所有已测输入组、方法与攻击强度曲线PDF](../reports/rp1_conditional_comparison_v3/figures/06_all_attack_strength_curves.pdf)。\n',
      '- [机器可读结论](../reports/rp1_conditional_comparison_v3/empirical_conclusions.csv) · [全部参数](../reports/rp1_conditional_comparison_v3/configuration_parameters.json) · [来源SHA256](../reports/rp1_conditional_comparison_v3/sources.json) · [校验结果](../reports/rp1_conditional_comparison_v3/verification.json)。\n\n',
      '## 6. 保留的限制与补实验条件\n\n',
      '本轮不以某一方法持续获胜或指标变化小为缺陷，不为制造差异增加扰动。当前成本规模曲线只有6种方法；若要对其余方法提出规模结论，才需要补同条件计时。当前参数图只有三个方法各两个值；若要确定连续最优参数或精确转折点，才需要补参数点。历史训练用途和原生核验接口单列，不混入当前消息恢复配置的排名。\n\n',
      '已有独立输入验证作为结论的范围补充，[规则验证报告](RP1_Method_Parameter_Selection_Rules_Validation.md)保留其原数值；其中“与固定策略比较”是补充分析，不是主实验完成标准。本轮不提出新的自动选择算法。\n']
    (DOC/'RP1_Three_Core_Conditional_Comparisons.md').write_text(''.join(text))
    return summary

def verify(cost,task,purpose,attacks,configs):
    assert len(cost)==49 and len(task)==529 and len(purpose)==958
    assert task.method.nunique()==29 and task.dataset.nunique()==22
    assert not task.duplicated(['dataset','method']).any()
    assert (task.BER==0).all()
    assert len(attacks)==570 and configs.method.nunique()==22
    assert len(configs)==25
    assert set(attacks[attacks.configuration=='upper'].method)=={'Sion','Shehab','SCPW'}
    # Check saved-product identities against the current registry. Hash existing
    # products once, and ensure both task and science aggregation use these IDs.
    reg=js('configs/rp1/minimum_budget_v1/selected_configurations.json')
    n=0
    for item in reg['configurations']:
        rec=source_record(item['dataset'],item['method'])
        for x,y in zip(rec['checks'],item['configurations'],strict=True):
            assert x['saved_product']==y['saved_product']
            assert x['artifact_sha256']==y['artifact_sha256']['candidate.npz']
            # Existing verification already hashes all binary products; this
            # reanalysis links those same hashes, rather than repeating all I/O.
            n+=1
    assert n==1587
    original=csv('reports/rp1_utility_score_v1/purpose_values.csv')
    a=purpose.sort_values(['dataset','method','purpose'])
    b=original.sort_values(['dataset','method','purpose'])
    np.testing.assert_allclose(a.signed_change,b.signed_change,rtol=1e-12,atol=0)
    # Verify every group table and figure input keeps all intended methods.
    for (d,gid),g in task.groupby(['dataset','group_id']):
        assert set(g.method)==set(original[(original.dataset==d)&(original.group_id==gid)].method)
    for fname in ['figure_model_science_data','figure_scoring_scope_data','figure_distortion_task_data']:
        x=pd.read_csv(OUT/(fname+'.csv'))
        for (d,gid),g in x.groupby(['dataset','group_id']):assert set(g.method)==set(task[(task.dataset==d)&(task.group_id==gid)].method)
    for name in ['RP1_Three_Core_Conditional_Comparisons.md']+[f'RP1_Conditional_Comparison_Experiment{i}.md' for i in [1,2,3]]:
        import re
        doc=DOC/name
        for url in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' not in url and 'verification.json' not in url:assert (doc.parent/url.split('#')[0]).exists(),url
    result=dict(status='PASS',cost_rows=len(cost),cost_time_summaries_recomputed=49,task_means_recomputed=len(task),
        artifact_identities_matched=n,all_purpose_values_preserved=len(purpose),attack_aggregates_recomputed=len(attacks),
        all_group_members_retained=True,new_experiments=0,
        verification_scope='existing artifact identities and source records; no fresh extraction, training or binary-product rehash',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump('verification',result)
    return result

def main():
    FIG.mkdir(parents=True,exist_ok=True);style()
    cf=csv('reports/rp1_utility_score_v1/all_configuration_metrics.csv')
    cost,coverage=experiment1(cf);print('Experiment 1 complete',flush=True)
    task,purpose=experiment2(cf);print('Experiment 2 complete',flush=True)
    attacks,configs=experiment3(task);print('Experiment 3 complete',flush=True)
    dump('configuration_parameters',PARAMS)
    draw_cost(cost);draw_purposes(task,purpose);draw_attacks(attacks,configs);print('Figures complete',flush=True)
    summary=findings(cost,task,purpose,attacks,configs)
    verification=verify(cost,task,purpose,attacks,configs)
    dump('sources',SOURCES)
    print(json.dumps(dict(summary=summary,verification=verification),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
