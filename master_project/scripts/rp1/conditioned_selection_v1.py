"""Apply explicit use requirements to existing configurations, then join cost/BER.

This is a descriptive decision analysis, not a new embedding/attack experiment
or an independently validated recommendation model.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_conditioned_selection_v1'
DOC=ROOT/'docs/RP1_Conditioned_Selection_Results.md'
SOURCES={}


def track(p):
    p=Path(p);SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p


def read(p):return json.loads(track(p).read_text())
def csv(p):return pd.read_csv(track(p))
def f(x):
    if pd.isna(x):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.6g}'
    return str(x).replace('|','/')
def table(h,rows):
    return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(map(f,r))+' |' for r in rows])


def nondominated(frame, cols):
    x=frame[cols].to_numpy(float)
    return np.array([not np.any(np.all(x<=v,axis=1)&np.any(x<v,axis=1)) for v in x])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    c=csv(ROOT/'reports/rp1_current_selection_v1/current_configuration_selection.csv')
    s=csv(ROOT/'reports/rp1_e2_conditions_v1/prediction_scope_summary.csv')
    sr=csv(ROOT/'reports/rp1_e2_conditions_v1/prediction_scope_repeats.csv')
    sc=csv(ROOT/'reports/rp1_e2_conditions_v1/science_field_dependencies.csv')
    attacks=csv(ROOT/'reports/rp1_current_selection_v1/attack_rankings.csv')
    names=csv(ROOT/'reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    name=lambda m:names[m].replace('†','')
    registry=read(ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json')
    reg={(r['dataset'],r['method']):r for r in registry['configurations'] if r['status']!='incompatible'}
    params=read(ROOT/'reports/rp1_current_selection_v1/full_parameters.json')
    assert len(c)==len(reg)==529 and c.BER.eq(0).all()
    records={};joins=[]
    for r in c.itertuples():
        rec=read(ROOT/r.source);cfg=reg[(r.dataset,r.method)];records[(r.dataset,r.method)]=rec
        assert rec['input_sha256']==r.input_sha256 and rec['message_bits']==r.message_bits
        assert rec['parameter_value']==cfg['selected_value'] and rec['parameter']==cfg['parameter']
        assert [z['saved_product'] for z in rec['checks']]==params[r.configuration_id]['products']
        for z,rr in zip(rec['checks'],cfg['configurations']):
            assert z['artifact_sha256']==rr['artifact_sha256']['candidate.npz']
        if r.cost_available:
            cost=read(ROOT/r.cost_source)
            assert cost['matches_registered_product'] and cost['input_sha256']==r.input_sha256
            assert cost['output_sha256']==rec['checks'][0]['output_sha256']
            assert cost['parameter_value']==cfg['selected_value'] and cost['parameter']==cfg['parameter']
        if r.attack_available:
            rr=read(ROOT/r.attack_source)
            assert rr['input_sha256']==r.input_sha256 and rr['message_bits']==r.message_bits
            assert rr['selected_value']==cfg['selected_value'] and rr['parameter']==cfg['parameter']
        joins.append(dict(configuration_id=r.configuration_id,cost_matched=r.cost_available,attack_matched=r.attack_available,
            input_sha256=r.input_sha256,message_bits=r.message_bits,parameter=r.parameter,parameter_value=r.parameter_value))
    pd.DataFrame(joins).to_csv(OUT/'configuration_join_audit.csv',index=False)

    forest=c[c.dataset=='D24'].merge(s[['dataset','method','modified_label_change_percent','modified_records']],on=['dataset','method'],validate='one_to_one')
    maximum=sr[sr.dataset=='D24'].groupby('method').modified_label_change_percent.max()
    forest['local_labels_unchanged']=forest.method.map(maximum).eq(0)
    # Explicit hypothetical preferences; no domain usability cutoffs are inferred.
    forest['global_f1_no_decrease']=forest.task_max.le(0)
    for col in ['preserve_elevation','no_registered_auxiliary']:
        forest[col]=False
    for i,r in forest.iterrows():
        rec=records[('D24',r.method)]
        ff=[z for ck in rec['checks'] for z in ck['input_statistics'] if z['comparison']=='watermark' and z['field']=='Elevation']
        assert len(ff)==3
        forest.loc[i,'preserve_elevation']=all(z['modified_fraction']==0 for z in ff)
        sides=[read(ROOT/rr['side_file']) for rr in reg[('D24',r.method)]['configurations']]
        forest.loc[i,'no_registered_auxiliary']=all(not side for side in sides)
    forest['input_group']=forest.input_rows.astype(str)+'rows_'+forest.message_bits.astype(str)+'bits_'+forest.input_sha256.str[:8]
    assert len(forest)==22
    forest.to_csv(OUT/'forest_all_configurations.csv',index=False)
    scenarios={
        'S0':dict(label='仅比较保护能力与成本',required=[]),
        'S1':dict(label='总体宏F1不下降',required=['global_f1_no_decrease']),
        'S2':dict(label='被修改记录的预测类别不变',required=['local_labels_unchanged']),
        'S3':dict(label='预测类别不变，且Elevation不修改',required=['local_labels_unchanged','preserve_elevation']),
        'S4':dict(label='预测类别不变，且登记辅助文件为空',required=['local_labels_unchanged','no_registered_auxiliary'])}
    eligibility=[];rankings=[];winners=[];pareto=[]
    for sid,config in scenarios.items():
        for r in forest.to_dict('records'):
            reasons=[k for k in config['required'] if not r[k]]
            eligibility.append(dict(scenario=sid,configuration_id=r['configuration_id'],method=r['method'],input_group=r['input_group'],
                eligible=not reasons,excluded_by=';'.join(reasons)))
        eligible=forest[forest[config['required']].all(axis=1)] if config['required'] else forest
        for gid,g in forest.groupby('input_group'):
            candidates=eligible[eligible.input_group==gid]
            assert g.input_sha256.nunique()==1 and g.message_bits.nunique()==1
            for attack in ['delete','update','replace','zero','multifaceted']:
                for level in [10,30,50,70,90]:
                    a=attacks[(attacks.input_sha256==g.iloc[0].input_sha256)&(attacks.message_bits==g.iloc[0].message_bits)&(attacks.attack==attack)&(attacks.level==level)]
                    a=a.merge(candidates[['method','embed_ms','extract_ms','side_bytes_mean','parameter_summary']],on='method',validate='one_to_one')
                    good=a[a.complete&a.BER_mean.notna()].copy()
                    if len(good):
                        low=good.BER_mean.min();best=good[good.BER_mean==low]
                        good['BER_rank']=good.BER_mean.rank(method='min')
                        good['cost_frontier']=nondominated(good,['BER_mean','embed_ms','extract_ms'])
                        for r in good.to_dict('records'):
                            rankings.append(dict(scenario=sid,input_group=gid,**r))
                        if level==50:
                            for r in good[good.cost_frontier].to_dict('records'):pareto.append(dict(scenario=sid,input_group=gid,**r))
                    else:best=good;low=np.nan
                    winners.append(dict(scenario=sid,input_group=gid,input_rows=g.iloc[0].input_rows,message_bits=g.iloc[0].message_bits,
                        attack=attack,level=level,initial_methods=len(g),eligible_methods=len(candidates),
                        evaluated_methods=len(good),not_rankable_methods=';'.join(sorted(set(candidates.method)-set(good.method))),
                        best_methods=';'.join(sorted(best.method)),best_BER=low,
                        fastest_among_best=';'.join(sorted(best[best.embed_ms==best.embed_ms.min()].method)) if len(best) else ''))
    e=pd.DataFrame(eligibility);e.to_csv(OUT/'scenario_candidates.csv',index=False)
    ranked=pd.DataFrame(rankings);ranked.to_csv(OUT/'scenario_rankings.csv',index=False)
    w=pd.DataFrame(winners);w.to_csv(OUT/'scenario_winners.csv',index=False)
    front=pd.DataFrame(pareto);front.to_csv(OUT/'cost_robustness_frontiers.csv',index=False)
    # Field protection for every currently registered representative science use.
    scientific=[]
    for rr in sc.to_dict('records'):
        ds,m=rr['dataset'],rr['method'];need=set(rr['required_fields'].split(';'))
        rec=records[(ds,m)]
        fields=[z for ck in rec['checks'] for z in ck['input_statistics'] if z['comparison']=='watermark' and z['field'] in need]
        assert len(fields)==3*len(need)
        protected=all(z['modified_fraction']==0 for z in fields)
        cr=c[(c.dataset==ds)&(c.method==m)].iloc[0]
        scientific.append(dict(**rr,required_fields_preserved_entire_input=protected,
            cost_available=cr.cost_available,attack_available=cr.attack_available,
            input_rows=cr.input_rows,message_bits=cr.message_bits,input_sha256=cr.input_sha256,
            parameter_summary=cr.parameter_summary,embed_ms=cr.embed_ms,extract_ms=cr.extract_ms))
    sci=pd.DataFrame(scientific);sci.to_csv(OUT/'scientific_field_candidates.csv',index=False)
    # Retain all parameters used in selections rather than merely method labels.
    (OUT/'selected_parameters.json').write_text(json.dumps({r.configuration_id:params[r.configuration_id] for r in forest.itertuples()},ensure_ascii=False,indent=2))
    protocol=dict(date='2026-11-04',scenarios=scenarios,
        selection='Explicit use requirements, then minimum mean BER per attack/strength; report cost Pareto alternatives without weighted scores.',
        fairness='Group by exact input content hash and message length; preserve auxiliary information, native parameters, and costs.',
        repeats='Existing 3 products; use maximum F1 loss / local label change for exact-preservation scenarios, not a new usability tolerance.',
        no_auxiliary='All registered side JSON objects empty; this excludes no public keys/parameters or code dependencies.',
        scope='Unattacked data-use scores; separate attacked-watermark recovery. Does not claim post-attack tasks remain unchanged.',
        no_domain_threshold=True,new_embeddings=0,new_predictions=0,new_attacks=0,new_training=0)
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    main_group=forest[(forest.input_rows==512)&(forest.message_bits==64)].input_group.unique()
    assert len(main_group)==1;gid=main_group[0]
    mainf=forest[forest.input_group==gid];assert len(mainf)==15
    chosen=w[(w.input_group==gid)&(w.level==50)]
    def win(sid,attack):return chosen[(chosen.scenario==sid)&(chosen.attack==attack)].iloc[0]
    def show(ms):return '、'.join(name(m) for m in ms.split(';') if m) or '无可排序结果'
    result_rows=[]
    for sid in scenarios:
        v=win(sid,'update');ms=v.best_methods.split(';');pick=mainf[mainf.method==ms[0]].iloc[0]
        result_rows.append([scenarios[sid]['label'],v.eligible_methods,show(v.best_methods),v.best_BER,pick.embed_ms,pick.extract_ms])
    summary=table(['用途要求','候选数','50%更新最低BER方法','BER↓','嵌入/ms','提取/ms'],result_rows)
    excerpt='''**2026-11-04已执行条件筛选。** Forest相同512条输入、64位消息，共15个当前成功配置。以下要求是示例使用需求，不是通用科学可用标准；按具体攻击的平均BER选候选，并同时报告成本。

'''+summary+'''

总体宏F1保持与逐条预测保持会给出不同选择：GAHSW→SCPW。再要求Elevation不修改，选择变为Hu。若最重视运行时间，Medical-CP仍是候选，但更新BER较高。完整方法、参数、其他攻击强度与成本取舍见[条件筛选结果](RP1_Conditioned_Selection_Results.md)。科学数据上无法连接同配置成本或攻击的项目明确保留缺口，不移用Forest数值。
'''
    (OUT/'selection_summary.md').write_text(excerpt)
    lines=['# 从用途条件到水印方法选择：现有结果的实际筛选',
        '更新：2026-11-04。**研究目标：为数值型数据所有者提供水印方法及参数的选择依据；benchmark应具备对其他数值数据集的扩展能力。**',
        '**本轮完成了实际筛选，不是另做一轮参数实验。** 核对529个配置，复用31项同配置成本与22项Forest攻击结果；对Forest全部22个兼容方法分组筛选，另核查12项代表科学计算、298个配置的字段保护与证据覆盖。',
        '## 1. 选择确实会改变','主表使用Forest同一批512条输入、64位消息的15种方法；更新攻击强度为50%。先满足用途要求，再优先比较平均BER。',summary,
        '**读法：** 第一行忽略用途要求，作为对照；后四行分别提出明确需求。宏F1“不下降”要求三份已有成品均不下降；局部“不变”要求每份成品实际被修改记录的预测类别均不变。没有把人为容差当作科学可用标准。任务评价使用无攻击水印数据，BER使用攻击后数据，不据此声称攻击后的任务结果仍保持。',
        '**变化原因：** GAHSW总体宏F1不下降，但局部标签改变率为0.140653%，不满足逐条类别保持要求；SCPW局部标签改变率为0，但修改了Elevation，所以加入字段保护要求后转为Hu。登记辅助文件为空时，SCPW也不满足要求。这里保留所有公开参数和密钥需求，“辅助文件为空”不等于完全不需要任何信息。',
        '**变化不是“谁成为万能冠军”。** 以上仅按50%更新的平均BER优先选择。SCPW比GAHSW嵌入快约10.2倍，但BER从0.02934增加到0.05017；Hu嵌入更快，但BER进一步增加到0.09861。这些是方法和已测配置之间的取舍。',
        '## 2. 具体筛选规则',
        '1. 从保存后BER=0的配置开始，按确切输入哈希、消息长度分组。\n2. 根据用途检查任务结果、实际修改记录和指定字段。\n3. 只连接同一配置的成本与攻击结果；不以同名方法替代同配置。\n4. 按实际关心的攻击及强度排序，保留全部并列最低BER方法。\n5. 同时保留BER、嵌入时间、提取时间之间无法相互替代的候选；不用任意加权总分。',
        'Forest现有配置分为512条/64位（15种）、8192条/64位（6种）和512条/32位（SelfID）三组。使用相同输入内容和消息量，不要求各方法有相同辅助信息和修改幅度；这些差异是待比较的代价。完整分组选择记录均在CSV中，主文重点展示15种方法组。',
        '本轮处理当前29种消息/指纹方法的成功配置；其他检测接口与零水印继续使用原有功能协议，不强行纳入消息BER排序。',
        '## 3. 全部15种方法：为什么保留或排除',
        table(['方法','宏F1三份均不下降','局部类别不变','Elevation不改','辅助文件为空','局部标签改变/%','50%更新BER','嵌入/ms','提取/ms'],
            [[name(r.method),'是' if r.global_f1_no_decrease else '否','是' if r.local_labels_unchanged else '否','是' if r.preserve_elevation else '否','是' if r.no_registered_auxiliary else '否',r.modified_label_change_percent,r.update_50_BER,r.embed_ms,r.extract_ms] for r in mainf.sort_values('update_50_BER').itertuples()]),
        'Li的平均宏F1变化接近0，但单份成品存在正向损失，因此在“三份均不下降”示例要求下未纳入；这不表示其平均用途代价明显大。Gort的总体损失也很小：若允许这些变化，应回到全表比较，而不是永久剔除。',
        '其余7种方法也已筛选，但保持输入规模或消息量分组，不能混入上面的15种方法排名：',
        table(['方法','输入记录数','消息/bit','总体宏F1均不下降','局部类别不变','50%更新BER','嵌入/ms'],
            [[name(r.method),r.input_rows,r.message_bits,'是' if r.global_f1_no_decrease else '否','是' if r.local_labels_unchanged else '否',r.update_50_BER,r.embed_ms] for r in forest[forest.input_group!=gid].sort_values(['input_rows','update_50_BER']).itertuples()]),
        '## 4. 攻击类型与强度会进一步改变选择',
        table(['攻击（强度50%）','不限制用途的最低BER','总体宏F1不下降后的最低BER','局部类别不变后的最低BER'],
            [[{'delete':'删除','update':'更新','replace':'替换','zero':'置零','multifaceted':'组合'}[a]]+[show(win(sid,a).best_methods)+f'；{win(sid,a).best_BER:.6g}' for sid in ['S0','S1','S2']] for a in ['delete','update','replace','zero','multifaceted']]),
        '下面检查全部已有10%、30%、50%、70%、90%强度，不只挑选50%的结果。',
        table(['更新强度/%','总体宏F1保持：最低BER方法','BER','局部类别保持：最低BER方法','BER'],
            [[level,show(w[(w.input_group==gid)&(w.scenario=='S1')&(w.attack=='update')&(w.level==level)].iloc[0].best_methods),w[(w.input_group==gid)&(w.scenario=='S1')&(w.attack=='update')&(w.level==level)].iloc[0].best_BER,show(w[(w.input_group==gid)&(w.scenario=='S2')&(w.attack=='update')&(w.level==level)].iloc[0].best_methods),w[(w.input_group==gid)&(w.scenario=='S2')&(w.attack=='update')&(w.level==level)].iloc[0].best_BER] for level in [10,30,50,70,90]]),
        '**限制：** 部分位置编码实现不支持当前删除后的紧凑记录输入，缺少删除/组合攻击结果。它们显示为“无可排序结果”，不赋BER=0，也不自动赋BER=1。各场景、攻击、强度均保留未能排序的方法清单。最低均值用于当前配置选择，不等于统计显著胜出或新数据上的可靠冠军。',
        '## 5. 选择更低BER，要付出多少运行时间',
        '下面仅保留“局部类别不变”且在50%更新BER、嵌入时间、提取时间三个指标上未被其他候选同时优于的方法。辅助信息列出，但不加入这三个指标的支配关系。',
        table(['方法','50%更新BER↓','嵌入/ms↓','提取/ms↓','辅助信息/B','当前参数摘要'],
            [[name(r.method),r.BER_mean,r.embed_ms,r.extract_ms,r.side_bytes_mean,r.parameter_summary] for r in front[(front.scenario=='S2')&(front.input_group==gid)&(front.attack=='update')].sort_values('BER_mean').itertuples()]),
        '例如，运行时间优先时可看Medical-CP；更新误码优先时可看SCPW。若需要Elevation保持，Hu与Zhang的更新BER只相差0.00365，但Zhang嵌入更快（2.42ms对4.47ms），因此两个候选都值得保留。表中参数对应已测成功配置，不是本轮新搜索的最优参数。计时为已有三次单独嵌入、提取的中位数，不含对象初始化、训练或数据保存时间；不称为总部署成本。',
        '## 6. 科学用途：指定字段条件可以筛选，但不能挪用其他数据集成本或BER',
        '为每项代表计算登记必需字段，并检查三份成品的整个嵌入输入是否保持这些字段。不修改相关字段是一个明确的数据发布要求；它比“计算输出恰好不变”更强。',
        table(['数据集','要求保持的字段','配置数','相关字段保持候选','同配置成本数','同配置攻击数'],
            [[c[c.dataset==ds].iloc[0].dataset_name,(g.iloc[0].required_fields.replace(';','、') if len(g.iloc[0].required_fields)<100 else f'全部{len(g.iloc[0].required_fields.split(";"))}个输入字段'),len(g),'、'.join(name(m) for m in g[g.required_fields_preserved_entire_input].method) or '当前无候选',int(g[g.required_fields_preserved_entire_input].cost_available.sum()),int(g[g.required_fields_preserved_entire_input].attack_available.sum())] for ds,g in sci.groupby('dataset')]),
        '“当前无候选”只表示没有现有配置满足“相关字段完全不修改”这一要求，不表示没有科学用途可用的方法。此时应比较对应科学计算误差，并由实际用途决定可接受程度。所有298个配置的计算差异、消息长度、输入范围及成本覆盖已保留在科学条件表。',
        '**目前可以完成三实验联合选择的是Forest。** 其他科学数据可以完成用途候选筛选，但上述字段保持候选没有完整的同配置成本与攻击证据。按既定安排，鲁棒性仍只在Forest评价；不为了填满表格把攻击扩展到所有数据集，也不直接转移Forest的BER。',
        '## 7. 对benchmark的实际贡献与下一步',
        '**现在得到的不只是方法排名，而是可复算的条件性选择：** 总体分类得分保持、逐条类别保持、字段保护、辅助信息条件不同，候选及最佳已测BER配置会发生变化；时间优先与BER优先也会保留不同方法。',
        '本轮验证的是“现有结果是否足以支持不同需求下的不同选择”。后续已完成[跨数据集规律与独立输入检验](RP1_Cross_Dataset_Rules_Validation.md)：HGW／NSHGW在PDEBench、ERA5、HIGGS的独立输入上保留低任务损失候选，但相对单选其中一种的差距很小。当前仍缺ERA5独立输入的QIM强度1对照；只补可能改变选择的配置，鲁棒性仍只在Forest。',
        '## 完整数据与复算',
        '- [全部22种Forest配置](../reports/rp1_conditioned_selection_v1/forest_all_configurations.csv)及[参数与成品](../reports/rp1_conditioned_selection_v1/selected_parameters.json)。\n- [逐场景保留/排除依据](../reports/rp1_conditioned_selection_v1/scenario_candidates.csv)、[全部分组与攻击强度选择](../reports/rp1_conditioned_selection_v1/scenario_winners.csv)、[完整候选排序及BER波动](../reports/rp1_conditioned_selection_v1/scenario_rankings.csv)。\n- [成本—鲁棒性候选](../reports/rp1_conditioned_selection_v1/cost_robustness_frontiers.csv)、[298项科学用途条件表](../reports/rp1_conditioned_selection_v1/scientific_field_candidates.csv)。\n- [比较协议](../reports/rp1_conditioned_selection_v1/protocol.json)、[配置核对](../reports/rp1_conditioned_selection_v1/configuration_join_audit.csv)、[复核记录](../reports/rp1_conditioned_selection_v1/verification.json)。',
        '复算：`.venv/bin/python scripts/rp1/conditioned_selection_v1.py`。只读取既有成品登记、用途结果、计时与攻击结果。']
    DOC.write_text('\n\n'.join(lines)+'\n')
    verification=dict(status='verified',configurations_checked=529,cost_joins=int(c.cost_available.sum()),attack_joins=int(c.attack_available.sum()),
        forest_methods=len(forest),input_groups=forest.input_group.nunique(),scenario_candidate_rows=len(e),
        scientific_configurations=len(sci),sources=SOURCES,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'},
        new_embeddings=0,new_attacks=0,new_training=0)
    (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
    print(summary)
    print('science protected candidates',int(sci.required_fields_preserved_entire_input.sum()))


if __name__=='__main__':main()
