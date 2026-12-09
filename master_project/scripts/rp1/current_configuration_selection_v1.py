"""Summarize current successful configurations and join verified cost/attack evidence.

Read-only with respect to experiments: writes analysis tables and documentation only.
"""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'reports/rp1_experiment2_systematic_v1'
EVAL = ROOT / 'reports/rp1_recovery_evaluation_v1'
OUT = ROOT / 'reports/rp1_current_selection_v1'
DOC = ROOT / 'docs/RP1_Current_Configuration_Selection.md'


def f(x):
    if pd.isna(x): return '—'
    if isinstance(x, (float, np.floating)): return f'{x:.6g}'
    return str(x).replace('|', '/')


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(f,r))+' |' for r in rows])


def concise_report(full, joined):
    """Keep complete numerical tables as appendices; put the decision logic first."""
    def get(m):
        return joined[(joined.dataset=='D24')&(joined.method==m)].iloc[0]
    g,s,z=get('GAHSW'),get('SCPW'),get('Zhang2011-numeric-adapted')
    a=full.index('## 2. 跨数据集总体表现')
    b=full.index('## 5. 数据所有者可以怎样选择')
    appendices=full[a:b].strip()
    appendices=appendices.replace('## 2. 跨数据集总体表现：分类与回归分别比较','## 附表A：分类与回归完整排序')
    appendices=appendices.replace('## 3. 科学计算：选择指标先由数据用途确定','## 附表B：科学计算结果')
    appendices=appendices.replace('## 4. 同一当前配置连接用途、成本与鲁棒性','## 附表C：同配置的任务、成本与攻击结果')
    intro=full[:full.index('## 1. 总体规律')]
    conditions=(ROOT/'reports/rp1_e2_conditions_v1/selection_explanation.md').read_text()
    selected=(ROOT/'reports/rp1_conditioned_selection_v1/selection_summary.md').read_text()
    cross_dataset=(ROOT/'reports/rp1_cross_dataset_rules_v1/selection_summary.md').read_text()
    body=f'''## 1. 整体差异：目前哪些方法表现较好

以下均指本项目已测配置。分类和回归分别比较相同10个数据集、共同覆盖的21种方法；每个数据集使用各自参数。

| 直接结论 | 关键结果 |
|---|---|
| **HGW、NSHGW、SDHSW对当前分类和回归任务影响很小。** | 三者在10个分类数据集上宏F1均未下降；在10个回归类数据集上，最大RMSE相对增加分别为0.000732%、0.000148%、0.000746% |
| **Sion和Ontology在多个回归任务上明显增大预测误差。** | Sion在Bike、Concrete上RMSE增加258.6%、125.4%；Ontology在ERA5、Concrete、Beijing上增加58.6%、39.1%、24.2% |
| **分类得分不变的方法，遭受更新攻击后仍可能大量误码。** | Forest中HGW、NSHGW宏F1保持，但50%更新后BER为0.504、0.352；同组GAHSW为0.0293 |
| **GAHSW比SCPW更抗当前更新攻击，但嵌入更慢。** | BER为{g.update_50_BER:.4f}和{s.update_50_BER:.4f}；嵌入时间为{g.embed_ms:.1f}和{s.embed_ms:.1f}ms，约相差{g.embed_ms/s.embed_ms:.1f}倍 |
| **提高Shehab参数，有利于删除、更新恢复，却不利于置零恢复。** | 参数0.25→0.5，50%删除BER为0.103→0.032，更新为0.487→0.323，置零为0.722→0.870 |

Forest方法比较使用同一512条输入、64位消息；Shehab参数对照使用8192条、64位消息。BER越小越好。Sion在Appliances上略有改善，在PDEBench上变化很小，因此不能把上述回归结果推广到所有任务。

完整数值在文末：附表A为任务排序，附表B为科学计算，附表C为任务、成本与攻击联合比较。

## 2. 解释条件：实验二已补充系统分析

已分解529个配置的修改比例与幅度，复核20个机器学习任务、479个配置的缓存预测，并检查298个科学计算配置的字段依赖。详见[实验二条件分析](RP1_Experiment2_Condition_Explanation.md)。

{conditions}

Sion/Hu在Bike、Concrete的比较已核对共同条件；Forest局部分析解释各方法当前配置，不因输入行数相同就视为严格公平对照。三份已有成品分别计算后求均值，没有新增嵌入或训练。

实验一的规模与实际处理量关系仍待汇总；实验三中Shehab提高参数后更怕置零的分组统计反转已经核实。GAHSW的耗时、辅助信息与攻击BER存在取舍，但不能仅凭这些数值认定因果关系。

## 3. 选择建议：条件筛选已经实际执行

{selected}

这些是不同需求的示例，不要求所有使用者都采用“零任务变化”。仅总体分数保持、逐条预测保持、指定字段保持是不同要求；每项先筛选配置，再连接已有成本及攻击结果。成本为嵌入、提取的单独计时，不含初始化和训练。

如果更看重运行时间，在“局部类别保持”条件下可同时比较Medical-CP、Zhang、Hu、WATERMILL、SCPW，它们形成不同的时间—更新BER取舍。具体参数和全部22种Forest方法见[完整筛选报告](RP1_Conditioned_Selection_Results.md)。

## 4. 跨数据集规律与独立输入检验

{cross_dataset}

## 5. 扩展能力：新数据集可以复用哪些内容

扩展能力是benchmark的设计要求，不是当前必须继续增加数据集的任务。

- **可复用：** 水印方法接口、指标公式、参数记录格式、结果表格式。
- **新增数据需要定义：** 数值字段及精度、修改约束、消息长度、任务或科学计算、评分范围。
- **需要在新数据上确认：** 方法是否兼容、参数能否恢复水印、用途影响有多大。旧排名和绝对参数不能直接视为新数据上的结论。

目前已整理[新增数据集评价协议](../reports/rp1_current_selection_v1/new_dataset_protocol.json)。本报告不以新增数据集数量衡量扩展能力。

---

'''
    sources=full[full.index('## 7. 数据与复算'):].replace('## 7. 数据与复算','## 数据与复算')
    return intro+body+appendices+'\n\n'+sources


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    sources = {}
    def track(path):
        path = Path(path)
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    def read(path): return pd.read_csv(track(path))
    def js(path): return json.loads(track(path).read_text())
    d = read(SRC/'current_task_rankings.csv')
    dataset_names=d.drop_duplicates('dataset').set_index('dataset').dataset_name.to_dict()
    c = read(EVAL/'cost_comparison.csv')
    r = read(EVAL/'robustness_summary.csv')
    names = read(ROOT/'reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    registry = js(ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json')
    configs = {(z['dataset'],z['method']):z for z in registry['configurations'] if z['status'] != 'incompatible'}
    assert len(d)==len(configs)==529 and (d.BER==0).all()
    rows = []
    full_params = {}
    audit = []
    for row in d.to_dict('records'):
        ds,m = row['dataset'],row['method']
        cfg = configs[(ds,m)]
        rec = js(ROOT/row['source'])
        input_hash=cfg.get('input_sha256') or rec['input_sha256']
        assert rec['input_sha256'] == input_hash
        assert rec['message_bits'] == cfg['message_bits']
        assert [v['saved_product'] for v in rec['checks']] == [v['saved_product'] for v in cfg['configurations']]
        assert all(v['artifact_sha256'] == (w['artifact_sha256'].get('candidate.npz') if isinstance(w['artifact_sha256'],dict) else w['artifact_sha256'])
                   for v,w in zip(rec['checks'],cfg['configurations']))
        cid = ds+'/'+m
        params = rec['parameters']
        full_params[cid] = dict(parameters=params, export_policy=rec['export_policy'],
                               selected_parameter=cfg['parameter'],selected_value=cfg['selected_value'],
                               input_sha256=input_hash,message_bits=cfg['message_bits'],
                               products=[z['saved_product'] for z in cfg['configurations']], source=row['source'])
        if cfg['parameter'] is not None:
            brief = f"{cfg['parameter']}={cfg['selected_value']:g}"
        else:
            p = params[-1].get('p',{})
            keys = ['profile','gamma','epsilon','group_multiplier','lsb_range','msb_range','msb','budget_ticks','quantum','support_scalars']
            brief = '; '.join(f'{k}={p[k]}' for k in keys if k in p) or '固定配置（见完整参数）'
        row.update(configuration_id=cid,parameter_summary=brief,parameter_source=row['source'],
                   input_sha256=input_hash,configuration_status=cfg['status'])
        cc = c[(c.dataset==ds)&(c.method==m)&c.scale_rows.isna()]
        assert len(cc)<=1
        row['cost_available'] = not cc.empty
        if not cc.empty:
            cost = cc.iloc[0]
            assert cost.input_sha256 == input_hash and cost.message_bits == cfg['message_bits']
            for rep in range(3):
                z=js(ROOT/f'results/rp1_recovery_evaluation_v1/cost/{ds}/{m}/native/r{rep}.json')
                assert z['matches_registered_product'] and z['ber']==0
                assert z['parameter']==cfg['parameter'] and z['parameter_value']==cfg['selected_value']
                assert z['input_sha256']==input_hash
                assert z['output_sha256']==rec['checks'][0]['output_sha256']
                audit.append(dict(dataset=ds,method=m,kind='cost',repeat=rep,status='input/parameter/product matched'))
            row.update(embed_ms=1000*cost.embed_seconds_median,extract_ms=1000*cost.extract_seconds_median,
                       cost_input_rows=cost.input_rows,cost_source=f'results/rp1_recovery_evaluation_v1/cost/{ds}/{m}/native/r0.json')
        rr = r[(r.method==m)&(r.configuration=='selected')] if ds=='D24' else r.iloc[:0]
        row['attack_available'] = not rr.empty
        if not rr.empty:
            z=js(ROOT/f'results/rp1_recovery_evaluation_v1/robustness/{m}/record.json')
            assert z['input_sha256']==input_hash and z['message_bits']==cfg['message_bits']
            assert z['parameter']==cfg['parameter'] and z['selected_value']==cfg['selected_value']
            row['attack_source']=f'results/rp1_recovery_evaluation_v1/robustness/{m}/record.json'
            assert (rr[rr.attack=='none'].BER_mean==0).all()
            for attack in ['delete','update','replace','zero','multifaceted']:
                v=rr[(rr.attack==attack)&(rr.level==50)]
                if len(v):
                    v=v.iloc[0]
                    # Decoder failures do not acquire BER=0 and do not enter a complete ranking.
                    row[attack+'_50_BER']=v.BER_mean
                    row[attack+'_50_decoder_failure']=v.decoder_failure_fraction
                    row[attack+'_50_complete']=bool(v.BER_defined_observations==v.observations and v.decoder_failure_fraction==0)
                else:
                    row[attack+'_50_complete']=False
            audit.append(dict(dataset=ds,method=m,kind='attack',status='registered input/message/parameter matched; selected variant only'))
        rows.append(row)
    joined = pd.DataFrame(rows)
    joined.to_csv(OUT/'current_configuration_selection.csv',index=False)
    (OUT/'full_parameters.json').write_text(json.dumps(full_params,ensure_ascii=False,indent=2)+'\n')
    pd.DataFrame(audit).to_csv(OUT/'joint_evidence_audit.csv',index=False)

    summaries,details,sens = [],[],[]
    for metric,label in [('macro_f1_drop_pp','分类'),('rmse_relative_increase_percent','回归预测重建')]:
        g=d[d.primary_metric==metric].copy()
        datasets=sorted(g.dataset.unique())
        complete=set(g.groupby('method').size().loc[lambda v:v==len(datasets)].index)
        assert len(complete)==21 and len(datasets)==10
        g['loss']=g.task_change.clip(lower=0).round(12)
        q=g[g.method.isin(complete)].copy()
        q['within_dataset_rank']=q.groupby('dataset').loss.rank(method='average')
        q['family']=label
        details.append(q)
        loo=[]
        for omitted in datasets:
            z=q[q.dataset!=omitted].groupby('method').within_dataset_rank.mean()
            for m,v in z.items(): loo.append(dict(family=label,omitted_dataset=omitted,method=m,mean_rank=v))
        loo=pd.DataFrame(loo);sens.append(loo)
        for m,zz in g.groupby('method'):
            s=zz.task_change
            rank=q[q.method==m].within_dataset_rank
            lr=loo[loo.method==m].mean_rank
            summaries.append(dict(family=label,method=m,coverage=len(zz),common_set=m in complete,
                                  average_rank=rank.mean(),loo_rank_min=lr.min(),loo_rank_max=lr.max(),
                                  no_loss=int((s<=1e-12).sum()),signed_median=s.median(),
                                  positive_loss_mean=zz.loss.mean(),positive_loss_max=zz.loss.max(),
                                  worst_dataset=zz.loc[s.idxmax(),'dataset'] if zz.loss.max()>0 else '均未下降',input_nrmse_median=zz.nrmse_full.median(),
                                  modified_fraction_median=zz.modified_fraction_full.median(),
                                  auxiliary_bytes_median=zz.side_bytes_mean.median(),
                                  bits_min=zz.message_bits.min(),bits_max=zz.message_bits.max()))
    sm=pd.DataFrame(summaries).sort_values(['family','common_set','average_rank','method'],ascending=[True,False,True,True])
    sm.to_csv(OUT/'cross_dataset_summary.csv',index=False)
    pd.concat(details).to_csv(OUT/'common_coverage_ranks.csv',index=False)
    sensitivity=pd.concat(sens)
    sensitivity['best_mean_rank']=sensitivity.groupby(['family','omitted_dataset']).mean_rank.transform('min')
    sensitivity['tied_best']=np.isclose(sensitivity.mean_rank,sensitivity.best_mean_rank,rtol=0,atol=1e-12)
    sensitivity.to_csv(OUT/'leave_one_dataset_out_rank_sensitivity.csv',index=False)

    # Full attack ranks, separate exact input and information length groups and all measured levels.
    attack_rows=[]
    for ds,m in configs:
        if ds!='D24': continue
        cfg=configs[(ds,m)]
        for v in r[(r.method==m)&(r.configuration=='selected')&(r.attack!='none')].to_dict('records'):
            v['input_sha256']=full_params[ds+'/'+m]['input_sha256']
            v['complete']=bool(v['BER_defined_observations']==v['observations'] and v['decoder_failure_fraction']==0)
            attack_rows.append(v)
    ar=pd.DataFrame(attack_rows)
    group=['input_sha256','message_bits','attack','level']
    ar['rank']=np.nan
    good=ar.complete & ar.BER_mean.notna()
    ar.loc[good,'rank']=ar[good].groupby(group).BER_mean.rank(method='min')
    ar.to_csv(OUT/'attack_rankings.csv',index=False)
    native=c[c.scale_rows.isna()].copy()
    for v in ['embed_seconds_median','extract_seconds_median']:
        native[v+'_rank']=native.groupby(['dataset','input_sha256','message_bits'])[v].rank(method='min')
    native.to_csv(OUT/'native_cost_rankings.csv',index=False)

    # Matched comparisons explain an association; no regression on incomparable task units.
    pair=read(SRC/'within_condition_pairs.csv')
    # Existing audit includes exact restricted comparison groups; retain rather than recompute an unstratified correlation.
    pair.to_csv(OUT/'matched_condition_pairs.csv',index=False)
    science=read(SRC/'purpose_configurations.csv')
    specs=[('D04','E2-03',None,'MHW成员改变/%'),('D07','E2-27',None,'速度差异RMSE'),
           ('D09','E2-41',None,'能量残差变化/Wh'),('D10','E2-44',None,'日均PM2.5变化'),
           ('D13','E2-42',None,'水胶比变化'),('D14','E2-39',None,'加速度模长RMSE/g'),
           ('D18','E2-29',None,'时间差分RMSE/K'),('D19','E2-31',None,'32日径流变化/mm'),
           ('D20','E2-35','II','II峰序列改变/%'),('D21','E2-38',None,'Top20集合损失/%'),
           ('D22','E2-43',None,'标准化响应RMSE'),('D25','E2-22',None,'坡度RMSE/度')]
    sci_rows=[]
    for ds,definition,variant,label in specs:
        g=science[(science.dataset==ds)&(science.definition_id==definition)]
        g=g[g.variant==variant] if variant else g[g.variant.isna()]
        low=g['mean'].min();best=g[np.isclose(g['mean'],low,rtol=0,atol=1e-12)]
        sci_rows.append(dict(dataset=ds,metric=label,definition=definition,variant=variant,methods=len(g),
                             minimum=low,maximum=g['mean'].max(),best_methods=';'.join(best.method),
                             worst_methods=';'.join(g[g['mean']==g['mean'].max()].method)))
    sci=pd.DataFrame(sci_rows);sci.to_csv(OUT/'scientific_use_candidates.csv',index=False)

    def name(m):return names[m].replace('†','')
    def get(ds,m):return joined[(joined.dataset==ds)&(joined.method==m)].iloc[0]
    findings='## 1. 总体规律'
    lines=['# RP1 总体规律与当前配置选择表',
           '**研究目标：为数值型数据所有者提供水印方法及参数的选择依据；benchmark应具备对其他数值数据集的扩展能力。**',
           '更新：2026-11-04。仅复用现有结果；没有新增数据集、嵌入、训练或攻击。当前主集合为29种消息／指纹适配、22个数据集、529个保存后BER=0配置；109个不兼容组合另列。另5种检测接口和6种零水印仍保留于[全方法功能表](RP1_All_Method_Function_Audit_v2.md)，不用消息BER给它们强行排序。',
           '[全部配置选择表CSV](../reports/rp1_current_selection_v1/current_configuration_selection.csv) · [完整参数与原成品](../reports/rp1_current_selection_v1/full_parameters.json) · [全方法逐数据集结果](RP1_Three_Core_Empirical_Conclusions.md)',findings,
           '## 2. 跨数据集总体表现：分类与回归分别比较',
           '本节使用固定模型评价：分类包括单标签与PTB-XL多标签任务；回归类包括回归、时间预测与固定POD重建，以各自RMSE相对变化比较。重新训练、重新聚类和科学计算仍按各自用途单列，不把固定模型结果当成训练用途结果。',
           '每类都有21种方法覆盖全部10个相同数据集。先在每个数据集按正向损失L=max(0,主指标变化)排名，同值取平均名次，再对10个数据集等权平均；偶然改善与不下降在该选择目标下并列。该表评价“避免任务退化”，不是“每个输出完全不变”。没有采用用途容差。',
           '平均名次用于概括表现，同时必须看最大损失。平均名次9.2不等于没有优选方法：多个零损失配置并列时会占据一段名次。数字只作当前配置排序，不声称所有差异显著。参数、实际输入范围、消息长度仍按方法变化；本表是原生成功配置比较，共同条件的算法对照另保留625对。']
    for family in sm.family.unique():
        g=sm[(sm.family==family)&sm.common_set]
        unit='百分点' if family=='分类' else '%'
        covered=pd.concat(details).query('family == @family').dataset.unique()
        lines += [f'### {family}：相同10个数据集、21种方法',
                  '数据集：'+'、'.join(dataset_names[x] for x in sorted(covered))+'。',
                  table(['方法','平均名次↓','未下降数据集数','最大正向损失/'+unit,'最大值数据集','消息量范围/bit','输入NRMSE中位数'],
                        [[name(v.method),v.average_rank,v.no_loss,v.positive_loss_max,dataset_names.get(v.worst_dataset,v.worst_dataset),
                          f'{v.bits_min}—{v.bits_max}',v.input_nrmse_median] for v in g.itertuples()])]
    lines += ['Li在Forest的宏F1下降约2.15×10⁻⁹个百分点，属于接近浮点精度的差异，不据此认为它实际劣于零下降方法。其他覆盖不全的方法也保留，不能因只覆盖更少或更容易的数据就与上表混排。',
              table(['用途','方法','已测数据集数','最大正向损失（原指标单位）'],
                    [[v.family,name(v.method),v.coverage,v.positive_loss_max] for v in sm[~sm.common_set].itertuples()]),
              '逐次删去一个数据集重新汇总：分类中HGW、NSHGW、SDHSW、Zhou仍始终并列平均名次最低，支持保留这一候选集合；回归中最低平均名次在NSHGW（7次）、Sardroudi（2次）、WATERMILL（1次）间变化，支持保留多个候选而不是只指定NSHGW。该检查衡量现有总体排名对数据集构成的敏感性，不是新数据集的推荐准确率。[名次敏感性](../reports/rp1_current_selection_v1/leave_one_dataset_out_rank_sensitivity.csv)。',
              '## 3. 科学计算：选择指标先由数据用途确定',
              '下面每行对应一种具体用途，列出该指标数值最小的全部并列配置；不能把不同指标相加成总排名，也不能直接把对某个字段未作修改的配置解释成普遍保持所有字段。完整12数据集、298配置多指标表及修改字段见经验结论文档E2-6。',
              table(['数据集','具体用途指标↓','方法数','最小值','最小值对应候选','最大值'],
                    [[dataset_names[v.dataset],v.metric,v.methods,v.minimum,'、'.join(name(m) for m in v.best_methods.split(';')),v.maximum] for v in sci.itertuples()]),
              '## 4. 同一当前配置连接用途、成本与鲁棒性',
              '当前31项原生计时覆盖29种方法，已逐项核对输入、参数和计时重建成品与登记成品一致；22项Forest配置关联当前攻击记录。其余配置没有计时／攻击证据的位置留空，不借用其他数据集的秒数或BER。',
              '**评分范围：** Forest未攻击F1变化评价完整87151条验证记录；参与嵌入的512或8192条是其中的已登记输入。攻击BER评价该嵌入输入，故不能把全验证集上很小的F1变化理解为每条修改记录都不受影响。攻击后任务配对只保存种子0，本表不将其当成30个种子的任务平均。',
              '**成本范围：** 毫秒为单核、三次计时中位数；嵌入和提取分别计，不含初始化和磁盘I/O。辅助JSON是三份成品平均字节数，不是整个系统存储量。BER为0—1比例，含未恢复位。']
    forest=joined[joined.dataset=='D24'].copy()
    for (sha,bits),g in forest.groupby(['input_sha256','message_bits']):
        g=g.sort_values(['update_50_BER','method'],na_position='last')
        n=int(g.input_rows.iloc[0])
        lines += [f'### Forest：{n}条、{bits}位消息、{len(g)}种方法（按50%更新BER排序）',
                  table(['方法','当前关键参数','F1下降/百分点','嵌入/ms','提取/ms','辅助JSON/B','50%删除BER','50%更新BER','50%置零BER'],
                        [[name(v.method),v.parameter_summary,v.task_change,v.embed_ms,v.extract_ms,v.side_bytes_mean,
                          v.delete_50_BER,v.update_50_BER,v.zero_50_BER] for v in g.itertuples()])]
    lines += ['“—”表示当前原生接口没有对应可评价结果，不是BER=0。删除后位置对应不受支持、解码失败与正常解码误码在[完整攻击表](../reports/rp1_current_selection_v1/attack_rankings.csv)及原unsupported记录中分别保留。不同组不混排，尤其不能用8192条上的零误码证明胜过512条上的方法。当前图案编码方法保留其消息形状和后处理，结果不自动代表任意随机比特串。',
              '### 其他输入结构上的原生计时',
              '下表按数据集、输入和消息量分组，组内按嵌入时间排序；只有一个方法的组只能报告时间，不能声称比其他组更快。']
    for (ds,sha,bits),g in native[native.dataset!='D24'].groupby(['dataset','input_sha256','message_bits']):
        g=g.sort_values('embed_seconds_median')
        lines += [f'**{ds}，形状{g.input_shape.iloc[0]}，{bits}位消息**',
                  table(['方法','嵌入/ms','提取/ms','当前关键参数'],
                        [[name(v.method),v.embed_seconds_median*1000,v.extract_seconds_median*1000,
                          get(ds,v.method).parameter_summary] for v in g.itertuples()])]
    lines += ['规模增加时的成本仍按原同输入实验使用：[512/2048/8192条的六方法比较](RP1_Three_Core_Review_v2.md)。这批结果不与不同原生输入的计时拼成规模曲线。',
              '## 5. 数据所有者可以怎样选择',
              table(['需求','优先查看的候选／参数','依据及取舍'],[
                  ['发布后分类／回归用途尽量保持','HGW、NSHGW、SDHSW作为初始候选；参数查对应数据集记录','20个数据集有重复支持；仍需按辅助信息和攻击操作进一步筛选'],
                  ['Forest 512条、64位，主要面对更新','GAHSW、Gort、SCPW当前配置','GAHSW BER较低但嵌入慢、辅助JSON较大；SCPW更省嵌入与提取时间；Gort兼顾当前删除／置零结果'],
                  ['同一Forest组，主要面对删除／置零','Gort；若计算时间优先，再看Zhang等','Gort这两项BER均约0.005035；Zhang约0.014410但嵌入约快39倍'],
                  ['Forest 8192条、64位','查看该组完整六方法表','Sardroudi在当前50%攻击点BER为0，但消息图案与后处理保持原设置，不能跨组或跨消息断言最优'],
                  ['已有固定阈值异常检测','Hydraulic中修改正常记录且FPR仍为0的13种配置','排除当前Shehab和Ontology的明显误报代价；候选完整名单见主文档E2-4'],
                  ['重新聚类并保持原分组','RNA-Seq的19种分组保持配置','如果目标是与真实类别的一致性，另按外部ARI选择；不能把分组变化等同质量下降'],
                  ['科学计算输出保持','按第3节所需指标及完整表筛选','例如峰检测看峰输出变化、坡度看坡度RMSE，不只按分类F1'],
                  ['调整Shehab强度','当前0.25与0.5为已测候选，不给通用最佳值','删除／更新可考虑提高；置零下高参数反而更差，并付出更多用途代价'],
                  ['数据值完全不能修改','转入零水印功能表','不以当前29种消息嵌入方法的任务排名代替零水印核验评价']]),
              '这些建议输出候选，不强制用户接受统一容差。用户给出最大任务损失、允许的辅助信息和预期攻击后，可以按对应列筛选；若没有用途容差，就直接比较原始差值和代价。',
              '## 6. 扩展到新数据集：复用什么，重新确认什么',
              '**可复用的是方法接口、指标公式、参数登记和比较流程；已有数据上的绝对参数与排名是新数据的起点，不是无需评价的结论。**',
              table(['步骤','新数据需要提供','沿用的输出'],[
                  ['输入定义','数值字段、dtype/精度、不可修改字段、范围约束、记录ID；若有时间／空间轴则保留','兼容候选及不能使用的具体原因'],
                  ['用途定义','用户实际运行的任务／科学计算、原始任务基线、训练与评分划分','原始分数、水印后分数、变化量、单位与方向'],
                  ['候选与参数','依据已有总体结果选候选，固定输入与消息长度；将参数按新数据精度／尺度设置','保存后BER=0的已验证配置及实际扰动；不直接复用1250等绝对数值'],
                  ['任务与成本','复用同一成品评价用途；选定规模独立计时','与本报告同列名的选择表，新数据一组'],
                  ['攻击条件','登记会发生的删除／更新／置零及ID处理规则','现有Forest结果作为先验选择依据；只有主张新结构上的攻击恢复时才做针对性确认'],
                  ['结论检验','冻结候选和参数后，使用不参与选择的划分、时间段或区域','确认候选在新输入上的表现；失败返回具体条件，不把旧排名当作验证']]),
              '本轮没有扩展新数据集，也没有宣称已经验证跨数据集自动推荐。下一项最有价值的补证，是在上述候选真正发生取舍的场景做独立输入确认，而不是全方法、全数据集重跑。',
              '## 7. 数据与复算',
              '[汇总与全部29种方法覆盖](../reports/rp1_current_selection_v1/cross_dataset_summary.csv) · [完整参数](../reports/rp1_current_selection_v1/full_parameters.json) · [输入与参数匹配核查](../reports/rp1_current_selection_v1/joint_evidence_audit.csv) · [范围与验证](../reports/rp1_current_selection_v1/verification.json)。',
              '复算：`.venv/bin/python scripts/rp1/current_configuration_selection_v1.py`。分类／回归按10个数据集等权；三份已有成品先在配置内平均，不作为三个独立数据集。所有已测配置保留，未计算或不兼容不填0。'
              ]
    DOC.write_text(concise_report('\n\n'.join(lines)+'\n',joined))

    transfer=dict(objective='为数值型数据所有者提供水印方法及参数的选择依据；benchmark应具备对其他数值数据集的扩展能力',
                  required_input_fields=['dataset_id','numeric_fields','dtype','precision','field_constraints','protected_fields','record_ids','native_axes'],
                  required_use_fields=['purpose','baseline','metric_formula','metric_unit','metric_direction','train_split','selection_split','evaluation_split'],
                  fixed_comparison_fields=['message_bits','input_scope','score_scope','receiver_information','saved_artifact'],
                  current_seed_candidates={'task_preservation':['HGW','NSHGW','SDHSW'],
                                           'forest512_update':['GAHSW','Gort2017-adapted','SCPW'],
                                           'forest512_delete_zero':['Gort2017-adapted','Zhang2011-numeric-adapted']},
                  parameter_policy='原值仅供来源追溯；按新数据精度和尺度设置并验证恢复；无独立扰动参数时不伪造搜索维度',
                  attack_policy='沿用单数据集主实验；不自动扩展全数据集攻击，只补选择结论确实需要的新结构验证',
                  transfer_validation='冻结选择后以未参与选择的输入评价；本轮未新增迁移实验')
    (OUT/'new_dataset_protocol.json').write_text(json.dumps(transfer,ensure_ascii=False,indent=2)+'\n')
    # Deterministic checks against source records and independent aggregation.
    assert not joined.duplicated(['dataset','method']).any()
    assert len(joined)==529 and joined.cost_available.sum()==31 and joined.attack_available.sum()==22
    assert len(native)==31 and native.method.nunique()==29
    assert len(sm[sm.common_set])==42 and len(ar)>0
    for _,v in sm[sm.common_set].iterrows():
        qq=pd.concat(details);qq=qq[(qq.family==v.family)&(qq.method==v.method)]
        assert len(qq)==10 and np.isclose(qq.within_dataset_rank.mean(),v.average_rank)
    for ds,m in [('D24','GAHSW'),('D24','Gort2017-adapted'),('D24','SCPW')]:
        assert get(ds,m).cost_available and get(ds,m).attack_available
    # No undocumented imputation of missing attack values.
    assert joined[joined.dataset!='D24'].update_50_BER.isna().all()
    for path in re.findall(r'\]\(([^)]+)\)',DOC.read_text()):
        if path.endswith('verification.json'):continue
        assert (DOC.parent/path.split('#')[0]).exists(),path
    out=dict(status='verified',scope='source joins, preserved product hashes, group/rank arithmetic; no new experiments',
             current_configurations=len(joined),datasets=joined.dataset.nunique(),message_methods=joined.method.nunique(),
             complete_methods_per_task_family=21,datasets_per_task_family=10,
             matched_cost_configurations=int(joined.cost_available.sum()),matched_attack_configurations=int(joined.attack_available.sum()),
             cost_methods=int(native.method.nunique()),scientific_use_summaries=len(sci),
             source_files=len(sources),new_embeddings=0,new_training=0,new_attacks=0,
             sources=sources,outputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [DOC,*OUT.glob('*.csv'),OUT/'full_parameters.json',OUT/'new_dataset_protocol.json']})
    (OUT/'verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    (OUT/'README.md').write_text('# 当前配置总体规律与方法选择\n\n主文档：[总体规律与当前配置选择表](../../docs/RP1_Current_Configuration_Selection.md)。\n\n只使用当前529项成功配置；CSV和JSON为主文档的数值与参数来源。旧版指南及其独立验证保留原参数身份，本批不改写旧实验。\n\n复算：`.venv/bin/python scripts/rp1/current_configuration_selection_v1.py`。\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ['sources','outputs']},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
