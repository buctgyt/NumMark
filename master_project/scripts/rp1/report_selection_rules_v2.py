"""Summarize frozen method-selection rules and their actual conditional checks."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_selection_rules_v2'
RUN=ROOT/'results/rp1_selection_rules_v2'
DOC=ROOT/'docs'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(name,d):d.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def md(df):
    def v(x):
        if pd.isna(x):return '—'
        return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(v(x) for x in r)+' |' for r in df.itertuples(index=False,name=None))+'\n'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cfgpath=ROOT/'configs/rp1/selection_rules_v2/protocol.json';cfg=read(cfgpath)
    sources={str(cfgpath.relative_to(ROOT)):sha(cfgpath)};rows=[]
    for p in sorted((RUN/'execution').glob('*/*/*/*/record.json')):
        r=read(p);assert r['protocol_sha256']==sha(cfgpath)
        sources[str(p.relative_to(ROOT))]=sha(p)
        for f,h in r['artifacts'].items():assert sha(ROOT/f)==h
        t=r['metrics'];row={k:r[k] for k in ['dataset','block','method','repeat','side_bytes','side_empty','reused_product']}
        row.update(BER=r['recovery']['ber'],erased_bits=r['recovery']['erased_bits'],message_bits=64,
            input_sha256=r['input_sha256'],input_shape=json.dumps(r['input_shape']),
            task_change_percent=t['task_change_percent'],reference_task_rmse=t['reference_task_rmse'],marked_task_rmse=t['marked_task_rmse'],
            prediction_change_rmse=t['prediction_change_rmse'],nrmse=t['nrmse'],modified_cell_percent=t['modified_cell_percent'],
            constraints_ok=all(v==0 for v in r['field_constraints'].values()),
            record=str(p.relative_to(ROOT)))
        if r['dataset']=='D19':
            cc=t['marked_constraints']
            row['constraints_ok'] &= cc['finite'] and cc['nonnegative_violations']==0 and cc['tmin_above_tmax']==0
        for k in ['protected_X0_changed_percent','protected_raw_changed_percent','protected_X0_max_abs','protected_raw_max_abs']:
            row[k]=t.get(k,np.nan)
        for name,s in t['science'].items():
            for kind,v in s.items():row[name+'_'+kind]=v
        rows.append(row)
    f=pd.DataFrame(rows);assert len(f)==36
    save('repeat_results',f)
    summary=[]
    for (d,b,m),g in f.groupby(['dataset','block','method']):
        assert set(g['repeat'])=={0,1,2}
        r=dict(dataset=d,block=b,method=m,BER_max=g.BER.max(),BER_mean=g.BER.mean(),
            message_bits=64,input_sha256=g.input_sha256.iloc[0],input_shape=g.input_shape.iloc[0],
            protected_fields='streamflow_mm_day' if d=='D19' else '',
            task_change_mean_percent=g.task_change_percent.mean(),task_change_min_percent=g.task_change_percent.min(),task_change_max_percent=g.task_change_percent.max(),
            task_harm_percent=max(0.,g.task_change_percent.mean()),prediction_change_rmse=g.prediction_change_rmse.mean(),
            nrmse=g.nrmse.mean(),modified_cell_percent=g.modified_cell_percent.mean(),side_bytes_mean=g.side_bytes.mean(),
            side_empty=bool(g.side_empty.all()),constraints_ok=bool(g.constraints_ok.all()),reused_products=int(g.reused_product.sum()))
        for k in f.columns:
            if k.endswith(('_watermark_rmse','_representation_rmse','_total_rmse')):r[k]=g[k].mean()
            if k.startswith('protected_'):r[k]=g[k].max()
        summary.append(r)
    s=pd.DataFrame(summary);save('configuration_results',s)
    strategies=[]
    for b,g in s[s.dataset=='D18'].groupby('block'):
        compatible=g[(g.BER_max==0)&g.constraints_ok]
        for name,methods in [('HGW_NS_shortlist',['HGW','NSHGW']),('QIM_only',['QIM']),('HGW_only',['HGW']),('NSHGW_only',['NSHGW'])]:
            chosen=compatible[compatible.method.isin(methods)]
            for metric in ['task_harm_percent','prediction_change_rmse','temperature_temporal_K_watermark_rmse','temperature_spatial_K_watermark_rmse']:
                best=compatible[metric].min();value=chosen[metric].min() if len(chosen) else np.nan
                strategies.append(dict(block=b,strategy=name,metric=metric,candidate_count=len(chosen),
                    full_best=best,retained_best=value,extra_loss=value-best,
                    retains_exact_best=bool(len(chosen) and value==best),
                    chosen_methods=';'.join(chosen.method),
                    scope='candidate-set retention after measuring outcomes; not automatic selection without evaluation'))
    strategies=pd.DataFrame(strategies);save('era5_rule_checks',strategies)
    rules=[]
    for b,g in s[s.dataset=='D18'].groupby('block'):
        for requirement in ['task_priority','science_priority','empty_side_information']:
            c=g[(g.BER_max==0)&g.constraints_ok]
            if requirement=='empty_side_information':c=c[c.side_empty]
            elif requirement=='task_priority':c=c[c.method.isin(['HGW','NSHGW'])];c=c[c.task_harm_percent==c.task_harm_percent.min()]
            else:
                c=c[c.method.isin(['HGW','NSHGW'])]
                # No cross-unit sum: Pareto comparison of temporal/spatial outputs.
                cols=['temperature_temporal_K_watermark_rmse','temperature_spatial_K_watermark_rmse']
                keep=[not any((other[cols]<=row[cols]).all() and (other[cols]<row[cols]).any() for _,other in c.iterrows()) for _,row in c.iterrows()]
                c=c.loc[keep]
            rules.append(dict(dataset='D18',block=b,requirement=requirement,selected_methods=';'.join(c.method),candidates=len(c)))
    for requirement,col in [('protected_X0_exact','protected_X0_changed_percent'),('protected_raw_exact','protected_raw_changed_percent')]:
        g=s[s.dataset=='D19'];c=g[(g.BER_max==0)&g.constraints_ok&(g[col]==0)]
        rules.append(dict(dataset='D19',block='development_2000_2004',requirement=requirement,selected_methods=';'.join(c.method),candidates=len(c)))
    rule_results=pd.DataFrame(rules);save('scenario_choices',rule_results)
    # Paired, existing parameter evidence. Do not invent independent attacks.
    pp=ROOT/'reports/rp1_core_review_v2/parameter_attack_pairs.csv';pairs=pd.read_csv(pp);sources[str(pp.relative_to(ROOT))]=sha(pp)
    tp=ROOT/'reports/rp1_core_conclusions_v1/parameter_evidence.csv';tasks=pd.read_csv(tp);sources[str(tp.relative_to(ROOT))]=sha(tp)
    save('forest_parameter_all_strengths',pairs)
    paired=pairs[(pairs.level==50)&pairs.method.isin(['Shehab','SCPW'])].copy()
    for index,r in paired.iterrows():
        t=tasks[tasks.method_id==r.method]
        low=t[np.isclose(t.value,r.low_value)];high=t[np.isclose(t.value,r.high_value)]
        assert len(low)==len(high)==1 and int(low.rows.iloc[0])==r.rows==int(high.rows.iloc[0])
        assert int(low.message_bits.iloc[0])==r.message_bits==int(high.message_bits.iloc[0])
        paired.loc[index,'low_F1_drop_pp']=low.macro_f1_drop_pp.iloc[0]
        paired.loc[index,'high_F1_drop_pp']=high.macro_f1_drop_pp.iloc[0]
    save('forest_parameter_choices_50',paired)
    # Supporting evidence from prior matching configurations, explicitly limited.
    oldp=ROOT/'reports/rp1_cross_dataset_rules_v1/independent_repeats.csv';old=pd.read_csv(oldp);sources[str(oldp.relative_to(ROOT))]=sha(oldp)
    save('supporting_existing_independent',old[old.dataset.isin(['D07','D23'])&old.method.isin(['HGW','NSHGW'])])
    (OUT/'sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
    result=dict(P0='three frozen rules',P1='ERA5 three disjoint years; CAMELS disjoint development period; Forest existing parameter pairs',
        P2='documented workflow, machine-readable request and filter',observations=len(f),new_products=int((~f.reused_product).sum()),
        reused_products=int(f.reused_product.sum()),new_attacks=0,new_training=0,
        ERA5_max_abs_task_change=float(s[s.dataset=='D18'].task_change_mean_percent.abs().max()),
        CAMELS_development_is_blind_test=False)
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    render(s,strategies,rule_results,paired,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

def render(s,strategies,choices,paired,result):
    era=s[s.dataset=='D18'];cam=s[s.dataset=='D19']
    cols=['block','method','BER_max','task_change_mean_percent','task_change_min_percent','task_change_max_percent','temperature_temporal_K_watermark_rmse','temperature_spatial_K_watermark_rmse','side_bytes_mean']
    eratable=era[cols].rename(columns={'block':'年份','method':'方法','BER_max':'最大BER','task_change_mean_percent':'RMSE增幅均值/%','task_change_min_percent':'最小增幅/%','task_change_max_percent':'最大增幅/%','temperature_temporal_K_watermark_rmse':'温度时间差分变化RMSE/K','temperature_spatial_K_watermark_rmse':'温度空间差分变化RMSE/K','side_bytes_mean':'辅助信息/字节'})
    ccols=['method','BER_max','protected_X0_changed_percent','protected_raw_changed_percent','protected_raw_max_abs','cumulative_flow_mm_watermark_rmse','cumulative_flow_mm_total_rmse','task_change_mean_percent']
    camtable=cam[ccols].rename(columns={'method':'方法','BER_max':'最大BER','protected_X0_changed_percent':'相对X0径流修改率/%','protected_raw_changed_percent':'相对原始径流修改率/%','protected_raw_max_abs':'原始径流最大变化/mm每天','cumulative_flow_mm_watermark_rmse':'累计流量水印增量RMSE/mm','cumulative_flow_mm_total_rmse':'累计流量总变化RMSE/mm','task_change_mean_percent':'预测RMSE增幅均值/%'})
    checks=strategies.groupby(['strategy','metric']).agg(max_extra_loss=('extra_loss','max'),mean_extra_loss=('extra_loss','mean'),retains_exact_best_percent=('retains_exact_best',lambda x:100*x.mean())).reset_index()
    save('strategy_summary',checks)
    text=['# RP1 方法及参数选择规则：固定、检验与使用\n\n更新：2026-11-04。目标是为数值型数据所有者提供方法及参数选择依据，并保留对其他数据集的扩展能力。\n\n',
      '**定位说明：本报告为补充验证。当前主结果见[三个核心实验的完整比较与条件性结论](RP1_Three_Core_Conditional_Comparisons.md)。** “规则是否优于固定方法”不作为核心实验或benchmark完成标准。以下已产生的独立输入和参数结果保留。\n\n',
      '**本轮完成P0、P1、P2。** 固定3条规则；补18份必要成品（ERA5当前QIM1 9份，CAMELS 9份），复用18份ERA5 HGW／NSHGW成品。没有重训、负例检测、新攻击或参数搜索。另保留PDEBench／HIGGS的同参数历史独立输入作为辅证。\n\n',
      '## 先看实际选择结果\n\n',
      '| 需要什么 | 当前怎样选 | 检验结果与范围 |\n|---|---|---|\n',
      '| ERA5预测与温度差分变化小 | 保留HGW、NSHGW；温度差分优先HGW，平均预测退化优先NSHGW或并列配置 | 三个年份中都保留了三个受测方法中的最小损失；任务退化上未优于固定单选NSHGW。若不保存非空辅助信息，选QIM强度1，并接受已测的小幅变化 |\n',
      '| CAMELS径流字段不变 | 允许原表示转换时，保留HGW、NSHGW；要求原始值精确保持时，当前三种配置都不符合 | 字段保护规则必须注明比较原始值还是X0。这里是开发期跨时段复核，不是完全未见测试 |\n',
      '| Forest发布后经常更新或置零 | Shehab更新场景比较0.5，置零及较小任务损失优先保留0.25 | 提高参数改善删除／更新BER，却恶化置零BER；来自已有参数对照，尚未新增独立攻击验证 |\n\n',
      '这些是所列方法、参数和数据上的选择依据，不是29种方法的通用排序。ERA5比较范围固定为HGW、NSHGW、QIM，不能据此排除本轮未测方法。\n\n',
      '## 1. P0：先固定规则，再计算新增结果\n\n',
      '| 规则 | 使用需求 | 事先固定的候选／比较方式 | 本轮检验 |\n|---|---|---|---|\n',
      '| R1 用途保持 | 保持固定预测和温度差分 | 优先HGW、NSHGW；与当前QIM强度1以及单选HGW、单选NSHGW比较；无攻击BER必须为0 | ERA5 2019、2020、2021，固定模型、输入形状、数值表示和64位消息；不同方法各复用原凭据 |\n',
      '| R2 字段保护 | 径流字段必须保持不变 | 预选HGW、NSHGW已有字段子集；QIM为对照；分别检查原始数据和数值表示后的X0 | CAMELS 2000—2004开发期，908个32日窗口；与规则分析的2010—2014日期不重叠 |\n',
      '| R3 按攻击选择参数 | 发布后可能删除、更新或置零 | 分攻击比较Shehab 0.25/0.5和SCPW 0.00075/0.001，同时列任务损失 | 复核Forest已有同输入、同消息量的参数对照，不新增攻击 |\n\n',
      '[执行前固定的规则与输入](../configs/rp1/selection_rules_v2/protocol.json)。这是条件性选择规则，不是未评价新数据就自动返回最佳方法的模型。历史结果曾被项目分析读取；CAMELS开发期还曾用于模型及方法开发，明确不称全流程未见测试。\n\n',
      '## 2. P1：ERA5当前配置的独立年份检查\n\n',md(eratable),
      '\n每格是同一方法三个既有消息／密钥的统计。年份是独立输入单位，密钥不是三个新数据集。任务增幅带符号，负值表示改善；候选选择的退化量为max(0,平均增幅)。用途和科学计算变化以同一数值表示后的X0作水印增量对照。辅助信息包括保存文件，不含密钥和公开参数；QIM的空JSON文件为3字节。\n\n',
      '**结论：** 当前QIM强度1可以正确恢复，平均预测误差增幅为约0.00324%—0.01093%，不能再用旧强度10的0.111%—0.159%代替它。HGW／NSHGW平均任务变化更小，但差距属于百分之一量级的RMSE相对增幅，不能直接称为科学用途不可用。\n\n',
      '### 与简单选择策略的实际差异\n\n',
      md(checks.rename(columns={'strategy':'策略','metric':'评价量','max_extra_loss':'最大额外损失','mean_extra_loss':'平均额外损失','retains_exact_best_percent':'保留最小观测损失的年份比例/%'})),
      '\nHGW_NS_shortlist保留两个候选；其他策略固定一个。额外损失为候选中的最小损失减去三个BER=0候选中的最小损失。task_harm_percent的单位是RMSE相对增幅的百分点；prediction_change_rmse及温度差分单位为K。这里验证候选集合能否保留较好配置，不等于无需评价就能选中它。\n\n',
      '如果单选NSHGW与保留两种方法在任务退化上相同，就没有证据声称更复杂的预筛策略更优。输出差分、辅助信息和容量可以继续区分候选。QIM不需要非空辅助文件，因此在该需求下仍是有效候选。\n\n',
      '## 3. P1：CAMELS字段保护检查\n\n',md(camtable),
      '\n输入取既有开发期中按原记录顺序排列的前908个有效窗口，每个窗口有32日输入及下一日目标，共17个流域；不是连续无间隔的五年日序列。它与2010—2014规则分析输入日期不重叠，但属于曾用于开发的数据，只支持跨时段复核。没有将其包装为完全未见的新测试集。\n\n',
      '**R2只能带上对照条件保留：** HGW和NSHGW没有进一步修改X0的径流字段，累计流量的水印增量RMSE为0；QIM修改约48%的X0径流值。\n\n',
      '**如果要求原始径流数值逐值不变，这三个当前配置都不满足。** 原来的数值表示转换已改变约98.91%的径流值，但HGW／NSHGW最大绝对变化仅约0.001219 mm/day，累计流量总变化RMSE约0.006613 mm。修改比例大不等于变化幅度大。这里指出的是精确字段保持要求未满足，不作科学损害判断。\n\n',
      '因此，规则已从笼统的“保护字段”细化为“明确保护原始值还是允许表示转换后的值”。需要原始值不变时，本轮返回无符合配置；没有在看到结果后改导出规则以让测试通过。\n\n',
      '## 4. P1：参数应按预期攻击选择\n\n',
      md(paired[['method','rows','message_bits','attack','low_value','high_value','low_BER','high_BER','low_NRMSE','high_NRMSE','low_F1_drop_pp','high_F1_drop_pp']].rename(columns={'method':'方法','rows':'记录数','message_bits':'消息/bit','attack':'50%攻击','low_value':'较低参数','high_value':'较高参数','low_BER':'低参数BER','high_BER':'高参数BER','low_NRMSE':'低参数NRMSE','high_NRMSE':'高参数NRMSE','low_F1_drop_pp':'低参数F1下降/百分点','high_F1_drop_pp':'高参数F1下降/百分点'})),
      '\nShehab参数为budget_training_sd_fraction；SCPW为residual_fraction。两种方法输入规模不同，因此只在同一方法内部比较参数。所有强度见[完整参数表](../reports/rp1_selection_rules_v2/forest_parameter_all_strengths.csv)。本表是已有攻击结果复核，不是新独立攻击试验，也不推断参数空间全局最优。\n\n',
      '**选择含义：** Shehab 0.5改善本次删除／更新恢复，但增加分类退化且置零BER更高；面向更新优先检查0.5，面向置零或更重视用途保持则保留0.25。SCPW两个参数的差别应按具体攻击强度查看，不能因平均BER略低就忽略其差异大小。\n\n',
      '## 5. 本轮实际返回的候选\n\n',md(choices.rename(columns={'dataset':'数据集','block':'输入','requirement':'要求','selected_methods':'候选','candidates':'候选数'})),
      '\n要求解释：task_priority优先避免预测退化；science_priority在时间／空间差分两个指标上取非支配候选；empty_side_information要求无非空辅助文件；protected_X0_exact要求表示后的字段不再变化；protected_raw_exact要求原始字段精确保持。\n\n',
      '## 6. P2：怎样用于其他数据\n\n',
      '[可复用选择流程](RP1_Watermark_Selection_Workflow.md)规定数据登记、恢复条件、字段约束、用途评分、参数比较及结果输出；[请求示例](../configs/rp1/selection_rules_v2/era5_no_side_request.json)和[可执行筛选程序](../scripts/rp1/select_watermark_configurations_v1.py)可直接读取同格式结果。\n\n',
      '扩展的是评价与筛选流程。新数据仍需定义用途、实现必要的数据读取／任务计算适配，并验证消息恢复；不会直接继承ERA5排名或Forest攻击BER。原始字段保持和表示后字段保持已分别成为显式请求条件。\n\n',
      '## 7. 交付与检查\n\n',
      '- [逐成品结果](../reports/rp1_selection_rules_v2/repeat_results.csv)与[配置汇总](../reports/rp1_selection_rules_v2/configuration_results.csv)\n',
      '- [每年、每策略的额外损失](../reports/rp1_selection_rules_v2/era5_rule_checks.csv)\n',
      '- [PDEBench／HIGGS同参数历史辅证](../reports/rp1_selection_rules_v2/supporting_existing_independent.csv)：仅保留HGW／NSHGW，不混入旧参数QIM/Sion\n',
      '- [执行程序](../scripts/rp1/selection_rules_v2.py) · [分析程序](../scripts/rp1/report_selection_rules_v2.py) · [来源校验](../reports/rp1_selection_rules_v2/sources.json)\n',
      '- [重新加载成品的核验结果](../reports/rp1_selection_rules_v2/verification.json)\n']
    (DOC/'RP1_Method_Parameter_Selection_Rules_Validation.md').write_text(''.join(text))

if __name__=='__main__':main()
