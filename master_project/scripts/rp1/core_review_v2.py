"""Summarize existing frozen outputs; no embedding, attack, or model execution."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_core_review_v2'
DOC = ROOT / 'docs'

def read(p):
    return json.loads((ROOT / p).read_text())

def csv(p):
    return pd.read_csv(ROOT / p)

def fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    if isinstance(v, (float, np.floating)):
        return f'{v:.6g}'
    return str(v).replace('|', '/').replace('\n', ' ')

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(fmt(x) for x in row)+' |' for row in rows])

def save(name, data):
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    df.to_csv(OUT/name, index=False, encoding='utf-8-sig')
    return df

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = csv('reports/rp1_core_conclusions_v1/baseline_display_names.csv').set_index('method_id').display_name.to_dict()
    matrix = csv('reports/rp1_all_dataset_recovery_v1/full_matrix.csv')
    selected = {(r['dataset'], r['method']): r for r in read('configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']}
    audit = csv('reports/rp1_minimum_budget_v1/parameter_audit.csv').set_index(['dataset','method'])
    candidates = csv('reports/rp1_minimum_budget_v1/candidate_results.csv')
    cfg_compare = csv('reports/rp1_minimum_budget_v1/configuration_comparison.csv').set_index(['dataset','method'])
    utilities = csv('reports/rp1_utility_framework_v1/configuration_metrics.csv')
    params, cells = {}, []
    for r in matrix.to_dict('records'):
        key = r['dataset'], r['method']
        row = dict(dataset=key[0], dataset_name=r['dataset_name'], method=key[1], display_name=names[key[1]])
        if key not in selected:
            row.update(status='input_incompatible', cell='I', reason=r['reason'], source=r['evidence'])
        else:
            s = selected[key]
            p = f'results/rp1_recovery_evaluation_v1/uses/{key[0]}/{key[1]}/record.json'
            rec = read(p)
            cc = cfg_compare.loc[key]
            assert cc.selected_BER_max == 0 and len(rec['checks']) == 3
            unique = {json.dumps(x, ensure_ascii=False, sort_keys=True) for x in rec['parameters']}
            pars = [json.loads(x) for x in sorted(unique)]
            params['/'.join(key)] = dict(parameters=pars, export_policy=rec['export_policy'],
                                       input_shape=rec['input_shape'], input_sha256=rec['input_sha256'],
                                       message_bits=rec['message_bits'], source=p)
            c = candidates[(candidates.dataset==key[0]) & (candidates.method==key[1])]
            ok = c[(c.BER_max==0) & (c.checked_credentials==3) & c.passed_all_fixed_credentials]
            vals = sorted(set(ok.value.tolist() + ([s['baseline_value']] if s['parameter'] else [])))
            tested = json.dumps(vals, ensure_ascii=False) if s['parameter'] else 'fixed'
            cell = f"{s['parameter']}∈{tested}" if s['parameter'] else 'F'
            row.update(status='saved_BER_zero', cell=cell, parameter=s['parameter'],
                       selected_value=s['selected_value'], tested_success_values=tested,
                       message_bits=rec['message_bits'], input_shape=json.dumps(rec['input_shape']),
                       BER_max=0, NRMSE=cc.selected_NRMSE_mean,
                       modified_fraction=cc.selected_modified_fraction_mean,
                       export_policy=rec['export_policy'], input_sha256=rec['input_sha256'],
                       audit_status=audit.loc[key,'status'],
                       failed_test_values=json.dumps(c[c.BER_max>0].value.tolist()),
                       fixed_parameters_json=json.dumps(pars, ensure_ascii=False), source=p)
        cells.append(row)
    datasets = matrix[['dataset','dataset_name']].drop_duplicates().sort_values('dataset')
    for n in names:
        if n not in set(matrix.method):
            for d in datasets.to_dict('records'):
                cells.append(dict(**d,method=n,display_name=names[n],status='BER_not_applicable',cell='NA',
                                  reason='当前功能为存在性检测或零水印核验，不以消息BER定义兼容；本表未重新评价其原生指标'))
    coverage = save('all_methods_configuration_coverage.csv', cells)
    assert len(coverage)==880 and (coverage.status=='saved_BER_zero').sum()==529
    (OUT/'successful_parameters.json').write_text(json.dumps(params,ensure_ascii=False,indent=2)+'\n')
    wide = coverage.pivot(index='method',columns='dataset',values='cell').reindex(names)
    save('configuration_matrix.csv',wide.reset_index())
    blocks = ['# 全方法、全数据集：BER=0的已验证配置\n\n更新：2026-11-03。复用当前冻结结果，无新增搜索。',
              '**表中列的是离散成功点，不是连续保证区间。** 29项消息／指纹方法×22个数据集：529项成功、109项输入不兼容。其余11项（5项存在性检测、6项零水印）用NA标明BER不适用，不能记作失败。',
              'F＝一个已验证固定配置，并非任意参数均成功；I＝当前输入不满足机制要求；NA＝BER不适用。成功值是在相同输入、消息、其余参数、保存规则和既有凭据下核验。新数据仍需单独验证。',
              '[全部880项CSV](../reports/rp1_core_review_v2/all_methods_configuration_coverage.csv)保存消息位数、输入形状、扰动、完整参数和来源；[529项完整参数JSON](../reports/rp1_core_review_v2/successful_parameters.json)。']
    for i in range(0,len(datasets),6):
        ds=datasets.dataset.tolist()[i:i+6]
        blocks += ['## 数据集 '+ '、'.join(ds),table(['ID','数据集'],datasets[datasets.dataset.isin(ds)].values.tolist()),
                   table(['方法']+ds,[[names[n]]+[wide.loc[n,d] for d in ds] for n in names])]
    blocks += ['## 按数据集列出成功配置与实际扰动',
               'NRMSE和修改比例沿用成功配置登记的输入范围；不同范围不能直接排序。参数列只简写被搜索的参数，其余固定参数见上述JSON。']
    for d,dname in datasets.values:
        g=coverage[(coverage.dataset==d)&(coverage.status=='saved_BER_zero')]
        blocks += [f'### {d} {dname}',table(['方法','输入形状','消息位数','已测成功值','选中值','NRMSE','修改比例'],
            [[r.display_name,r.input_shape,int(r.message_bits),r.cell,r.selected_value,r.NRMSE,r.modified_fraction] for r in g.itertuples()])]
    (DOC/'RP1_Compatibility_Configuration_Table.md').write_text('\n\n'.join(blocks)+'\n')

    cost=csv('reports/rp1_recovery_evaluation_v1/cost_comparison.csv')
    scale=cost[cost.scale_rows.notna()].copy()
    ranking=[]
    for size,g in scale.groupby('scale_rows'):
        assert g.input_sha256.nunique()==1 and g.message_bits.nunique()==1
        for operation in ['embed','extract']:
            col=operation+'_seconds_median'
            for rank,r in enumerate(g[g.ber_max==0].sort_values(col).itertuples(),1):
                ranking.append(dict(rows=int(size),operation=operation,rank=rank,method=r.method,
                                    seconds=getattr(r,col),minimum=getattr(r,operation+'_seconds_min'),
                                    maximum=getattr(r,operation+'_seconds_max')))
    ranks=save('scale_rankings.csv',ranking)
    growth=[]
    for n,g in scale.groupby('method'):
        g=g.set_index('scale_rows')
        for op in ['embed','extract']:
            t0=g.loc[512,op+'_seconds_median'];t1=g.loc[8192,op+'_seconds_median']
            growth.append(dict(method=n,operation=op,input_multiplier=16,time_multiplier=t1/t0,
                               seconds_per_row_512=t0/512,seconds_per_row_8192=t1/8192,
                               success_all_scales=bool((g.ber_max==0).all())))
    save('scale_growth.csv',growth)

    # Supplementary accuracy is read from the same current artifacts, never older configurations.
    acc=[]
    for r in utilities.itertuples():
        rec=read(r.source)
        for ck in rec['checks']:
            t=ck['task']['watermark'];a=t.get('reference_metrics',{});b=t.get('marked_metrics',{})
            if 'accuracy' in a and 'accuracy' in b:
                acc.append(dict(dataset=r.dataset,method=r.method,repeat=ck['repeat'],
                                reference_accuracy=a['accuracy'],marked_accuracy=b['accuracy'],
                                accuracy_drop_pp=100*(a['accuracy']-b['accuracy']),
                                macro_f1_drop_pp=t['primary'],source=r.source))
    accuracy=save('accuracy_existing_results.csv',acc)
    summaries=[]
    for (d,dname,metric),g in utilities.groupby(['dataset','dataset_name','primary_metric']):
        summaries.append(dict(dataset=d,dataset_name=dname,metric=metric,configurations=len(g),
            minimum=g.task_change.min(),median=g.task_change.median(),maximum=g.task_change.max(),
            largest_change_method=g.loc[g.task_change.idxmax(),'method'],restricted_groups=g.restricted_group_id.nunique()))
    tasks=save('all_task_summary.csv',summaries)
    # Rank only shared-condition subgroups. Signed improvement is retained separately, not rewarded as watermark superiority.
    utilities['task_preservation_loss']=utilities.task_change.clip(lower=0)
    utilities['group_size']=utilities.groupby('restricted_group_id').method.transform('size')
    utilities['within_group_loss_rank']=utilities.groupby('restricted_group_id').task_preservation_loss.rank(method='min')
    utilities.loc[utilities.group_size<2,'within_group_loss_rank']=np.nan
    utilities['within_group_science_rank']=utilities.groupby('restricted_group_id').science_change.rank(method='min')
    utilities.loc[utilities.group_size<2,'within_group_science_rank']=np.nan
    save('all_task_conditional_comparisons.csv',utilities)
    sciences=[]
    for (d,metric,unit),g in utilities.dropna(subset=['science_metric']).groupby(['dataset','science_metric','science_unit']):
        sciences.append(dict(dataset=d,metric=metric,unit=unit,configurations=len(g),minimum=g.science_change.min(),
                             median=g.science_change.median(),maximum=g.science_change.max()))
    for d,metric,unit in [('D04','MHW事件成员改变','%'),('D25','坡度变化RMSE','度')]:
        g=utilities[utilities.dataset==d]
        sciences.append(dict(dataset=d,metric=metric,unit=unit,configurations=len(g),minimum=g.task_change.min(),
                             median=g.task_change.median(),maximum=g.task_change.max()))
    sciences=save('scientific_summary.csv',pd.DataFrame(sciences).sort_values('dataset'))

    robust=csv('reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
    pairs=[]
    for r in robust[robust.configuration=='upper'].itertuples():
        s=robust[(robust.method==r.method)&(robust.configuration=='selected')&(robust.attack==r.attack)&(robust.level==r.level)]
        assert len(s)==1
        s=s.iloc[0];c=cfg_compare.loc[('D24',r.method)]
        assert s.input_rows==r.input_rows and s.message_bits==r.message_bits
        pairs.append(dict(method=r.method,rows=r.input_rows,message_bits=r.message_bits,attack=r.attack,level=r.level,
            parameter=c.parameter,low_value=c.selected_value,high_value=c.baseline_value,
            low_NRMSE=c.selected_NRMSE_mean,high_NRMSE=c.baseline_NRMSE_mean,
            low_BER=s.BER_mean,high_BER=r.BER_mean,BER_change_high_minus_low=r.BER_mean-s.BER_mean,
            low_failure_fraction=s.decoder_failure_fraction,high_failure_fraction=r.decoder_failure_fraction))
    attacks=save('parameter_attack_pairs.csv',pairs)
    details=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/robustness_details.csv',low_memory=False)
    details=details[(details.method=='Shehab') & (details.level==50) & details.attack.isin(['delete','update','zero'])]
    keys=['method','input_rows','input_sha256','message_bits','repeat','attack','level','attack_seed']
    paired=details[details.configuration=='selected'].merge(details[details.configuration=='upper'],
            on=keys,validate='one_to_one',suffixes=('_low','_high'))
    assert len(paired)==270 and paired.ber_low.notna().all() and paired.ber_high.notna().all()
    paired['BER_high_minus_low']=paired.ber_high-paired.ber_low
    save('shehab_paired_attack_check.csv',paired[keys+['ber_low','ber_high','BER_high_minus_low','erased_bits_low','erased_bits_high']])
    text=['# 三个主实验：问题核查与补充比较\n\n2026-11-03。仅汇总已有结果；没有新嵌入、训练或攻击。',
          '## 1. 兼容性与成本',
          '完整配置见[BER=0配置表](RP1_Compatibility_Configuration_Table.md)。以BER=0作为消息恢复兼容条件，不等于字段约束、用途或鲁棒性合格。有限成功点不能证明连续区间，不能对其余11项功能强行定义消息BER。',
          '### 不同规模的Top3（秒）',
          '仅当前6种可变规模实现；Forest、64位消息、同规模同输入。排除BER非零条件。按计时中位数列顺序，波动范围重叠时不称稳定领先。']
    rr=[]
    for (size,op),g in ranks.groupby(['rows','operation']):
        rr.append([size,'嵌入' if op=='embed' else '提取']+[f'{names[r.method]}：{r.seconds:.6g}' for r in g.head(3).itertuples()])
    text += [table(['记录数','操作','第1','第2','第3'],rr),
             'QIM在本组全部规模提取最快，仍是有用的选择信息；不能为了排名变化挑选方法。2048条DCT和ATBaM嵌入中位数接近，需保留计时范围，不能夸大名次。只有6种方法测了三档规模，不能宣称全方法Top3。',
             '线性增长本身不是主要发现，但每条记录成本、吞吐率、嵌入与提取差异仍有实际价值。三档小规模不足以确认渐近复杂度；固定消息量也可能造成近常数的局部工作，不能称某算法具有次线性复杂度。',
             '## 2. 实验二全部主任务',
             '下表是22个数据集、529个配置的覆盖与分布，不是跨不同输入配置的公平排名。变化为水印相对同表示无水印对照；F1单位百分点、回归RMSE相对增加单位%、事件改变单位%、坡度RMSE单位度。负值表示性能改善，不据此宣称水印使模型更好。',
             table(['ID','数据集','指标','配置数','最小','中位数','最大'],tasks[['dataset','dataset_name','metric','configurations','minimum','median','maximum']].values.tolist()),
             '[全部配置及组内比较](../reports/rp1_core_review_v2/all_task_conditional_comparisons.csv)保留消息、输入、修改比例、辅助信息和比较组；仅共同条件子组排名，性能改善与未下降在保持排名中并列。排名是数值顺序，不代表显著差异；不能仅凭极小差值宣布方法优势。',
             '### 科学计算与信号指标',
             '以下是12个数据集的代表列，非所有科学指标。完整科学指标和补充任务仍见原始结果表；不能把统计字段数量当作新增用途数量。',
             table(['ID','指标','单位','配置数','最小','中位数','最大'],sciences[['dataset','metric','unit','configurations','minimum','median','maximum']].values.tolist()),
             '[完整科学计算结果](../reports/rp1_recovery_evaluation_v1/scientific_metrics.csv)；[异常检测、补充模型、峰检测与重新聚类](../reports/rp1_recovery_evaluation_v1/supplementary_models_peaks_clusters.csv)。这些结果此前存在，但上一版经验结论文档没有完成全范围的分析。',
             '### RNA-Seq：分类和集合保持是两项用途',
             'Macro-F1是当前分类主指标，Accuracy补充整体正确比例；Top20集合损失是表达集合保持用途的主指标，不是天然低一级的辅助指标。',
             '对同一条记录，从当前评测的基因字段中分别选水印前、后的表达值最高20个基因集合T与T′。集合损失=100×(1−|T∩T′|/20)，然后对120条记录及已有成品取均值。替换1个成员，该记录损失5%；集合内部排序改变但成员不变时，损失为0。完整排序使用已有Spearman指标补充。']
    aa=accuracy[accuracy.dataset=='D21'].groupby('method').agg(accuracy_before=('reference_accuracy','mean'),accuracy_after=('marked_accuracy','mean'),accuracy_drop_pp=('accuracy_drop_pp','mean')).reset_index()
    eg=utilities[(utilities.dataset=='D21')&utilities.method.isin(['Li2005-adapted','Zhang2011-numeric-adapted','Sion'])].merge(aa,on='method')
    text += [table(['方法','Macro-F1下降/百分点','原Accuracy/%','水印后Accuracy/%','Top20损失/%'],
                   [[names[r.method],r.task_change,r.accuracy_before*100,r.accuracy_after*100,r.science_change] for r in eg.itertuples()]),
             'Accuracy确已评价，此例三项方法均为99.1667%，与Macro-F1一样没有区分它们。因此增加Accuracy不会消除科学计算评价的必要性。',
             '### 训练用途：移出主要经验发现',
             'E2-B把固定模型用途和重新训练用途并排展示，二者使用的拟合模型与评分输入不同，不能当作只改变训练数据的单因素对照。现有小样本训练差异小且范围重叠，只能报告有限变化，不能推出稳定方法排名。保留补充结果，暂不为追求显著差异重训。',
             '如后续确需训练用途，使用同一固定训练/测试划分、模型和超参数、配对随机种子，比较原训练数据与水印训练数据训练出的模型，在同一干净测试集评分。与固定模型输入影响分表报告，优先复用符合条件的成品。',
             '## 3. 更新场景与参数—攻击关系',
             'E3-A改为“按记录更新条件比较方法”。现有更新是一次性按比例替换记录数值并保留公开ID与标签，不是随时间反复更新；因此不能直接宣称适用于持续、频繁更新数据库。不同方法仍按消息、输入规模和接收端信息分组。',
             '参数实验已经有Sion、Shehab、SCPW的低/高两个成功参数。Sion和Shehab覆盖删除、更新、替换、置零、组合攻击；SCPW覆盖更新、替换、置零，删除与组合攻击因接口不支持不能记为BER=0。',
             table(['方法','攻击','低参数','高参数','低参数BER','高参数BER','高−低'],
                   [[names[r.method],r.attack,r.low_value,r.high_value,r.low_BER,r.high_BER,r.BER_change_high_minus_low] for r in attacks[(attacks.level==50)&attacks.attack.isin(['delete','update','zero'])].itertuples()]),
             'Shehab的输入NRMSE从0.074013升至0.138696；同一参数提高后，删除与更新BER下降，置零BER反而上升。这是已测反例，足以否定“更大扰动总是更鲁棒”的绝对命题；尚未解释算法内部原因，也不证明所有参数点均如此。',
             '逐条按输入哈希、消息位数、凭据编号及攻击种子配对后，50%更新的BER差（高−低）范围为−0.296875至−0.03125，置零为0.046875至0.296875；方向反转不只是汇总均值造成的。见[配对记录](../reports/rp1_core_review_v2/shehab_paired_attack_check.csv)。这些重复仍不是独立数据集。',
             '### 新实验应怎样定义',
             '“水印成本”先分开：①数值扰动（NRMSE/最大误差）；②修改比例或冗余；③计算时间；④辅助信息大小。调高一个扰动参数不等于同时增加其他三项，不能混为单一横坐标。',
             '先复用已有三方法、两参数、五强度的配对数据，分别画删除/更新/置零图，保留失败和未支持项。横轴为原生参数或实测扰动，纵轴为BER；单独展示任务变化与实际修改比例。现有两点只能作配对比较，不连成已验证的单调曲线。',
             '若需解释Shehab置零反转，先读取已有逐次解码记录，区分错误位与未恢复位，检查置零字段与分组/判决统计的关系；原因未确定前不写机制结论。只有需要检验趋势时，才追加同一方法一个中间参数；固定输入、64位消息、密钥、导出、攻击掩码和评分范围，无攻击BER必须为0。此项为待执行设计，不是已完成实验。',
             '## 4. 调整后的优先级',
             '1. 先使用完整成功配置表、成本分组Top3和全部用途结果，替代少量案例代表全局。',
             '2. 实验二按分类、回归/预测、科学计算、异常检测、聚类分别提炼支持范围和反例；不能只展示RNA-Seq，也不将不同单位硬平均。',
             '3. 实验三优先分析已有“参数提高后，对不同攻击方向相反”的证据；E3-B旧常识性表述不再作为主要发现。',
             '4. 成本结果无论是否线性、是否同一方法领先都如实保留；不为制造排名反转新增规模。训练用途暂列补充。',
             '[参数攻击全表](../reports/rp1_core_review_v2/parameter_attack_pairs.csv) · [成本全排名及计时范围](../reports/rp1_core_review_v2/scale_rankings.csv) · [分类Accuracy已有结果](../reports/rp1_core_review_v2/accuracy_existing_results.csv)。']
    (DOC/'RP1_Three_Core_Review_v2.md').write_text('\n\n'.join(text)+'\n')
    summary=dict(analysis_only=True,new_experiments=0,matrix_cells=len(coverage),successful_configurations=len(params),
                 BER_not_applicable=int((coverage.status=='BER_not_applicable').sum()),
                 input_incompatible=int((coverage.status=='input_incompatible').sum()),
                 datasets=len(datasets),scale_methods=scale.method.nunique(),parameter_attack_pairs=len(attacks),
                 accuracy_rows=len(accuracy),scientific_datasets=len(sciences),task_configurations=len(utilities))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    source_paths=['configs/rp1/minimum_budget_v1/selected_configurations.json',
                  'reports/rp1_all_dataset_recovery_v1/full_matrix.csv',
                  'reports/rp1_minimum_budget_v1/candidate_results.csv',
                  'reports/rp1_minimum_budget_v1/configuration_comparison.csv',
                  'reports/rp1_recovery_evaluation_v1/cost_comparison.csv',
                  'reports/rp1_recovery_evaluation_v1/robustness_summary.csv',
                  'reports/rp1_recovery_evaluation_v1/robustness_details.csv',
                  'reports/rp1_utility_framework_v1/configuration_metrics.csv']
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in source_paths}
    (OUT/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':
    main()
