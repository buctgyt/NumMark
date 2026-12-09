"""Publish training-use evidence without replacing historical inference results."""
from pathlib import Path
from collections import defaultdict
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import training_use_v1 as r

def interval(xs):return [float(min(xs)),float(max(xs))]
def fmt(xs,scale=1):return '['+', '.join(f'{v*scale:.6g}' for v in xs)+']'

def main():
    v=r.read(r.OUT/'verification.json');assert v['passed'];r.check_inputs()
    for p,h in v['output_sha256'].items():assert r.sha(ROOT/p)==h,p
    details=r.read(r.OUT/'details.json');cfg=r.config();receipt=r.read(r.OUT/'input_receipt.json')
    grouped=defaultdict(list);repeats=[];embedding_rows=[];classrows=[];basinrows=[];seedrows=[]
    for rec in details:
        d,m=rec['dataset'],rec['method'];grouped[(d,m)].append(rec);e=rec['embedding']
        embedding_rows.append(dict(dataset=d,method=m,watermark_repeat=rec['watermark_repeat'],detection_pass=e['detection']['detection_checks_pass'],
            full_message_recovered=e['positive']['payload_match'],unmarked_accepted=e['detection']['unmarked_correct_key_accepted'],
            wrong_key_false_families=e['detection']['false_families'],wrong_key_families=e['detection']['families'],
            conditional_false_rate_upper=e['detection']['conditional_rate_upper'],threshold=e['detection']['threshold'],
            information_bits=e['information_bits'],side_bytes=e['side_bytes'],original_required=e['method_capability']['original_access'],
            support_training_records=e['support_training_records'],support_scalar_cells=e['support_scalar_cells'],
            changed_training_records=e['changed_training_records'],changed_training_fraction=e['changed_training_records']/e['support_training_records'],
            changed_scalar_cells=e['changed_scalar_cells'],watermark_nrmse=e['watermark_nrmse'],max_tick_change=e['max_tick_change'],
            field_pass=all(e['constraints'][k] for k in ('finite','field_bounds','integers','protected_fields_unchanged','labels_unchanged')),
            budget_pass=e['constraints']['budget'],new_tmin_above_tmax=e['domain_constraints'].get('new_tmin_above_tmax'),
            embed_save_seconds=e['embed_save_seconds'],detection_seconds=e['detection_seconds'],record=rec['embedding_record']))
        for item in rec['models']:
            seed=item['model_seed'];model=r.read(ROOT/item['model_record']);wm=item['changes']['watermark'];primary=cfg['primary_metrics'][d]
            row=dict(dataset=d,method=m,watermark_repeat=rec['watermark_repeat'],model_seed=seed,detection_pass=e['detection']['detection_checks_pass'],
                test_records=item['metrics']['raw']['n'],primary_metric=primary,raw_primary=item['metrics']['raw'][primary],
                represented_primary=item['metrics']['represented'][primary],watermarked_primary=item['metrics']['watermarked'][primary],
                representation_degradation=item['changes']['representation']['primary_degradation'],watermark_degradation=wm['primary_degradation'],
                total_degradation=item['changes']['total']['primary_degradation'],output_rmse=wm['output_rmse'],output_abs_quantiles=wm['output_abs_quantiles'],
                label_changes=wm.get('label_changes'),harmed_correct_predictions=wm.get('harmed_correct_predictions'),repaired_wrong_predictions=wm.get('repaired_wrong_predictions'),
                fit_reused=model['fit_reused'],fit_seconds=model['fit_seconds'],prediction_seconds=model['prediction_seconds'],model_size_bytes=model['model_size_bytes'],
                model_record=item['model_record'])
            repeats.append(row)
            if d=='D19':
                for basin,ms in item['metrics']['raw']['per_basin'].items():
                    rr=item['metrics']['represented']['per_basin'][basin];ww=item['metrics']['watermarked']['per_basin'][basin]
                    basinrows.append(dict(dataset=d,method=m,watermark_repeat=rec['watermark_repeat'],basin=basin,test_records=ms['n'],
                        raw_rmse=ms['rmse_mm_day'],represented_rmse=rr['rmse_mm_day'],watermarked_rmse=ww['rmse_mm_day'],
                        rmse_increase=ww['rmse_mm_day']-rr['rmse_mm_day'],raw_nse=ms['nse'],represented_nse=rr['nse'],watermarked_nse=ww['nse']))
            else:
                for i,cl in enumerate(item['metrics']['raw']['classes']):
                    ms=item['metrics'];classrows.append(dict(dataset=d,method=m,watermark_repeat=rec['watermark_repeat'],model_seed=seed,
                        class_id=cl,test_records=ms['raw']['class_counts'][i],raw_recall=ms['raw']['recall'][i],represented_recall=ms['represented']['recall'][i],
                        watermarked_recall=ms['watermarked']['recall'][i],recall_degradation=ms['represented']['recall'][i]-ms['watermarked']['recall'][i],
                        raw_f1=ms['raw']['class_f1'][i],represented_f1=ms['represented']['class_f1'][i],watermarked_f1=ms['watermarked']['class_f1'][i]))
    rows=[]
    for (d,m),records in sorted(grouped.items()):
        rr=[x for x in repeats if (x['dataset'],x['method'])==(d,m)];ee=[x for x in embedding_rows if (x['dataset'],x['method'])==(d,m)]
        for seed in r.model_seeds(d):
            ss=[x for x in rr if x['model_seed']==seed]
            seedrows.append(dict(dataset=d,method=m,model_seed=seed,watermark_repeats=len(ss),primary_degradation_range=interval([x['watermark_degradation'] for x in ss]),
                mean_primary_degradation=float(np.mean([x['watermark_degradation'] for x in ss])),interpretation='Paired within training seed; three watermark credentials, not independent datasets.'))
        rows.append(dict(dataset=d,dataset_name=r.u.NAMES[d],method=m,training_rows=receipt['datasets'][d]['split_rows']['0'],
            comparison_group=f'T/{d}/all-training/64bits/no-original/10ticks-1pctSD/historical-threshold/59-null-families',
            clean_test_rows=receipt['datasets'][d]['split_rows']['3'],watermark_repeats=3,model_seeds=r.model_seeds(d),paired_model_results=len(rr),
            detection_pass=sum(x['detection_pass'] for x in ee),full_message_recovered=sum(x['full_message_recovered'] for x in ee),
            field_pass=sum(x['field_pass'] for x in ee),budget_pass=sum(x['budget_pass'] for x in ee),
            information_bits=64,side_bytes_range=interval([x['side_bytes'] for x in ee]),original_required=False,
            changed_training_fraction_range=interval([x['changed_training_fraction'] for x in ee]),watermark_nrmse_range=interval([x['watermark_nrmse'] for x in ee]),
            primary_metric=cfg['primary_metrics'][d],raw_primary_range=interval([x['raw_primary'] for x in rr]),represented_primary_range=interval([x['represented_primary'] for x in rr]),
            watermarked_primary_range=interval([x['watermarked_primary'] for x in rr]),representation_degradation_range=interval([x['representation_degradation'] for x in rr]),
            watermark_degradation_range=interval([x['watermark_degradation'] for x in rr]),total_degradation_range=interval([x['total_degradation'] for x in rr]),
            watermark_primary_no_degradation=sum(x['watermark_degradation']<=1e-12 for x in rr),
            label_change_range=interval([x['label_changes'] for x in rr]) if d!='D19' else None,
            output_change_rmse_range=interval([x['output_rmse'] for x in rr]),
            new_tmin_above_tmax_range=interval([x['new_tmin_above_tmax'] for x in ee]) if d=='D19' else None,
            historical_fixed_inference_detection_pass=sum(receipt['historical'][d+'/'+m]['old_detection_pass']),
            boundary='One reused clean test split; classification3training seeds x3watermark credentials, deterministic Ridge3credentials. No universal usability or same-model I-vs-T effect claim.'))
    baselines=r.read(r.OUT/'baseline_check.json')['rows'];baseline_rows=[]
    for b in baselines:
        d=b['dataset'];s=b['model_seed'];primary=cfg['primary_metrics'][d]
        rep=r.read(r.OUT/'controls'/d/f's{s}'/'represented/record.json')
        rawp=np.load(ROOT/b['raw']['prediction'],allow_pickle=False)['test'];repp=np.load(ROOT/rep['prediction'],allow_pickle=False)['test']
        change=r.compare(d,r.indices(d,3),rawp,repp)
        baseline_rows.append(dict(dataset=d,model_seed=s,training_rows=b['raw']['training_rows'],clean_test_rows=b['raw']['test']['n'],
            raw_development_primary=b['raw']['development'][primary],reference_development_primary=b['reference']['development'][primary],
            development_better_than_simple=b['development_better_than_simple'],raw_test_primary=b['raw']['test'][primary],
            represented_test_primary=rep['test'][primary],reference_test_primary=b['reference']['test'][primary],primary_metric=primary,
            representation_degradation=change['primary_degradation'],reference=b['reference_name'],
            raw_zero_recall_classes=b['raw']['test'].get('zero_recall_classes'),raw_per_basin=b['raw']['test'].get('per_basin'),
            raw_test_auroc=b['raw']['test'].get('auroc')))
    for filename,table in [('method_comparison.csv',rows),('paired_training_results.csv',repeats),('embedding_detection.csv',embedding_rows),
                            ('baseline_validation.csv',baseline_rows),('class_results.csv',classrows),('basin_results.csv',basinrows),('seed_stratified_results.csv',seedrows)]:
        r.u.csvwrite(r.REPORT/filename,table)
    olddetails=r.read(ROOT/cfg['historical_details']);cross=[]
    for row in rows:
        old=[x for x in olddetails if (x['dataset'],x['method'])==(row['dataset'],row['method'])]
        cross.append(dict(dataset=row['dataset'],method=row['method'],historical_inference_detection_pass=sum(x['detection_pass'] for x in old),
             historical_inference_primary_metric=old[0]['scopes']['full']['primary_metric'],
             historical_inference_model='fixed clean-trained Ridge' if row['dataset']=='D19' else 'fixed clean-trained logistic classifier',
             training_model='refitted Ridge' if row['dataset']=='D19' else 'refitted ExtraTrees classifier',
             historical_inference_full_primary_degradation=[x['scopes']['full']['watermark_primary_degradation'] for x in old],
             training_detection_pass=row['detection_pass'],training_primary_metric=row['primary_metric'],training_degradation_range=row['watermark_degradation_range'],
             inference_source_records=[x['record'] for x in old],training_report='reports/rp1_training_use_v1/report.md',
             comparison='Distinct usage protocols. Classification models differ, support/context/payloads and null protocol differ; no direct I-minus-T causal effect or pooled ranking.'))
    r.u.csvwrite(r.REPORT/'inference_training_use_comparison.csv',cross)
    source=ROOT/cfg['existing_main_table'];before=r.u.csvread(source);lookup={(x['dataset'],x['method']):x for x in rows};merged=[]
    for old in before:
        row=old.copy();item=lookup.get((old['dataset'],old['method']));row['training_use_status']='evaluated_including_failures' if item else 'not_in_this_batch'
        if item:
            for key in ('training_rows','clean_test_rows','watermark_repeats','model_seeds','paired_model_results','detection_pass','full_message_recovered',
                        'field_pass','budget_pass','watermark_degradation_range','representation_degradation_range','changed_training_fraction_range','side_bytes_range'):
                row['training_use_'+key]=item[key]
            row['training_use_report']='reports/rp1_training_use_v1/report.md'
            row['training_use_protocol']='configs/rp1/training_use_v1/protocol.json'
            row['training_use_comparison_group']=item['comparison_group']
        merged.append(row)
    mainpath=r.REPORT/'use_impact_main_table_with_training.csv';r.u.csvwrite(mainpath,merged);after=r.u.csvread(mainpath)
    assert len(after)==len(before)==651 and all(all(a[k]==b[k] for k in b) for a,b in zip(after,before))
    assert sum(x['training_use_status']=='evaluated_including_failures' for x in after)==12
    summary=dict(completed=r.stamp(),datasets=3,method_dataset_configurations=12,new_training_watermark_artifacts=36,
        paired_task_comparisons=84,classification_training_seeds=3,watermark_credentials=3,deterministic_regression_training_seeds=1,
        model_records=v['counts']['model_records'],new_task_fits=v['counts']['new_task_fits'],model_aliases=v['counts']['model_aliases'],verification_refits=3,
        threshold_recalibrations=0,wrong_key_families_per_artifact=59,main_wrong_key_detector_calls=36*59*2,
        all3_detection_pass_configurations=sum(x['detection_pass']==3 for x in rows),detection_pass_artifacts=sum(x['detection_pass'] for x in embedding_rows),
        positive_rejected_artifacts=sum(not x['embedding']['detection']['positive_accepted'] for x in details),
        unmarked_accepted_artifacts=sum(x['unmarked_accepted'] for x in embedding_rows),
        artifacts_with_wrong_key_false_families=sum(x['wrong_key_false_families']>0 for x in embedding_rows),
        full_message_recovered=sum(x['full_message_recovered'] for x in embedding_rows),field_pass_artifacts=sum(x['field_pass'] for x in embedding_rows),
        budget_pass_artifacts=sum(x['budget_pass'] for x in embedding_rows),new_robustness_runs=0,new_zero_watermark_runs=0,
        dataset_sources_unchanged=21,existing_evaluated_combinations_unchanged=422,source_main_table=r.rel(source),source_main_table_sha256=r.sha(source),
        current_main_table=r.rel(mainpath),historical_main_cells_preserved=True)
    r.write(r.OUT/'summary.json',summary)
    lines=['# 水印训练数据 → 模型训练 → 干净测试集评价', '',
       f"**已完成3个数据集、4项代表方法、12个配置、36份水印训练数据和84组配对模型评价。实际新增{summary['new_task_fits']}次任务训练，{summary['model_aliases']}条记录复用完全相同训练输入的模型；另进行3次指定配置复训核验。**", '',
       '| 数据集 | 训练记录 | 开发记录 | 干净测试记录 | 任务模型 |', '|---|---:|---:|---:|---|']
    for d in cfg['datasets']:
        n=receipt['datasets'][d]['split_rows'];lines.append(f"| {r.u.NAMES[d]} | {n['0']:,} | {n['1']:,} | {n['3']:,} | {'Ridge alpha=10，确定性' if d=='D19' else 'ExtraTrees，96棵树，3个训练种子'} |")
    lines += ['', 'CoverType与HIGGS完整保留既有分组划分，完全相同原始特征组不跨训练/开发/校准/测试。CAMELS按既有时间区间划分，每个32日输入和下一日目标均与其他窗口不重叠。测试输入与目标保持原始干净数据；校准split=2未用于训练或模型选择。**这些测试数据过去已用于固定模型实验，本轮属于训练用途的新增证据，不是全新盲测。**', '',
       '## 训练对照与比较条件', '',
       '1. 原始训练数据→训练模型→干净测试；表示后未嵌入训练数据→同设置训练→同一干净测试；水印训练数据→同设置训练→同一干净测试。分类无需拟合标准化器；CAMELS每个分支分别在自己的训练输入上拟合特征均值和尺度。标签、分类受保护字段、流域与时间身份不修改。',
       '2. 模型家族和参数在任何新训练前固定。分类用3训练种子×3水印凭据的完整交叉设计；每个水印分支与同训练种子的表示对照配对。确定性Ridge只对每份不同训练输入训练一次。CoverType原始与表示输入相同，复用对应模型。',
       '3. 四方法均64位消息，工程预算为min(10刻度,1%训练标准差对应整数刻度)，沿用历史表示与方法实现。全部训练输入均允许修改，实际修改受方法原生位置/组数上限影响；HGW最多16,384个标量位置，Sion最多512组，每组16值。实际修改比例和侧信息单列，不能仅凭相同预算认为实际扰动相等。',
       '   CoverType按原字段顺序的有效预算为[2,1,0,2,0,10,0,0,0,10]个整数刻度；其中5列因1%训练标准差不足一个原生整数刻度而保持不变。该限制没有为追求检测通过而放宽。',
       '4. 检测沿用历史校准阈值，不以本轮结果调阈值。每份成品59组错误密钥，每组分别检测未水印和水印数据；0/59的单项95%上界约4.95%，支持本轮5%条件目标，不表示总体误报率。此负例口径与历史199组、CoverType不同内容负例协议不完全相同。检测结果不等同于模型用途保持。',
       '5. 表中退化均为水印训练相对表示后未嵌入训练的配对变化，正数为下降、负数为改善；原始→表示与原始→水印另表保留。没有赋予任意变化量科学可用/不可用标签。', '',
       '## 原始任务基线', '', '| 数据集 | 模型种子 | 原始测试主指标 | 表示对照主指标 | 简单参考主指标 | 开发集优于参考 |', '|---|---:|---:|---:|---:|---|']
    for b in baseline_rows:lines.append(f"| {r.u.NAMES[b['dataset']]} | {b['model_seed']} | {b['raw_test_primary']:.6f} | {b['represented_test_primary']:.6f} | {b['reference_test_primary']:.6f} | {'是' if b['development_better_than_simple'] else '否'} |")
    lines += ['', '分类主指标为宏平均F1，参考为训练多数类；CAMELS主指标为RMSE（mm/day），参考为最后一天观测流量。CAMELS同时保留各流域NSE；整体RMSE优于参考不意味着所有流域或全部指标更好。分类没有声称达到领域最优，HIGGS也不构成粒子物理发现显著性评价。', '',
       '## 12配置联合主表', '',
       '区间是实际重复的最小/最大值，不是置信区间。分类退化以F1百分点计，CAMELS以RMSE增量mm/day计。检测分母是3份嵌入成品；任务分母是9个分类配对或3个确定性回归配对，不能混用。', '',
       '| 数据集 | 方法 | 检测/3 | 完整消息/3 | 任务配对数 | 水印训练主指标退化区间 | 实际改变训练记录比例 |', '|---|---|---:|---:|---:|---|---|']
    for x in rows:lines.append(f"| {r.u.NAMES[x['dataset']]} | {x['method']} | {x['detection_pass']}/3 | {x['full_message_recovered']}/3 | {x['paired_model_results']} | {fmt(x['watermark_degradation_range'],1 if x['dataset']=='D19' else 100)} | {fmt(x['changed_training_fraction_range'],100)}% |")
    lines += ['', f"字段检查通过{summary['field_pass_artifacts']}/36，预算检查通过{summary['budget_pass_artifacts']}/36；{summary['all3_detection_pass_configurations']}/12配置三份成品均通过本轮登记检测。CAMELS的温度关系新增违规在嵌入表中另列，不用字段合规替代关系合规。", '', '## 本批发现与解释边界', '']
    lines.append(f"检测阶段记录：{summary['positive_rejected_artifacts']}份正例未被接受；{summary['unmarked_accepted_artifacts']}份接受了正确密钥的未水印对照；{summary['artifacts_with_wrong_key_false_families']}份出现错误密钥误接受组。检测与消息恢复结果均来自实际训练成品，不能由任务分数保持代替。")
    lines.append('')
    for d in cfg['datasets']:
        subset=[x for x in rows if x['dataset']==d];passnames=[x['method'] for x in subset if x['detection_pass']==3]
        fail=[f"{x['method']} {x['detection_pass']}/3" for x in subset if x['detection_pass']<3]
        degradation=interval([v for x in subset for v in x['watermark_degradation_range']]);unit='mm/day' if d=='D19' else 'F1百分点'
        lines.append(f"- {r.u.NAMES[d]}：三份成品全部通过检测的方法为{', '.join(passnames) or '无'}；其余为{'、'.join(fail) or '无'}。水印训练任务退化总体观察范围{fmt(degradation,1 if d=='D19' else 100)} {unit}。各方法及种子详见主表和逐次表，检测失败的任务结果也全部保留。")
    lines += ['', '- 训练集中的修改可能通过模型影响所有测试记录，因此本批在整个干净测试集评分，不把训练修改位置映射成所谓局部测试子集。分类另列每类召回和标签翻转，CAMELS另列逐流域误差与NSE。',
       '- 三个训练种子和三个水印凭据是两种随机化因素；它们没有提供九份独立数据。按训练种子分别报告水印变化；不把观察到的训练波动当作领域容差。',
       '- 原始→表示的变化可能经模型训练传播，不能把所有总差异归因于水印。尤其要同时阅读baseline_validation.csv中的表示变化与本表的水印增量。',
       '- 历史固定推理与本轮训练用途并列。分类任务模型不同，嵌入范围、消息/上下文和部分检测条件也不同，不能把两列之差解释为纯粹的“训练比推理更敏感”。本轮因果对照限定于同数据、同模型设置、同种子的三组训练输入。',
       '- CAMELS仅支持既有流域的后续时期、当前稀疏不重叠窗口和当前回归流程；不推论未观测流域、完整洪水事件召回或业务水文预报。',
       '- CoverType为既有特征组划分，不代表独立新地区；HIGGS仍来自此前10万行低层数值特征子集，不代表完整1100万条数据或官方末50万条测试集。',
       '- 没有新增数据源、baseline或鲁棒性实验，项目仍为21数据源、422个已评价直接嵌入组合。本批为12个既有组合新增训练用途证据，旧科学独立输入及Shuttle/Gas模型证据全部保留。', '',
       '## 复核与交付', '',
       f"已核查全部输入哈希、四阶段划分隔离、12个历史阈值、36份成品约束；复算{v['counts']['paired_metric_checks']}组配对指标和{v['counts']['paired_change_checks']}组变化，重放{v['counts']['unique_prediction_replays']}份唯一开发/测试预测。对每数据集QIM/r0的首个训练种子单独复训，共3次，测试预测完全一致。全部正例与未水印检测重放，另固定抽查每份成品第0/29/58组错误密钥；所有59组负例的判定统计重新计算，没有声称所有负例检测再次执行。", '',
       '- [12配置主表](method_comparison.csv) · [84条配对训练结果](paired_training_results.csv) · [36份嵌入与检测](embedding_detection.csv)。',
       '- [原始与表示任务基线](baseline_validation.csv) · [按训练种子分组](seed_stratified_results.csv) · [分类别结果](class_results.csv) · [逐流域结果](basin_results.csv)。',
       '- [固定推理／训练用途对照](inference_training_use_comparison.csv) · [651行当前用途主表](use_impact_main_table_with_training.csv)。',
       '- [冻结协议](../../configs/rp1/training_use_v1/protocol.json) · [数据与实现来源](../../results/rp1_training_use_v1/input_receipt.json) · [复核](../../results/rp1_training_use_v1/verification.json) · [统计](../../results/rp1_training_use_v1/summary.json) · [交付检查](../../results/rp1_training_use_v1/delivery_check.json)。', '',
       '复算入口：项目.venv/bin/python，OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1；training_use_v1.py prepare→controls→run，再执行review_training_use_v1.py与publish_training_use_v1.py。冻结来源变动会拒绝复用；同输入模型复用记录和实际新训练数量分开。计时为本机并发阶段的实测值，未进行专门的硬件公平效率排名。', '',
       '## Material Passport', '', 'run + validate；官方本地数值数据、冻结协议和真实模型训练。无外部模型上传、无人工参与者研究、无显著性或通用可用性声明。历史测试集已被研究者查看；本批为新增使用场景的配对测量。', '']
    (r.REPORT/'report.md').write_text('\n'.join(lines))
    docs=[ROOT/'CURRENT.md']+[ROOT/'docs'/n for n in ('RP1_Benchmark_Overview_Current.md','RP1_Applicability_Conditions_Current.md','RP1_Evaluation_Design_v1.md','RP1_Benchmark_Master_Plan.md')]
    for doc in docs:
        text=doc.read_text();text=re.sub(r'\n<!-- training-use-v1 -->.*?<!-- /training-use-v1 -->\n','\n',text,flags=re.S)
        title,body=text.split('\n',1);prefix='' if doc.name=='CURRENT.md' else '../';base=prefix+'reports/rp1_training_use_v1/'
        banner=f'''
<!-- training-use-v1 -->
**当前更新：水印训练数据→模型训练→干净测试集评价完成。** CoverType、HIGGS、CAMELS共12配置、36份水印训练数据、84组配对任务比较；新增{summary['new_task_fits']}次任务训练，复用{summary['model_aliases']}条完全相同输入的模型记录，另3次复训核验。

四方法QIM/NSHGW/HGW/Sion使用完整既有训练划分、64位消息和冻结预算；分类3训练种子×3水印凭据，确定性回归每输入训练一次。测试输入保持干净，沿用历史测试划分，属于新增训练用途证据。{summary['all3_detection_pass_configurations']}/12配置三份成品均通过本轮检测；任务变化及实际修改比例分列，失败保留。

[完整报告]({base}report.md) · [12配置主表]({base}method_comparison.csv) · [84条配对结果]({base}paired_training_results.csv) · [推理／训练用途对照]({base}inference_training_use_comparison.csv) · [651行当前主表]({base}use_impact_main_table_with_training.csv)

原21数据源、422已评价直接组合计数不变；下方历史证据保留。当前主表在12行增加training_use_字段，未覆盖旧测量。
<!-- /training-use-v1 -->
'''
        doc.write_text(title+'\n'+banner+body)
    scopepath=ROOT/'configs/rp1/numerical_scope_v4/method_scope.json';scope=r.read(scopepath)
    scope.update(training_use_evidence=r.rel(r.REPORT/'report.md'),training_use_comparison=r.rel(r.REPORT/'method_comparison.csv'),
                 training_use_protocol=r.rel(r.CFG),use_impact_current_table=r.rel(mainpath));r.write(scopepath,scope)
    r.write(r.OUT/'delivery_check.json',dict(passed=False));links=0
    for doc in docs+[r.REPORT/'report.md']:
        text=doc.read_text()
        if doc in docs:text=text.split('<!-- training-use-v1 -->')[1].split('<!-- /training-use-v1 -->')[0]
        for dest in re.findall(r'\]\(([^)]+)\)',text):
            if dest.startswith(('http:','https:','#')):continue
            assert (doc.parent/dest).exists(),(doc,dest);links+=1
    files=docs+[scopepath,Path(__file__),r.OUT/'summary.json']+list(r.REPORT.iterdir())
    r.write(r.OUT/'delivery_check.json',dict(passed=True,checked=r.stamp(),main_rows=651,training_use_supplement_rows=12,
          all_historical_main_cells_preserved=True,local_links_checked=links,verification_sha256=r.sha(r.OUT/'verification.json'),
          artifact_sha256={r.rel(p):r.sha(p) for p in files if p.is_file()}))
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
