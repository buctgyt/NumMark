"""Publish the completed batch, scoped conclusions and unified current entries."""
from pathlib import Path
from collections import Counter
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import comparison_conditions_v1 as run, unify_use_impact_v2 as unify
P,O=run.REPORT,run.OUT
read,write,sha,csvread,csvwrite=unify.read,unify.write,unify.sha,unify.csvread,unify.csvwrite
SHORT={run.old.methods.ZHOU:'Zhou-core',run.old.methods.SARD:'Sardroudi',run.old.methods.DCT:'DCT',run.old.methods.HU:'Hu'}


def supporting_tables():
    registry=csvread(ROOT/'reports/rp1_use_impact_v1/condition_registry.csv')
    registry.append(dict(id='complete_message_and_task',kind='optional_scenario',
        rule='message-bearing methods require full message, detection, field/budget/finite checks, plus selected task condition; presence methods require detection only for watermark function',
        source='scripts/rp1/unify_use_impact_v2.py',interpretation='complete recovery is explicitly added for this scenario; not a mandatory application requirement for every watermark'))
    csvwrite(P/'condition_registry.csv',registry)
    main=csvread(P/'use_impact_main_table.csv');rows=[]
    for name in sorted({r['method'] for r in main}):
        rr=[r for r in main if r['method']==name]
        rows.append(dict(method=name,group=rr[0]['group'],datasets=21,
            evaluated=sum(r['status'] in ('complete','evaluated_including_failures') for r in rr),
            incompatible=sum(r['status']=='incompatible' for r in rr),encoding_degenerate=sum(r['status']=='known_encoding_degeneracy' for r in rr),
            datasets_evaluated=[r['dataset'] for r in rr if r['status'] in ('complete','evaluated_including_failures')],
            note='coverage counts only; multiple detection/encoding/information conditions'))
    csvwrite(P/'method_coverage_summary.csv',rows)
    checks=[
        ('Simpson','guarded','No average across heterogeneous data/tasks; full, affected and common512 reported separately.'),
        ('Ecological','bounded','Three credentials on one input are not independent datasets or per-record population evidence.'),
        ('Selection','limited','Representatives chosen from observed failures; inference limited to these configurations, no unbiased population ranking.'),
        ('Collider','not_applicable','No regression adjustment or selection conditional on post-treatment success; failures retained.'),
        ('Base_rate','bounded','Wrong-credential bounds conditional on registered generators, not real deployment positive predictive values.'),
        ('Regression_to_mean','bounded','Size changes paired by key/message; prior poor configurations not claimed universally improved.'),
        ('Survivorship','checked','All13 declared profiles and all819 scope rows retained including incompatible and failed outcomes.'),
        ('Multiple_search','bounded','No p values or significance claims; all declared sizes and message types shown.'),
        ('Forking_paths','disclosed','Design follows prior results; new execution frozen before run, no validation tuning, exploratory claims only.'),
        ('Causal','bounded','DCT input size also changes required hash group count; avoid attributing all change solely to capacity.'),
        ('Reverse_causality','not_applicable','Message generation precedes embedding and evaluation; no observational causal population claim.')]
    write(O/'interpretation_checks.json',dict(coverage='11/11 considered',checks=[dict(item=a,status=b,evidence=c) for a,b,c in checks],
        confidence_scope='reproducibility verified; empirical conclusions conditional and descriptive'))


def plots(rows):
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(2,3,figsize=(9,6))
    for j in range(3):
        for i,kind in enumerate(('random','structured')):
            r=read(run.location('message',run.old.methods.ZHOU,kind,'validation',j)/'record.json')
            bits=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8)).reshape(8,8)
            ax[i,j].imshow(bits,cmap='gray_r',vmin=0,vmax=1,interpolation='nearest')
            d=run.message_diagnostics(bits.ravel())
            ax[i,j].set_title(f"{kind}, repeat {j}\nones={d['ones']}, edge changes={d['neighbour_disagreements']}")
            ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
    fig.suptitle('Paired 64-bit messages: equal length and weight; different spatial structure')
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(P/'paired_messages.png',dpi=170,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    for name,color in zip(run.SCALE_METHODS,('#bb3333','#24845d','#2465a5')):
        rr=sorted((r for r in rows if r['track']=='scale' and r['method']==name),key=lambda r:int(r['setting']))
        x=[int(r['setting']) for r in rr];scores=np.array([r['bit_accuracy'] for r in rr])
        axes[0].plot(x,scores.mean(1),'-o',label=SHORT[name],color=color)
        axes[0].fill_between(x,scores.min(1),scores.max(1),alpha=.12,color=color)
        axes[1].plot(x,[r['detection_pass']/3 for r in rr],'-o',color=color)
        axes[2].plot(x,[r['full_message_recovered']/3 for r in rr],'-o',color=color)
    for ax,title in zip(axes,('Bit accuracy: mean and observed range','Detection checks passed / 3','Full information recovered / 3')):
        ax.set_title(title);ax.set_xscale('log',base=2);ax.set_xticks(run.SIZES,[str(x) for x in run.SIZES]);ax.set_ylim(-.04,1.04);ax.grid(alpha=.2);ax.set_xlabel('Input records (nested supports)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    for ext in ('png','pdf'):fig.savefig(P/f'input_size_curves.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def report(rows):
    s=read(O/'contrast_summary.json');u=read(unify.OUT/'summary.json')
    datasets=csvread(P/'dataset_summary.csv')
    lines=['# 新增方法比较条件验证与全方法用途结果统一','',
        '**本批已完成两类针对性对照，并将34项直接数值水印适配＋5项零水印、21数据集统一到同一用途结果表。** 方法和数据集数量不变，失败和不兼容项均保留。', '',
        '[819行统一用途主表](use_impact_main_table.csv) · [精简适用条件表](applicability_main_table.csv) · [21数据集摘要](dataset_summary.csv) · [39项方法覆盖](method_coverage_summary.csv)', '',
        '## 完成规模','',
        '| 内容 | 本轮结果 |','|---|---|',
        '| 两类对照 | Hydraulic消息类型4配置＋Forest CoverType输入规模9配置；共91条开发/校准/验证记录，39条为验证 |',
        '| 实际新增嵌入 | 56次；35份原成品复用，其中14份随机消息成品重新匹配负例、21份512行规模结果直接复用 |',
        '| 统一用途评价 | 590个已评价直接水印组合，1770份验证记录，3540个全范围/受影响范围评分视图 |',
        '| 必要补算 | 复用1266份已标准化记录；新增标准化504份保存预测，含72份局部预测恢复全范围；没有为此重新运行任务模型 |',
        '| 全项目范围 | 直接714＝590已评价＋124不兼容；零水印105＝98已评价＋7编码退化；共819行 |',
        '| 复用与限制 | 63份Huang聚类诊断复用；无新增训练、无新增攻击、无新增数据集；固定模型的评分与验证重算不等于重新训练 |', '',
        '所有819行原索引字段在[来源保留索引](current_formal_index.csv)中逐项保留。统一主表将新增8项的任务字段映射到旧标准，映射记录见[schema_mapping_changes.csv](schema_mapping_changes.csv)。这不是用新实验覆盖旧阈值、旧任务结果或旧独立数据证据。', '',
        '## 1. 消息类型：图像后处理确实依赖消息结构','',
        '使用Hydraulic原64周期输入和原Zhou/Sardroudi方法参数、密钥；每次结构化消息与原随机消息具有相同64位长度、相同1的数量。结构化消息用4邻域连通前景生成，生成器在实验前冻结。它不是原论文的大幅标志图；两种消息的生成概率和有效熵不同，不将“64个编码比特”等同于两者具有相同身份容量。', '',
        '随机分支直接复用原成品和任务预测；结构化分支新嵌入。每种类型分别生成同类型、同重量且不等于真消息的负消息，使用39组校准和59组验证负凭据；共同解码和图像后处理视图分别校准。', '',
        '| 方法 | 消息 | 后处理前检测 /3 | 后处理后检测 /3 | 后处理前完整恢复 /3 | 后处理后完整恢复 /3 | 后处理后位准确率（三次） |',
        '|---|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['track']=='message':lines.append(f"| {SHORT[r['method']]} | {'随机' if r['setting']=='random' else '结构化'} | {r['detection_pass']} | {r['native_detection_pass']} | {r['full_message_recovered']} | {r['native_full_message_recovered']} | "+' / '.join(f'{x:.4f}' for x in r['native_bit_accuracy'])+' |')
    lines += ['',
        '**直接发现：两方法在两种消息下，后处理前均3/3完整恢复；后处理后，随机消息降为1/3，结构化消息为2/3。** 结构化分支仍有一次从正确结果变成错误结果，说明空间结构有帮助，但当前后处理并不保证恢复结果。二值前景连通也不保证背景没有孤立像素。', '',
        '这是固定输入和三个具体消息的配对观察，不是总体显著性或安全性结论。随机分支本轮检测次数与旧报告不同，是因为负消息改为同重量条件并重新校准；同一成品的正例解码和任务结果已核对完全一致。新校准结果只进入该对照，不替换基础主表。', '',
        '![两类消息实例](paired_messages.png)', '',
        '[消息类型主表](message_type_comparison.csv)保存每次位准确率、阈值、负例接受数、预算和任务变化；图像后处理不修改数据，所以同一成品后处理前后的任务结果相同。', '',
        '## 2. 输入规模：增加记录能解决部分容量问题，但不能消除预算限制','',
        '在Forest CoverType使用512、1024、2048条嵌套记录，比较DCT、Zhou核心和Hu。保留原512条正例和512条负例，新增正例不会混入旧负例；三个数据阶段互不混用。方法参数、字段预算、64位消息和密钥固定，各规模单独校准检测阈值。Zhou依旧使用112编码位。', '',
        '| 方法 | 记录数 | 检测通过 /3 | 完整恢复 /3 | 位准确率（三次） | 发布后平票位（三次） |',
        '|---|---:|---:|---:|---|---|']
    for r in rows:
        if r['track']=='scale':lines.append(f"| {SHORT[r['method']]} | {r['setting']} | {r['detection_pass']} | {r['full_message_recovered']} | "+' / '.join(f'{x:.4f}' for x in r['bit_accuracy'])+' | '+' / '.join(map(str,r['ties']))+' |')
    lines += ['',
        '- **Zhou：** 512与1024条均没有完整恢复，2048条达到2/3；这支持当前配置存在输入规模边界，但尚不能说2048条已稳定完整恢复。',
        '- **DCT：** 512条只有32组，直接限制64位消息覆盖。1024条达到64组后，发布前有2/3完整恢复，但字段/预算修正后全部失去完整恢复。2048条达到128组，发布后每次有29、33、29个信息位平票，导致位准确率回落。具体见投影前后诊断。',
        '- **Hu：** 三个规模均未完整恢复，2048条检测仅1/3通过；输入变大不保证负例检查和消息恢复改善。所有结果保留，未根据成绩继续增大输入或改参数。', '',
        'DCT的规模变化同时改变分组数和消息重复投票结构，因此不能把所有变化单独归因于“更多数据”。本次直接核对了容量覆盖、分组投票以及预算修正前后的不同阶段，未将发布前越预算的候选当作有效成品。', '',
        '![输入规模曲线](input_size_curves.png)', '',
        '任务使用同一个固定模型，并列出整个验证集、当前被修改范围及三个规模共有的原512条记录；避免仅因受影响比例或评分分母变化而误解任务影响。', '',
        '| 方法 | 记录数 | 当前修改范围标签变化（三次） | 共同512条标签变化（三次） | 全验证集macro-F1退化（三次，负数为改善） |',
        '|---|---:|---|---|---|']
    for r in rows:
        if r['track']=='scale':
            scopes=r['task_scopes']
            lines.append(f"| {SHORT[r['method']]} | {r['setting']} | "+' / '.join(str(x['affected']['changes']['label_changes']) for x in scopes)+' | '+' / '.join(str(x['common512']['changes']['label_changes']) for x in scopes)+' | '+' / '.join(f"{x['full']['watermark_macro_f1_degradation']:.4g}" for x in scopes)+' |')
    lines += ['',
        '[输入规模主表](input_size_comparison.csv) · [39条任务范围结果](contrast_task_scopes.csv) · [39条阶段定位](contrast_stage_diagnostics.csv)', '',
        'Huang未新增实验：复用的63份验证中18次簇成员改变、3次消息段长度分配改变；这3次均未完整恢复，分别为OISST、CAMELS、HIGGS的一次重复。这是同步变化与失败共现的线索，尚未隔离预算等其他因素；[原诊断表](huang_existing_sync_evidence.csv)保留反例与未变分配的失败。', '',
        '## 3. 全方法统一用途评价','',
        '统一的是字段、指标含义和判定场景。历史消息量、检测负例、辅助信息、输入范围及预算条件仍保留，按登记条件分组，不能将所有方法强行合成一个总排名。当前590个已评价组合形成251个登记条件组；历史方法未统一登记的编码冗余标为未知，不能据此假定与新增方法编码开销相同。', '',
        '| 数据集 | 已评价直接方法 /34 | 三次检测通过的方法数 | 完整消息场景＋协议＋任务精确保持的方法数 |',
        '|---|---:|---:|---:|']
    for r in datasets:lines.append(f"| {r['dataset']} {r['name']} | {r['evaluated_direct']} | {r['detected_all3']} | {r['joint_exact_task_all3']} |")
    lines += ['',
        '最后一列是明确的可选严格场景：消息方法要求完整恢复，存在性方法不附加消息恢复；还须通过检测、字段、预算和有限输出检查，并保持受影响范围的分类标签/连续输出/OISST已评分MHW标签。它不是默认用途标准；连续输出只要有数值变化就可能不通过，0不等于该数据不可用。OISST该列只涉及MHW成员和类别，DHW容差另列。', '',
        '每个已评价直接组合均保留：', '',
        '- 原始、仅数值表示转换、水印三个结果，以及水印增量和总变化。',
        '- 全评分范围与按输入依赖确定的受影响范围；OISST事件与DHW分量保持各自单位。',
        '- 原检测条件、消息完整恢复、字段与预算、任务指标变化、标签或概率变化、辅助信息和运行代价。',
        '- 可选精确保持、主指标不退化和容差敏感性；0/1/5个百分点macro-F1、0/1/5%相对RMSE等只作场景，不冒充领域标准。',
        '- 原任务模型质量限制，以及已有补充模型、独立数据、训练用途证据；新增方法未验证这些扩展条件时不从旧方法继承结论。', '',
        'Huang含4个原数值向量的中心辅助信息，单独分组；Zhou的112编码位和数值核心范围单列。零水印105行独立保留输入不变与核验结果，未新增任务运行或鲁棒性。124个结构不兼容项及7个编码退化项不生成虚构评分。', '',
        '[590行比较条件](comparison_conditions.csv) · [3540个逐次评分视图](repeat_scope_details.csv) · [条件登记](condition_registry.csv) · [新增504记录的指标明细](new_method_metric_deltas.csv)', '',
        '## 复核与结论范围','',
        '新对照：4项协议测试通过；91份记录和成品哈希、1176条同类型负消息、39条验证阈值核对通过；39份重新嵌入/检测、13个配置重新评分与保存结果一致。用途统一：1770条来源、3540个条件视图全部复核；新增168个组合各取重复0，以独立公式核对1008次主指标及336次输出变化。原1266份标准化记录逐项复用。', '',
        '结果是观察已知失败后的针对性验证，协议在本批运行前冻结。三次重复共享输入，嵌套规模也不独立；不报告虚构显著性，不把条件负例上界当总体误报保证。全部配置保留，未追求每项方法都通过。', '',
        '[对照复核](../../results/rp1_comparison_conditions_v1/contrast_verification.json) · [用途统一复核](../../results/rp1_comparison_conditions_v1/use_impact/verification.json) · [解释检查](../../results/rp1_comparison_conditions_v1/interpretation_checks.json) · [最终交付检查](../../results/rp1_comparison_conditions_v1/delivery_checks.json)', '',
        '本批完成了约定的两个对照和全方法用途统一。后续实验应由具体主张决定；当前证据不足以认定某方法普遍可用，也不足以认定所有失败都能通过扩大输入解决。', '']
    (P/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def update_entries():
    files=['CURRENT.md','docs/RP1_Benchmark_Overview_Current.md','docs/RP1_Benchmark_Master_Plan.md',
        'docs/RP1_Evaluation_Design_v1.md','docs/RP1_Applicability_Conditions_Current.md',
        'docs/Project_Architecture_Current_v6.md']
    for f in files:
        path=ROOT/f;prefix='' if path.parent==ROOT else '../'
        block=f'''<!-- comparison-conditions-v1 -->
**当前更新：新增方法比较条件验证＋全方法用途结果统一已完成。**

方法和数据范围保持34项直接数值水印适配＋5项零水印、21数据集。统一用途主表819行，直接714＝590已评价＋124不兼容；零水印105＝98已评价＋7编码退化。590组合共1770份验证记录、3540个全范围/受影响范围视图，新增8项的504份保存预测已标准化，原1266份直接复用；没有为统一任务表重新运行模型。

Hydraulic消息类型对照＋Forest CoverType512/1024/2048记录对照共13配置、91条记录；56次新增嵌入、35份原成品复用。无新训练、新攻击或新数据集。图像后处理的随机/结构化消息完整恢复为1/3和2/3；Zhou扩大到2048条达到2/3完整恢复；DCT仍受字段预算修正和平票影响。全部结论限定于本配置，不强行修成成功案例。

[本轮报告]({prefix}reports/rp1_comparison_conditions_v1/report.md) · [819行统一用途表]({prefix}reports/rp1_comparison_conditions_v1/use_impact_main_table.csv) · [精简适用条件表]({prefix}reports/rp1_comparison_conditions_v1/applicability_main_table.csv) · [比较条件]({prefix}reports/rp1_comparison_conditions_v1/comparison_conditions.csv) · [数据集摘要]({prefix}reports/rp1_comparison_conditions_v1/dataset_summary.csv) · [消息对照]({prefix}reports/rp1_comparison_conditions_v1/message_type_comparison.csv) · [规模对照]({prefix}reports/rp1_comparison_conditions_v1/input_size_comparison.csv)

既有819行索引全部原字段保留；历史校准、鲁棒性、补充模型、独立输入与训练用途证据保持其原范围。统一字段不表示所有历史条件相同；按消息功能、编码量、辅助信息、数据和检测协议分组。精确保持与容差为可选场景，无实际用途标准时不赋予普遍可用/不可用结论。

本批入口为`scripts/rp1/comparison_conditions_v1.py`及`unify_use_impact_v2.py`；配置、结果、报告在各自`rp1_comparison_conditions_v1`目录（配置为`configs/rp1/comparison_conditions_v1/`）。原文继续集中在`baselines_paper/`。当前范围文件为[scope v9]({prefix}configs/rp1/numerical_scope_v9/method_scope.json)，方法数量不增加。
<!-- /comparison-conditions-v1 -->

'''
        text=path.read_text();text=re.sub(r'<!-- comparison-conditions-v1 -->.*?<!-- /comparison-conditions-v1 -->\n*','',text,flags=re.S)
        title,_,body=text.partition('\n');path.write_text(title+'\n\n'+block+body.lstrip('\n'))
    scope=read(ROOT/'configs/rp1/numerical_scope_v8/method_scope.json')
    scope.update(schema_version='numerical-scope-v9',previous_scope='configs/rp1/numerical_scope_v8/method_scope.json',
        authority='User requested matched message/input-size contrasts and all-method task harmonization; method/data scope unchanged.',
        current_evidence='reports/rp1_comparison_conditions_v1/report.md',current_formal_index='reports/rp1_comparison_conditions_v1/current_formal_index.csv',
        use_impact_current_table='reports/rp1_comparison_conditions_v1/use_impact_main_table.csv',
        applicability_current_table='reports/rp1_comparison_conditions_v1/applicability_main_table.csv',
        current_comparison_eligibility='reports/rp1_comparison_conditions_v1/comparison_conditions.csv',
        targeted_conditions='reports/rp1_comparison_conditions_v1/contrast_comparison.json',
        use_impact_evidence='reports/rp1_comparison_conditions_v1/report.md',
        use_impact_summary='results/rp1_comparison_conditions_v1/use_impact/summary.json')
    write(ROOT/'configs/rp1/numerical_scope_v9/method_scope.json',scope)
    return files


def check(files):
    run.lock();unify.lock()
    old=csvread(unify.SOURCE);current=csvread(P/'current_formal_index.csv');main=csvread(P/'use_impact_main_table.csv')
    assert len(main)==len(current)==819 and len({(r['dataset'],r['method']) for r in main})==819
    assert len(csvread(P/'repeat_scope_details.csv'))==3540
    assert len(csvread(P/'comparison_conditions.csv'))==590
    for a,b in zip(old,current):
        for k,v in a.items():assert b[k]==v,(a['dataset'],a['method'],k)
    # Extended scientific/training/supplementary evidence is not lost in normalization.
    lookup={(r['dataset'],r['method']):r for r in main};kept=0
    for r in old:
        for k,v in r.items():
            if k.startswith(('independent_','training_use_','supplemental_')):
                assert lookup[(r['dataset'],r['method'])].get(k)==v;kept+=1
    links=0
    for path in [P/'report.md']:
        for dest in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if dest.startswith(('http:','https:')):continue
            if dest.endswith('delivery_checks.json'):continue
            assert (path.parent/dest).exists(),dest;links+=1
    assert read(O/'contrast_verification.json')['passed'] and read(unify.OUT/'verification.json')['passed']
    outputs=list(P.glob('*'))+[ROOT/f for f in files]+[ROOT/'configs/rp1/numerical_scope_v9/method_scope.json',Path(__file__),ROOT/'scripts/rp1/review_comparison_conditions_v1.py']
    write(O/'delivery_checks.json',dict(passed=True,current_index_rows=819,old_source_rows_all_fields_preserved=819,
        unified_rows=819,evaluated_direct=590,normalized_validation_records=1770,scored_views=3540,
        extra_evidence_fields_preserved=kept,contrast_records=91,new_embeddings=56,reused_embeddings=35,
        new_methods=0,new_datasets=0,new_training=0,new_attacks=0,links_checked=links,
        contrast_verification=read(O/'contrast_verification.json'),use_verification=read(unify.OUT/'verification.json'),
        output_hashes={str(p.relative_to(ROOT)):sha(p) for p in outputs if p.is_file()}))
    print('DELIVERY_VERIFIED819 rows/1770 records/3540 scopes;91 contrast records',flush=True)


if __name__=='__main__':
    rows=read(P/'contrast_comparison.json');supporting_tables();plots(rows);report(rows);files=update_entries();check(files)
