"""Publish concise evidence views; consumes results without running experiments."""
from pathlib import Path
from collections import Counter
import json
import re
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import review_image_payload_v3 as review
run, attack = review.run, review.attack
P, O = run.REPORT, run.OUT
SHORT = dict(zip(run.NAMES, ('Zhang2011', 'ATBaM', 'Gort2017')))
ATTACK_NAMES = dict(delete='删除', update='更新', replace='记录替换', zero='置零')


def audit():
    rows = review.csvread(ROOT/'reports/rp1_image_payload_v2/candidate_mechanism_audit.csv')
    titles = {
        'Huang2009-cluster': 'A Cluster-Based Watermarking Technique for Relational Database',
        'Hu2009': 'An Image Based Algorithm for Watermarking Relational Databases',
        'Zhou2007': 'An additive-attack-proof watermarking mechanism for databases’ copyrights protection using image',
        'Sardroudi2010': 'A new approach for relational database watermarking using image',
        'DCT2010-relational': 'DCT Transform Based Relational Database Robust Watermarking Algorithm'}
    evidence = {
        'Huang2009-cluster': ('original_conference_metadata_only', 'https://www.proceedings.com/content/006/006067webtoc.pdf',
            '题名作者已核实；聚类嵌入仍为综述描述，未取得原算法。',
            '簇数、训练范围、中心和簇标签辅助信息、检测重聚类与编号同步。'),
        'Hu2009': ('original_abstract_only', 'https://www.researchgate.net/publication/224577081_An_Image_Based_Algorithm_for_Watermarking_Relational_Databases',
            '原摘要确认数值属性中嵌入图像消息，未展开字段定位和用途约束。',
            '字段选择、位定位、约束定义、回退和提取同步。'),
        'Zhou2007': ('bibliographic_metadata_and_secondary_mechanism', 'https://dblp.uni-trier.de/rec/conf/sac/ZhouHP07.html',
            '身份已核实；消息头及重复嵌入仲裁仍待原算法，记录替换不能替代该威胁模型。',
            '头生成与开销、头到分组映射、验证者已知信息、重复嵌入仲裁规则。'),
        'Sardroudi2010': ('original_abstract_and_later_author_comparison', 'https://www.researchgate.net/publication/261389090_A_new_approach_for_relational_database_watermarking_using_image',
            '原摘要确认多数投票后还恢复缺失像素，且提取不需要原始数据/原始水印；应分列观测解码与推断恢复。',
            '字段/位选择、补偿和后处理恢复公式；随机消息与图像结构假设的兼容性。'),
        'DCT2010-relational': ('original_abstract_only', 'https://www.researchgate.net/publication/232620439_DCT_Transform_Based_Relational_Database_Robust_Watermarking_Algorithm',
            '原摘要确认分组排序、DCT系数嵌入、每记录影响一个属性、提取不需要原始数据。',
            '分组排序、块维度、字段及系数选取、强度、逆变换量化和增删同步。')}
    logs = []
    for r in rows:
        name = r['candidate']
        r['audit_date'] = '2026-10-25'
        if name in titles:
            level, url, confirmed, gap = evidence[name]
            r.update(title=titles[name], evidence_level=level, verified_progress=confirmed,
                primary_or_metadata_url=url, unresolved_details=gap,
                decision='pending_original_algorithm', source_evidence='remaining5_mechanism_audit.md',
                full_algorithm_available=False, implementation='', count_as_new_independent_baseline=False)
            if name == 'DCT2010-relational':
                r['adaptation_plan'] = '盲提取接口已可确认；仍需原文分组、排序、变换、嵌入及同步规则，不用DEM-DCT替代。'
            if name == 'Sardroudi2010':
                r['adaptation_plan'] = '分别保存多数投票观测位与后处理推断像素；原选位/补偿/恢复需全文，不能只缩减Gort字段数。'
            logs.append(dict(candidate=name, date='2026-10-25', doi=r['doi'], url=url,
                accessible_evidence=level, full_algorithm_retrieved=False, confirmed=confirmed,
                unresolved=gap, current_action='user searching original PDF using full title and DOI'))
        else:
            r['current_evaluation'] = '21 datasets; Hydraulic4attacks5levels3repeats'
    review.csvwrite(P/'candidate_mechanism_audit.csv', rows)
    run.write(P/'candidate_mechanism_audit.json', rows)
    run.write(P/'sources/access_log.json', logs)


def plots(rows):
    sys.path.insert(0, str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = ['#1764ab', '#d07114', '#24845d']
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for col, a in enumerate(attack.ATTACKS):
        axes[0, col].set_title(a.title())
        for name, color in zip(run.NAMES, colors):
            rr = sorted((r for r in rows if r['method'] == name and r['attack'] == a), key=lambda r:r['nominal_percent'])
            x = [r['nominal_percent'] for r in rr]
            for ax, field in zip(axes[:, col], ('detection_pass', 'full_message_recovered')):
                ax.plot(x, [r[field]/3 for r in rr], '-o', color=color, label=SHORT[name], linewidth=1.5, markersize=4)
                ax.set_xticks(attack.LEVELS); ax.set_ylim(-.06, 1.06); ax.grid(alpha=.2)
            if name == 'ATBaM-adapted':
                axes[0, col].plot(x, [r['paper_detection_pass']/3 for r in rr], '--x', color=color, label='ATBaM native decoder', linewidth=1.1)
        axes[1, col].set_xlabel('Nominal attack intensity (%)')
    axes[0, 0].set_ylabel('Detection checks passed / 3')
    axes[1, 0].set_ylabel('Complete observed message / 3')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle('Hydraulic: fixed inputs, inherited thresholds; three paired repeats', y=.99)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .95), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    for suffix in ('png', 'pdf'): fig.savefig(P/f'robustness_curves.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, a in zip(axes, attack.ATTACKS):
        rr = sorted((r for r in rows if r['method'] == run.NAMES[0] and r['attack'] == a), key=lambda r:r['nominal_percent'])
        x = [r['nominal_percent'] for r in rr]
        ctrl = np.array([r['control_macro_f1'] for r in rr])
        ax.plot(x, ctrl.mean(axis=1), '--', color='#222222', linewidth=2, label='Processed unmarked control')
        ax.fill_between(x, ctrl.min(axis=1), ctrl.max(axis=1), color='#999999', alpha=.15)
        for name, color in zip(run.NAMES, colors):
            ss = sorted((r for r in rows if r['method'] == name and r['attack'] == a), key=lambda r:r['nominal_percent'])
            ax.plot(x, [np.mean(r['marked_macro_f1']) for r in ss], ':o', markersize=3, color=color, label=SHORT[name])
        ax.set_title(a.title()); ax.set_xlabel('Nominal intensity (%)'); ax.set_xticks(attack.LEVELS); ax.set_ylim(-.05, 1.05); ax.grid(alpha=.2)
    axes[0].set_ylabel('Macro-F1 over fixed three classes')
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88))
    for suffix in ('png', 'pdf'): fig.savefig(P/f'processed_task_controls.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def report(summary, rows, attacks):
    panel = [r for r in rows if r['method'] in run.NAMES]
    lines = ['# 三项数值水印方法：覆盖补齐与Hydraulic鲁棒性评价', '', '日期：2026-10-25。', '',
        '**本批完成39个新增方法—数据集组合，三项方法均覆盖当前21个数据集；Hydraulic新增60个攻击配置、180条评价记录。** 五项候选的机制核查继续推进，完整题名已提供；未取得原算法的五项没有计入已实现数量。', '',
        '## 交付范围', '',
        '| 内容 | 结果 |', '|---|---|',
        '| 新增基础评价 | 3方法×13数据集＝39组合；39开发＋117校准＋117验证＝273份记录/成品 |',
        '| 复用 | 三项方法此前24组结果＋Li2005的21组对照；合并84行分组表 |',
        '| 鲁棒性 | 仅Hydraulic：3方法×4攻击×5强度×3重复＝180记录；共用60份处理对照，零次新嵌入 |',
        '| 补充任务模型 | 复用Shuttle、Gas已选ExtraTrees模型；18条新评分，无新训练 |',
        '| 全项目覆盖 | 29项直接方法＋5项零水印，21数据集；直接609＝485已评价＋124不兼容＋0待评价 |',
        '| 零水印 | 105组合＝98已评价＋7编码退化，保持历史结果 |',
        '| 历史保留 | 714行正式索引中仅填补39行待评价；其余675行原字段逐项保留，3个Hydraulic行追加攻击字段 |', '',
        '[84行分组主表](grouped_comparison.csv) · [714行覆盖索引](current_formal_index.csv) · [60行鲁棒性主表](robustness_main_table.csv) · [180条攻击明细](robustness_validation_details.csv) · [范围v7](../../configs/rp1/numerical_scope_v7/method_scope.json)', '',
        '“已评价”包含失败，不代表全部通过检测或适用于某项用途。124个不兼容项也没有变成成功嵌入。', '',
        '## 基础比较的共同条件', '',
        '沿用训练阶段确定的数值表示、字段顺序、允许修改范围、数据划分和固定任务模型；每配置64位消息，3次校准与3次验证，凭据分阶段生成。三项新方法在同一数据/重复上使用相同消息。Li2005使用其原有买方派生消息，消息量相同但内容不相同，因此保留分组条件，不把四项当作所有细节完全相同。', '',
        '检测器使用公开ID及必要参数，不读取原始数值；正确消息只由评价器计算匹配。公开ID、表示和参数与每份成品的side.json开销分别列出。共同评分中缺失/平票记擦除、分母固定64。ATBaM另外按原文默认填1解码，并使用该视图自己的校准阈值，结果不混计。', '',
        '39组校准负凭据、59组验证负凭据；每组取错误密钥下的干净/水印数据及错误消息分数的最大值。阈值仅由校准负例确定，验证时同时检查正例、无水印、其他内容、错误凭据上界。这里的“三次通过”是固定输入条件下的结果，不是总体误报率，也不是三个独立数据样本。', '',
        'Gort新增缓存只消除重复哈希计算，单元测试与原实现逐项比较位置、成品、诊断和解码；不增加方法身份。运行时间仍保留，但跨实现版本的速度不能解释为纯算法性能差异。', '',
        '## 基础比较结果', '',
        '| 方法 | 三次均通过检测的数据集/21 | 原文解码检测/21 | 三次均完整恢复/21 | 检测且完整恢复/21 |', '|---|---:|---:|---:|---:|']
    for name, s in summary['by_method'].items():
        lines.append(f"| {SHORT[name]} | {s['detection_all3']} | {s['native_detection_all3']} | {s['full_message_all3']} | {s['joint_detection_and_full_all3']} |")
    lines += ['', '下表每格为“通过检测的重复数／完整恢复的重复数”，分母各为3。ATBaM采用共同擦除视图；原文默认填值视图在CSV中单列。', '',
        '| 数据集 | Zhang2011 | ATBaM | Gort2017 |', '|---|---:|---:|---:|']
    for did in run.ALL_DATASETS:
        ss = [next(r for r in panel if r['dataset']==did and r['method']==name) for name in run.NAMES]
        lines.append(f"| {did} {ss[0]['dataset_name']} | " + ' | '.join(f"{r['detection_pass']}/3；{r['full_message_recovered']}/3" for r in ss) + ' |')
    lines += ['', '**完整恢复不等于可靠检测。** Gort有18个数据集三次均完整恢复，但仅12个三次通过包含负例的检测检查；两项交集为11个。ATBaM共同视图15个数据集检测通过，原文默认填值视图为9个，说明缺失处理会同时影响正例和负例。不能选择数值更高的视图作为唯一结果。', '',
        '**没有写入不等于用途保持成功。** Zhang在当前Bike Sharing、Shuttle三份验证成品上均没有改变数值；这两个配置必须结合资格条件、实际提交修改数与检测失败解释。小输入、消息位置覆盖不足、字段约束与投影也会形成不同失败，逐份证据见[117条阶段定位](failure_localization.csv)。这些是当前适配参数的边界，不是证明原论文在所有条件下无效。', '',
        '## 任务结果及判定边界', '',
        '三方法×21数据集×3重复共189条基础验证均满足当前字段范围和预算检查。表中同时保留原始任务、仅表示转换任务、水印任务、受影响位置结果、标签变化和代价；不同单位的RMSE不跨数据集平均。OISST保留事件指标，不能强行变成单个分类准确率。', '',
        '- HAR中ATBaM、Gort的最大macro-F1下降均为约0.000671；标签变化单列，不把小的均值变化直接叫作不可用。',
        '- PTB-XL三项方法在本次32条被修改验证记录上均未改变阈值后的标签，但预测概率已改变；原模型保存的逐标签阈值用于判定，没有另设0.5阈值。',
        '- Shuttle和Gas补充模型结果见[18条配对评分](supplemental_task_comparison.csv)。完整评价集与受影响子集分别报告；Shuttle子集仍缺部分类别，Gas补充模型仍有零召回类别，不能用一次不变的宏平均分数宣称普遍保持任务。',
        '- 全评价集含大量未修改样本，可能稀释影响。因此时间窗口任务按实际输入依赖确定受影响位置，概率/回归输出报告其局部变化；分类ID不计算无意义的标签RMSE。', '',
        '没有新增实际用途容差，也没有将数值较小直接标记为“科学可用”。已满足的只是明示的检测、消息、字段和预算条件，任务指标提供指定模型与输入下的影响证据。', '',
        '## Hydraulic单数据集鲁棒性', '',
        '沿用此前4种攻击及相同的嵌套选择、随机种子、替换来源。输入为同一组64个完整周期，每周期60×4数值；公开ID保留，删除只删对应周期及ID，接收方不能读取被删数值。', '',
        '| 攻击 | 统计单位和实现 |', '|---|---|',
        '| 删除 | 保留floor((1−p)×64)个完整周期；例如标称10%实际删除7/64。任务只评剩余周期 |',
        '| 更新 | 选floor(p×64×60×4)个数值单元，同字段从训练数据值池抽样；不保持周期内部相关性 |',
        '| 记录替换 | 替换floor(p×64)个周期，来自不重叠开发划分的完整周期及其标签；保留目标公开ID |',
        '| 置零 | 与更新使用同一单元掩码，直接赋0，不额外修复；同时检查字段范围 |', '',
        '标称强度为10%、30%、50%、70%、90%；CSV另列实际选中单元比例和保留周期数。每个处理对照在三方法之间共享，水印成品直接复用以前的9份验证输入；正例阈值及ATBaM原文解码阈值均继承原校准，不针对攻击重新调阈值。', '',
        '各格为“检测通过次数/完整恢复次数”，分母各为3。', '',
        '| 方法 | 攻击 | 10% | 30% | 50% | 70% | 90% |', '|---|---|---:|---:|---:|---:|---:|']
    for name in run.NAMES:
        for a in attack.ATTACKS:
            rr = sorted((r for r in attacks if r['method']==name and r['attack']==a), key=lambda r:r['nominal_percent'])
            lines.append(f"| {SHORT[name]} | {ATTACK_NAMES[a]} | " + ' | '.join(f"{r['detection_pass']}/{r['full_message_recovered']}" for r in rr) + ' |')
    lines += ['', '![攻击强度曲线](robustness_curves.png)', '',
        '共同评分下，Zhang、ATBaM、Gort分别在19/20、16/20、17/20个攻击配置上三次通过检测；三次完整恢复分别为16/20、12/20、18/20。这里的分母20是4攻击×5强度，不是20个数据集。原文解码视图另见CSV及曲线中的ATBaM虚线。', '',
        '检测曲线可以不单调：一次错误凭据误接受即可使该重复的检测检查失败，即使消息已完全恢复。不能据此声称更强攻击改善水印。90%删除时，Gort三次完整恢复，Zhang三次均未完整恢复但仍通过匹配阈值；ATBaM完整恢复2/3。', '',
        '**必须同时查看攻击本身对任务的破坏。** 在这180条处理结果中，水印与对应处理后无水印对照的分类输出相同。但更新、置零在这批输入的全部测试强度上已经使对照accuracy和macro-F1降为0；零额外变化不能证明处理后数据仍然可用。', '',
        '删除的部分子集accuracy为1，但固定三类macro-F1为2/3，是子集缺类别造成的；记录替换采用供体标签，类别覆盖也会改变。不同攻击不能仅凭macro-F1的绝对值排序。保留混淆矩阵、样本数、处理对照、实际标签以及水印增量才能解释这些结果。', '',
        '![处理后任务对照](processed_task_controls.png)', '',
        '本批与历史一般方法使用相同数据处理机制，但新三项沿用其自己的39/59负凭据协议和原阈值。不同校准协议的检测通过比例不直接混合排名。零水印没有新增鲁棒性评价；其他20个数据集没有重复这批攻击。', '',
        '## 剩余五项与后续缺口', '',
        '[五篇完整题名及DOI](papers_to_find.md) · [机制进展与待确认规则](remaining5_mechanism_audit.md) · [8项候选状态CSV](candidate_mechanism_audit.csv)。本轮新增确认了DCT2010不需原始值的提取接口，以及Sardroudi多数投票后的像素恢复步骤；其他细节仍区分原文、综述和未确认信息。五项完整算法正文仍未取得，用户正在查找。', '',
        '当前三项的基础兼容覆盖和约定单数据集攻击已补齐。取得候选全文后，先核对规则与已有方法去重，再复用当前接口；不要为了补数量复制旧算法并换名。新三项的独立输入确认、训练用途证据与多预算曲线仍未完成，仅当对应结论需要时安排代表配置，不默认重跑全矩阵。', '',
        '## 验证与复算', '',
        '- 核验273份新记录及文件哈希；117份验证重建成品并重新解码，39个配置各复算一次任务评分，含补充模型。',
        '- 60份攻击对照逐项与旧攻击实现相等；180份处理成品重建与评分核验，24个端点配置重新运行接收器及任务。',
        '- Gort缓存优化测试通过；冻结的393份覆盖依赖、293份攻击依赖均通过哈希检查。以上是完整性核验，不增加实验样本数。', '',
        '[覆盖核验](../../results/rp1_image_payload_v3/coverage_verification.json) · [攻击核验](../../results/rp1_image_payload_v3/robustness_verification.json) · [汇总计数](../../results/rp1_image_payload_v3/summary.json) · [最终交付核验](../../results/rp1_image_payload_v3/delivery_checks.json)', '',
        '运行入口：`scripts/rp1/image_payload_v3.py`、`scripts/rp1/image_payload_attacks_v3.py`；核验/汇总：`review_image_payload_v3.py`；本报告与图：`report_image_payload_v3.py`。参数与源文件哈希分别见覆盖协议及robustness_protocol.json；重跑时先检查冻结依赖，已有记录可复用，不新增下载或训练。', '']
    (P/'report.md').write_text('\n'.join(lines), encoding='utf-8')


def entries():
    files = ['CURRENT.md', 'docs/RP1_Benchmark_Overview_Current.md', 'docs/RP1_Benchmark_Master_Plan.md',
        'docs/RP1_Evaluation_Design_v1.md', 'docs/RP1_Applicability_Conditions_Current.md', 'docs/Project_Architecture_Current_v6.md']
    for file in files:
        p = ROOT/file; text = p.read_text(); prefix = '' if file == 'CURRENT.md' else '../'
        block = f'''<!-- image-payload-numeric-v3 -->
**当前更新：Zhang2011、ATBaM、Gort的兼容覆盖补齐，Hydraulic单数据集攻击评价完成。**

新增3方法×13数据集＝39组合、273份开发/校准/验证记录；三项现均有21数据集结果。复用24组历史配置及21组Li对照，分组表84行。Hydraulic复用9份成品，完成4攻击×5强度×3方法×3重复＝180条评价，没有新增攻击用嵌入。

当前**29项直接数值方法＋5项零水印、21数据集**；直接609＝485已评价＋124不兼容＋0待评价。零水印105＝98已评价＋7编码退化。714行覆盖索引只填补39个空项，其余675行原字段保留；3个Hydraulic行追加鲁棒性字段。

[本轮报告]({prefix}reports/rp1_image_payload_v3/report.md) · [84行分组表]({prefix}reports/rp1_image_payload_v3/grouped_comparison.csv) · [当前覆盖索引]({prefix}reports/rp1_image_payload_v3/current_formal_index.csv) · [攻击主表]({prefix}reports/rp1_image_payload_v3/robustness_main_table.csv) · [五篇待找论文]({prefix}reports/rp1_image_payload_v3/papers_to_find.md) · [机制核查]({prefix}reports/rp1_image_payload_v3/remaining5_mechanism_audit.md) · [范围v7]({prefix}configs/rp1/numerical_scope_v7/method_scope.json)

完整恢复与负例检测分列；Zhang/ATBaM/Gort分别有7/13/18个数据集三次完整恢复，10/15/12个三次通过共同检测。ATBaM原文默认填值视图为9个，不与共同视图混计。攻击后任务与处理后无水印对照并列；更新、置零中出现任务已退化而水印增量为零，不能判作用途保持成功。

当前适配、执行、协议、结果及报告分别位于`src/watermark/benchmark/image_payload_v3.py`、`scripts/rp1/*image_payload*v3.py`、`configs/rp1/image_payload_v3/`、`results/rp1_image_payload_v3/`、`reports/rp1_image_payload_v3/`。旧实现与结果保持冻结。五项候选仍待原算法正文，不计已实现数量；三项新增方法的独立输入、训练用途和多预算证据未由此次基础覆盖自动获得。
<!-- /image-payload-numeric-v3 -->

'''
        text = re.sub(r'<!-- image-payload-numeric-v3 -->.*?<!-- /image-payload-numeric-v3 -->\n*', '', text, flags=re.S)
        first, rest = text.split('\n', 1)
        p.write_text(first+'\n\n'+block+rest.lstrip('\n'), encoding='utf-8')
    return files


def checks(files):
    frozen = run.lock(); af = attack.lock()
    current = review.csvread(P/'current_formal_index.csv')
    assert len(current) == 714 and len({(r['dataset'],r['method']) for r in current}) == 714
    assert len({r['method'] for r in current}) == 34 and len({r['dataset'] for r in current}) == 21
    assert sum(r['status']=='not_evaluated' for r in current) == 0
    old = review.csvread(ROOT/'reports/rp1_image_payload_v2/current_formal_index.csv')
    kept = 0
    for a,b in zip(old,current):
        if a['status']=='not_evaluated': continue
        for k,v in a.items(): assert b[k]==v, (a['dataset'],a['method'],k)
        kept += 1
    assert kept == 675
    links = 0
    for path in [P/'report.md',P/'papers_to_find.md',P/'remaining5_mechanism_audit.md']:
        for dest in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if dest.startswith(('https:', 'http:')): continue
            from urllib.parse import unquote
            target = (path.parent/unquote(dest)).resolve()
            if target.name == 'delivery_checks.json': continue
            assert target.exists(), (path,dest)
            links += 1
    relevant = [p for p in P.rglob('*') if p.is_file()]+[ROOT/'configs/rp1/numerical_scope_v7/method_scope.json']
    relevant += [ROOT/'scripts/rp1/review_image_payload_v3.py', ROOT/'scripts/rp1/report_image_payload_v3.py']
    run.write(O/'delivery_checks.json', dict(status='verified', index_rows=714, unique_method_dataset_pairs=714,
        preserved_previous_rows=kept, filled_pending_rows=39, links_checked=links,
        coverage_integrity=run.read(O/'coverage_verification.json'), robustness_integrity=run.read(O/'robustness_verification.json'),
        updated_entry_files=files, remaining_original_algorithms=5,
        output_hashes={str(p.relative_to(ROOT)):run.sha(p) for p in relevant}))
    print('DELIVERY_VERIFIED', len(current), 'rows;', kept, 'preserved; 39 filled; five original algorithms pending', flush=True)


if __name__ == '__main__':
    summary = run.read(O/'summary.json')
    if 'unchanged_previous_measured_rows' in summary:
        summary['unchanged_previous_rows'] = summary.pop('unchanged_previous_measured_rows')
        run.write(O/'summary.json', summary)
    rows = run.read(P/'grouped_comparison.json'); attacks = run.read(P/'robustness_main_table.json')
    audit(); plots(attacks); report(summary, rows, attacks)
    scope_path = ROOT/'configs/rp1/numerical_scope_v7/method_scope.json'
    scope = run.read(scope_path)
    scope.update(candidate_mechanism_audit='reports/rp1_image_payload_v3/candidate_mechanism_audit.csv',
        remaining_candidate_originals='reports/rp1_image_payload_v3/papers_to_find.md')
    run.write(scope_path,scope)
    files = entries(); checks(files)
