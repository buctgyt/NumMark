"""Produce consolidated evidence and archive links from audited saved results."""
from pathlib import Path
from collections import Counter
from urllib.parse import quote, unquote
import json
import re
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import review_image_payload_v4 as review
run,attack=review.run,review.attack
P,O=run.REPORT,run.OUT
SHORT=dict(zip(run.NAMES,('Huang2009','Hu2009','Zhou2007-core','Sardroudi2010','DCT2010')))
CANDIDATES=dict(zip(('Huang2009-cluster','Hu2009','Zhou2007','Sardroudi2010','DCT2010-relational'),run.NAMES))
ATTACK_NAMES=dict(delete='删除',update='更新',replace='记录替换',zero='置零')


def audit():
    rows=run.read(ROOT/'reports/rp1_image_payload_v3/candidate_mechanism_audit.json')
    completion={
        run.methods.HUANG:('接收方重新聚类；原文未展开的Regulate、阈值和映射已声明补充；私有初始中心含4个原值向量。','聚类＋十进制奇偶'),
        run.methods.HU:('原文编码表述有冲突；选择可逆XOR路线，采用SHA256序列；单字段定位、约束回退及默认0视图分列。','变动字段＋约束回退＋低位写入'),
        run.methods.ZHOU:('实现BCH(7,4)数值核心；64信息位编码112位；头部增加密钥派生标识；未实现TTP/重复嵌入所有权仲裁。','头部定位＋BCH纠错的数值核心'),
        run.methods.SARD:('单字段、MSB异或、单个低位补偿；恢复轴和遍历顺序是声明补充，与Gort不等价。','单字段＋MSB异或＋单低位补偿'),
        run.methods.DCT:('原文确认分组排序和DCT符号规则；字段/中频坐标/归一化明确补充；检测保持原分组数。','关系表分组＋DCT系数符号')}
    checks=[]
    for row in rows:
        candidate=row['candidate']; name=CANDIDATES.get(candidate)
        if not name:
            row['source_evidence']='reports/rp1_image_payload_v2/mechanism_crosswalk.md' if candidate!='Gort2017' else 'reports/rp1_image_payload_v1/candidate_mechanism_audit.md'
            continue
        code='Huang2009' if candidate=='Huang2009-cluster' else 'DCT2010' if candidate=='DCT2010-relational' else candidate
        preflight=run.read(P/'sources'/f'{code}_preflight.json')
        assert preflight['verdict']=='PASS' and run.sha(ROOT/preflight['file'])==preflight['sha256']
        detail,family=completion[name]
        row.update(implementation=name,decision='implemented_full_source_declared_adaptation',
            evidence_level='full_original_text_and_rendered_algorithm',full_algorithm_available=True,
            source_has_underspecified_subroutines=True,full_original_system_reproduced=False,
            source_evidence='reports/rp1_image_payload_v4/mechanism_crosswalk.md',
            primary_source=preflight['file'],primary_source_sha256=preflight['sha256'],primary_source_pages=preflight['reader_page_count'],
            primary_or_metadata_url=row['source_url'],verified_progress=detail,family=family,
            unresolved_details='原文已取得；未规定子函数的补充及不实现能力见适配说明：'+detail,
            adaptation_plan=detail,current_evaluation='21datasets; Hydraulic4attacks5levels3repeats',
            count_as_new_independent_baseline=True,scope_eligible=True,
            counting_unit='distinct declared method identity; related families, not independent mechanism inventions')
        checks.append(dict(candidate=candidate,method=name,pdf=preflight['file'],sha256=preflight['sha256'],
            pages=preflight['reader_page_count'],pdf_preflight='PASS',evidence='full text plus algorithm-page rendering',
            implementation_boundary=detail))
    review.csvwrite(P/'candidate_mechanism_audit.csv',rows)
    run.write(P/'candidate_mechanism_audit.json',rows)
    run.write(P/'sources/source_verification.json',dict(status='verified_with_declared_adaptations',sources=checks,
        unresolved_access=0,claim_boundary='source acquisition complete; unspecified subroutines remain declared engineering choices, not source facts'))
    return checks


def plots(rows):
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#1764ab','#d07114','#24845d','#9b50a4','#c64146']
    fig,axes=plt.subplots(2,4,figsize=(14,6),sharex=True,sharey=True)
    for col,a in enumerate(attack.ATTACKS):
        axes[0,col].set_title(a.title())
        for name,color in zip(run.NAMES,colors):
            rr=sorted((r for r in rows if r['method']==name and r['attack']==a),key=lambda r:r['nominal_percent'])
            for ax,field in zip(axes[:,col],('detection_pass','full_message_recovered')):
                ax.plot([r['nominal_percent'] for r in rr],[r[field]/3 for r in rr],'-o',label=SHORT[name],color=color,markersize=4,linewidth=1.3)
                ax.set_xticks(attack.LEVELS);ax.set_ylim(-.05,1.05);ax.grid(alpha=.2)
        axes[1,col].set_xlabel('Nominal intensity (%)')
    axes[0,0].set_ylabel('Detection checks passed / 3')
    axes[1,0].set_ylabel('Full message recovered / 3')
    h,l=axes[0,0].get_legend_handles_labels()
    fig.suptitle('Hydraulic: fixed inputs and thresholds; 3 paired credential repeats',y=.99)
    fig.legend(h,l,ncol=5,loc='upper center',bbox_to_anchor=(.5,.95),frameon=False)
    fig.tight_layout(rect=(0,0,1,.87))
    for ext in ('png','pdf'):fig.savefig(P/f'robustness_curves.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)


def report(summary,rows,attacks,sources):
    new=[r for r in rows if r['method'] in run.NAMES]
    loc=run.read(P/'failure_localization.json')
    catalog=run.read(ROOT/'baselines_paper/catalog.json')
    lines=['# 五项数值水印适配：全数据集比较、单数据集鲁棒性与文献归档','',
        '日期：2026-10-25。', '',
        '**五篇原文已核查并实现声明的数值适配，新增5×21＝105个方法—数据集组合。** 完成735份开发/校准/验证记录，其中315份为正式验证；Hydraulic复用15份验证成品，新增300条攻击评价。', '',
        '| 交付 | 当前结果 |','|---|---|',
        '| 方法范围 | 34项直接数值水印适配＋5项零水印；图像只作为消息，不是受保护数据 |',
        '| 数据与覆盖 | 21数据集；直接714＝590已评价＋124不兼容＋0待评价；零水印105＝98已评价＋7编码退化 |',
        '| 合并比较 | 8项图像消息数值适配＋Li2005对照，共189行；其中84行直接复用 |',
        '| 全项目索引 | 819个方法—数据集组合；此前714行的全部原字段保留 |',
        '| 鲁棒性 | 仅Hydraulic；本轮5方法×4攻击×5强度×3重复＝300条；复用60份无水印处理对照，未重新嵌入 |',
        '| 文献归档 | 28份论文/学位论文PDF＋1份作者履历；迁移24份旧文件，原位置保留同字节相对符号链接 |', '',
        '[189行分组主表](grouped_comparison.csv) · [105行新增方法表](new_methods_comparison.csv) · [819行全项目索引](current_formal_index.csv) · [8项方法攻击合并表](robustness_all8_methods.csv) · [范围v8](../../configs/rp1/numerical_scope_v8/method_scope.json) · [论文目录](../../baselines_paper/README.md)', '',
        '“已评价”包含失败。39是适配方法身份数，不是39个完全不同的底层机制，也不是39篇论文全系统的严格复现。原8项候选均已有可运行适配；其他历史候选的状态不会因此自动改变。', '',
        '## 原文依据与实现边界','',
        '| 方法 | 本轮核查后保留的关键机制及边界 |','|---|---|']
    for s in sources:
        link='../../'+quote(s['pdf'],safe='/')
        lines.append(f"| [{SHORT[s['method']]}]({link}) | {s['implementation_boundary']} |")
    lines += ['',
        '五篇PDF均通过结构完整性预检；正文与算法页图像已核对。[逐规则来源—实现对照](mechanism_crosswalk.md)在正式实验前冻结，列出原文规定、未展开子函数及工程补充。Hu正文的XOR编码与伪代码不可逆哈希表述不一致，本适配选择可逆路线；不将两者混称为原文唯一算法。', '',
        '**Huang需要私有初始中心，含4个输入数值向量。** 主表按“需要原值片段辅助信息”单独标记，`original_access=False`仅指检测时不加载完整原数据，不能解释成不使用任何原值信息。Zhou保存64信息位、112编码位及86字节可由密钥重建的头凭据，不隐藏纠错和辅助信息开销；未实现TTP登记/仲裁，也不声称抵抗重复嵌入的所有权攻击。', '',
        '## 共同实验条件','',
        '沿用21个数据集已冻结的数值表示、公开ID、字段范围、输入划分、固定任务模型和“最多10整数刻度且受1%训练标准差限制”的字段预算。每项每数据集1次开发、3次校准、3次验证，消息为8×8二值形式的64位随机信息；不按验证成绩调整参数。Zhou编码位数为112，其余为64。', '',
        '主视图保留观测多数票的缺失/平票；Zhou主视图含BCH纠错但不含图像去噪。原文默认值或图像恢复流程适配视图另存、另校准，不能择优混报。Hu默认0在编码消息空间处理，然后解码。随机8×8消息不是原论文的大幅结构化标志图，关于图像恢复的结论限定于本消息设置。', '',
        '检测阈值只由3次校准的负例最大值确定，每次使用39组负凭据；验证每次59组，每组取错误密钥下干净/水印数据及错误消息的最不利分数。检查正确凭据接受、原始及其他内容拒绝、错误凭据条件上界；三次是同一输入上的凭据重复，不能称三个独立数据样本或总体误报率保证。Huang负例固定初始中心，仅改变映射密钥，其条件单列。', '',
        'Li2005只复用历史结果，64位消息由其买方编码生成，与其余8方法消息内容不相同；其他旧方法具有各自历史协议。本表保留差异，不将819行解释成完全相同条件下的全局排名。', '',
        '## 基础检测与消息恢复','',
        '| 新增方法 | 三次均检测通过 /21 | 原文流程适配视图检测 /21 | 三次均完整恢复 /21 | 检测且完整恢复 /21 | 原文流程适配视图完整恢复 /21 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in summary['by_method'].items():
        lines.append(f"| {SHORT[name]} | {s['detection_all3']} | {s['native_detection_all3']} | {s['full_message_all3']} | {s['joint_detection_and_full_all3']} | {s['native_full_message_all3']} |")
    lines += ['', '下表每格为“通过检测次数／完整恢复次数”，分母分别为3；使用共同主视图。', '',
        '| 数据集 | Huang | Hu | Zhou核心 | Sardroudi | DCT |','|---|---:|---:|---:|---:|---:|']
    for did in run.DATASETS:
        rr=[next(r for r in new if r['dataset']==did and r['method']==name) for name in run.NAMES]
        lines.append(f"| {did} {rr[0]['dataset_name']} | "+' | '.join(f"{r['detection_pass']}/{r['full_message_recovered']}" for r in rr)+' |')
    lines += ['',
        '完整消息恢复与检测检查是两种结果：消息正确仍可能因错误凭据接受而不通过检测；检测分数过阈值也不保证64位全部恢复。Sardroudi和Zhou在随机消息上增加图像后处理后，完整恢复结果下降；这是图像先验与本消息设置不匹配的边界，不能据此否定结构化图案上的恢复作用。', '',
        '## 任务影响与成本','',
        f"新增315份验证成品中，字段检查通过{sum(r['field_check_pass'] for r in new)}/315，预算检查通过{sum(r['budget_check_pass'] for r in new)}/315。全部21个数据集复用了各自原始任务及模型；Shuttle和Gas另复用既有补充模型得到30条评分，没有新增训练。", '',
        '主表逐配置同时保存原始任务、仅表示转换对照、水印任务、受影响评分位置、标签/概率变化、嵌入与检测时间、公开ID字节数、私有辅助信息、消息量及编码量。不同单位的任务误差不跨数据集平均；分类ID不计算距离。', '',
        '| 方法 | OISST MHW成员变化（三次，网格点日） | OISST DHW受影响位置RMSE（三次，℃·周） | Forest CoverType标签变化（三次） | PTB-XL标签判断变化（三次） |',
        '|---|---|---|---|---|']
    for name in run.NAMES:
        d={r['dataset']:r for r in new if r['method']==name}
        mhw=' / '.join(str(t['mhw_membership_changed']) for t in d['D04']['task_changes'])
        dhw=' / '.join(f"{t['dhw_affected_rmse_C_weeks']:.4g}" for t in d['D04']['task_changes'])
        forest=' / '.join(str(t['class_flips']) for t in d['D24']['task_changes'])
        ecg=' / '.join(str(t['multilabel_decisions_changed']) for t in d['D20']['task_changes'])
        lines.append(f'| {SHORT[name]} | {mhw} | {dhw} | {forest} | {ecg} |')
    lines += ['',
        'PTB-XL沿用模型保存的各标签阈值，标签未变不代表预测概率完全相同。全评价集含未修改样本，时间窗口按实际依赖确定受影响位置；Gas基线能力和Shuttle子集类别覆盖的既有局限保留。任务变化小不能自动判为科学可用；检测失败且没改变数据也不能算适用成功。', '',
        '[30条补充模型配对结果](supplemental_task_comparison.csv) · [原任务基线质量审查](../rp1_task_quality_audit_v1/report.md)', '',
        '## 失败阶段与适用边界','',
        '对全部315份验证结果核对分数、阈值及成品哈希；每个配置只选重复0重新嵌入、提取、执行任务，共105次核对，未重复跑负例扫描。投影前后信息仅对这105份重算，其他重复保留成品诊断。', '',
        '| 方法 | 当前直接观察到的边界 |','|---|---|']
    for name in run.NAMES:
        ll=[r for r in loc if r['method']==name]
        if name==run.methods.HUANG:
            msg=f"63次验证中，{sum(r['cluster_assignment_changed'] for r in ll)}次簇成员改变、{sum(r['cluster_allocation_changed'] for r in ll)}次簇间消息长度分配改变。重新聚类和分配是同步风险；仅成员变动也可能仍完整恢复，不能只凭变动就断言失败。"
        elif name==run.methods.HU:
            msg=f"{sum((r['rejections'] or 0)>0 for r in ll)}次验证发生字段/预算回退；主表保留回退后检测与任务结果。小输入时消息覆盖和默认填值也可能影响负例。"
        elif name==run.methods.ZHOU:
            msg='同一64信息位需要112编码位，小输入可能不足以形成唯一可解码字；纠错后与图像去噪后分别计分。未把常规记录替换当作TTP所有权攻击验证。'
        elif name==run.methods.SARD:
            msg='绝对值的二进制位数必须大于6才参与；单字段资格检查、MSB变化及低位补偿影响提取。图像补全产生的推断位另计。'
        else:
            msg='m=16时g=ceil(n/16)；小输入g<64限制可覆盖消息位置。DCT逆变换舍入、低位截断及公共投影可进一步损失信息，不能把所有失败都归因于容量。'
        lines.append(f'| {SHORT[name]} | {msg} |')
    lines += ['', '[315条失败阶段定位](failure_localization.csv)同时保留实际修改数、消息覆盖、聚类分配、推断位与投影前后分数。上述是本实现和参数的条件边界，没有通过增大输入或调参掩盖失败。', '',
        '## Hydraulic常规攻击','',
        '只使用同一组64个完整周期，每周期60×4数值。删除和记录替换以完整周期为单位；更新、置零按数值单元统计。名义强度10/30/50/70/90%，实际比例另存。公开ID保留；删除同步删除对应ID，DCT检测仍使用原分组数；Huang沿用私有初始中心但重新聚类。', '',
        '更新值来自训练数据的同字段值池；替换来自不重叠开发数据的完整周期及对应标签，保留目标ID；置零直接写0，不额外修复。继承原阈值和各自后处理阈值，不根据攻击结果重新校准。攻击后任务与同样处理后的无水印对照配对，分离处理本身与水印的增量影响。', '',
        '| 方法 | 攻击 | 10% | 30% | 50% | 70% | 90% |','|---|---|---:|---:|---:|---:|---:|']
    for name in run.NAMES:
        for a in attack.ATTACKS:
            rr=sorted((r for r in attacks if r['method']==name and r['attack']==a),key=lambda r:r['nominal_percent'])
            lines.append(f'| {SHORT[name]} | {ATTACK_NAMES[a]} | '+' | '.join(f"{r['detection_pass']}/{r['full_message_recovered']}" for r in rr)+' |')
    lines += ['', '每格仍为“检测通过次数／完整恢复次数”，分母分别为3。', '',
        '![Hydraulic攻击曲线](robustness_curves.png)', '',
        '曲线不要求单调：消息、记录选择及负例检查均可能改变通过状态。失败也保留；这些是单数据集、固定输入与参数下的结果，不推广成方法普遍鲁棒性排名。未对零水印增加攻击实验。', '',
        '[本轮100行攻击主表](robustness_main_table.csv) · [300条明细](robustness_validation_details.csv) · [8方法160行合并表](robustness_all8_methods.csv)', '',
        '## 归档与复核','',
        '旧PDF集中至baselines_paper，短文件名尽量展开；已退出范围的Physics-aware、TabWak放在historical_out_of_scope，作者履历放在reference_materials并标明不是论文。论文收录不自动增加baseline。旧路径改成相对符号链接，冻结协议仍读相同字节；实验图表、软件图标和正文提取文本保留原用途目录。', '',
        '[文献清单](../../baselines_paper/README.md) · [原路径—新路径—SHA256清单](../../baselines_paper/catalog.json) · [8候选机制登记](candidate_mechanism_audit.csv) · [来源核查](sources/source_verification.json)', '',
        '10项机制测试已通过；735份基础记录和300份攻击记录完成哈希与评分检查，105配置重新嵌入/检测/任务核对，40个攻击边界点重新检测/评分，60份处理对照复用。新旧全项目索引逐字段比较，714行历史字段保持原值。', '',
        '[基础核对记录](../../results/rp1_image_payload_v4/coverage_verification.json) · [攻击核对记录](../../results/rp1_image_payload_v4/robustness_verification.json) · [最终交付检查](../../results/rp1_image_payload_v4/delivery_checks.json)', '',
        '## 后续只补能区分解释的证据','',
        '本轮五项基础覆盖和既定Hydraulic攻击已完成，不再批量重跑。后续如研究图像恢复，应先明确结构化图案与随机消息的比较问题，再选少量代表配置；如研究DCT容量或Huang同步，应依据本轮实际失败选择输入规模/分配条件对照。独立数据、训练用途或多预算证据尚未为这五项新增，不沿用旧方法结论。Zhou完整TTP系统属于额外能力范围，当前不计作完成。', '']
    (P/'report.md').write_text('\n'.join(lines),encoding='utf-8')


def entries():
    files=['CURRENT.md','docs/RP1_Benchmark_Overview_Current.md','docs/RP1_Benchmark_Master_Plan.md',
        'docs/RP1_Evaluation_Design_v1.md','docs/RP1_Applicability_Conditions_Current.md','docs/Project_Architecture_Current_v6.md']
    for f in files:
        path=ROOT/f;prefix='' if path.parent==ROOT else '../'
        body=f'''<!-- image-payload-numeric-v4 -->
**当前更新：五篇原文已核查，五项数值适配完成21数据集比较及Hydraulic攻击评价；文献集中归档。**

当前34项直接数值水印适配＋5项零水印，21数据集。直接714＝590已评价＋124不兼容＋0待评价；零水印105＝98已评价＋7编码退化。新增105组合、735份开发/校准/验证记录；Hydraulic复用15份成品和60份处理对照，新增300条攻击评价，没有新增攻击用嵌入或模型训练。

[本轮报告]({prefix}reports/rp1_image_payload_v4/report.md) · [189行分组表]({prefix}reports/rp1_image_payload_v4/grouped_comparison.csv) · [819行全项目索引]({prefix}reports/rp1_image_payload_v4/current_formal_index.csv) · [8方法攻击合并表]({prefix}reports/rp1_image_payload_v4/robustness_all8_methods.csv) · [原文与适配规则]({prefix}reports/rp1_image_payload_v4/mechanism_crosswalk.md) · [范围v8]({prefix}configs/rp1/numerical_scope_v8/method_scope.json) · [文献目录]({prefix}baselines_paper/README.md)

Huang包含4个原始中心向量辅助信息；Zhou仅实现BCH数值嵌入/提取核心，64信息位对应112编码位，不包含TTP仲裁。Hu原文冲突和其余未展开子函数均有明确适配说明。检测、完整消息、图像后处理与任务影响分列，失败保留；39项是方法适配身份数，不表示39个完全不同机制或原论文全系统复现。

实现、执行、协议、成品、报告依次位于`src/watermark/benchmark/image_payload_v4.py`、`scripts/rp1/*image_payload*v4.py`、`configs/rp1/image_payload_v4/`、`results/rp1_image_payload_v4/`、`reports/rp1_image_payload_v4/`。28份论文/学位论文PDF和单列的1份作者履历集中在`baselines_paper/`，旧路径保留同字节符号链接。下方“五篇待原文”等仅为历史状态；本次5项全文已到齐，8项候选均有可运行适配。
<!-- /image-payload-numeric-v4 -->

'''
        old=path.read_text();old=re.sub(r'<!-- image-payload-numeric-v4 -->.*?<!-- /image-payload-numeric-v4 -->\n*','',old,flags=re.S)
        first,sep,rest=old.partition('\n');path.write_text(first+'\n\n'+body+rest.lstrip('\n'),encoding='utf-8')
    return files


def checks(files):
    run.lock();attack.lock()
    old=review.csvread(ROOT/'reports/rp1_image_payload_v3/current_formal_index.csv')
    current=review.csvread(P/'current_formal_index.csv')
    assert len(current)==819 and len({(r['dataset'],r['method']) for r in current})==819
    for a,b in zip(old,current):
        for k,v in a.items():assert b[k]==v,(a['dataset'],a['method'],k)
    assert len({r['method'] for r in current})==39
    assert len({r['dataset'] for r in current})==21
    archive=run.read(ROOT/'baselines_paper/catalog.json');moved=0
    for row in archive:
        src,dst=ROOT/row['original_path'],ROOT/row['canonical_path']
        assert run.sha(src)==run.sha(dst)==row['sha256']
        if src!=dst:
            assert src.is_symlink() and src.resolve()==dst.resolve();moved+=1
    assert moved==24
    links=0
    for path in [P/'report.md',P/'mechanism_crosswalk.md',ROOT/'baselines_paper/README.md']:
        for dest in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if dest.startswith(('https:','http:')):continue
            target=(path.parent/unquote(dest)).resolve()
            if target.name=='delivery_checks.json':continue
            assert target.exists(),(path,dest);links+=1
    tracked=[p for p in P.rglob('*') if p.is_file()]+[ROOT/'configs/rp1/numerical_scope_v8/method_scope.json',Path(__file__),ROOT/'scripts/rp1/review_image_payload_v4.py']
    run.write(O/'delivery_checks.json',dict(status='verified',index_rows=819,preserved_previous_rows=714,new_rows=105,
        archive_files=len(archive),research_publications=sum(r['source_type']=='research_publication' for r in archive),migrated_paths_verified=moved,
        pdf_preflights_pass=5,new_candidate_access_pending=0,links_checked=links,updated_entry_files=files,
        coverage_integrity=run.read(O/'coverage_verification.json'),robustness_integrity=run.read(O/'robustness_verification.json'),
        output_hashes={str(p.relative_to(ROOT)):run.sha(p) for p in tracked}))
    print('DELIVERY_VERIFIED:819 rows;714 preserved;105 appended;24 old PDF paths verified',flush=True)


if __name__=='__main__':
    s=run.read(O/'summary.json');rows=run.read(P/'grouped_comparison.json');attacks=run.read(P/'robustness_main_table.json')
    sources=audit();plots(attacks);report(s,rows,attacks,sources);files=entries();checks(files)
