"""Generate a design brief only; never load datasets or run experiments."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import shutil
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_utility_scope_20261114_v1'
TITLE = '正常用途评价范围、核心任务与数据覆盖要求'
SOURCE = ROOT / 'baselines_paper/数据集水印/数值型数据水印的正常用途保持评价思路_20261114.md'

def rows(headers, values):
    return [dict(zip(headers, v)) for v in values]

SCOPE = rows(['范围项', '本轮设计', '评价或实施规则'], [
    ('研究问题', '数值型数据加入水印后，原有用途的结果和任务质量改变多少？', '数据性质保持与下游用途保持分开；有应用容差依据时再判断用途是否满足要求。'),
    ('评价对象', '表格数据、时间序列数据、网格数据中的可修改数值输入。', '标签、监督目标、坐标、时间索引、身份标识及受保护类别字段固定；预测目标保留原始副本。'),
    ('主比较条件', '原始数据与嵌入水印并保存重读后的数据。', '核心比较不叠加攻击。共同记录保存格式和数值转换；存在格式转换时区分总变化与嵌入增量。'),
    ('S1 模型输入用途', '原始数据建立模型；模型固定后分别处理原始评价输入和含水印评价输入。', '预处理参数、特征规则、阈值和模型参数固定；按变化后的输入重算特征。'),
    ('S2 训练用途', '用原始训练输入和含水印训练输入分别训练，在同一干净评价集评分。', '按拟定研究范围保留训练用途。覆盖哪些输出类型由要支持的结论决定；撤回类别判定和连续输出各一项的预设配额。'),
    ('S2 控制条件', '两分支共享划分、监督目标、算法配置、训练预算及随机配置。', '配置先在原始开发数据确定；预处理按相同规则在各自训练输入上拟合。水印分支不重新搜索超参数，评价集不参与拟合。'),
    ('S3 程序输入用途', '固定公式、数值程序及外部参照，分别处理原始输入和含水印输入。', '数据拟合的基底、正常参考库或气候参照也须固定；按输入求解的系数和输出允许改变。'),
    ('评价视角', '任务性能变化与任务输出保持。', '有真实目标时分别比较任务质量与输出；只有固定程序参照时报告输出变化。同任务两视角不重复算用途覆盖。'),
    ('结论层级', '变化描述；有依据的用途合格判断。', '先核验原始任务质量。没有应用容差时报告实际变化，不预设通用百分比门槛。'),
    ('本轮边界', '论证评价范围、任务必要性和数据覆盖要求。', '先完成任务必要性审查，再进入下一轮数据集与算法筛选；不增加指标，不修改现有准入结论，不运行实验。'),
    ('暂不纳入核心', '攻击后的用途、训练与评价输入同时含水印、去水印后的恢复用途，以及图和非结构网格用途。', '这些情形单独立项；不与当前主对照合并，也不由当前结果推断。'),
    ('执行约定', '未来每个固定条件执行一次；本轮执行次数为零。', '原始与含水印训练分支属于两个对照条件，各拟合一次；可复用配置一致的原始基线。不增加重复种子，不估计随机训练成功概率。'),
])

TASKS = rows(['编号', '候选任务', '输入与输出', '覆盖作用', '评价参照', '适用场景'], [
    ('C01', '样本类别判定', '样本的数值属性或信号窗口 → 单个或多个类别。', '检查离散判断是否改变；以样本为评分单元，与连续事件目录分开。', '真实类别；原始输入的预测输出。', 'S1或S2；是否必选见必要性审查。'),
    ('C02', '连续属性估计', '已知属性 → 同一对象的未知连续属性。', '检查跨属性映射；目标不在未来，也不是同一数值场的缺测位置。', '独立测量或可信模拟目标；原始预测输出。', 'S1；可承担S2的连续输出覆盖。'),
    ('C03', '未来数值预测', '预测时已知的历史信息 → 未来数值。', '检查时间外推；单步、多步、单点与完整场是任务子型。', '原始未来观测或模拟真值；原始预测输出。', 'S1；可承担S2的连续输出覆盖。'),
    ('C04', '缺测数值场重建', '同一时刻或状态的部分观测 → 未观测位置的数值。', '检查利用空间信息恢复缺测场的能力；不与未来预测重复。', '保留的完整原始场；固定非观测位置评分。', 'S1或S3，按后续选定实现登记；本轮不指定算法。'),
    ('C05', '连续事件识别', '有序观测 → 满足条件的事件成员、区间或事件目录。', '检查局部变化经持续时间与合并规则形成事件的影响；逐点分类不能替代事件结构评价。', '固定领域程序的原始输出；有独立事件标注时另评价质量。', '固定程序属于S3；学习式实现按S1或S2登记。'),
    ('C06', '领域派生量计算', '带单位的观测及领域参照 → 有明确用途的派生物理量或业务量。', '检查空间变化或跨时段累积形成的实际结果；必须说明派生量用于什么决策或分析。', '固定程序的原始输出；如有独立参考则同时评分。', 'S3；普通均值、固定倍数累计及输入差不单独充当核心用途。'),
])

COVERAGE = rows(['覆盖维度', '必须覆盖或登记', '增强覆盖', '边界与理由'], [
    ('任务与场景', '拟定范围包括S1、S2、S3，各场景的结论须有对应对照；按明确用途决定任务集合。', '在同一任务中增加具有明确差异的数据条件。', '撤回六项全部必选及训练任务数量配额；候选数量不代表覆盖完整，必要性审查未通过前不确定最终任务清单。'),
    ('数据结构', '全套覆盖表格数据、时间序列数据、网格数据。', '三维网格、非规则采样、不同采样间隔。', '按实际评价数据归类；网格可静态或时变。图、非结构网格和点集不纳入本轮核心范围。'),
    ('数值语义', '同时覆盖有数量意义的整数与连续量；逐字段登记单位、精度、范围和可修改性。', '明显不同的数值尺度、动态范围和零值比例。', '类别编码即使存为整数也不等于可修改的整数数值；不能靠转型制造类型覆盖。'),
    ('关系结构', '时间序列任务实际利用时间顺序；至少一个网格任务实际利用空间邻接或观测布局。', '同一任务中显式使用时空关系。', '仅保存坐标或把多个位置拼在一起，不算已检验空间关系的用途。'),
    ('输出形式', '每个已选用途登记离散或连续输出及其组织形式；需支持的结论决定哪些形式必须覆盖。', '多标签、多目标、多步预测和方向角。', '空间场与事件目录不再自动列为必覆盖；输出形式不另算独立用途，角度不能用普通差值。'),
    ('作用机制', '每项说明数据特征如何进入用途流程，以及为何现有任务不能提供同一证据。', '围绕实际用途检查阈值附近、低幅值或极值区域。', '机制用于解释任务必要性，不能仅凭计算敏感就新增任务；敏感位置按原始数据预先规定，保留完整评价集。'),
    ('数据来源与参照', '每项有公开可追溯来源和明确参照；记录实测或模拟属性。', '对相同用途增加不同来源的验证。', '实测与模拟不强制一一配对；模拟数据的结论限定为相应模拟任务。'),
    ('划分与质量', '登记训练、开发、评价样本数及分组单位；原始用途具备可解释的质量参照。', '高维小样本、不平衡类别或缺测数据。', '未来预测按时间；同主体、同轨迹及空间相关样本采用与泛化目标匹配的划分。具体阈值下一轮依据任务落实。'),
    ('字段约束', '每项登记有限值、范围、整数性及受保护字段等适用约束。', '比例、非负量、和约束、物理关系或角度周期性。', '训练监督目标与评分真值保持原值；水印造成的无定义输出不得从评分记录中静默删除。'),
    ('实施条件', '数据版本、许可、获取方式、参考程序和计算预算必须可落实。', '可复用的固定模型或小规模参考实现。', '下一轮据此准入；本轮不因已有代码便利而认定某数据集应保留。'),
])

EXTRA = rows(['项目', '定位', '处理原则'], [
    ('聚类与正常参考异常检测', '其他候选用途', '与六项候选使用同一必要性审查，不预先认定优先级更低；根据研究目标与独特覆盖决定是否纳入。'),
    ('多标签、多目标、多步预测', '任务子型', '根据用途增加输出结构覆盖，不按子型数量重复扩大任务证据。'),
    ('差分、排序、Top-K、统计量', '诊断项或有条件的用途', '用于解释变化；有独立使用目的、参照和评分规则时才升级为用途任务。'),
    ('数据性质、BER及数据失真', '已有评价维度', '沿用现有指标体系；不与核心下游用途重复计数，不扩充本轮指标数量。'),
])

REFS = rows(['文献', '核对位置', '可采用的思路', '迁移边界', '来源'], [
    ('Did You Train on My Dataset', '§4.2.4、表2', '比较原始与水印数据训练出的模型在原任务上的表现。', '借用对照设计；不照搬后门验证机制、重复试验或任务准确率阈值。', 'https://kdd.org/exploration_files/p43-watermark_Dataset_KDD_Exploration_.pdf'),
    ('Domain Watermark', '§5.1、表1', '区分正常任务准确率与验证行为的有害程度。', '无害性具有该论文的行为定义，不能直接推广为科学数值用途全面保持。', 'https://proceedings.neurips.cc/paper_files/paper/2023/file/aa6287ca31ae1474ea802342d0c8ba63-Paper-Conference.pdf'),
    ('EntropyMark', 'CVPR官方摘要、补充材料符号表', '保留预测结果与改变置信度是不同要求；支持区分输出一致性和任务性能。', '本轮核对范围为摘要及补充材料相关说明；不将其结论推广为数值预测或物理量不变。', 'https://openaccess.thecvf.com/content/CVPR2025/html/Sun_EntropyMark_Towards_More_Harmless_Backdoor_Watermark_via_Entropy-based_Constraint_for_CVPR_2025_paper.html'),
    ('A General Framework for Data-Use Auditing', '§6.1.2；§6.3、表8', '用下游任务评价表征用途；区分微调收益与水印净影响。', '表8的微调前后比较不能单独隔离水印影响，需同条件原始数据训练对照。', 'https://arxiv.org/html/2407.15100v3#S6'),
    ('Dataset Watermarking with Provable Black-Box Detection', '§5.3、表5；v2预印本', '固定基础模型，比较原始与水印评测数据上的表现。', '原实验为文本基准用途；本项目迁移其固定模型输入对照，不迁移文本指标。', 'https://arxiv.org/html/2605.06865v2#S5.SS3'),
])

JUSTIFICATION = rows(['拟支持的结论或范围', '需要的证据', '依据', '不能由此推出的要求'], [
    ('数据可以继续作为既有模型输入', 'S1：同一模型对原始与含水印输入的配对比较。', '源文档第2、4节明确该用途；这是拟定研究范围。', '不能仅凭固定模型结果声称训练用途保持，也不能据此要求所有六项任务。'),
    ('数据可以继续用于模型训练', 'S2：原始与含水印训练分支，在同一干净评价集评分。', '源文档第4节；组会04:24由学生介绍过两种场景，并非导师逐项指定。', '不能只比较微调前后；不能自动要求分类、回归各一个或更多任务。'),
    ('数据可以继续用于指定计算或分析', 'S3：明确实际用途，固定程序、参数与参照，比较其输出。', '源文档第2、4、6节；导师09:24要求限定领域或说明领域代表性。', '尚未限定领域和具体计算时，不能宣布事件识别和派生量计算都必选。'),
    ('覆盖表格、时间序列、网格数据', '每种已声明结构有可执行用途，且任务实际使用所声称的时间或空间关系。', '用户确定三类名称；导师05:47—07:21要求数据特征、任务与算法相匹配。', '时间序列不必只能预测，网格不必只能重建；数据格式不能决定唯一任务。'),
    ('覆盖不同数值特征', '明确整数、连续量及字段约束如何影响水印与实际用途。', '导师06:48明确提到整数、浮点数及其他数据特征。', '不能把浮点数组当作连续语义，也不能把特征数目直接换成任务数目。'),
])

AUDIT = rows(['编号', '候选任务', '何时成为必要任务', '省略后缺少的结论', '与其他任务的关系', '数据必须具备的特征'], [
    ('C01', '样本类别判定', '研究明确评价样本分类用途时。', '不能回答类别判断或分类训练质量是否保持。', '证明离散输出用途；仅声明模型输入用途时，也可选择其他真实任务。', '有意义的样本单元、可信类别标签、可修改数值输入及防泄漏分组。'),
    ('C02', '连续属性估计', '研究明确评价同一对象的连续属性估计时。', '不能回答该属性估计用途是否保持。', '与C03共享连续输出，但对应不同使用问题；只为增加连续输出覆盖时不必两者都选。', '可用预测属性、独立连续目标、单位及对象分组；目标不在未来。'),
    ('C03', '未来数值预测', '研究明确评价未来预测用途时。', '不能声称未来预测能力保持。', '分类或事件任务可以覆盖其他时间序列用途，但不能替代未来预测证据。', '真实时间顺序、预测时可用输入、独立未来真值、明确预测跨度与时间隔离。'),
    ('C04', '缺测数值场重建', '研究明确评价从部分观测恢复完整场时。', '不能声称缺测场恢复能力保持。', '其他空间计算也能检验网格用途；保留网格数据本身不足以推出必须重建。', '可保留的完整场真值、固定观测掩码、空间位置及非观测评分单元。'),
    ('C05', '连续事件识别', '选定领域中事件识别是需要保护的实际用途时。', '不能回答事件出现、持续或合并结果是否保持。', '具有阈值敏感性不等于必选；逐点标签与事件目录属于不同输出组织。', '有序且连续性明确的观测、有效参考期或标注、持续与合并规则、完整评分区间。'),
    ('C06', '领域派生量计算', '选定具体物理量或业务量，且其计算服务于明确用途时。', '不能回答该具体计算结果是否保持。', '这是一组候选计算，不能作为一个已落实任务；不得重复均值、输入误差或C05已覆盖的同一结果。', '公式所需输入、单位、坐标或时间间隔、边界及有效性规则、可复算参照。'),
])

ASSESSMENT = [
    '有参考价值。可作为用途评价的设计说明：它区分任务性能与输出保持，区分模型输入、训练数据和程序输入，并要求原始基线与用途容差有依据。',
    '文献支持对照设计，未提供六项任务全部必选的依据。上一版将六项候选直接列为最低要求，必要性论证不足，本版撤回该要求。',
    '本版补充结论与证据的对应关系，以及逐项任务必要性审查。六项保留为候选，最终核心任务集合尚未确定；领域用途的范围和代表性理由仍需在本阶段落实。',
    '学习式数据集水印论文常验证训练后模型的行为。本项目仍以原有数值水印及BER规则评价数据保护，仅借鉴用途对照设计。',
    '“冻结预处理”适用于固定模型输入比较。训练用途冻结的是拟合规则，各分支从各自训练输入拟合预处理参数；评价数据始终不参与拟合。',
]

PROTOCOL = [
    '任务先于数据集选择。先定义输入、输出、实际目的和参照，再检查候选数据的结构与数值特征；算法是实现属性，下一轮按同类任务制定共同选择规则。',
    '任务同时登记输出类型、输入与目标关系、实际使用目的。上一版六项混合了这些维度，不能直接当作同一层级的完整分类。',
    '同一任务可以兼具连续输出、未来预测和网格场等属性；通过统一任务定义去重，不以属性标签数量计算覆盖。',
    '同一任务可采用S1、S2两种场景，两场景分别报告；不把场景数、输出端点数或指标数当作独立用途数量。',
    'C06必须能说明派生量的使用目的，并明确公式、单位和参照。普通均值、固定倍数累计、同位置输入误差及无用途解释的Top-K不能据此进入核心。',
    '任务纳入前必须写清实际用途、对应研究结论、独特覆盖、不可替代性、参照和数据要求。省略某任务不影响已声明结论，且其证据可由其他任务提供时，不应列为必选。',
    '发现缺少必要结论的证据时补充任务；发现重复时合并；发现参照不足时更换任务或缩小对应结论。每次修改同步更新用途、任务和覆盖要求，不用改名称掩盖设计变动。',
    '任务必要性尚未论证完成，当前不进入具体数据集和算法筛选。先明确领域用途范围，再将逐项审查中的条件落实为选取决定。',
    '当前数据集与任务表描述已有实现。本说明是下一轮选取的设计依据，不将候选任务或新增训练场景写成已完成，也不覆盖现有登记。',
]

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    archive=OUT/'备查材料/v1'
    if not archive.exists():
        archive.mkdir(parents=True)
        for p in OUT.iterdir():
            if p.is_file():shutil.copy2(p,archive/p.name)
    immutable = [SOURCE, ROOT/'configs/rp1/task_metric_registry_v4_2.json', ROOT/'configs/rp1/metric_test_rules_v4_1.json', ROOT/'reports/rp1_metric_framework_20261112_v4/数据集与任务选取依据表.html']
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in immutable}
    tables = [('评价范围', SCOPE), ('候选任务', TASKS), ('数据覆盖要求', COVERAGE), ('其他候选与诊断', EXTRA), ('文献核对', REFS), ('结论与证据', JUSTIFICATION), ('任务必要性审查', AUDIT)]
    for old_name in ['核心任务.csv','补充与诊断.csv']:
        p=OUT/old_name
        if p.exists():p.unlink()
    for name, rr in tables:
        with (OUT/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            w=csv.DictWriter(f, list(rr[0]));w.writeheader();w.writerows(rr)
    payload = dict(version='v1.1', date='2026-11-14', status='必要性审查中；尚未进入数据集与算法筛选', research_question='数值型数据加入水印后，原有用途的结果和任务质量改变多少？', assessment=ASSESSMENT, scope=SCOPE, core_tasks=[], candidate_tasks=TASKS, necessity_audit=AUDIT, claim_evidence=JUSTIFICATION, coverage=COVERAGE, additional=EXTRA, protocol=PROTOCOL, references=REFS, selected_datasets=[], selected_algorithms=[], experiments_run=False, source_sha256=hashes)
    (OUT/'设计登记.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('framework_scope', ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables, filename=TITLE+'.xlsx', verification='workbook_verification.json')
    esc=html.escape
    def render(rr):
        head=''.join('<th>'+esc(k)+'</th>' for k in rr[0])
        body=''
        for r in rr:
            cells=[]
            for k,v in r.items():
                cells.append('<td>'+('<a href="'+esc(v,quote=True)+'">原文</a>' if k=='来源' else esc(v))+'</td>')
            body+='<tr>'+''.join(cells)+'</tr>'
        return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    sections='<section id="assessment"><h2>文档参考价值</h2>'+''.join('<p>'+esc(x)+'</p>' for x in ASSESSMENT)+f'<p><a href="{esc(str(SOURCE),quote=True)}">审阅原文</a></p></section>'
    for i,(name,rr) in enumerate(tables):
        sections+=f'<section id="s{i}"><h2>{name}</h2>'+render(rr)+'</section>'
    sections+='<section id="protocol"><h2>任务审查与修订规则</h2><ol>'+''.join('<li>'+esc(x)+'</li>' for x in PROTOCOL)+'</ol><p>进入下一阶段的条件：明确要支持的用途结论，每个纳入任务通过必要性审查，数据特征覆盖可追溯到用途。未完成这些条件，不按六项候选直接收集数据。</p></section>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f6f9;color:#243342;font-family:doc,'Microsoft YaHei',sans-serif;line-height:1.7}main{max-width:1500px;margin:auto;padding:24px}header,section{background:white;border:1px solid #dce4ec;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#000}h1{font-size:27px;margin:4px 0 16px}h2{font-size:21px;margin:0 0 16px}p{margin:8px 0 12px}small{color:#65798c}a{color:#245d8a}nav{display:flex;gap:18px;flex-wrap:wrap}li{margin:8px 0}.note{background:#edf4fa;border-left:4px solid #3977aa;padding:12px 16px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;min-width:900px}th,td{text-align:left;vertical-align:top;border:1px solid #dce4ec;padding:12px;min-width:100px}th{background:#edf3f8}tbody tr:nth-child(even){background:#f8fafc}#s1 td:first-child{white-space:nowrap}footer{font-size:13px;color:#65798c}@media(max-width:900px){main{padding:10px}header,section{padding:16px}h1{font-size:23px}}@media print{body{background:white}main{padding:0}nav{display:none}section{break-before:page;border:0;padding:0}.scroll{overflow:visible}table{min-width:0;font-size:11px}@page{size:A3 landscape;margin:12mm}}"""
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style></head><body><main><header><small>2026-11-14 · 用途评价设计 v1.1 · 必要性审查</small><h1>'+TITLE+'</h1><p>研究问题：数值型数据加入水印后，原有用途的结果和任务质量改变多少？</p><p class="note">已撤回“六项任务全部必选”的要求。六项现列为候选，并逐项说明纳入条件、不可替代的结论和数据要求。核心清单尚未确定，未进入数据集或算法筛选。</p><nav><a href="#assessment">文档审阅</a><a href="#s0">评价范围</a><a href="#s1">候选任务</a><a href="#s5">结论与证据</a><a href="#s6">必要性审查</a><a href="#s2">覆盖要求</a><a href="#protocol">修订规则</a><a href="'+TITLE+'.xlsx">下载Excel</a></nav></header>'+sections+'<footer>AI辅助整理；文献核对范围见文献表，项目设计与文献结论分别标明。源文档、当前任务表、指标规则和历史结果保持不变。<a href="设计登记.json">设计登记</a></footer></main></body></html>'
    (OUT/(TITLE+'.html')).write_text(page)
    (OUT/(TITLE+'_必要性审查版.html')).write_text(page)
    checks=[]
    def check(name, ok):
        checks.append(dict(check=name, passed=bool(ok)));assert ok,name
    check('六项候选任务编号唯一', [r['编号'] for r in TASKS]==['C01','C02','C03','C04','C05','C06'])
    check('候选未冒充已定核心任务',not payload['core_tasks'] and len(payload['necessity_audit'])==len(TASKS))
    check('撤回全部六项必选配额','C01—C06各至少一个合格实例' not in page and 'S2至少包含类别判定与连续输出各一项' not in page)
    check('未选择数据集和算法且未运行实验', not payload['selected_datasets'] and not payload['selected_algorithms'] and not payload['experiments_run'])
    check('来源与现有规则未改动',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
    check('无空白字段',all(str(v).strip() for _,rr in tables for r in rr for v in r.values()))
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,(name,rr) in enumerate(tables,1):
            x=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in x.findall('s:sheetData/s:row',ns)]
            check(name+' Excel回读一致',back==[list(rr[0])]+[list(r.values()) for r in rr])
            with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:check(name+' CSV回读一致',list(csv.DictReader(f))==rr)
    (OUT/'verification.json').write_text(json.dumps(dict(status='passed',checks=checks,experiments_run=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),core_tasks=0,candidate_tasks=len(TASKS),checks=len(checks),experiments_run=False),ensure_ascii=False))

if __name__=='__main__':
    build()
