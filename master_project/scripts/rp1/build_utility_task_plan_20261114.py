"""Build the source-backed task-selection report. No experiments or dataset access."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import re
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_utility_task_plan_20261114_v2'
TITLE = '正常用途任务选取方案_文献依据与取舍版'

def rows(headers, values):
    return [dict(zip(headers, v)) for v in values]

REFERENCES = rows(['编号', '来源', '核对位置', '支持的事实', '链接'], [
    ('R01', 'Thiyagalingam et al. Scientific Machine Learning Benchmarks, 2022', '§2.1；§2.3', '科学问题、数据和参考实现共同构成基准；文中列举分类、估计、聚类等科学用途。', 'https://arxiv.org/pdf/2110.12773'),
    ('R02', 'UCI：Breast Cancer Wisconsin (Diagnostic)；关联 Street et al., 1993', 'Dataset Information；Variables Table；Introductory Paper', '细胞核数值特征用于良恶性分类，标识与诊断标签另列。', 'https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic'),
    ('R03', 'Hong et al. Probabilistic energy forecasting: GEFCom2014 and beyond, 2016', '引言；§3', '能源预测服务规划与运行；该届竞赛评价概率预测。项目本轮只借用用途依据，暂按点预测规划。', 'https://robjhyndman.com/papers/gefcom2014.pdf'),
    ('R04', 'Manohar et al. Data-Driven Sparse Sensor Placement for Reconstruction, 2018', '摘要；Sea surface temperature (SST) 算例；图9—11', '少量观测结合数据基底重建高维场；海温算例区分训练快照与验证快照。', 'https://arxiv.org/pdf/1701.07569'),
    ('R05', 'Hobday et al. A hierarchical approach to defining marine heatwaves, 2016', '摘要；定义与建议部分；表2', '用海温、气候参照及持续时间规则识别海洋热浪，支持事件比较及生态影响研究。', 'https://wernberglab.org/wp-content/uploads/2013/03/2016_hobday-et-al-pio-mhw-definition.pdf'),
    ('R06', 'Wagner et al. PTB-XL, a large publicly available electrocardiography dataset, 2020', '摘要；数据说明及评估划分', '多导联心电记录及专家多标签支持自动心电判读研究。', 'https://www.nature.com/articles/s41597-020-0495-6'),
    ('R07', 'Henghes et al. Benchmarking and Scalability of ML Methods for Photometric Redshift Estimation, 2021', '摘要；期刊正文数据与评价说明', '由测光属性估计红移，以光谱红移作监督参照，属于同一对象的属性估计。', 'https://academic.oup.com/mnras/article/505/4/4847/6288434'),
    ('R08', 'NOAA Coral Reef Watch：Degree Heating Week 产品说明', '页面末尾产品解释', '累计近期热应激用于珊瑚白化风险监测；该量具有特定参考值和时间窗。', 'https://coralreefwatch.noaa.gov/product/5km/index_5km_dhw.php'),
    ('R09', 'Tarboton. A new method for the determination of flow directions and upslope areas in grid DEMs, 1997', '摘要；引言；方法', '地形网格支持水流方向与上坡汇水面积计算，用于水文分析。', 'https://hydrology.usu.edu/dtarb/96wr03137.pdf'),
    ('R10', 'The Tabula Muris Consortium. Single-cell transcriptomics of 20 mouse organs creates a Tabula Muris, 2018', '细胞类型比较；Extended Data Fig. 8；Methods 分类与变量选择；Data availability', '表达计数与细胞注释可支持类别研究；聚类发现群体关系另需生物学核验。', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC6642641/'),
    ('R11', 'Hundman et al. Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding, KDD 2018', '摘要', '航天遥测异常监测有实际运行目的及专家标注，包含预测与异常阈值环节。', 'https://arxiv.org/abs/1802.04431'),
    ('R12', 'Love, Anders, Huber：Analyzing RNA-seq data with DESeq2', '输入数据；设计公式；差异分析与结果解释', '用计数矩阵和实验设计检验差异表达；样本条件、重复与混杂关系影响推断。', 'https://www.bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html'),
    ('R13', 'Godahewa et al. Monash Time Series Forecasting Archive, 2021', '摘要', '预测基准按领域、频率、长度和缺测等数据特征组织比较，并提供共同基线。', 'https://arxiv.org/abs/2105.06643'),
])

# Each entry answers the five requested questions, then records evidence and a decision.
AUDIT = rows(['编号', '实际用途', '服务什么用途：使用者、输入与输出', '支持哪条研究结论', '省略会缺少什么', '其他任务能否替代', '需要什么数据条件', '水印如何进入流程与评价参照', '决定', '判断理由', '来源'], [
    ('A01', '数值特征支持的样本诊断', '诊断研究人员根据同一样本的数值测量，判定已有类别；细胞核特征判别良恶性是可核查实例。', '水印对已知类别判别质量、逐样本输出及分类训练用途的影响。', '缺少有真实类别参照的离散判别证据。', '连续预测不能替代类别误判评价；其他有可靠标签的样本分类可承担同一任务组。', '表格记录、可修改测量字段、固定类别标签、样本或主体标识；划分按主体防泄漏。', '分别修改评价输入或训练输入；标签固定。质量对标签评分，输出与原始分支逐样本比较。', '纳入 K1', '类别判断是明确用途，输出与连续误差不同；用标签同时核验原始质量和水印影响。具体诊断数据尚未选定。', 'R02'),
    ('A02', '表达数据的已知细胞类型识别', '细胞图谱研究根据表达特征识别已有细胞类型；以固定专家注释组织监督任务。', '同 K1，并检验有数量意义的计数输入及稀疏高维特征。', '若其余数据没有计数输入，会缺少整数数值条件。', '与 A01 同属已知类别识别；数据特征不同，可以作为 K1 的计数实例或替换实例。不能代表未知亚群发现。', '原始计数、固定注释、供体或个体分组、批次信息；核验标签产生方式，不能用本次聚类输出自证分类正确。', '水印作用于原始计数，随后按固定规则归一化与选特征；训练场景按各自训练输入拟合预处理。', '合并至 K1，优先用于计数覆盖', '合并共同任务规则，不把不同领域评分合并。下一轮在标签质量与计数语义合格后决定承担 K1 的具体数据。', 'R10'),
    ('A03', '自动心电判读', '心电研究人员由多导联信号输出诊断类别，支持自动判读研究。', '有序波形及多标签判断的用途保持。', '缺少波形形态与多标签组合的证据。', '可沿用分类评价原则，但表格分类不能替代波形判读；未来预测也不能证明诊断质量保持。', '采样率、导联单位、完整记录、专家多标签、患者分组及标签质量说明。', '修改原始波形，重算特征；标签与模型固定，按同一记录评分。', '合并分类规则；暂不纳入核心实例', '本轮 K1 优先落实表格与数值语义；波形分类属于后续结构扩展。明确留下波形判读缺口，避免把每种分类子型都设为必选。', 'R06'),
    ('A04', '测光红移估计', '天文研究人员由测光属性估计星系红移，为后续天文分析提供属性估计。', '同一对象的跨属性连续估计质量保持。', '缺少静态属性回归证据。', 'K2 覆盖连续预测与训练，但不能替代红移用途或同一对象跨属性关系。', '测光属性、独立光谱红移、对象去重、有效范围与选择偏差说明。', '修改测光输入；光谱参照固定；对原始与水印预测分别评价。', '暂不纳入；连续回归扩展候选', '本轮连续学习任务优先选择同时检验时间关系的 K2。接受静态属性回归缺口，不用“都是回归”宣称等价。', 'R07'),
    ('A05', '未来用电负荷预测', '能源研究或运行人员根据历史负荷及预测时可得信息，估计未来负荷，供规划和运行参考。', '连续预测结果、预测质量及预测模型训练用途受到的影响。', '缺少输入先于目标、严格按时间使用数据的证据。', '静态回归和空间重建都不能回答未来预测问题。其他真实预测用途可采用同组规则，但需保留领域解释。', '时间戳、频率、足够历史、固定预测跨度、未来真值、外生变量可用时刻；按时间划分。', '只修改历史或合法外生输入；未来真值固定。训练与固定模型输入分别对照。', '纳入 K2', '连续输出与时间顺序同时得到检验；已有基准支持按频率、长度、缺测组织数据。当前目标为点预测，不承担概率预测结论。', 'R03、R13'),
    ('A06', '由稀疏观测恢复海温或流场', '观测与计算研究人员用少量位置的观测估计同一时刻完整场，支持有限观测条件下的状态恢复。', '水印对未观测位置的场恢复质量和输出的影响。', '缺少空间观测布局及跨位置误差传播的证据。', 'K2 预测未来，K3 恢复当前缺测位置；DEM 派生量计算没有同一重建目标。三者不能互代。', '完整原始场、坐标、单位、有效域、独立历史场、固定观测布局和未观测评分位置。', '修改进入重建的观测值；完整原始场作真值；基底或模型及观测布局固定，仅重算状态估计。', '纳入 K3', '真实用途与完整场参照均清楚；同时满足网格必须实际利用空间布局的要求。暂不指定 POD 或其他算法。', 'R04'),
    ('A07', '海洋热浪识别', '海洋与生态研究人员由逐日海温识别持续异常暖事件，供事件比较及影响研究。', '固定领域定义下，热浪成员日期及其对应事件记录的输出变化。', '缺少无需监督训练、由阈值及连续性规则形成领域结果的证据。', 'K1 的离散标签不能替代持续与间断合并规则；K2 的温度预测误差不能证明热浪成员不变。', '逐日序列、合格的气候参考期或外部参照、有效掩码、缺测规则、覆盖事件起止的连续评价期。', '修改评价期海温；气候参照与规则固定。以原始程序输出为参照，先用已有成员变化指标；保留事件记录供核验。', '纳入 K4', '选择海洋作为固定领域计算的明确范围，落实导师“先指定领域”的建议。定义和参照可追溯，且无需另设监督标签体系。', 'R05'),
    ('A08', '珊瑚白化热应激累计', '珊瑚监测人员从海温和领域参照计算 DHW，观察累计热应激及白化风险。', '连续领域派生量和阈值后累计过程的输出保持。', '缺少热应激累计及相关风险产品的证据。', '与 K4 同用海温，但用途及输出不同；不可合并为一个评分，也不能用固定窗口均值代替。', '足够长的海温序列、适用海域、规定气候参照、热应激计算规则与单位。', '修改海温，固定参考值与程序，对比累计结果；独立白化观测另用于风险质量判断。', '暂不纳入；领域扩展优先候选', '核心先完成一个定义明确的领域用途。DHW 是有实际意义的新增用途，后续若研究结论扩展到连续领域计算，优先考虑它。', 'R08'),
    ('A09', '地形水流路径与汇水面积分析', '水文研究人员由高程网格计算水流方向及汇水面积，分析地表汇流。', '邻接关系经过方向选择和路径累计后，空间分析结果的保持程度。', '缺少路径连通与空间累计的证据。', 'K3 的场恢复不能替代路径分析；仅比较坡度或坡向也不足以证明汇流结果保持。', '有空间参照与单位的高程网格、边界、洼地和平地处理、有效域；固定参考程序。', '修改高程后重跑同一程序；比较原始输出。独立水文参照另用于正确性评价。', '暂不纳入', '这是可靠的独立用途，但将固定程序验证扩展到第二领域。当前先落实海洋领域；DEM 局部差分不再作为完整水文用途的替代。', 'R09'),
    ('A10', '细胞群体发现与聚类', '生物研究人员根据表达相似性发现细胞群体，并通过标记基因等证据解释群体。', '数据驱动分组结构及生物学解释受到的影响。', '缺少无监督群体发现证据。', '已知类别识别不能替代未知群体发现；固定中心分配也不能代表重新发现群体。', '表达数据、批次与个体信息、外部注释或标记证据、明确聚类分辨率和群体匹配规则。', '若目标是群体发现，应分别对原始与水印数据聚类，评价结构并核验解释；不能只比较固定中心输出。', '暂不纳入', '来源充分，但需要独立的无监督对照与解释规则。核心结论限定在已知类别与明确目标的用途，不声称无监督发现保持。', 'R10'),
    ('A11', '航天遥测异常告警', '运行人员用遥测历史及异常评分发现异常区间，减少人工监测负担。', '正常参考建模、低频异常检出和告警输出受到的影响。', '缺少异常检出与误报控制证据。', 'K4 是固定领域定义，异常告警还涉及正常参考学习及告警阈值，不能互代。', '正常参考段、专家异常区间、时间边界、运行状态和标签完整性说明；评分覆盖正常时段。', '分别说明正常模型建立与应用阶段；固定告警规则，参照异常标注与原始告警。', '暂不纳入', '独特覆盖成立，但需另立告警评价范围；不能把 K1 分类或 K4 热浪识别包装成异常检测已经覆盖。', 'R11'),
    ('A12', '条件间差异表达分析', '生物研究人员比较不同处理条件的表达计数，获得差异表达结果以研究条件相关变化。', '统计估计、显著性结论及入选基因集合的保持。', '缺少统计推断用途及多重检验结果的证据。', '分类、聚类和单样本 Top20 都不能替代条件间差异分析。', '计数矩阵、实验条件、真实生物样本重复、批次与混杂信息、固定设计公式及参照流程。', '修改计数，固定实验设计和程序规则，分别完成分析；与原始结论比较，独立真值另行核验。', '暂不纳入', '需要统计推断专项协议，当前不扩展研究结论。已有生物学样本重复是数据条件，与重复运行水印实验是两回事。', 'R12'),
])

CORE = rows(['任务', '数据结构与数值特征', '输入→输出／任务类别', '模型建立与水印阶段', '支持的研究结论', '必须具备的数据与评价参照'], [
    ('K1 已知类别识别', '表格数据；有意义的测量或计数；固定样本与字段语义。', '记录属性→已有类别；监督分类。A01/A02 是同组候选用途。', '按标签训练；S1 固定模型输入＋S2 训练数据，分别报告。', '指定类别识别任务的性能、输出及训练质量变化；不推出临床安全或未知类别发现。', '可信标签、主体分组、原始质量检查；优先由此落实整数计数覆盖，不能改写类别编码充当数值计数。'),
    ('K2 未来数值预测', '时间序列数据；连续量、时间顺序、采样频率及可能的周期性。', '历史及当时可得信息→未来负荷等数值；有时间约束的回归。', '以历史输入—未来目标训练；S1＋S2，各自保留固定对照。', '指定跨度的点预测质量和输出变化，以及该预测模型的训练用途变化。', '未来真实观测、预测跨度、输入可用时刻、时间划分；原始模型需与持久性等参照比较。'),
    ('K3 稀疏观测场重建', '网格数据；连续场、空间坐标、布局及有效域。', '当前部分位置观测→当前未观测位置；空间重建。', '可用历史场建立基底或模型；本轮方案评价 S1 固定重建模型的观测输入。建立方式由下一轮确定。', '给定布局下，未观测位置恢复误差及输出变化。训练基底的水印影响另立任务。', '保留完整干净真值；训练场与评价场分离；固定观测掩码，重点在非观测位置评分。'),
    ('K4 海洋热浪识别', '时间序列数据；使用时空格点产品时按网格数据展示，并标注时间轴。', '海温＋固定气候参照→热浪成员日期及事件记录；固定规则事件识别。', 'S3 固定程序输入；无需训练预测模型。气候参照估计与固定使用分开登记。', '固定定义下的事件成员输出变化；现有成员指标不解释为完整事件目录匹配性能。', '逐日海温、气候参照、连续时段、缺测及边界规则；原始程序输出作参照。没有独立事件真值时只评价输出保持。'),
])

COMPARISONS = rows(['比较', '共同点', '关键差异', '本轮取舍'], [
    ('样本诊断／细胞类型／心电判读', '均可形成有标签的分类任务。', '表格、计数、波形及多标签不同；共同规则不等于可互推领域结论。', 'K1 保留；A01/A02 下一轮按覆盖与标签质量选；心电为扩展。'),
    ('静态属性估计／未来预测', '均可评价连续预测质量及训练用途。', '后者必须满足时间因果顺序，前者是同对象跨属性关系。', '核心选未来预测；静态属性估计暂缓。'),
    ('未来预测／当前场重建', '都产生连续输出。', '目标在未来还是当前缺测位置，所需关系与真值位置不同。', '均纳入，分别支撑时间外推与空间恢复结论。'),
    ('场重建／DEM 汇流', '都实际使用空间组织。', '前者可对完整真值评价恢复质量；后者检验方向与路径传播。', '核心选重建；当前不扩展地形领域计算。'),
    ('热浪识别／DHW／遥测异常', '都涉及时间过程与阈值。', '分别是固定事件定义、连续热应激累计、学习正常状态后的告警。', '核心选定义清楚的热浪识别；其余用途明确留缺口。'),
    ('已知类别识别／聚类／差异表达', '都可使用表达数据。', '分别回答属于哪类、存在何种群体、条件之间有何差异。', '只将已知类别识别纳入核心；不把同一数据来源视为任务等价。'),
])

COVERAGE = rows(['要求', '落实到任务', '验收办法', '不满足时的处理'], [
    ('三种数据结构', 'K1 表格；K2 时间序列；K3 网格；K4 按实际输入登记。', '展示名称固定为表格数据、时间序列数据、网格数据；时空网格同时登记时间属性，不重复计数据集。', '更换候选数据或缩小结构覆盖声明。'),
    ('整数与连续量', 'K1 优先寻找有数量意义的计数；K2/K3/K4 连续观测。', '核验字段语义、原始精度、单位和可修改性；计数维持非负整数等约束。', '若合格计数分类数据不能落实，明确整数覆盖缺口，不能靠浮点转整数凑覆盖。'),
    ('时间与空间关系真正进入任务', 'K2 利用历史；K3 利用观测位置和空间关系。', '核验输入组织与评分目标；把网格摊平后逐点独立回归不能自动算空间恢复覆盖。', '调整任务实例；不以文件形状代替用途证据。'),
    ('有可信参照', 'K1 标签；K2 未来真值；K3 完整场；K4 固定定义的原始输出。', '分别登记真值来源与程序输出来源；检查标签循环生成和评价泄漏。', '换参照、换数据，或将结论降为输出变化。'),
    ('原始用途有效', 'K1—K3 核验任务质量；K4 核验定义实现与事件记录。', '用原始数据对照简单参照；记录逐类表现或有效评分范围；具体门槛下一轮按任务填写。', '原始用途不合格的实例不得进入水印用途结论。'),
    ('数值约束及异常输出', '全部任务。', '固定标签、目标、坐标、时间索引和保护字段；记录新增无定义输出，禁止静默删除后评分。', '报告约束违例并纠正任务或算法适用范围。'),
    ('数据来源与实施成本', '全部任务；具体实例下一轮筛选。', '补全版本、许可、样本量、参考实现、划分及时间/内存预算；不把“已有代码”当选取理由。', '在同一用途内寻找替代实例；只有用途本身无法落实时才修改范围。'),
])

PROTOCOL = rows(['项目', '规定'], [
    ('方案范围', '推荐采用跨数据结构的用途评价，固定领域程序先明确为海洋热浪识别。核心为 K1—K4；数据集与代表性算法下一轮选择。'),
    ('选择逻辑', '分类与连续预测检验两种不同任务结果；未来预测实际检验时间关系；场重建检验空间恢复且有完整真值；热浪检验固定领域程序。每项都有删除后丢失的具体结论。四项为本轮建议方案。'),
    ('同层级组织', '按数据结构展示；另列实际用途、输出形式、输入与目标关系、模型建立方式、领域和水印阶段。K1—K4 是任务编号，不把它们当作互斥的数据分类。'),
    ('S1 固定模型输入', '用原始训练数据建立模型及预处理；固定后分别输入原始/含水印评价数据。两分支共享目标、评分位置与参照。按变化后的输入重算特征。'),
    ('S2 训练用途', 'K1/K2 分别用原始/含水印训练输入建立模型，在同一干净评价集评分。只修改输入，监督目标固定；配置在原始开发数据确定，各分支按同规则拟合预处理。'),
    ('为何安排 S2', '此前研究范围包含训练用途，仅做 S1 无法回答。K1/K2 分别承担已选分类与预测任务的训练结论；不由此推出重建基底、聚类或所有模型训练都保持。'),
    ('S3 固定领域程序', 'K4 固定气候参照、定义、程序版本和边界规则，只修改评价期输入。重新估计气候参照属于另一作用阶段，不混入主对照。'),
    ('数值载体与评分真值', '划分及干净真值先冻结，再对允许的输入嵌入水印并保存重读。K3 完整场原始副本专供评分；算法若处理整场，重建阶段也只可读取固定观测位置，未观测值不得作为辅助信息。'),
    ('既有指标衔接', 'K1 使用分类质量与类别输出比较；K2/K3 使用已有连续任务质量与输出保持指标；K4 先使用已有事件成员变化指标。最终指标编号、单位与评分范围下一轮绑定，不增加指标数量。'),
    ('结论层级', '有真实目标时分别报告质量变化和输出变化；K4 主要报告固定程序输出变化。作“满足用途要求”判断前，必须有预先登记的具体容差和来源，不能采用通用百分比门槛。'),
    ('执行约定', '本阶段不运行实验。未来同一固定条件执行一次；固定消息、密钥、攻击随机种子及版本。原始/水印训练分支各一次，不增加多种子重复，不估计成功概率。BER 与纠错规则沿用现有配置。'),
    ('分组与汇总', '合并只合并共同任务规则；不同用途、领域、输出单位及水印阶段分别报告。按任务描述证据，不以任务数量或平均分制造全面保持结论。'),
    ('明确留出的范围', '静态属性估计、波形诊断、概率预测、无监督发现、异常告警、统计推断、地形汇流和珊瑚热应激暂不列核心。需要新增这些结论时，须补对应任务证据。'),
])

NEXT = rows(['顺序', '下一轮交付', '完成条件'], [
    ('1', '为 K1—K4 筛选具体数据，逐项列入选与淘汰理由。', '满足用途、真值、结构、数值语义、划分、许可与预算；保留数据覆盖缺口清单。'),
    ('2', '为同类任务确定代表性算法范围和共同选择规则。', '分类、时间预测、空间重建分别制定规则；不强迫所有任务同一模型；不按含水印结果挑模型。'),
    ('3', '将每个实例写成任务配置卡，并同步两张正式表。', '输入、目标、作用阶段、程序版本、评分位置、指标引用、原始质量与容差来源齐备。未执行的检查明确标记待执行。'),
    ('4', '形成实验实施清单，另行开展获授权的实验。', '当前无训练、推理或 BER 实验；历史结果只在配置一致时引用，不改名合并。'),
])

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = [ROOT/'configs/rp1/metric_test_rules_v4_1.json', ROOT/'configs/rp1/task_metric_registry_v4_2.json', ROOT/'reports/rp1_metric_framework_20261112_v4/数据集与任务选取依据表.html']
    before = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    tables = [('核心任务方案', CORE), ('用途五问审查', AUDIT), ('任务比较与取舍', COMPARISONS), ('数据覆盖要求', COVERAGE), ('范围与对照规则', PROTOCOL), ('来源核对', REFERENCES), ('下一轮交付', NEXT)]
    payload = dict(version='v2.0',date='2026-11-14',status='任务方案建议已形成；待下一轮落实数据集与算法',core_tasks=CORE,audit=AUDIT,comparisons=COMPARISONS,coverage=COVERAGE,protocol=PROTOCOL,references=REFERENCES,next_steps=NEXT,selected_datasets=[],selected_algorithms=[],experiments_run=False,protected_sha256=before)
    (OUT/'任务方案登记.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    for name, rr in tables:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    esc=html.escape
    def links(value):
        return re.sub(r'R\d{2}',lambda m:f'<a href="#ref-{m[0]}">{m[0]}</a>',esc(value))
    def table(rr):
        header=''.join('<th>'+esc(k)+'</th>' for k in rr[0])
        body=''.join('<tr>'+''.join('<td>'+links(str(v))+'</td>' for v in r.values())+'</tr>' for r in rr)
        return '<div class="scroll"><table><thead><tr>'+header+'</tr></thead><tbody>'+body+'</tbody></table></div>'
    summary=[{'用途':r['编号']+' '+r['实际用途'],'决定':r['决定'],'取舍理由':r['判断理由'],'依据':r['来源']} for r in AUDIT]
    cards=''
    for r in AUDIT:
        detail=''.join('<dt>'+esc(k)+'</dt><dd>'+links(r[k])+'</dd>' for k in list(r)[2:8])
        cards+=f'<article id="{r["编号"]}"><h3>{esc(r["编号"]+" "+r["实际用途"])}</h3><p class="decision">{esc(r["决定"])} · {links(r["来源"])}</p><dl>{detail}</dl><p><b>取舍理由：</b>{esc(r["判断理由"])}</p></article>'
    refs=''.join(f'<li id="ref-{r["编号"]}"><a href="{esc(r["链接"],quote=True)}">{r["编号"]} {esc(r["来源"])}</a><p>核对：{esc(r["核对位置"])}。{esc(r["支持的事实"])}</p></li>' for r in REFERENCES)
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#25313b;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1480px;margin:auto;padding:24px}header,section{background:#fff;padding:26px;border:1px solid #dbe2e8;border-radius:8px;margin-bottom:20px}h1,h2,h3{color:#000;line-height:1.5}h1{font-size:28px}h2{font-size:23px}h3{font-size:19px}p{margin:10px 0}a{color:#225e8c}nav{display:flex;flex-wrap:wrap;gap:12px 22px}.lead,.decision{background:#edf4f8;padding:12px 16px}.scroll{overflow-x:auto}table{width:100%;min-width:880px;border-collapse:collapse;font-size:14px}th,td{vertical-align:top;text-align:left;border:1px solid #dce3e8;padding:12px;min-width:110px}th{background:#eef3f6}tbody tr:nth-child(even){background:#fafbfc}article{border-top:2px solid #d7e3eb;padding:16px 0;margin-top:24px}dl{display:grid;grid-template-columns:220px 1fr;gap:9px 20px}dt{font-weight:bold}dd{margin:0}small,footer{color:#526372;font-size:13px}li{margin:14px 0}#refs li{scroll-margin-top:20px}#refs p{font-size:14px}@media(max-width:800px){main{padding:10px}header,section{padding:16px}dl{grid-template-columns:1fr;gap:5px}dd{margin-bottom:12px}h1{font-size:24px}}@media print{body{background:white}main{padding:0}header,section{border:0}.scroll{overflow:visible}table{min-width:0;font-size:10px}article{break-inside:avoid}nav{display:none}@page{size:A3 landscape;margin:12mm}}"""
    intro='''<p class="lead"><b>建议采用四项核心任务：已知类别识别、未来数值预测、稀疏观测场重建、海洋热浪识别。</b>本轮完成用途与范围取舍；下一轮据此筛选数据集、确定代表性算法。</p><p>选择依据是各任务增加的用途证据、可靠参照与数据关系。原先六项候选不再构成配额；已有代码不参与必要性判断。文献证明用途真实存在，纳入与暂缓决定由本报告逐项论证。</p>'''
    teacher='''<p>导师在 05:47—07:21 要求把数据特性、下游任务与代表性算法对应起来；09:24 提出，领域计算可先指定领域，或论证多个领域的代表性。依此，本方案保留跨结构的学习任务，将固定领域程序先限定为海洋热浪识别。四项取舍是本报告的建议，不是导师逐项指定。</p><p>文献核对覆盖科学基准、样本分类、预测、场重建、事件识别、领域计算、聚类、异常告警与统计推断。<a href="#ref-R01">R01</a> 提供“科学问题—数据—参考实现”的组织依据；各用途的依据见下表。本轮查阅的文献实例不等于下一轮已选数据集。</p>'''
    diagnostic='''<p>直接输入误差与波形误差归入数据失真；均值与固定倍数累计合并；没有明确使用目的的差分、Top-K 和排序仍列诊断。若要评价差异表达，应定义条件间分析任务，不能把单样本 Top20 改名为生物学用途。</p><p>热浪与 DHW 有不同目的和输出，不能因同用海温而合并。分类的多个领域实例可以共用规则，但保留各自结果；“合并”不表示一个实例已经验证另一个用途。</p>'''
    body=f'<section id="basis"><h2>导师建议与选择依据</h2>{teacher}</section><section id="core"><h2>四项核心任务及研究结论</h2>{table(CORE)}</section><section id="decisions"><h2>十二项用途的取舍</h2>{table(summary)}</section><section id="comparison"><h2>相近任务如何取舍</h2>{table(COMPARISONS)}</section><section id="audit"><h2>逐项回答五个问题</h2><p>每项另列水印进入流程的位置，明确任务参照。</p>{cards}</section><section id="coverage"><h2>下一轮数据覆盖要求</h2>{table(COVERAGE)}</section><section id="protocol"><h2>范围与对照规则</h2>{table(PROTOCOL)}</section><section id="diagnostic"><h2>合并与诊断项</h2>{diagnostic}</section><section id="next"><h2>下一轮交付</h2>{table(NEXT)}</section><section id="refs"><h2>来源与核对位置</h2><ol>{refs}</ol></section>'
    nav=''.join(f'<a href="#{k}">{v}</a>' for k,v in [('core','核心方案'),('decisions','取舍总表'),('audit','五问审查'),('coverage','数据要求'),('protocol','对照规则'),('refs','来源')])
    page=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · v2.0 · 研究内容二用途选取建议</small><h1>正常用途任务选取方案</h1>{intro}<nav>{nav}<a href="{TITLE}.xlsx">Excel 全表</a></nav></header>{body}<footer>本报告接替 v1.1 中“核心清单待定”的设计状态。既有任务登记、指标规则和历史实验保持原状。<a href="任务方案登记.json">结构化登记</a> · 本阶段实验执行次数：0。</footer></main></body></html>'
    (OUT/(TITLE+'.html')).write_text(page)
    checks=[]
    def check(name,ok):
        checks.append(dict(check=name,passed=bool(ok)));assert ok,name
    check('四个核心任务',len(CORE)==4)
    check('十二项五问齐备且有结论',len(AUDIT)==12 and all(str(v).strip() for _,rr in tables for r in rr for v in r.values()))
    ref_ids={r['编号'] for r in REFERENCES}
    check('所有用途有可追溯来源',all(set(re.findall(r'R\d{2}',r['来源']))<=ref_ids and re.findall(r'R\d{2}',r['来源']) for r in AUDIT))
    check('未选择数据集算法或执行实验',not payload['selected_datasets'] and not payload['selected_algorithms'] and not payload['experiments_run'])
    check('现有正式规则和表格未改变',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==v for p,v in before.items()))
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,(name,rr) in enumerate(tables,1):
            x=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in x.findall('s:sheetData/s:row',ns)]
            check(name+' Excel回读一致',back==[list(rr[0])]+[list(r.values()) for r in rr])
            with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:check(name+' CSV回读一致',list(csv.DictReader(f))==rr)
    (OUT/'verification.json').write_text(json.dumps(dict(passed=True,checks=checks,experiments_run=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),core_tasks=len(CORE),reviewed_uses=len(AUDIT),sources=len(REFERENCES),checks=len(checks),experiments_run=False),ensure_ascii=False))

if __name__=='__main__':
    build()
