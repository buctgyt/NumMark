"""A concise, evidence-linked selection table; no experiments or admission edits."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import importlib.util
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'reports/rp1_metric_framework_20261112_v4'
PLAN = ROOT/'reports/rp1_model_task_plan_20261113_v1/方案登记.json'
TITLE = '数据集与任务选取依据表'
HEADERS = ['候选与建议', '用途是什么？', '独特覆盖是什么？', '参照是否可靠？', '水印影响如何进入用途流程？', '能否规范实施？']

# Each record answers exactly the user's five questions. Recommendations do not
# replace the historical admission decisions in the existing v4.4 registry.
DATA = [
('D01-T01','保留候选','Credit Default · 违约分类',
 '客户账单和还款记录→违约标签；比较风险分类用途。',
 '整数金额、数量级差异及受保护类别字段；作为表格二分类代表。',
 '有原始违约标签；已有模型和多数类参照，基线核查通过。',
 '修改13个金额字段；冻结标签、其他属性、模型和预处理；评价标签预测变化。',
 'UCI来源已登记；相同完整输入分组划分；逻辑回归已实现。可复用，资源记录待汇总。'),
('D13-T01','保留候选','Concrete · 抗压强度回归',
 '原料配比与龄期→抗压强度；比较材料性能估计用途。',
 '有物理单位的连续目标、配比约束与龄期；优先作为表格回归代表。',
 '有原始强度目标（MPa）；已有Ridge和均值参照，基线核查通过。',
 '修改配比、龄期等登记输入并遵守字段约束；强度目标、模型及划分固定。',
 'UCI来源已登记；相同配方的不同龄期同组；Ridge已实现。可复用，资源记录待汇总。'),
('D21-T01','保留候选','RNA-Seq · 癌症类别分类',
 '基因表达向量→五类癌症标签；比较表达数据的分类用途。',
 '训练侧选定512个表达字段，补充高维、小样本表格；不是全基因版本。',
 '有原始类别标签；分类基线已核查。支持该数据任务，不代表临床诊断验证。',
 '修改选定表达字段；冻结选基因规则、标签、模型和标准化，比较分类性能。',
 '项目已绑定原始来源；482/119/80/120条划分已存；逻辑回归已实现。资源记录待汇总。'),
('D24-T01','保留候选','CoverType · 森林覆盖分类',
 '地形及环境特征→七类覆盖标签；比较地表类型分类用途。',
 '10个可修改数值字段与44个固定类别指示混合；补充多分类和字段保护限制。',
 '有原始覆盖类型标签；模型及多数类参照已核查。',
 '修改10个地形数值字段；固定类别指示、目标标签和模型；比较分类性能。',
 'UCI来源已登记；相同完整特征分组并按类别分层；逻辑回归已实现。不据此声称跨地区泛化；资源待汇总。'),
('D14-T01','保留候选','HAR · 活动分类',
 '128点×6通道运动信号→六类活动；比较动作识别用途。',
 '多通道窗口、时间形态及受试者隔离；与未来数值预测不同。',
 '有原始活动标签和受试者编号；分类基线已核查。',
 '修改窗口内传感器数值，再重算统计特征；固定标签、受试者划分和分类器。',
 'UCI HAR；官方测试受试者保留，训练受试者分15/3/3；特征分类器已实现。资源待汇总。'),
('D20-T01','保留候选','PTB-XL · 心电多标签分类',
 '10秒×12导联心电→五个诊断超类；比较心电判读用途。',
 '同一记录可有多个标签；补充多标签输出和跨导联波形信息。',
 '有原始诊断标注及患者划分；已有逐标签分类基线，不以波形误差替代诊断评价。',
 '修改12导联波形，再重算336个特征；固定标签、患者划分、模型及逐标签阈值。',
 'PhysioNet PTB-XL；患者隔离折1–7/8/9/10；逻辑回归已实现。资源待汇总，新增波形模型另审。'),
('D19-T01','保留候选','CAMELS-US · 下一日流量预测',
 '32日气象与历史流量→下一日流量；比较已知流域的未来期预测。',
 '多变量时间依赖、流域分组和非负水文量；作为时间预测代表。',
 '有原始流量观测；模型及持久性参照已核查。缺测位置按既有规则处理。',
 '修改历史窗口内六变量；固定下一日目标、时间索引、模型及截断规则；不把目标一同修改。',
 'CAMELS来源已登记；按1980–2014分四时段；Ridge已实现。365日历史仅列扩展待审，资源记录待汇总。'),
('D07-T01','保留候选','PDEBench · 稀疏速度场重建',
 '同刻25%位置的观测→其余75%速度场；比较缺测场恢复用途。',
 '空间相关、多分量场和未观测位置推断；不同于预测未来场。',
 '原始完整模拟场提供非观测位置真值；现有POD基线已核查。当前每阶段仅4条轨迹。',
 '水印改变输入观测的速度值；冻结训练基底、观测索引及完整真值；只在未观测位置评分。',
 'PDEBench来源与独立模拟文件已绑定；rank-8 POD已实现。优先扩充独立轨迹；资源记录待汇总。'),
('D04-T01','保留候选','OISST · 海洋热浪事件识别',
 '日海温＋固定气候参照→事件成员日；比较海洋热浪识别用途。',
 '阈值判断和持续时间组合，将连续扰动映射为离散事件变化。',
 '有冻结程序和原始事件输出；这是输出保持参照，不是独立观测的事件真值。',
 '修改海温；固定气候参照、阈值、事件规则和评分日；比较事件成员变化，不重复输入RMSE。',
 'NOAA OISST；四阶段为2011/2014/2017/2019；事件程序已实现。先核对海区覆盖再扩展，资源待汇总。'),
('D04-T02','保留候选','OISST · 热应激累计量',
 '海温与固定MMM参照→DHW；比较热应激指标的保持。',
 '阈值筛选后的跨日累计，补充MHW事件判断；与固定窗口均值不同。',
 '有固定MMM、DHW程序和原始输出；只能据此判断输出变化，不能证明生态效应。',
 '修改海温；固定MMM、累计规则、窗口与有效日；比较DHW输出变化。',
 '与MHW共用OISST来源和年份划分；程序已有。共同扩展区域覆盖，不计作新的数据源；资源待汇总。'),
('D25-T01','保留候选','DEM · 坡度计算',
 '高程邻域→坡度；比较地形分析用途。',
 '空间差分对邻域扰动的响应；补充表格分类和场重建之外的固定数值程序。',
 '有固定差分、距离换算和原始坡度输出；评价结果保持，不是外部测量精度。',
 '修改高程；固定网格坐标、邻域与边界处理；在共同内部位置比较坡度。',
 'N40W106来源与程序已存；当前64×64块、内部62×62评分。优先补地貌区域覆盖；资源待汇总。'),
('D25-T02','保留候选','DEM · 坡向计算',
 '高程邻域→坡向；比较地形朝向分析用途。',
 '补充环形角度输出及平坦区无定义情形；与坡度共用数据，不重复计数据源。',
 '有原始坡向输出；3839个有效位置、5个平坦位置已登记。',
 '修改高程；冻结计算程序，按预登记的无定义规则确定有效位置；以圆周差比较角度。',
 '与坡度共用DEM来源和区域；程序已有。扩区时继续登记平坦区规则；资源记录待汇总。'),
('D08-T01','补充候选','Wine Quality · 质量评分回归',
 '11个理化属性→葡萄酒评分；比较品质估计用途。',
 '与Concrete同为表格回归；额外覆盖离散等级作为数值目标，不增加新的输入结构。',
 '有原始质量评分；Ridge与均值参照已核查。评分是质量标注，不是精确物理量。',
 '修改理化输入；冻结评分标签、颜色字段、模型和预处理；比较预测误差。',
 'UCI来源已登记；相同量化输入及颜色分组；Ridge已实现。资源待汇总；作为回归补充。'),
('D09-T01','补充候选','Household Power · 下一小时功率',
 '历史电力记录→下一小时功率；比较短期用电预测。',
 '补充小时级用电变化；与其他单步预测重叠，不仅凭“电力领域”认定独特。',
 '有原始功率目标；Ridge和持久性参照已核查。',
 '修改历史七变量，再重建滞后特征；未来目标、时间划分和模型固定。',
 'UCI来源；训练早于2009，开发/校准在2009，验证2010；实现已有，资源待汇总。'),
('D10-T01','补充候选','Beijing Air · 下一小时PM2.5',
 '站点历史气象和污染物→下一小时PM2.5；比较污染预测。',
 '补充站点身份与污染变化；与其他单步预测重叠，季节性等差异仍需原始数据特征支持。',
 '有原始PM2.5观测；模型和持久性参照已核查。',
 '修改11个历史数值字段；固定站点、时间、未来PM2.5目标和模型。',
 'UCI北京空气质量来源；2015年按四时段划分；同站点生成窗口。Ridge已有，资源待汇总。'),
('D11-T01','补充候选','Online Shoppers · 购买分类',
 '访问行为记录→是否购买；比较转化分类用途。',
 '计数与连续输入混合；与Credit Default二分类覆盖重叠，暂不并列为核心证据。',
 '有原始购买标签；已有基线通过旧规则核查。',
 '修改9个访问数值字段；固定购买标签、其他字段和模型；比较分类变化。',
 'UCI来源；相同完整输入分组；现有Ridge分类器。模型选择规则仍需统一，资源记录待汇总。'),
('D12-T01','补充候选','Shuttle · 航天器状态分类',
 '状态特征→七类状态；比较遥测状态识别。',
 '整数输入与极少数类别；补充类别不平衡，类别样本稀少限制结论。',
 '有原始标签；ExtraTrees基线已核查，须同时展示稀有类支持数。',
 '修改8个状态数值字段；固定时间字段、标签与模型；比较各类预测。',
 'UCI来源；重复输入分组、官方测试优先；开发集选定的ExtraTrees已存，资源待汇总。'),
('D15-T01','补充候选','Hydraulic · 冷却器状态分类',
 '60点×4个温度通道→冷却器状态；比较设备状态识别。',
 '周期过程与工况组合；与HAR序列分类重叠，额外覆盖设备工况。',
 '有状态标签；现有宏F1=1。保留这一事实，不能据此认定能敏感区分水印影响。',
 '修改四路温度，再重算周期特征；固定标签、工况划分与分类器。',
 'UCI来源；工况组合分组、边界两周期隔离；特征分类器已实现，资源待汇总。'),
('D16-T01','补充候选','Appliances · 下一10分钟能耗',
 '历史室内外环境与能耗→下一10分钟能耗；比较短期负荷预测。',
 '26变量与10分钟频率；与Power单步预测高度接近，作为频率和变量数补充。',
 '有原始能耗目标；Ridge与持久性参照已核查。',
 '修改历史26变量，再生成六步特征；固定未来能耗、时间边界和模型。',
 'UCI来源；按时间60/15/10/15%划分；Ridge实现已有，资源待汇总。'),
('D17-T01','补充候选','Superconductivity · 临界温度',
 '80个材料描述符→临界温度；比较材料属性估计。',
 '补充较高维的表格回归；与Concrete的用途形式相同，领域名称不单独构成覆盖。',
 '有原始临界温度目标（K）；已有回归基线。描述符对应的材料物理关系需保持解释边界。',
 '修改描述符；固定目标、字段顺序与模型；评价表示层面的性能变化。',
 'UCI来源；组成、化学式及相同描述符合并分组；Ridge已有。字段物理约束及资源记录需补齐。'),
('D18-T01','补充候选','ERA5 · 16位置温度预测',
 '16位置的8时刻×5变量→下一6小时温度；比较离散位置天气预测。',
 '地点身份与气象变量；当前没有完整网格邻域，不能算完整天气场预测覆盖。',
 '有原始再分析目标；已有Ridge及简单参照。再分析值不等同于独立站点观测。',
 '修改历史五变量；冻结位置、未来目标、预处理与模型；比较预测误差。',
 'ERA5来源已登记；2014–2015/2016/2017/2018分区；实现已有。与完整场候选分开，资源待汇总。'),
('D23-T01','补充候选','HIGGS · 粒子事件分类',
 '事件运动学特征→信号/背景标签；比较粒子事件筛选用途。',
 '补充模拟事件来源；与既有表格二分类重叠，当前仅使用既定子集。',
 '有模拟事件标签；原始宏F1约0.542，虽通过旧基线检查，参考模型效用仍需重点审查。',
 '修改17个低层特征；固定其他输入、事件标签、模型与划分；不宣称扰动后仍物理自洽。',
 'UCI HIGGS来源；现有固定子集与划分已存，逻辑回归已有。物理关联字段约束和资源记录需补齐。'),
('D09-T02','补充候选','Household Power · 分表外电量',
 '同一采样分钟总功率和分表电量→未分表电量；比较电量核算结果。',
 '单位换算与差额核算；主要是简单派生量，不增加主要任务类别。',
 '有固定公式和原始输出；已有负值，不能当作经外部校准的未计量真值。',
 '修改功率与分表输入；固定分钟单位换算和采样点；比较核算输出，不重复输入误差。',
 '与D09共用来源和划分；公式已有。先解释负值及采样粒度，资源待汇总；保留补充定位。'),
('D10-T02','补充候选','Beijing Air · 日均PM2.5',
 '完整站点日的24小时PM2.5→日均浓度；比较日汇总结果。',
 '与数据统计量的均值保持重叠；归入补充，不计独立核心用途覆盖。',
 '有492个完整站点日的原始汇总输出；参照为固定程序。',
 '修改小时PM2.5；固定站点日分组、完整性规则和评分日；比较均值输出。',
 '与D10共用来源和时间划分；分组程序已有。无需另建学习模型，资源待汇总。'),
('D10-T03','补充候选','Beijing Air · 日峰时识别',
 '完整日PM2.5序列→峰值时刻；比较污染峰时定位。',
 '补充时间位置的离散选择；与MHW持续性事件不同，但使用同一空气质量数据源。',
 '已保存459个原始唯一峰日及33个并列峰日；固定程序输出可核对。',
 '修改小时PM2.5；固定日历与峰值规则；比较峰时结果，并列峰按登记规则处理。',
 '与D10共用来源和划分；程序已有。改变率和小时偏移分别解释，不改名合并；资源待汇总。'),
('D13-T02','补充候选','Concrete · 水胶比',
 '水及胶凝材料用量→水胶比；比较配比参数计算。',
 '比值及分母变化；简单派生量，不能替代抗压强度这一实际性能任务。',
 '有固定配方公式和原始输出；不是独立材料实验结果。',
 '修改水、水泥、矿渣与粉煤灰用量；固定公式、分母有效规则和样本；比较比值输出。',
 '与Concrete共用来源和配方分组；公式已有。无需追加学习器，资源待汇总。'),
('D21-S01','补充候选','RNA-Seq · 固定聚类',
 '512个表达字段→五簇分组；比较既定分组流程的质量和稳定性。',
 '补充无监督分组；与癌症分类共享数据，不增加新的数据源。',
 '真实类别供外部ARI评价；原始簇标签供输出一致性评价，两种参照分开。',
 '修改表达字段；冻结选字段、标准化和簇中心；标签仅用于评价，不参与重新拟合。',
 '与RNA-Seq共用来源和划分；固定K-means已保存。仅支持指定聚类流程，资源待汇总。'),
('D15-S01','补充候选','Hydraulic · 异常检测',
 '设备周期特征→异常分数和判定；比较正常参考下的异常筛查。',
 '仅正常样本训练、阈值判断；与有监督状态分类不同，共享同一设备数据。',
 '以冷却器标签定义异常；已有AP、FPR和固定阈值。该异常定义不代表全部设备故障。',
 '修改温度周期并重算特征；固定正常训练参考、阈值和测试标签；比较检测输出。',
 '与Hydraulic共用来源；固定正常训练集、开发阈值与测试集；kNN已有，资源记录待汇总。'),
('N01','优先核实','ETTh1 · 未来24小时油温',
 '过去油温和负载→未来24小时油温；比较多步预测用途。',
 '补充连续多步输出；相比已有下一时刻预测，增加预测跨度这一任务差异。',
 '官方数据包含油温观测；本项目尚未生成目标索引或原始基线。',
 '拟修改历史七变量；冻结未来油温、时间索引和预测器；不修改未来目标来构造参照。',
 '作者仓库公开；时间划分、窗口和参考实现尚未冻结，下载量及计算预算待登记。上一版168→24只是候选配置。'),
('N02','优先核实','WeatherBench · 完整场预测',
 '历史完整Z500场→未来完整场；比较网格天气预报用途。',
 '补充空间邻域与未来完整场；当前ERA5的16位置预测不能替代。',
 '官方ERA5派生场可作目标；本项目尚未绑定子集、时间索引或原始基线。',
 '拟修改历史场；冻结未来场、经纬度、面积权重与预测器；比较预测性能而非输入场差。',
 '官方有数据与基线代码；先核实5.625度单变量子集和存储量，再冻结年份、时效与实现。成本尚未核定。'),
('N03','暂缓候选','Energy Efficiency · 双目标负荷',
 '8个建筑参数→供暖和制冷负荷；比较建筑能耗估计。',
 '补充表格多目标回归；现有表格任务较多，优先级低于多步和完整场预测。',
 'UCI提供两个模拟目标；当前项目未建立分组索引或原始基线，目标单位待核实。',
 '拟修改允许变化的建筑数值参数；固定离散设计字段、两个目标与模型；两个输出分别评分。',
 'UCI公开768条记录；需按基础建筑几何组合分组，冻结字段约束及参考实现。规模小，实际资源尚未核定。'),
('N04','暂缓候选','EEG运动想象 · 左右手分类',
 '左右手想象事件的脑电窗口→左右类别；比较脑电意图识别用途。',
 '补充64通道脑电；与HAR、PTB的信号覆盖有重叠，先完成已有信号任务。',
 'PhysioNet提供事件注释；标签含义依赖run，当前尚未核对映射与质量清单。',
 '拟修改事件窗口内脑电数值；冻结run标签、通道顺序、受试者分组和识别流程。',
 'PhysioNet v1.0.0公开；须核对run、坏通道及采样异常，按受试者划分；实现和计算预算未冻结。'),
]


def build_legacy():
    registry_path=OUT/'任务指标登记.json'
    config_path=ROOT/'configs/rp1/task_admission_review_v4_3.json'
    inputs=[registry_path, OUT/'已通过任务.csv', OUT/'任务配置与版本.csv',config_path,PLAN]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    registry=json.loads(registry_path.read_text()); byid={t['task_id']:t for t in registry['tasks']}
    config=json.loads(config_path.read_text()); plan=json.loads(PLAN.read_text())
    with (OUT/'已通过任务.csv').open(encoding='utf-8-sig') as f:passed={r['任务编号'] for r in csv.DictReader(f)}
    evidence={}; table=[]
    for tid,status,name,*answers in DATA:
        assert len(answers)==5
        table.append(dict(zip(HEADERS,[f'{tid} · {name}\n{status}']+answers)))
        if tid in byid:
            t=byid[tid]; a=t['admission']; meta_path=ROOT/config['datasets'][t['dataset_id']]['metadata']
            meta=json.loads(meta_path.read_text()); hashes[str(meta_path.relative_to(ROOT))]=hashlib.sha256(meta_path.read_bytes()).hexdigest()
            evidence[tid]={'kind':'existing','source_metadata':str(meta_path),'source':meta.get('source_url',meta.get('source', '来源见元数据')), 'reference':t['reference'],'baseline':a.get('原始性能或输出基线'),'simple_reference':a.get('简单参照'),'input_fields':a.get('input_fields'),'implementation':t['program'],'files':a.get('核查来源'),'historical_admission':t['decision']}
        else:
            refid={'N01':'R09','N02':'R11','N03':'R12','N04':'R13'}[tid]
            ref=next(r for r in plan['references'] if r['编号']==refid)
            evidence[tid]={'kind':'candidate','source_url':ref['链接'],'source_note':ref['核查所得与使用范围'],'status':'未运行新实验；未准入'}
    counts=Counter(r[1] for r in DATA)
    assert len(DATA)==32 and len({r[0] for r in DATA})==32
    assert passed=={r[0] for r in DATA if r[0].startswith('D')}
    with (OUT/(TITLE+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,HEADERS);w.writeheader();w.writerows(table)
    spec=importlib.util.spec_from_file_location('framework_docs',ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook([(TITLE,table)],filename=TITLE+'.xlsx',verification='selection_basis_workbook_verification.json')
    payload={'version':'v1','date':'2026-11-13','scope':'用途选取建议；不修改现有准入登记','rows':[dict(id=x[0],recommendation=x[1],name=x[2],answers=x[3:]) for x in DATA],'counts':dict(counts),'evidence':evidence,'source_sha256':hashes,'experiments_run':False,'excluded_from_selection':'8项结构诊断和3项历史训练用途仍保留原登记；已移除项目不恢复','merged_extensions':{'E01':'并入D07-T01轨迹覆盖要求','E02':'并入D04与D25区域覆盖要求','E03':'并入D19-T01后续窗口扩展，尚未采用'}}
    (OUT/(TITLE+'.json')).write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    trs=[]
    for (tid,status,name,*answers),r in zip(DATA,table):
        ev=evidence[tid]
        if ev['kind']=='existing':
            detail=f'<a href="{html.escape(ev["source_metadata"],quote=True)}">原始元数据</a><p>{html.escape(str(ev["baseline"]))}</p><p>{html.escape(str(ev["implementation"]))}</p>'
        else:detail=f'<a href="{html.escape(ev["source_url"],quote=True)}" target="_blank" rel="noreferrer">官方来源</a><p>{html.escape(ev["status"])}</p>'
        first=f'<strong>{html.escape(name)}</strong><div class="id">{tid}</div><span class="badge">{status}</span><details><summary>证据</summary>{detail}</details>'
        trs.append(f'<tr data-status="{status}"><td>{first}</td>'+''.join('<td>'+html.escape(a)+'</td>' for a in answers)+'</tr>')
    buttons='<button data-filter="全部" aria-pressed="true">全部 32</button>'+''.join(f'<button data-filter="{s}" aria-pressed="false">{s} {counts[s]}</button>' for s in ['保留候选','优先核实','补充候选','暂缓候选'])
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>数据集与任务选取依据表</title><style>
    @font-face{font-family:doc;src:url('ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#203043;font-family:doc,'Microsoft YaHei',sans-serif;line-height:1.65}main{max-width:1560px;margin:auto;padding:26px}header,.panel{background:white;border:1px solid #dae2eb;border-radius:9px;padding:22px;margin-bottom:18px}h1{font-size:27px;color:black;margin:0 0 10px}p{margin:8px 0 12px}.meta{font-size:13px;color:#627286}.lead{font-size:17px}.note{padding:12px 16px;background:#edf4fb;border-left:4px solid #3574aa}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}button,.download{border:1px solid #b8cada;border-radius:5px;padding:7px 12px;background:white;color:#254c70;font:inherit;cursor:pointer;text-decoration:none}button[aria-pressed=true]{background:#244f76;color:white}.search{padding:9px;font:inherit;border:1px solid #b8cada;border-radius:5px;width:min(480px,100%)}.tablewrap{overflow-x:auto}table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:14px}th,td{border:1px solid #d8e1eb;padding:12px;vertical-align:top;text-align:left;overflow-wrap:anywhere}th{background:#eaf1f7;color:#1a3851}th:first-child{width:16%}tbody tr:nth-child(even){background:#f8fafc}.id{font-size:12px;color:#687a8c;margin-top:5px}.badge{display:inline-block;padding:2px 7px;background:#e6eff8;border-radius:4px;font-size:12px;margin:6px 0}a{color:#256398}details{font-size:12px}summary{cursor:pointer;color:#256398}details p{margin:5px 0}footer{font-size:13px;color:#516378;padding:10px}.count{margin-left:12px;color:#516378}@media(max-width:900px){main{padding:12px}header,.panel{padding:15px}table{min-width:1100px}h1{font-size:23px}}@media print{nav,.search,.count,.download,details{display:none}main{padding:0}body{background:white}header,.panel{border:0;padding:0}table{font-size:10px}th,td{padding:6px}.tablewrap{overflow:visible}@page{size:A3 landscape;margin:10mm}}
    </style><main><header><div class="meta">2026-11-13 · 选取依据 v1 · 对应已有任务登记 v4.4</div><h1>数据集与任务选取依据表</h1><p class="lead">每个候选只回答五个问题。共32项：现有28项用途，以及4个新增数据任务候选。</p><p>建议优先保留12项，其余16项已有用途作为补充；新增ETTh1和WeatherBench优先核实，Energy Efficiency与EEG暂缓。这里的建议针对覆盖价值，不改写已有准入结论；保留候选也不等于新规范已验证。</p><div class="note">PDE轨迹、OISST/DEM区域和CAMELS历史长度扩展并回原任务，不另计数据源。参照分为真实标签／观测、完整模拟场、固定程序输出；最后一类只支持输出保持结论。现有任务已存实现，但耗时和峰值内存尚未统一汇总；新增任务成本仍待核定。本轮未运行实验。</div><p><a class="download" href="数据集与任务选取依据表.xlsx">下载Excel · 一张工作表</a> <a class="download" href="数据集与任务选取依据表.csv">下载CSV</a></p><nav>'''+buttons+'''</nav><input class="search" type="search" aria-label="搜索候选" placeholder="搜索数据集、任务或选取依据"><span class="count" aria-live="polite">显示32项</span></header><div class="panel tablewrap"><table><thead><tr>'''+''.join('<th>'+html.escape(h)+'</th>' for h in HEADERS)+'''</tr></thead><tbody>'''+''.join(trs)+'''</tbody></table></div><footer><p>保留候选：优先保留其结构或用途覆盖；补充候选：保留结果，但与主选覆盖重叠或只回答较窄问题；优先核实：新增覆盖明确，实施证据未齐；暂缓候选：先完成已有同类任务。</p><p>8项结构诊断、3项历史训练用途继续保留在<a href="任务准入审查.html">原任务登记</a>，不混入本轮候选数。D03、D22及D19累计径流任务不恢复。字段完整清单、原始性能和来源引用见<a href="数据集与任务选取依据表.json">证据登记</a>；本表不增加评价指标。</p></footer></main><script>
    let active='全部';const search=document.querySelector('.search');const filter=()=>{let n=0;document.querySelectorAll('tbody tr').forEach(r=>{const ok=(active==='全部'||r.dataset.status===active)&&r.textContent.toLowerCase().includes(search.value.trim().toLowerCase());r.hidden=!ok;if(ok)n++});document.querySelector('.count').textContent='显示'+n+'项'};document.querySelectorAll('button[data-filter]').forEach(b=>b.addEventListener('click',()=>{active=b.dataset.filter;document.querySelectorAll('button[data-filter]').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));filter()}));search.addEventListener('input',filter);
    </script></html>'''
    (OUT/(TITLE+'.html')).write_text(page,encoding='utf-8')
    checks=[]
    def check(n,ok):checks.append({'check':n,'passed':bool(ok)});assert ok,n
    check('28项已有用途完整覆盖',passed=={r[0] for r in DATA if r[0].startswith('D')})
    check('每项恰有五个回答且无空格',all(len(r)==8 and all(str(x).strip() for x in r) for r in DATA))
    check('所有源文档及元数据未改动',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
    check('扩展未重复计为新数据任务',not any(x[0].startswith('E') for x in DATA))
    with (OUT/(TITLE+'.csv')).open(encoding='utf-8-sig') as f:check('CSV逐字段一致',list(csv.DictReader(f))==table)
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        x=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        back=[[''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in x.findall('s:sheetData/s:row',ns)]
        check('XLSX逐单元格一致',back==[HEADERS]+[list(r.values()) for r in table])
        check('右侧空列已隐藏',x.findall('s:cols/s:col',ns)[-1].get('hidden')=='1')
    (OUT/'selection_basis_verification.json').write_text(json.dumps({'status':'passed','checks':checks,'counts':dict(counts),'scope':'文档一致性和覆盖核查；不是实验验证'},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'rows':len(DATA),'counts':dict(counts),'checks':len(checks),'file':str(OUT/(TITLE+'.html'))},ensure_ascii=False))


def build():
    # Preserve the established entry command while generating the current view.
    spec=importlib.util.spec_from_file_location('selection_v2',ROOT/'scripts/rp1/build_dataset_task_selection_basis_v2.py')
    current=importlib.util.module_from_spec(spec);spec.loader.exec_module(current)
    current.build()


if __name__=='__main__':build()
