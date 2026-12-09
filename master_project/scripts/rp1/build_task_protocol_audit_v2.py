"""Build the protocol review documents only. Never load data or execute task models."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import re
import zipfile
import xml.etree.ElementTree as ET

from k1_execution_notice import add_execution_notice

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_task_protocol_audit_20261114_v2'
CONFIG = ROOT / 'configs/rp1/four_task_dataset_algorithm_rules_v2.json'
CURRENT = ROOT / 'configs/rp1/four_task_protocol_current.json'
TITLE = '四项任务协议对齐与简化审查'
ALIAS = ROOT / 'reports/rp1_metric_framework_20261112_v4/数据集与任务表_四项任务版.html'
K1_CONFIG = ROOT / 'configs/rp1/k1_dry_bean_task_v1.json'
K1_REPORT = 'K1_豆类品种识别任务配置表.html'
CLASS_CONFIG = ROOT / 'configs/rp1/classification_evaluation_coverage_v1.json'
CLASS_REPORT = '已知类别识别_评价规则与数据覆盖方案.html'
OLD_REPORT = ROOT / 'reports/rp1_four_task_selection_20261114_v1/数据集筛选与共同算法规则_四项任务版.html'

def rows(keys, values):
    return [dict(zip(keys, value)) for value in values]

SOURCES = rows(['编号', '来源', '核对位置与支持内容', '链接'], [
    ('R01', 'Köklü & Özkan，2020；Computers and Electronics in Agriculture 174, 105507', '作者论文介绍：品种识别用途、16特征、7类、MLP/SVM/kNN/DT与10折交叉验证。未取得原始折分清单及可执行训练代码。', 'https://ilkeraliozkan.com.tr/publication/koklu-multiclass-2020/'),
    ('R02', 'UCI Dry Bean，DOI 10.24432/C50S4B', '数据说明及变量表：13611条记录、16个整数/实值特征；保留字段原名与类型。', 'https://archive.ics.uci.edu/dataset/602/dry+bean+dataset'),
    ('R03', 'Monash Electricity Hourly，Version 3，DOI 10.5281/zenodo.4656140', 'Description及Files：321条小时序列、2012—2014；发布包MD5为18096614662b02640d265ad2a6a416bd。本轮未下载数据包。', 'https://zenodo.org/records/4656140'),
    ('R04', 'Godahewa等，Monash Time Series Forecasting Archive，2021', '数据说明、固定预测评价与公开基线。任务、数据版本与算法实现应共同对齐。', 'https://arxiv.org/abs/2105.06643'),
    ('R05', 'Monash作者代码：fixed_horizon.R', 'Electricity Hourly调用传入forecast_horizon=168；全局回归和CatBoost传入lag=30，integer_conversion=TRUE。已保存固定提交快照。', 'https://github.com/rakshitha123/TSForecasting/blob/d187b057af25a203f8b321ad52edf11bc3c8b619/experiments/fixed_horizon.R'),
    ('R06', 'Monash作者代码：fixed_horizon_functions.R', '按每条序列尾部h个点留出；读取TSF的horizon优先，缺省才使用传入值；结果中NaN替零、可选取整。实施前核对TSF头，不能只读调用参数。', 'https://github.com/rakshitha123/TSForecasting/blob/d187b057af25a203f8b321ad52edf11bc3c8b619/experiments/fixed_horizon_functions.R'),
    ('R07', 'Monash作者代码：global_models.R及global_model_helper.R', '训练期序列均值缩放、跨序列合并训练、递归预测；pooled regression是无截距glm，不能直接改名为Ridge。', 'https://github.com/rakshitha123/TSForecasting/tree/d187b057af25a203f8b321ad52edf11bc3c8b619/models'),
    ('R08', 'Manohar等，Data-Driven Sparse Sensor Placement for Reconstruction，IEEE Control Systems Magazine，2018', 'arXiv v2的Sea surface temperature小节及图10—11：全球周海温、1990—2016、前832快照训练；包含100模态/100观测配置。', 'https://arxiv.org/pdf/1701.07569v2'),
    ('R09', 'SSPOR论文作者补充代码', 'FIG_13_14_ENSO_LS.m：训练均值中心化、SVD、对基底转置作带列主元QR、最小二乘重建；图示测试只用首个留出快照。', 'https://github.com/kmanohar/SSPOR_pub/blob/b264ebdb96dc86c4d497a9b516a44be1d2357a70/MATLAB/FIG_13_14_ENSO_LS.m'),
    ('R10', 'NOAA OI SST V2周产品及作者读取程序', '周产品sst.wkmean.1990-present.nc及lsmask.nc；read_data_enso.m读取坐标、time、mask、sst。与日产品v2.1分别登记。', 'https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.html'),
    ('R11', 'Hobday等，2016；Progress in Oceanography 141, 227–238', '海洋热浪定义：历史气候阈值与持续时间。它支持事件识别用途，不提供本项目四个区域的抽样代表性。', 'https://doi.org/10.1016/j.pocean.2015.12.014'),
    ('R12', 'Oliver作者程序：marineHeatWaves.py', 'detect、alternateClimatology、闰日与事件合并代码；以返回的事件起止区间构造成员，不能仅以逐日超阈值代替。', 'https://github.com/ecjoliver/marineHeatWaves/blob/d7292bf08ade0af213fa760b0d7e4adfe5f52894/marineHeatWaves.py'),
    ('R13', 'NOAA OISST日产品', '保留本地v2.1日海温及已有来源回执，服务区域热浪识别；不与周产品混写为同一文件版本。', 'https://www.ncei.noaa.gov/products/optimum-interpolation-sst'),
])

DECISIONS = [{'任务': 'K1 豆类品种识别',
  '数据结构': '表格数据',
  '本轮决定': '保留Dry Bean；恢复全部16特征，撤回五特征核心配置。',
  '协议依据': 'R01、R02；原任务有农业用途，但原论文采用10折验证。',
  '修订后的定位': '沿用真实品种识别任务，采用本项目一次固定划分；不直接比较原论文交叉验证分数。'},
 {'任务': 'K2 电力负荷预测',
  '数据结构': '时间序列数据',
  '本轮决定': '采用Monash发布版全部321条序列；尾部168小时固定预测；撤回32客户面板和单小时滚动目标。',
  '协议依据': 'R03—R07；固定预测协议与作者代码可追溯。',
  '修订后的定位': '沿用公开预测任务；记录连续输出等处理与作者程序的差别。'},
 {'任务': 'K3 稀疏海温场重建',
  '数据结构': '网格数据',
  '本轮决定': '使用全球周海温，保留100个空间模态，按论文QR方法确定100个观测点；撤回四个小区域隔行隔列取点。',
  '协议依据': 'R08—R10；沿用论文数据产品、训练方法和观测机制。',
  '修订后的定位': '沿用论文重建任务；将评分扩展至全部固定评价周。'},
 {'任务': 'K4 海洋热浪识别',
  '数据结构': '网格数据',
  '本轮决定': '保留日海温四区域与Hobday定义；锁定作者程序，补齐事件成员及参考期规则。',
  '协议依据': 'R11—R13；成熟领域定义与作者实现。',
  '修订后的定位': '按固定领域定义比较四个区域的热浪识别结果。'}]

CARDS = [{'任务': 'K1 豆类品种识别',
  '实际用途': '用种子的16项形态特征识别七个品种，比较嵌入水印前后的分类表现。本任务从已提取的特征表开始，不包含拍照、图像分割和分选设备。',
  '输入数据': 'UCI Dry Bean完整13611条候选记录、16个官方特征。模型保留全部16列；Area和ConvexArea保持整数类型，其他字段按源文件精度保存。Class和记录身份不嵌入。',
  '水印作用阶段': 'S1（使用数据）：用原始数据训练模型，再把评价集中的特征换成水印特征；模型和预处理保持不变。S2（训练模型）：分别用原始特征和水印特征训练，使用相同标签、配置和干净评价集。两个阶段分开报告。',
  '模型或程序': '需要标签训练模型。共同候选为逻辑回归和直方图梯度提升树（HGB）；另用支持向量机（SVM）作同一划分下的参照。SVM的具体核函数和参数仍需登记，不能只凭算法名称声称复现了原论文。',
  '训练与评价范围': '只划分一次：训练集60%、开发集20%、评价集20%，种子为20261114。按类别分层，并把16项特征完全相同的记录放在同一组，防止重复记录跨集合。先处理标签冲突，保留全部合格记录，不为类别平衡删样本。这是本项目划分。',
  '比较哪些结果': '七个品种和评价记录保持不变。比较宏F1下降（U05）、预测类别改变率（U08）；训练用途比较重新训练后的宏F1下降（U11a）。逐类召回和多数类预测只用于检查原始模型。原论文交叉验证准确率不作为本项目宏F1的合格线。',
  '处理规则': '同时登记字段类型、取值范围和派生公式，例如长短轴比与轴长的关系。嵌入后保存并重新读取，再检查这些约束；不能悄悄重算派生字段或填回原值。算法无法满足约束时，记录不兼容原因，保留16特征任务。',
  '原始任务检查': '先在原始数据上训练并保存各模型，比较宏F1、逐类召回和混淆矩阵。简单参照始终预测训练集中最多的品种；SVM使用相同划分。分别记录实现是否正确、是否优于简单参照、与SVM相差多少。详见“原始任务检查”。',
  '开测前准备': '核对官方文件哈希，整理字段公式与精度；保存重复记录、标签冲突的处理记录及划分清单；登记SVM和共同候选的参数及软件版本。尚未开展原始模型检查。',
  '文献依据与本项目调整': 'R01、R02。输入特征和七个品种沿用原任务；单次分组划分和水印字段约束由本项目规定。原论文采用10折交叉验证，本项目不据此增加重复水印试验。'},
 {'任务': 'K2 电力负荷预测',
  '实际用途': '根据客户已有的小时负荷，预测接下来一周的168个小时。比较水印对预测误差和预测值的影响。本任务使用一个固定预测起点，结论针对这一周。',
  '输入数据': '使用Monash Electricity Hourly '
          'v3发布的全部321条序列，沿用原值、顺序和时标说明。数据包MD5为18096614662b02640d265ad2a6a416bd；预期每条26304点，下载后核对。不再自行聚合15分钟数据、剔除换时日期或挑选客户。',
  '水印作用阶段': 'S1（使用数据）：固定用原始数据训练的模型和缩放量，只修改预测起点前的321×30个历史输入值。S2（训练模型）：修改训练输入，预测目标保留原始副本，评价输入保持干净。每个分支使用自己的训练输入建立缩放量，标签与输出按同一缩放量换算。',
  '模型或程序': '对齐作者的合并回归（pooled '
           'regression）和CatBoost：把所有客户的训练样本放在一起训练，输入最近30个小时，递归预测168步。另比较持久性、日周期和周周期朴素预测。原来的逐客户Ridge/HGB及参数网格不再作为主协议。软件版本和具体参数需登记。',
  '训练与评价范围': '每条序列最后168点用于评价，其余历史用于训练。作者固定配置直接使用，不新增调参搜索。以后若增加需要调参的候选，从训练历史末尾另留168点作开发集，并登记这项调整；最终评价段始终不参与调参。',
  '比较哪些结果': '评价全部321×168个目标。先给出每个客户的原始/水印RMSE、RMSE相对增加（U06）及预测输出差异（U07），再对客户等权汇总。客户RMSE的均值与所有点混在一起计算的RMSE分开标注。训练用途沿用U11b；原始误差为0时只报绝对差。',
  '处理规则': '作者脚本会将预测取整、把NaN替换为0。本项目保留连续预测值，以免取整遮蔽水印影响；NaN或Inf记为计算异常。需要核对作者分数时，对已保存的同一预测另生成取整版本，不重复训练。',
  '原始任务检查': '先检查客户数、末尾168点的划分、缩放和逐步预测是否正确，再将两个模型与三种朴素预测比较。使用同一组客户和目标，保存每客户RMSE及客户等权均值。作者分数只有在数据、取整和汇总规则一致时才作直接比较。详见“原始任务检查”。',
  '开测前准备': '保存TSF文件哈希、文件头、序列和评价索引清单；登记作者依赖及运行参数。先核对文件头中的horizon：作者传入的168只在文件未指定时生效，存在冲突就先查明，不直接称为协议一致。尚未下载数据或生成预测。',
  '文献依据与本项目调整': 'R03—R07。数据版本与末尾168小时预测沿用作者方案；连续输出、异常不替零，以及S2中单独保留干净标签，是本项目为水印评价所作的调整。'},
 {'任务': 'K3 稀疏海温场重建',
  '实际用途': '用同一周100个固定位置的海温，重建其他海洋格点的温度，比较水印对重建结果的影响。评价答案来自完整NOAA分析场，不是另一次独立的现场测量。',
  '输入数据': '使用NOAA OI SST '
          'V2全球1°周产品：sst.wkmean.1990-present.nc和lsmask.nc。按时间坐标取1990—2016年，并使用官方海陆掩码。保留原生分辨率；本地四区域0.25°日数据不替代这套周数据。',
  '水印作用阶段': '只修改每周100个观测值。训练完整场、评价完整场、坐标和观测位置保持原始值。重建时只提供这100个观测值，其他格点的答案由评分程序独立保管。',
  '模型或程序': '需要用历史完整场建立重建模型。先用前832周计算各格点平均温度，再对减去均值的场作SVD，保留100个空间模态。按作者的QR方法选100个观测位置，用这些位置的温度求解系数并重建全场，最后加回均值。基底和位置都只由训练数据确定。',
  '训练与评价范围': '前832个周场用于建立模型，之后至2016年底的全部周场用于评价。记录每个周场的真实日期，不把832周写成准确的16个日历年。100个模态和100个观测点取自论文配置，评价时不重新选秩或选点。',
  '比较哪些结果': '只在评价期未被观测的有效海点计算RMSE相对增加（U06）和重建输出差异（U07），单位°C。对固定位置和全部评价周合并平方误差后开方，同时保留逐周结果。结果按格点等权，未作海洋面积加权。',
  '处理规则': '简单参照为训练期各格点的平均温度，即不读取当前观测也能给出的重建。完整场POD投影只用于检查低维模型的表达能力，不作为实际重建方法。局部平面插值已退出全球主比较；以后若加入空间方法，需要规定球面距离和跨经度边界处理。',
  '原始任务检查': '先核对坐标顺序、海陆位置、训练均值、空间基底、QR选点和线性求解，再与作者首个评价周的计算核对。随后对全部评价周计算未观测海点RMSE，与训练均值场比较，并保存矩阵秩和条件数。详见“原始任务检查”。',
  '开测前准备': '下载并记录周数据与海陆掩码的哈希，保存日期清单、100个观测坐标、基底文件哈希和资源预算，核对本地程序与作者计算。已有日数据932格点的文件校验不能替代这些准备。',
  '文献依据与本项目调整': 'R08—R10。训练方法、QR选点及100模态/100观测配置沿用论文；评分从原脚本展示的第一个评价周扩展到全部固定评价周，且只计算未观测位置。当前不增加随机布点或额外观测噪声。'},
 {'任务': 'K4 海洋热浪识别',
  '实际用途': '从每个海洋格点的逐日温度中找出热浪事件及其成员日，用于区域热浪监测。比较水印是否改变这些日期的事件归属；生态损失和其他事件属性不在当前评分范围内。',
  '输入数据': '使用本地OISST v2.1日数据，保留东北太平洋、西地中海、大堡礁邻近海域和加勒比海四个区域内全部预定有效格点。这四个范围由项目固定，结论按区域报告。',
  '水印作用阶段': '修改2012—2021年的连续日温度序列。1982—2011年气候资料保留独立原始副本，通过alternateClimatology传入程序；日期、格点和海陆掩码保持不变。',
  '模型或程序': '直接执行Hobday定义对应的作者程序，不训练模型。阈值取第90百分位，日历窗口为前后各5日，再作31日平滑；连续至少5日超阈值构成事件，相隔不超过2日的事件合并。程序参数见下方详细规则。',
  '训练与评价范围': '1982—2011年用于建立气候参照。连续识别2012—2021年的事件，只对2013—2020年评分。显式指定climatologyPeriod，并且只向alternateClimatology传入所选30年，防止计算窗口读到范围外年份。',
  '比较哪些结果': '对相同格点、相同日期比较事件归属，沿用离散输出改变率（U08）。分子是归属改变的格点日数，分母是全部预定有效格点日数。事件成员从合并后的起日至止日逐日标记，含两个端点和合并的短间隔。',
  '处理规则': '先在完整连续序列上识别，再取评分日期；记录跨年和触及输入序列边界的事件。两侧缓冲年份不能保证事件不触及边界。调用程序前检查缺测、NaN和Inf，发现后停止该输入，避免气候态替值。闰日插值和循环平滑沿用作者实现。detect固定smoothPercentile=True、joinAcrossGaps=True、coldSpells=False、Ly=False；数值参数按上述定义。',
  '原始任务检查': '用同一份原始温度和气候参照，核对作者程序与本地程序的阈值、事件起止和逐日成员。另检查5日持续、2日间隔、阈值相等和闰日等边界。统计原始事件数和覆盖日数；事件为空时记录“缺少事件评价证据”。详见“原始任务检查”。',
  '开测前准备': '登记作者代码与软件版本、程序改动及气候数组哈希，保存原始事件对照记录。旧的逐年截断结果保留原名，不迁成连续期结果；过去用过的年份不标成新盲测数据。',
  '文献依据与本项目调整': 'R11—R13。定义和识别方法沿用文献；四个区域、30年气候参照和评分年份由项目规定。固定原始气候参照后，本任务回答的是水印输入是否改变既有监测规则的输出。'}]

AUDIT = rows(['任务', '上一版设置', '审查决定', '理由与替代规则', '规则归属'], [
    ('K1', '只用五个基本几何字段', '撤回', '恢复16特征；原任务的字段冗余不等于用途证据重复，不能为水印便利改变分类输入。', 'R01、R02的原任务'),
    ('K1', '按五列识别重复记录', '修订', '按完整16特征分组并核查标签冲突，更新划分清单。', '项目防泄漏规则'),
    ('K1', '一次60/20/20划分', '保留并说明差异', '符合单次固定评价安排；不是原论文10折验证，原论文分数不作直接验收线。', '项目适配'),
    ('K1', '优于多数类即可有效', '撤回作为充分条件', '加入同划分SVM参照和逐类核验；没有原始性能时不能填“通过”。', '项目质量要求'),
    ('K2', '从370客户中选32客户', '撤回', '采用Monash发布的321条序列，不另按表现或规模选面板。', 'R03发布数据'),
    ('K2', '自己聚合15分钟、剔除换时日期', '撤回', '采用发布序列值和顺序，保留源时标说明；额外删日会改变基准索引。', 'R03、R06；物理时标问题留在数据说明'),
    ('K2', '168小时输入→下一小时；2014全年滚动评分', '替换', '主协议改为末尾168小时固定预测；作者PR/CatBoost用30个滞后量递归。', 'R05、R06'),
    ('K2', '每客户Ridge/HGB及旧参数网格', '移出对齐配置', '作者采用跨客户pooled regression/CatBoost。旧方法可作以后扩展，不直接改名冒充。', 'R07；算法安排随任务调整'),
    ('K2', '是否照搬预测取整和NaN替零', '显式偏离', '连续输出主评分，异常显式登记；同一预测可生成取整核验视图。避免取整遮蔽水印影响。', '水印评价适配'),
    ('K3', '四个4°×4°小区域日海温', '退出核心重建配置', '采用论文全球周场；旧小区仅保留为历史或以后实现调试，不计核心用途证据。', 'R08—R10'),
    ('K3', '隔行隔列的规则抽点', '替换', '固定100模态/100个训练期QR点；位置冻结后只修改观测值。', 'R09所示配置'),
    ('K3', 'r=4/8/16/32及相对正则化搜索', '撤回', '采用论文100模态与原最小二乘机制，当前不新增秩搜索、正则化或随机传感器比较。', 'R08、R09与项目范围取舍'),
    ('K3', '只照搬论文的一张重建示例图', '不采用', '用后续固定留出序列完整评分，保留首帧作实现核验；避免单图挑选。', '项目评价扩展'),
    ('K4', 'Hobday定义、固定30年参照', '保留', '固定作者版本和输入边界；明确参考期、闰日与连续识别。', 'R11、R12＋项目时间范围'),
    ('K4', '事件成员细节未写明', '补齐', '采用合并后事件区间，包含短间隔；不是单日超阈值掩码。', 'R12输出语义'),
    ('全部', '三来源四任务；K3/K4同一数据文件', '修订计数', '仍是三个来源家族，但有四个数据版本：Dry Bean、电力小时、海温周v2、海温日v2.1。两种海温产品不作为独立领域证据。', '数据版本与独立性分别登记'),
])

ALGORITHMS = [{'任务': 'K1',
  '原安排的处理': '逻辑回归/HGB保留为共同候选；同划分SVM作为文献参照要求。',
  '本轮确定的共同规则': '所有方法共享16特征、分组划分、原始标签和宏F1选择口径；不以不同输入制造模型差异。',
  '下一步算法登记重点': '写清SVM核函数和参数来源，以及各候选的开发预算、预处理和字段限制。登记完成后再训练。'},
 {'任务': 'K2',
  '原安排的处理': '撤回逐客户Ridge/HGB及旧参数搜索，采用作者的跨客户合并训练方法。',
  '本轮确定的共同规则': '合并回归（pooled regression）与CatBoost使用相同客户、30个历史输入及168小时预测目标。',
  '下一步算法登记重点': '锁定R及依赖版本，写明默认参数；固定模型输入试验复用原缩放量，训练试验单独保留干净目标。作者glm模型不改称Ridge。'},
 {'任务': 'K3',
  '原安排的处理': 'POD机制保留，训练范围/基底/选点按原算例更正；局部插值移出全球主比较。',
  '本轮确定的共同规则': 'r=p=100；训练均值中心化、确定性SVD、带列主元QR、最小二乘；空间输入固定。',
  '下一步算法登记重点': '记录数值精度、坐标顺序、QR并列处理和求解误差限；核对作者计算。避免构造全格点两两矩阵造成不必要的内存占用。'},
 {'任务': 'K4',
  '原安排的处理': '保留作者领域程序，不套用分类器或预测器。',
  '本轮确定的共同规则': '相同程序、气候参照、位置和日期；从完整事件区间取成员。',
  '下一步算法登记重点': '锁定依赖版本，列出本地修改，检查事件持续、合并间隔、阈值相等和缺测处理。'}]

GATES = [{'核验项': '来源与协议依据', '具体交付物或判据': '四项任务均有原论文/数据发布依据；电力、重建、热浪的作者代码已保存固定提交和SHA256。', '当前状态': '本轮完成静态核查'},
 {'核验项': '不合理简化处理', '具体交付物或判据': '逐项区分撤回、替换、保留与项目适配；当前入口和结构化配置统一到v2。', '当前状态': '本轮完成'},
 {'核验项': '数据版本与字段',
  '具体交付物或判据': '下载并核验Dry Bean、Monash小时版、NOAA周场；日产品沿用现有回执。落实哈希、数据字典、样本清单与字段约束。',
  '当前状态': '尚未实施；本轮无新实验数据下载'},
 {'核验项': '算法实施登记', '具体交付物或判据': 'K1参照与共同候选参数；K2依赖默认值；K3数值容差；K4参考适配。记录程序commit与环境锁文件。', '当前状态': '协议边界已定，实施参数待登记'},
 {'核验项': '实现一致性', '具体交付物或判据': '用同一原始输入核对作者程序与本地程序的输出；保存差异明细、软件版本和数值误差限。', '当前状态': '待后续获准实施；本轮未运行'},
 {'核验项': '原始任务检查', '具体交付物或判据': '按新增检查清单，逐任务、逐方法报告实现检查、原始表现、参照表现、差值和使用结论。', '当前状态': '无新基线结果，不能标实验通过'},
 {'核验项': '水印配对评价', '具体交付物或判据': '条件固定后每条件一次；消息、密钥、种子和数据版本登记；干净标签/完整场/气候参照独立。', '当前状态': '本阶段不运行'},
 {'核验项': '结论层级', '具体交付物或判据': '原始任务检查合格后，才能有依据地比较水印带来的变化。是否满足实际使用要求，另按有来源的用途容差判断。', '当前状态': '沿用既定结论边界，不增加指标'}]

GENERAL = [{'事项': '研究范围', '统一规定': '保留四种用途：品种识别、未来负荷预测、稀疏观测重建、领域事件识别。数据结构用于展示，监督学习/数值程序用于描述方法，不把二者混成同层分类。'},
 {'事项': '每项任务的依据', '统一规定': 'K1沿用论文分类任务并自定单次划分；K2沿用公开预测基准；K3沿用论文重建算例；K4应用领域事件定义。逐项说明沿用了什么、改了什么。'},
 {'事项': '一次条件一次执行', '统一规定': '不重复种子、不重复抽样、不重复BER。不同客户、目标时刻和留出周是固定评价集合，不伪装成重复实验。训练/开发候选的范围在执行前登记，本轮不运行。'},
 {'事项': '指标与BER',
  '统一规定': '沿用metric_test_rules_v4_1.json和task_metric_registry_v4_2.json；不增指标，不恢复消息完整恢复率或消息声明误接受率；不额外加ECC/CRC。擦除位计误码，BER分母为原消息总比特数。'},
 {'事项': '版本统一',
  '统一规定': 'four_task_protocol_current.json指向v2。v1配置与历史结果留存，旧页显示已替代；当前四任务表展示v2，旧五字段/32客户/四小区重建配置不再生效。正式指标主表本轮不改写。'},
 {'事项': '准备状态', '统一规定': '文献和代码阅读已完成。实验数据检查、程序输出核对和原始表现检查尚未执行，分别记录状态。下载的只有文献和代码快照。'},
 {'事项': '资源安排', '统一规定': '撤回旧“最多32客户、四小区、单拟合30分钟”的执行预算。新规模先按数据尺寸和算法复杂度登记内存/时间预算；超限如实标未完成，不静默缩小数据冒充主任务。'},
 {'事项': '结论范围', '统一规定': '分别报告四项用途的变化。两个海温任务共用同一数据来源家族，不算两个独立领域；不汇成缺少依据的总分或通过概率。'}]

FEATURES = ['Area', 'Perimeter', 'MajorAxisLength', 'MinorAxisLength', 'AspectRatio', 'Eccentricity', 'ConvexArea', 'EquivDiameter', 'Extent', 'Solidity', 'roundness', 'Compactness', 'ShapeFactor1', 'ShapeFactor2', 'ShapeFactor3', 'ShapeFactor4']

CHECK_STEPS = rows(['顺序', '具体操作', '留下什么记录'], [
    ('1. 固定检查条件', '在看评价结果前，写定数据版本、划分、模型参数、比较方法、评分范围和数值误差限。K1只用开发集选择配置；K2/K3/K4沿用已登记的固定方案。', '一份配置清单；当前尚缺的算法参数和程序误差限先补齐。'),
    ('2. 检查数据与程序', '核对标签、时间顺序、坐标和缺测；确保模型只读取规定输入。可对照作者程序的任务，用相同输入核对中间量和输出。', '逐项记录一致或不一致，附文件、样本或日期位置；发现错误先修实现。'),
    ('3. 保存原始结果', '各固定模型配置训练一次，保存模型及原始预测。K3保存基底、观测位置和重建结果；K4保存气候参照与事件清单。后续评分直接读取这些结果。', '模型/程序版本、原始输出及文件哈希。已有同版本结果能复用就复用，不为检查新增重复种子或BER试验。'),
    ('4. 比较并作记录', '按下表计算原始表现、参照表现及差值。逐方法记录实现检查和最低能力检查，再写清结果能支持什么结论。', '一份原始任务检查记录；不把程序跑通或刚超过简单参照写成满足实际使用要求。'),
])

BASELINE_CHECKS = [
    {
        '任务': 'K1 豆类品种识别',
        '具体怎么做': '在同一训练/开发/评价划分上检查逻辑回归、HGB和SVM。对每条原始评价记录保存真实品种和预测品种，计算宏F1、七类召回及混淆矩阵。',
        '与什么比较': '简单参照：始终预测训练集中样本最多的品种；并列时按预先登记的类别顺序选取。文献方法参照：同一划分、同样16个特征训练的SVM。',
        '怎样判定': '数据无跨集合重复泄漏、预处理只用训练数据、评分复算一致，才算实现检查通过。最低能力条件为宏F1高于多数类参照且七类召回均大于0。另报告与SVM的宏F1差和各类差异；不设没有依据的“必须接近SVM多少”门槛，也不拿原论文10折准确率验收。',
        '未满足时怎么办': '实现错误先修复并保留修改记录；若实现正确但最低能力未达标，将该方法标为原始表现不足。保留全部预定方法结果，不根据评价集重新划分、删类别或调参。',
        '检查记录': '方法、宏F1、各类召回、混淆矩阵；多数类宏F1；与多数类及SVM的差；实现状态、最低能力状态、限制说明。',
        '通过后能说明什么': '在这次固定评价中，该模型能区分七类且优于多数类预测，可据此比较水印前后变化。实际分选精度是否合格，需要另有分选用途要求。',
    },
    {
        '任务': 'K2 电力负荷预测',
        '具体怎么做': '分别保存合并回归和CatBoost对321个客户最后168小时的预测。检查递归预测只使用起点前历史和已经预测出的值，没有读到评价期真实负荷；逐客户计算RMSE。',
        '与什么比较': '在相同预测起点计算三种参照：持久性重复最后一个值；日周期重复最后24小时；周周期重复最后168小时。均一次预测完整一周，不在中途读取真实值。',
        '怎样判定': '数据索引、缩放、递归步骤和评分核对通过后，以321个客户RMSE的等权均值比较。模型均值低于三种参照中最低的均值，才通过最低能力检查；参照按整体均值选定，不为每个客户事后挑最有利的参照。仍报告全部客户结果。',
        '未满足时怎么办': '出现NaN/Inf或读入未来值，先处理程序问题；实现正确却未超过参照，记录原始表现不足。禁止删掉误差大的客户或更换评价周。核对公开分数时先统一数据、取整和汇总方式。',
        '检查记录': '每客户的模型及三种参照RMSE、差值；321客户等权均值；相对各参照改善/持平/变差的客户数；实现状态和最低能力状态。客户数是诊断记录，不新增正式指标。',
        '通过后能说明什么': '在固定这一周，模型利用历史关系取得了优于所列朴素方法的整体预测表现，可比较水印带来的误差变化；尚不能推断全年调度收益。',
    },
    {
        '任务': 'K3 稀疏海温场重建',
        '具体怎么做': '固定前832周建立的均值、100个模态和100个观测点。先核对作者首个评价周的选点和重建计算，再重建全部预定评价周；仅对未观测海点评分。记录观测矩阵秩和条件数。',
        '与什么比较': '对同一批格点和周，始终输出训练期均值场。这个参照不使用当前周的观测。完整场POD投影仅用于检查模型表达能力，不混入实际重建方法的比较。',
        '怎样判定': '坐标、掩码、训练均值和选点正确；对照计算满足预先登记的数值误差限，且观测矩阵满足所用求解条件，才算实现通过。全部未观测格点周的重建RMSE低于均值场RMSE，才通过最低能力检查；同时报告差值，不能把任意小改善称为实际可用。',
        '未满足时怎么办': '先查坐标顺序、是否读到未观测答案，以及线性求解问题。实现正确但未超过均值场，保留结果并标为原始表现不足；不能从评价周中挑好看的图，或看过结果再改模态数和观测位置。',
        '检查记录': '观测坐标、模型文件、作者计算差异、矩阵秩/条件数；重建和均值场的整体RMSE及逐周明细；实现状态和最低能力状态。',
        '通过后能说明什么': '在所选周场中，固定观测为恢复未观测海点提供了有效信息，可以评价水印对这一重建过程的影响；参照仍是NOAA分析产品。',
    },
    {
        '任务': 'K4 海洋热浪识别',
        '具体怎么做': '使用相同原始日序列和气候参照，核对作者程序与本地程序的阈值、事件起止和逐日成员。检查连续4/5日超阈值、事件间隔2/3日、温度等于阈值、闰日和跨年处理；确认缺测在调用前被拦截。',
        '与什么比较': '固定版本的作者程序及已写明的事件规则。没有独立人工事件标签，因此不计算或声称事件识别准确率。若直接使用作者程序，重点核对输入转换、参考期和成员日提取。',
        '怎样判定': '事件起止和成员布尔值必须一致；气候数值按预登记误差限核对，边界检查全部符合规则。另检查评价范围是否实际包含热浪事件：有事件才具有事件变化评价证据；实现一致和事件覆盖分别记状态。',
        '未满足时怎么办': '程序不一致先修复，不按结果修改事件定义。零事件格点按原范围保留；若整个范围没有事件，标为缺少事件评价证据，不能把全为0的成员序列当成用途保持的有力证据。',
        '检查记录': '气候参照版本及数值差、两份事件清单、逐日成员差异位置、边界检查记录、原始事件数和覆盖日数；实现状态和事件覆盖状态。',
        '通过后能说明什么': '程序正确执行了指定定义，且评价数据含有可比较的事件；后续可判断水印是否改变事件成员，不把程序一致等同于独立真值准确率。',
    },
]

CHECK_DECISIONS = rows(['记录结论', '使用条件', '后续处理'], [
    ('待检查', '数据、参数、实现核验或原始结果尚未完成。目前四项任务均处于此状态。', '补齐准备，获得后续实验授权后执行；不填入虚构的分数。'),
    ('实现检查未通过', '发现数据泄漏、输入错位、输出不一致或其他实现错误。', '记录错误与修订版本；当前结果不用于水印用途结论。修复后的重算保留原因，不作为多次随机重复择优。'),
    ('原始表现不足／缺少事件证据', '实现正确，但K1—K3未满足对应最低能力条件，或K4整个范围无事件。', '保留预定结果及原因；该方法或范围不支撑“有效用途得到保持”的核心结论。'),
    ('可用于水印前后比较', '实现检查通过，且满足K1—K3最低能力条件或K4事件覆盖要求；K1还须有同划分SVM差异记录。', '复用原始模型和结果作配对比较，报告表现与限制；满足行业使用要求仍需独立的用途标准。'),
])

# Use one column for task-specific semantics; no blank columns for other tasks.
for card in CARDS:
    specific = {'字段关系', '作者后处理的取舍', '参照与诊断', '边界与缺测规则'}
    normalized = {('关键规则' if key in specific else key): value for key, value in card.items()}
    card.clear()
    card.update(normalized)

def build():
    OUT.mkdir(parents=True, exist_ok=True)
    k1 = json.loads(K1_CONFIG.read_text())
    classification = json.loads(CLASS_CONFIG.read_text())
    implementation_path = ROOT / classification['implementation_review']['config']
    implementation = json.loads(implementation_path.read_text())
    CARDS[0].update({
        '任务': 'K1 已知类别识别',
        '实际用途': '根据数值特征识别每条记录所属的已知类别，覆盖二分类和多分类。Dry Bean暂且保留；HTRU2脉冲星候选识别及气体类别识别已完成任务实现审查，建议纳入。',
        '输入数据': '当前具体配置使用Dry Bean全部16项数值特征与原始Class标签。新增HTRU2为8项统计特征；气体数据为128项传感器响应特征，官方文件和时间划分已核验。三者均按表格数据展示，标签和身份不嵌入。',
        '水印作用阶段': '包含用水印数据训练模型，分两种用途评价。①已有模型使用水印数据：用原始数据训练模型，只给评价数据加水印，模型保持固定。②用水印数据训练模型：给训练特征加水印，保留原始标签，重新训练三个模型，再用同一份原始评价数据比较性能。两种用途分别进行。',
        '模型或程序': '共同考虑逻辑回归、HGB和RBF-SVM。Dry Bean已登记4、4、9组参数候选；新增数据分别按维数和输入尺度登记参数。各模型仅按原始开发集宏F1选参，保留三个模型结果。',
        '训练与评价范围': '每类按60/20/20目标比例划分一次，种子20261114。按完整16特征建立重复组，组内标签冲突则停止；整组分配，保存实际比例和行号清单。选参后复用已拟合模型，开发集不合并重训。',
        '处理规则': '在原始尺度嵌入，保存并重读后检查类型、取值范围及身份。LR/SVM按训练集统计量标准化，HGB直接读取16列。派生字段不自动重算；公式残差单独记录关系变化，不设逐位相等门槛。完整规则见K1任务配置表。',
        '比较哪些结果': '共同主指标为宏F1下降，S1对应U05、S2对应U11a；同时报告准确率的原始值、水印值及下降百分点。逐类Precision/Recall/F1和混淆矩阵用于诊断；S1另存U08。各数据集登记自身类别清单，不固定为七类。',
        '训练与评价范围': 'Dry Bean沿用60/20/20分层分组规则。HTRU2已保存10738/3580/3580条的一次分层分组划分；气体数据固定批次1—5训练、6开发、7—10评价，均已保存逐行清单。',
        '原始任务检查': '分别检查每个数据集、每个模型的原始宏F1、准确率、逐类结果和多数类参照。记录实现正确性与基本辨别能力；原始表现不足的结果单列。共同规则见分类评价方案。',
        '开测前准备': '新增数据的文件和划分已核验；补齐两套任务参数、输入约束与适配程序，先做不训练模型的接口检查。原始模型及水印实验尚未运行。',
        '文献依据与本项目调整': 'Dry Bean用途沿用R01、R02；分类共同方案另列指纹评价、水印训练用途、HTRU2及TabZilla文献。数据筛选与评分规则由本项目明确，分开记录来源做法和项目调整。',
    })
    CARDS[0]['处理规则'] = '水印作用于原始尺度的数值特征。LR/SVM只用训练输入拟合标准化，HGB使用规定的原始尺度；各数据集单独登记字段约束。Dry Bean的正值、整数及几何约束不直接套到其他数据。'
    DECISIONS[0]['任务'] = 'K1 已知类别识别'
    DECISIONS[0]['本轮决定'] = 'Dry Bean暂且保留；HTRU2与气体数据通过任务实现审查，建议纳入。新增任务均采用标准算法库及统一评分。'
    DECISIONS[0]['修订后的定位'] = 'K1是任务类别；Dry Bean已有配置，两个新增实例已完成文件与实现审查，模型配置和原始性能待完成。'
    BASELINE_CHECKS[0]['任务'] = 'K1 已知类别识别'
    BASELINE_CHECKS[0]['具体怎么做'] = '各数据集用固定划分检查LR、HGB和RBF-SVM，保存真实/预测类别，计算宏F1、准确率、逐类Precision/Recall/F1和混淆矩阵。'
    BASELINE_CHECKS[0]['怎样判定'] = classification['baseline_and_training']['minimum_check'] + classification['baseline_and_training']['evidence_strength']
    BASELINE_CHECKS[0]['检查记录'] = '数据集、模型、宏F1、准确率、逐类结果、混淆矩阵；与多数类及SVM的差；实现状态和原始能力状态。'
    BASELINE_CHECKS[0]['通过后能说明什么'] = '原始模型具有基本类别辨别能力，可在同一评价集上比较水印引起的变化。实际用途达标按预先登记的应用要求判断。'
    ALGORITHMS[0]['本轮确定的共同规则'] = '共同采用LR、HGB和RBF-SVM，原始开发集按宏F1选参。Dry Bean已登记4/4/9组候选；补充数据按各自维数和尺度登记参数。S1固定模型，S2固定参数训练。'
    ALGORITHMS[0]['下一步算法登记重点'] = '已固定HTRU2字段和划分、气体时间批次；下一步登记两套数据的候选参数、输入约束与适配接口。'
    GATES[3]['具体交付物或判据'] = 'K1参数、输入处理、划分和评分已登记；继续逐项明确K2依赖默认值、K3数值容差和K4参考适配。'
    GATES[3]['当前状态'] = 'Dry Bean配置完成；新增K1实例待补模型配置；K2—K4待逐项完成；实验均未运行'
    protected = [ROOT / p for p in [
        'configs/rp1/metric_test_rules_v4_1.json', 'configs/rp1/task_metric_registry_v4_2.json',
        'configs/rp1/four_task_dataset_algorithm_rules_v1.json',
        'reports/rp1_metric_framework_20261112_v4/评价指标体系表_BER统一版.html',
        'reports/rp1_metric_framework_20261112_v4/数据集与任务选取依据表.html']]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    evidence = json.loads((OUT / 'evidence/manifest.json').read_text())
    old = json.loads((ROOT / 'configs/rp1/four_task_dataset_algorithm_rules_v1.json').read_text())
    payload = {
        'version': 'v2.4', 'date': '2026-11-14', 'status': 'classification_implementation_review_complete',
        'experiments_run': False, 'new_experiment_data_downloaded': False, 'author_code_executed': False,
        'supersedes': 'configs/rp1/four_task_dataset_algorithm_rules_v1.json',
        'source_families': 3, 'data_product_versions': 4, 'task_instances': 4,
        'material_passport': {'type': 'protocol_review', 'scope': '四项既定用途的来源与简化审查', 'evidence': '公开来源与作者代码静态检查', 'execution_status': 'not_run', 'human_read_status': 'not_attested'},
        'decisions': DECISIONS, 'task_cards': CARDS, 'simplification_audit': AUDIT,
        'algorithm_disposition': ALGORITHMS, 'implementation_gates': GATES, 'general_rules': GENERAL,
        'baseline_check_steps': CHECK_STEPS, 'baseline_checks': BASELINE_CHECKS,
        'baseline_check_decisions': CHECK_DECISIONS,
        'baseline_check_status': {c['任务'].split()[0]: 'not_run' for c in BASELINE_CHECKS},
        'baseline_rule_origin': '本项目原始任务检查方案；用于判断结果是否适合水印前后比较，不作为来源论文或行业验收标准。',
        'sources': SOURCES, 'evidence_manifest': evidence, 'protected_sha256': hashes,
        'protocol_parameters': {
            'K1': {'feature_count': 16, 'feature_names': FEATURES, 'integer_features': ['Area', 'ConvexArea'], 'feature_names_check': 'match source schema before execution; preserve source case', 'classes': 7, 'split_fractions': [0.6, 0.2, 0.2], 'split_seed': 20261114, 'group_columns': 'all_16_features', 'folds': 1, 'split_origin': 'project_adaptation', 'reference_family': 'SVM', 'common_candidates': ['multinomial_logistic', 'HistGradientBoostingClassifier'], 'hyperparameters_frozen': False},
            'K2': {'source_doi': '10.5281/zenodo.4656140', 'zip_md5': '18096614662b02640d265ad2a6a416bd', 'series_count_expected': 321, 'length_expected': 26304, 'forecast_horizon': 168, 'horizon_header_must_be_checked': True, 'test_slice': '[-168:]', 'train_slice': '[:-168]', 'lag': 30, 'origin_count_per_series': 1, 'models': ['pooled_regression', 'CatBoost'], 'round_main_predictions': False, 'replace_invalid_predictions_with_zero': False, 'author_commit': 'd187b057af25a203f8b321ad52edf11bc3c8b619', 'legacy_panel_active': False, 'legacy_search_active': False, 'S1_carrier': '321_series_x_last_30_history_values', 'S2_labels': 'independent_original_copy'},
            'K3': {'product': 'NOAA_OI_SST_V2_weekly', 'files': ['sst.wkmean.1990-present.nc', 'lsmask.nc'], 'domain': 'global_valid_ocean_cells', 'years': [1990, 2016], 'training_snapshots': 832, 'evaluation': 'all_later_snapshots_through_2016', 'rank': 100, 'sensors': 100, 'sensor_method': 'pivoted_QR_on_transposed_training_basis', 'centering': 'per_cell_training_mean', 'solve': 'unregularized_least_squares', 'score_observed_cells': False, 'author_commit': 'b264ebdb96dc86c4d497a9b516a44be1d2357a70', 'legacy_small_regions_active': False},
            'K4': {'product': 'OISST_v2.1_daily', 'regions': old['regions'], 'climatology_years': [1982, 2011], 'host_years': [2012, 2021], 'score_years': [2013, 2020], 'percentile': 90, 'window_half_width': 5, 'smooth_width': 31, 'min_duration': 5, 'max_gap': 2, 'membership': 'inclusive_merged_event_intervals', 'missing': 'reject_before_detect', 'author_commit': 'd7292bf08ade0af213fa760b0d7e4adfe5f52894'},
        },
        'next_action': '完成HTRU2与气体数据的模型参数、输入约束及适配代码，先做不训练模型的接口检查；后续再逐项整理K2—K4。本阶段不运行实验。',
    }
    payload['protocol_parameters']['K1'].update({
        'hyperparameters_frozen': True,
        'hyperparameters_frozen_meaning': '候选范围和选择规则已固定，最优参数尚未通过实验选定',
        'selected_parameters_status': 'not_selected',
        'task_config': str(K1_CONFIG.relative_to(ROOT)),
        'task_config_sha256': hashlib.sha256(K1_CONFIG.read_bytes()).hexdigest(),
        'task_report': str((OUT / K1_REPORT).relative_to(ROOT)),
        'candidate_counts': {m['id']: m['candidate_count'] for m in k1['models']},
        'refit_train_plus_dev': False,
    })
    payload['task_configuration_status'] = {'K1': 'defined_not_run', 'K2': 'pending', 'K3': 'pending', 'K4': 'pending'}
    payload['task_configuration_status']['K1'] = 'common_rules_defined_DryBean_configured_supplements_pending'
    payload['classification_rules'] = {'config': str(CLASS_CONFIG.relative_to(ROOT)), 'sha256': hashlib.sha256(CLASS_CONFIG.read_bytes()).hexdigest(), 'report': str((OUT / CLASS_REPORT).relative_to(ROOT))}
    payload['implementation_review'] = {'config': str(implementation_path.relative_to(ROOT)), 'sha256': hashlib.sha256(implementation_path.read_bytes()).hexdigest(), 'report': classification['implementation_review']['report']}
    payload['classification_candidates'] = [{k: x[k] for k in ['id','name','decision','screen_status','execution_status']} for x in classification['candidates']]
    payload['count_scope'] = '来源家族、数据产品及任务实例计数沿用已有四项配置；新增建议与候选不计为已落实实验。'
    payload['protocol_parameters']['K1']['configured_instance'] = 'Dry Bean；此处16特征和七类参数只适用于该实例'
    CONFIG.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    (OUT / '方案登记.json').write_text(CONFIG.read_text())
    CURRENT.write_text(json.dumps({'version': 'v2.4', 'config': str(CONFIG.relative_to(ROOT)), 'report': str((OUT / (TITLE + '.html')).relative_to(ROOT)), 'entry': str(ALIAS.relative_to(ROOT)), 'task_configs': {'K1': str(K1_CONFIG.relative_to(ROOT))}, 'classification_rules': str(CLASS_CONFIG.relative_to(ROOT)), 'implementation_review': str(implementation_path.relative_to(ROOT)), 'experiments_authorized': (ROOT / 'configs/rp1/k1_current_execution.json').exists(), 'authorization_scope': 'K1执行范围与最新结果见k1_current_execution', 'k1_current_execution': 'configs/rp1/k1_current_execution.json'}, ensure_ascii=False, indent=2) + '\n')

    tables = [('审查结论', DECISIONS), ('任务协议', CARDS), ('简化取舍', AUDIT), ('算法处理', ALGORITHMS), ('实施核验', GATES), ('统一规则', GENERAL), ('来源依据', SOURCES), ('检查步骤', CHECK_STEPS), ('原始任务检查', BASELINE_CHECKS), ('检查结论如何使用', CHECK_DECISIONS)]
    for name, rr in tables:
        with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    spec = importlib.util.spec_from_file_location('metric_doc', ROOT / 'scripts/rp1/build_metric_framework_v4.py')
    lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib); lib.OUT = OUT
    # Long protocol records are vertical in Excel as well as HTML.
    workbook_tables = [(n, rows(['任务', '字段', '规定'], [(r['任务'], k, v) for r in rr for k, v in r.items() if k != '任务']) if n in ('任务协议', '原始任务检查') else rr) for n, rr in tables]
    lib.make_workbook(workbook_tables, filename=TITLE + '.xlsx', verification='workbook_verification.json')
    e = html.escape
    def text(value):
        return re.sub(r'R\d{2}', lambda m: f'<a href="#ref-{m[0]}">{m[0]}</a>', e(str(value)))
    def table(rr):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + e(k) + '</th>' for k in rr[0]) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + text(v) + '</td>' for v in r.values()) + '</tr>' for r in rr) + '</tbody></table></div>'
    sections = {}
    for i, (name, rr) in enumerate(tables):
        if name == '任务协议':
            body = '<p>先看用途、输入和水印作用位置；训练划分、评分及程序细节可展开查看。</p>'
            for r in rr:
                overview = ['实际用途', '输入数据', '水印作用阶段', '模型或程序']
                def fields(keys):
                    return '<dl>' + ''.join('<dt>' + e(k) + '</dt><dd>' + text(r[k]) + '</dd>' for k in keys) + '</dl>'
                body += '<article id="' + r['任务'].split()[0] + '"><h3>' + e(r['任务']) + '</h3>' + fields(overview)
                if r['任务'].startswith('K1 '):
                    body += '<p><a href="' + CLASS_REPORT + '">先看：分类共同规则与数据覆盖方案</a> · <a href="' + K1_REPORT + '">Dry Bean具体任务配置</a></p>'
                body += '<details><summary>查看训练划分、评分及程序细节</summary>' + fields([k for k in r if k != '任务' and k not in overview]) + '</details></article>'
        elif name == '原始任务检查':
            body = '<p>先确认原始数据上的任务程序算得对，再判断结果是否适合比较水印影响。下面的最低条件是本项目的检查规则，行业用途是否合格另按实际使用要求判断。</p>'
            body += ''.join('<article id="check-' + r['任务'].split()[0] + '"><h3>' + e(r['任务']) + '</h3><dl>' + ''.join('<dt>' + e(k) + '</dt><dd>' + text(v) + '</dd>' for k, v in r.items() if k != '任务') + '</dl></article>' for r in rr)
        elif name == '来源依据':
            body = '<ol>' + ''.join('<li id="ref-' + r['编号'] + '"><a href="' + e(r['链接'], quote=True) + '">' + e(r['编号'] + ' ' + r['来源']) + '</a><p>' + e(r['核对位置与支持内容']) + '</p></li>' for r in rr) + '</ol><p><a href="evidence/manifest.json">代码快照与SHA256回执</a>；仅作静态阅读，未执行第三方代码。</p>'
        else:
            body = table(rr)
        sections[i] = f'<section id="s{i}"><h2>{name}</h2>{body}</section>'
    # Keep existing anchors stable while putting the requested explanation near the top.
    section_order = [0, 7, 8, 9, 1, 2, 3, 4, 5, 6]
    sections = ''.join(sections[i] for i in section_order)
    css = """@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#24313a;font:16px/1.8 doc,'Microsoft YaHei','Noto Sans CJK SC',sans-serif}main{max-width:1360px;margin:auto;padding:24px}header,section{background:white;padding:26px;border:1px solid #dbe2e8;border-radius:8px;margin-bottom:20px}h1,h2,h3{color:#000}h1{font-size:28px}h2{font-size:22px}h3{font-size:19px}a{color:#225e86}nav{display:flex;flex-wrap:wrap;gap:12px 20px}.lead{padding:15px;background:#edf4f9;border-left:4px solid #3f7392}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px;min-width:760px}th,td{padding:12px;text-align:left;vertical-align:top;border:1px solid #dce3e8;overflow-wrap:anywhere}th{background:#edf3f7}td:first-child{min-width:120px}tbody tr:nth-child(even){background:#fafbfc}article{padding-top:10px;margin-top:24px;border-top:2px solid #dce3e8}dl{display:grid;grid-template-columns:170px 1fr;gap:12px 20px}dt{font-weight:bold}dd{margin:0}li{margin:16px 0}li p{margin:3px 0}small,footer{color:#53616b;font-size:13px}@media(max-width:800px){main{padding:10px}header,section{padding:16px}dl{grid-template-columns:1fr}dd{margin-bottom:10px}}@media print{nav{display:none}main{padding:0}section{border:0}.scroll{overflow:visible}table{min-width:0;font-size:10px}@page{size:A3 landscape;margin:12mm}}"""
    css += 'details{margin:18px 0;padding:12px 16px;background:#f7f9fb;border:1px solid #dce3e8;border-radius:6px}summary{cursor:pointer;color:#225e86;font-weight:bold}details dl{margin-top:18px}'
    nav = ''.join(f'<a href="#s{i}">{tables[i][0]}</a>' for i in section_order)
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE} v2.4</title><style>{css}</style></head><body><main><header><small>2026-11-14 · v2.4 · 任务协议审查</small><h1>{TITLE}</h1><p class="lead"><b>当前重点：K1已知类别识别。</b>Dry Bean暂且保留；HTRU2与气体数据已完成任务实现审查、文件核验和固定划分，建议纳入。</p><p><a href="{CLASS_REPORT}">先看分类共同规则与数据取舍</a>。<a href="新增分类数据集_任务实现审查.html">查看新增任务实现审查</a>。下一步补齐新增任务的模型参数和输入适配；K2—K4保留原方案，实验尚未执行。</p><nav>{nav}<a href="{TITLE}.xlsx">下载Excel</a><a href="方案登记.json">结构化配置</a></nav></header>{sections}<footer>当前版本由 configs/rp1/four_task_protocol_current.json 指定。v1为历史方案。研究内容一规则和正式指标主表保持原状；本轮不新增指标。</footer></main></body></html>'''
    page = add_execution_notice(page)
    (OUT / (TITLE + '.html')).write_text(page)
    alias_page = page.replace("../rp1_metric_framework_20261112_v4/ui_font.ttf", "ui_font.ttf")
    for target in [TITLE + '.xlsx', '方案登记.json', 'evidence/manifest.json', K1_REPORT, CLASS_REPORT, '新增分类数据集_任务实现审查.html']:
        alias_page = alias_page.replace('href="' + target + '"', 'href="../' + OUT.name + '/' + target + '"')
    ALIAS.write_text(alias_page)
    if OLD_REPORT.exists():
        old_html = OLD_REPORT.read_text()
        if 'id="protocol-superseded-v2"' not in old_html:
            notice = f'<aside id="protocol-superseded-v2" style="padding:20px;background:#fff1d8;border:2px solid #c38a22"><b>此页为已替代的v1历史方案。</b>五特征、32客户与小区域核心重建配置已撤回。<a href="../{OUT.name}/{TITLE}.html">查看当前v2任务协议与审查结论</a>。</aside>'
            OLD_REPORT.write_text(old_html.replace('<main>', '<main>' + notice, 1))

    checks = []
    def check(name, ok):
        checks.append({'check': name, 'passed': bool(ok)})
        assert ok, name
    check('四任务及四种数据版本', len(CARDS) == 4 and payload['source_families'] == 3 and payload['data_product_versions'] == 4)
    check('全部单元格有内容', all(str(v).strip() for _, rr in tables for r in rr for v in r.values()))
    check('v1及正式指标文件未改写', all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in hashes.items()))
    check('配置与报告登记一致', json.loads(CONFIG.read_text()) == json.loads((OUT / '方案登记.json').read_text()))
    check('入口已使用v2', 'v2.4' in ALIAS.read_text() and '分类共同规则' in ALIAS.read_text())
    check('K1配置与入口完整', K1_REPORT in page and (OUT / K1_REPORT).exists() and payload['protocol_parameters']['K1']['hyperparameters_frozen'])
    check('单次与未执行标记', not payload['experiments_run'] and not payload['author_code_executed'] and payload['protocol_parameters']['K1']['folds'] == 1)
    for receipt in evidence['files']:
        check('来源快照哈希 ' + receipt['file'], hashlib.sha256((OUT / 'evidence' / receipt['file']).read_bytes()).hexdigest() == receipt['sha256'])
    code = (OUT / 'evidence/fixed_horizon.R').read_text()
    check('作者电力lag30及h168调用已核对', '"electricity_hourly", 30, "electricity_hourly_dataset.tsf", "pooled_regression", "series_name", "start_timestamp", 168, TRUE' in code)
    code = (OUT / 'evidence/sspor_FIG_13_14_ENSO_LS.m').read_text()
    check('作者重建训练及QR机制已核对', 'Itrain = Iord(1:52*16)' in code and "qr(Psi(:,1:r)','vector')" in code and 'R = [100 200 r_opt 600]' in code)
    refs = {r['编号'] for r in SOURCES}
    check('引用编号有效', set(re.findall(r'R\d{2}', page)) <= refs)
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT / (TITLE + '.xlsx')) as z:
        for i, (name, rr) in enumerate(workbook_tables, 1):
            sheet = ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back = [[''.join(c.itertext()) for c in row.findall('s:c/s:is', ns)] for row in sheet.findall('s:sheetData/s:row', ns)]
            check('Excel内容一致 ' + name, back == [list(rr[0])] + [list(r.values()) for r in rr])
    for name, rr in tables:
        with (OUT / (name + '.csv')).open(encoding='utf-8-sig') as f:
            check('CSV内容一致 ' + name, list(csv.DictReader(f)) == rr)
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'scope': '文档、引用与配置一致性；不构成实验核验', 'checks': checks, 'experiments_run': False}, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'report': str(OUT / (TITLE + '.html')), 'config': str(CONFIG), 'checks': len(checks), 'experiments_run': False}, ensure_ascii=False))

if __name__ == '__main__':
    build()
