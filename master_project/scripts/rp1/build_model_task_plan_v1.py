"""Build a prospective model/task design from the saved v4.4 registry.

Documentation only. Uses the standard library; never imports experiment code.
The active admission registry, datasets, models and results are read-only inputs.
"""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import json
import shutil
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'reports/rp1_metric_framework_20261112_v4'
OUT = ROOT / 'reports/rp1_model_task_plan_20261113_v1'
VERSION = '模型与任务统一安排 v1 · 2026-11-13'


def rows(headers, values):
    assert all(len(v) == len(headers) for v in values)
    return [dict(zip(headers, v)) for v in values]


REFERENCES = rows(['编号', '来源', '链接', '核查所得与使用范围'], [
    ['R01', 'Grinsztajn等，NeurIPS 2022：Why do tree-based models still outperform deep learning on typical tabular data?', 'https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html', '45个表格数据集的比较支持纳入树模型。本文选ExtraTrees和直方图梯度提升是本研究的实施选择，论文没有要求这两个具体实现，也未证明树模型在所有数据上占优。'],
    ['R02', 'scikit-learn官方文档：Ensembles', 'https://scikit-learn.org/stable/modules/ensemble.html', '核对ExtraTrees的随机阈值机制及直方图梯度提升类别。采用两者是为了覆盖并行树集成和逐步提升两种拟合方式；正式运行须固定软件版本。'],
    ['R03', 'Dempster等，KDD 2021：MINIROCKET', 'https://arxiv.org/abs/2012.08791', '支持采用卷积特征变换加线性分类器作为序列分类代表。这里不引用论文速度数字作为本项目性能。'],
    ['R04', 'MiniRocket作者仓库：multivariate实现', 'https://github.com/angus924/minirocket/blob/main/code/minirocket_multivariate.py', '存在多通道扩展实现。引入时固定实现提交、随机状态及训练侧拟合的变换，不直接套用内部交叉验证流程。'],
    ['R05', 'Wang等：Time Series Classification from Scratch with Deep Neural Networks', 'https://arxiv.org/abs/1611.06455', 'FCN和ResNet提供直接学习序列特征的基线依据。采用1D ResNet作为本研究共享架构，具体通道数、优化参数需写入后续执行配置。'],
    ['R06', 'Strodthoff等：Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL', 'https://arxiv.org/abs/2004.13701', 'PTB-XL基准比较了特征方法与卷积网络，支持补充直接处理波形的模型；不据此声称当前336特征模型已失效。'],
    ['R07', 'Kratzert等，HESS 2018：Rainfall–runoff modelling using LSTM networks', 'https://hess.copernicus.org/articles/22/6005/2018/', '使用CAMELS研究降雨径流及长期依赖，支持水文序列纳入LSTM。当前32日、包含历史流量的预测任务与论文实验并不相同。'],
    ['R08', 'Takamoto等，NeurIPS 2022：PDEBench', 'https://proceedings.nips.cc/paper_files/paper/2022/hash/0a9747136d411fb83f0cf81820d44afb-Abstract-Datasets_and_Benchmarks.html', '包含多种PDE、模拟轨迹与FNO/U-Net等基线。原始基准的演化预测不能直接等同于本项目的缺测场重建。'],
    ['R09', 'ETDataset作者仓库', 'https://github.com/zhouhaoyi/ETDataset', '核对小时级ETTh变体、油温与6个负载变量。输入168小时、输出24小时是本研究拟定的任务配置。'],
    ['R10', 'Rasp等，2020：WeatherBench', 'https://arxiv.org/abs/2002.00469', 'ERA5派生的网格天气预测基准，提供线性、学习模型及物理模型参照。可补充当前离散位置预测缺少的完整空间输出。'],
    ['R11', 'WeatherBench官方仓库', 'https://github.com/pangeo-data/WeatherBench', '核对5.625度资料与基线代码；该版本已存在后继WeatherBench2。这里只选定较小的经典任务版本，不混用两个版本的分数。'],
    ['R12', 'UCI Energy Efficiency，Tsanas与Xifara', 'https://archive.ics.uci.edu/dataset/242/energy+efficiency', '768条模拟记录、8个输入，供暖与制冷两个连续目标；建筑设计具有重复结构，需按基础几何组合分组审查。'],
    ['R13', 'PhysioNet EEG Motor Movement/Imagery v1.0.0', 'https://physionet.org/content/eegmmidb/1.0.0/', '64通道、160Hz；T1/T2含义依赖实验run。仅作为后续跨受试者信号分类候选，先核对run与标签映射。'],
    ['R14', 'Everson与Sirovich，JOSA A 1995：Karhunen–Loève procedure for gappy data（作者摘要）', 'https://empslocal.ex.ac.uk/people/staff/reverson/archive/pubs/gappy-abs.html', '给定经验基底后，可通过部分观测上的最小二乘求解模态系数并填补缺测。支持保留稀疏场的POD重建配置；不等同于验证本项目的秩、观测比例和样本规模。'],
])

FAMILIES = rows(['配置组', '数据结构与任务类型', '代表性模型及理由', '适用数据集', '共同评价规则', '例外及原因'], [
    ['F01 表格单标签分类', '每条记录一个特征向量；输出一个二分类或多分类标签。整数、浮点、类别字段分别登记。', 'L2逻辑回归／多项逻辑回归：线性判别；ExtraTrees：随机树集成；HistGradientBoostingClassifier：逐步拟合的非线性树模型。[R01,R02]', '现有：D01 Credit Default、D11 Online Shoppers、D12 Shuttle、D21 RNA-Seq、D23 HIGGS、D24 CoverType。', '同一输入字段、标签、划分和评分样本；每个合格模型分别报告U05。宏F1、各类支持数和召回率用于原始质量检查。', 'RNA-Seq固定训练侧选择的512字段，属于当前压缩表示，不能写成全基因实验。Shuttle稀有类须列出支持数。Ridge分类器是有效方法，但不再作为D11唯一主模型。'],
    ['F02 表格回归', '记录级特征映射到连续数值；区分单目标和多目标。', 'Ridge：正则线性关系；ExtraTreesRegressor：随机非线性分割；HistGradientBoostingRegressor：提升式非线性拟合。[R01,R02]', '现有：D08 Wine、D13 Concrete、D17 Superconductivity。候选：N03 Energy Efficiency双目标回归。', '同一字段与划分；U06按目标分别计算。多目标调参先按训练目标标准差归一化误差后等权汇总；最终报告恢复各目标单位。', '提升树多目标采用每目标一个回归器，统一共享超参数。不得直接把不同物理单位的误差混成一个RMSE。葡萄酒评分仍按已登记的回归任务处理。'],
    ['F03 序列单标签分类', '多通道时间窗口或设备周期映射到一个类别。', '固定统计特征＋逻辑回归：人工摘要；多通道MiniRocket＋Ridge分类器：卷积变换；1D ResNet：直接学习波形特征。[R03–R05]', '现有：D14 HAR、D15 Hydraulic。备选：N04 EEG运动想象。', '固定原始窗口、通道、标签与分组；共享三类处理流程，按U05分别报告。MiniRocket与ResNet保留时间轴。', '不同采样率的液压通道先冻结对齐方式；HAR按受试者、EEG按受试者划分。人工特征与原始波形模型比较的是整个用途流程，不能把全部差异归因于分类器。'],
    ['F04 序列多标签分类', '一段多通道信号可同时对应多个标签。', '固定统计特征＋逐标签逻辑回归；1D ResNet＋逐标签sigmoid输出。覆盖特征摘要与波形学习两种方式。[R05,R06]', '现有：D20 PTB-XL五个诊断超类。其他多标签信号数据须满足相同患者划分和标签规则后才能加入。', '患者隔离；逐标签阈值只在原始开发集确定；U05采用固定五标签宏F1；校准集不用于选模型。', '不能用互斥softmax替代sigmoid。这里沿用当前五超类任务，不把五个任务拆成五份独立数据覆盖证据。'],
    ['F05 因果时序预测', '过去窗口预测未来值；单步与多步分别登记预测跨度，站点或流域ID单列。', '相同历史窗口展平＋Ridge；同窗口＋直方图梯度提升；LSTM＋直接输出头。覆盖线性、非线性表格映射与序列状态建模。[R02,R07]', '现有：D09 Power、D10 Air、D16 Appliances、D18 ERA5离散位置、D19 CAMELS-US。新增优先：N01 ETTh1多步油温预测。', '按时间划分，按目标时刻归属分区；未来标签不进入输入。各模型使用同一可用历史信息。U06按变量及预测步长报告；持久性和季节持久性作简单参照。', '当前6步、8步、32日和稀疏滞后设置均保留历史结果；新矩阵统一同一任务的信息窗口。CAMELS更长历史属于新的任务配置。16位置ERA5属于本组，不代表完整网格预测。'],
    ['F06 稀疏观测场重建', '同一时刻部分位置的观测，恢复该时刻未观测位置。', '固定POD基底＋观测点系数求解：低秩结构[R14]；带观测掩膜的U-Net：非线性空间映射。后者为本研究拟补充方案。[R08提供场数据与模型背景]', '现有：D07 PDEBench速度场；优先扩充同一PDE条件下的独立轨迹E01。', 'POD基底仅由原始训练场拟合；观测掩膜固定，U-Net输入同时包含数值和掩膜；共同非观测位置按U06评分；空间插值及训练均值场为参照。', '当前每阶段4条轨迹不足以验证新空间网络。POD利用空间基底，不能用逐记录分类器直接替代。FNO演化预测与同刻重建输入、目标不同，不直接并列。'],
    ['F07 完整网格场预测', '过去完整网格场预测未来完整网格场；保留经纬度、邻域和时间结构。', '按位置拟合的Ridge：不学习邻域的线性参照；共享空间CNN：学习局部空间联系。采用WeatherBench基线结构作为实现起点。[R10,R11]', '当前缺口；新增优先：N02 WeatherBench 5.625度Z500预测。不能用D18的16位置切片代替。', '相同输入时刻、变量和预报时效；持久性、训练期气候态为简单参照；U06使用固定cos(纬度)面积权重计算两项RMSE；单位m²/s²。', '全球网格要规定经向周期边界与纬向边界。它与F05同属预测，但空间输出和算子不同，需要单独配置。面积权重是该任务的评分规则，不新增指标。'],
    ['F08 固定领域计算', '输入产生有明确定义的事件、派生量或地形结果；无需训练分类器。', '固定领域程序：MHW/DHW、分表外电量、日均与峰时、水胶比、坡度与坡向。算法由用途定义确定。', '现有：D04、D09-T02、D10-T02/T03、D13-T02、D25-T01/T02。扩展E02覆盖不同区域或时段。', 'U07比较连续输出、U08比较离散输出；固定参照期、单位、有效位置、边界及并列规则。', '不为了统一模型而给公式再套回归器。日均、水胶比等简单派生量放补充层，不能与MHW、地形分析等量计算领域覆盖。坡向必须用环形差。'],
    ['S01 补充：聚类', '固定表达特征映射到簇标签，无监督拟合。', '保留K-means作为指定聚类用途；当前不扩大算法集合。若要研究聚类算法普遍性，再另立模型比较方案。', '现有：D21-S01 RNA-Seq；与F01共享数据源，单列用途。', '训练侧拟合并冻结中心；外部标签只用于评价；沿用U12a/U12b。', '五簇结果只支持此任务的变化比较；不能称为发现新的疾病亚型，也不能与分类宏F1合并。'],
    ['S02 补充：异常检测', '正常训练样本建立异常分数，区分测试正常与异常周期。', '保留kNN异常评分作为指定检测用途；当前不扩大算法集合。', '现有：D15-S01 Hydraulic；与状态分类分别登记。', '正常训练集拟合；原始开发集定阈值；固定测试集合；沿用U13a/U13b。', '异常标签语义和正常训练范围必须固定；AP与FPR不能替换为分类宏F1后视作同一任务。'],
])

CANDIDATES = rows(['编号与优先级', '数据集或扩展', '拟定用途及独特覆盖', '模型配置组', '输入、目标与划分方案', '加入前必须完成'], [
    ['N01 · P1', '新增：ETTh1小时级数据 [R09]', '变压器未来24小时油温预测；补足现有任务主要为下一时刻预测的缺口。', 'F05：Ridge＋直方图梯度提升＋LSTM', '过去168小时的7个数值变量→未来24小时OT；按时间60/15/10/15%分训练/开发/校准/测试，边界以全部目标时间归属划分。窗口可引用预测时已观测的过去；所有模型完全相同。比例与跨度为本研究设计。', '核对时间连续性、缺测、单位、版本与许可；生成固定时间索引；测试持久性和24小时季节持久性；逐步输出评分。当前仅完成来源审查，未下载、未准入。'],
    ['N02 · P1', '新增：WeatherBench经典5.625度子集 [R10,R11]', '完整500hPa位势场的未来72小时预测；补足空间邻域和完整网格输出。', 'F07：逐位置Ridge＋空间CNN', 'Z500在t与t−6h的完整场→t+72h；拟用1979–2014训练、2015开发、2016校准、2017–2018测试；按目标时间归属。使用原始网格及面积权重。为本研究子任务，不直接引用官方榜单分数。', '核对指定年份和变量可用性，估算单变量下载量；冻结边界处理、数据文件校验和、CNN配置。旧版全部5.625度数据约175GB，不下载全包。当前仅完成来源审查，未准入。'],
    ['E01 · P1', '扩展现有：D07 PDEBench独立轨迹 [R08]', '同一PDE任务下覆盖更多初始条件，支撑POD与掩膜U-Net的同刻重建比较。', 'F06：POD＋掩膜U-Net', '从同一PDE、参数、边界和网格版本按轨迹ID一次划分60/15/10/15%；同一轨迹的帧不得跨区；保留固定25%观测位置。轨迹总数由源清单核实后登记，不能沿用当前每阶段4条。', '盘点可用轨迹、检查跨文件重复与时间片来源；冻结观测索引、POD训练基底和空间参照。新配置先完成原始用途质量检查，再作水印比较；不把增加轨迹当作重复随机实验。'],
    ['E02 · P1', '扩展现有：D25 DEM、D04 OISST区域与时段', 'DEM补充不同坡度、地貌与平坦区；OISST补充不同海区、季节和事件条件。减少单瓦片或单局地窗口代表整个领域的问题。', 'F08：原有领域程序', '预先按地理属性与时间区间选定互不重叠的窗口；选择规则只依据原始地理、时间和质量标记，不依据水印结果；保留每区域的独立结果。', '先核对当前覆盖清单，再冻结瓦片、海区及时间索引和缺测掩膜；不做随机窗口反复抽样；不把多个同源窗口计成多个独立数据集。'],
    ['N03 · P2', '新增：UCI Energy Efficiency [R12]', '由建筑参数同时预测供暖和制冷负荷；补足表格多目标输出。现有单目标回归多，优先级低于场和多步预测。', 'F02：Ridge＋ExtraTrees＋直方图梯度提升', '8个输入→2个连续目标；先按X1–X5基础几何组合分组，完整组进入同一分区；再冻结一次组划分。朝向等离散字段保留语义，受保护字段另登记。', '核对组数及各区目标覆盖；冻结具体组ID后才拟合；两目标各自单位须从原始说明核实。768条记录不足以支持大模型比较。当前仅完成来源审查，未准入。'],
    ['N04 · P2备选', '新增：EEG Motor Movement/Imagery v1.0.0 [R13]', '左右手运动想象分类；增加高通道脑电与跨受试者迁移的覆盖。HAR/PTB已覆盖信号，因此本项后置。', 'F03：统计特征＋MiniRocket＋1D ResNet', '只选左右手想象对应run和事件；按受试者一次分区，同受试者所有run留在同区；固定事件窗口、通道顺序与采样率。', '先核对run编号与T1/T2映射、异常采样及坏通道；冻结预处理和受试者索引。不得混用真实动作、想象动作和双手/双脚标签。当前仅完成来源审查，未准入。'],
    ['E03 · P2', '扩展现有：D19 CAMELS-US历史长度', '检验较长水文记忆下的用途保持；与当前32日历史、已知流域未来期任务分开。', 'F05：相同长窗口下的Ridge＋直方图梯度提升＋LSTM', '先审查气象、流量覆盖；建议365日历史预测下一日，全部模型使用同一窗口与输入变量；保持按时间划分的已知流域任务。此长度为研究设计。', '先确认历史流量是否允许输入及预测时可用气象；不能将含历史流量预测与仅气象驱动的降雨径流模拟作同一模型比较。若改为未见流域，必须另建分组配置。'],
])

RULES = rows(['规则', '统一安排', '可核查交付'], [
    ['01 分类层次', '分别登记输入结构、输出类型、依赖关系及用途。“机器学习”是实现方式，“科学计算”是用途背景，二者不再作为互斥分类。F01–F08是配置组，不宣称是所有任务的唯一分类。', '每个任务有结构、目标、分组／时间约束和配置组ID；水印载体的整数／浮点／类别字段另列。'],
    ['02 代表性与边界', '同组统一模型家族；表格含线性、随机树、提升树，序列补充时间结构模型，场任务保留空间方法。ExtraTrees已覆盖随机树集成，首轮不再并列RandomForest；RBF-SVM在大样本上有计算负担，表格MLP与Transformer会增加新的开发范围，本轮均不列为必选。', '逐任务模型集合与排除理由；不把有限集合的结论外推到核模型或全部深度网络。补充聚类、异常检测只回答指定流程问题；不能因某模型水印后下降大而事后删掉。'],
    ['03 固定开发流程', '使用一次固定训练／开发／校准／测试划分。训练集拟合预处理、特征选择和模型；开发集选家族内配置、早停与标签阈值；校准集用于已登记的水印配置；测试集只用于冻结后的评价。', '保存划分索引和哈希；不使用默认交叉验证、重复种子或内置随机验证切分。已被查看的旧验证集明确记为历史评价集，不重新宣称为从未使用的测试集。'],
    ['04 保留家族内合格模型', '每个家族按同一开发主评分选一个配置，各家族分别进入用途比较，不只留下总体最优者。分类宏F1最大，回归RMSE最小；多目标按训练尺度归一化后等权选型。并列按预登记配置顺序。', '保存全部候选的原始开发评分、配置与选择理由。主模型选择完成后再接触水印评价结果。'],
    ['05 原始最低有效性', '在开发集上，分类宏F1须高于训练多数类参照，固定类别均有真实支持且召回非零；多标签逐标签检查正负样本与召回，宏F1高于训练先验常量参照。回归须优于训练均值；预测须优于持久性及有意义的季节参照；重建须优于训练均值场和指定空间插值。', '保存基线、简单参照、各类支持数及误差；记录哪个参照最强。该门槛只证明流程有基本效用，不等于达到业务要求。稀有类样本少须列数，不以非零召回声称稳定性。'],
    ['06 冻结后测试', '正式测试照实报告通过或低于参照。测试不达预设门槛时，标记该模型在此任务效用不足，不继续用测试调参，不掩去该结果。若需修改则升级配置并登记测试已被使用。', '模型家族失败也保留登记；区分模型不适用、开发不合格、测试效用不足、尚未执行。'],
    ['07 数据与模型公平性', '同任务共享输入字段、目标、评分样本及允许的历史信息。缺失值填补和标准化只由训练侧拟合；类别字段保持编码语义。信号可用不同表示，但必须写明在比较整条流程。', '保存字段顺序、单位、预处理版本、采样／对齐规则；更换历史窗口或512基因选择即建立新配置，不改写旧分数。'],
    ['08 调参预算与单次原则', '每模型家族每任务最多6个预先列出的配置；每个配置只拟合一次，固定一个随机种子。不同超参数属于模型开发条件，不用于估计均值、方差或成功率。多目标包装器的一次配置包含各输出子模型，须同时记录配置数和实际子模型拟合数。', '禁止重复种子、反复抽样或以多次初始化择优。K-means新实验n_init=1；历史多种子结果保留原状。各家族共享开发集，记录资源预算；全部网格和神经网络结构需在运行前冻结。'],
    ['09 水印与推理', '固定原始模型及预处理，对同一完整评分集合分别输入原始和含水印数据。若水印与模型无关，同一份含水印输入供所有模型共享；若水印依赖模型，记录指导模型并将迁移评价分开。', '记录模型、输入、水印消息、密钥、攻击种子与数据版本；同一BER条件只执行一次，不为多个用途模型重复生成随机水印实验。'],
    ['10 训练用途另列', 'D19/D23/D24历史训练实验保留。未来训练用途用原始开发集冻结的同一家族与超参数，在原始／水印训练分支各拟合一次；标签不修改，评价使用同一干净测试集。', '分支训练数据与预处理策略写入配置。不能将训练数据用途与固定模型输入用途混在一个结论中。'],
    ['11 指标与科学语义', '沿用U05–U13相关指标。分类／多标签用U05；回归、预测、重建用U06；固定领域输出用U07/U08；聚类异常沿用补充指标。坡向取环形差，地球网格固定面积权重，多目标／多步分开报告。', '不增加指标数量；保留原始性能、水印后性能和差值。U06原始RMSE为0时报告绝对差，不作除零。峰时改变率与小时偏移不能改名混用。'],
    ['12 结论级别', '各任务、各模型分别陈述性能或输出变化；模型间差异用于判断结论是否依赖具体用途流程。只有有来源的用途阈值、合格原始基线和水印后结果同时齐全，才写“满足用途要求”。', '不把有限模型集合称为所有模型；不把同源多窗口当成多个领域；保留诊断项与真正用途的区别。'],
])

BUDGET = rows(['模型或程序', '拟定配置范围', '运行前需冻结的内容'], [
    ['逻辑回归／多项逻辑回归', 'C∈{0.01,0.1,1,10,100}，共5个；L2。分类权重统一采用训练频率的balanced权重；多标签逐标签计算。', '固定求解器、收敛容差、最大迭代数与版本；旧自编sumNLL＋L2参数不直接当作同值C，需核对损失归一化。'],
    ['Ridge／MiniRocket后的Ridge分类器', 'alpha∈{0.01,0.1,1,10,100}，共5个；MiniRocket变换每个任务只在训练侧拟合一次、共用同一变换。', '固定数值求解器；MiniRocket固定特征数、通道实现、随机种子和提交，不启用RidgeClassifierCV。'],
    ['ExtraTrees分类／回归', '256棵树；min_samples_leaf∈{1,5,20}；max_features分类sqrt、回归1.0；3个配置。分类balanced；固定seed=20261113。', '固定max_depth、bootstrap、线程数和软件版本；如内存超预算，先登记新配置，不只降低个别数据集后混称同一设置。'],
    ['直方图梯度提升分类／回归', 'learning_rate∈{0.05,0.1}，max_leaf_nodes∈{15,31,63}，共6个；max_iter=200，min_samples_leaf=20，L2=0；关闭内部早停切分。', '固定类别处理、训练权重和版本；分类balanced使用训练频率；多目标／多步每输出一个回归器，共用一组超参数。'],
    ['1D ResNet／LSTM／空间CNN／掩膜U-Net', '每家族一个固定架构；最多比较学习率{0.0003,0.001}两个配置。原始开发集定早停，每配置只训练一次，保留该次最佳检查点。', '下一步必须写出层数、通道／隐藏维度、输入长度、优化器、损失、批量、最大epoch、早停耐心、padding、种子及实现提交。本轮只完成模型选择设计，未把这些网络标记为可执行配置。'],
    ['POD', '现有rank=8保留历史。新扩展比较rank∈{4,8,16}，限训练矩阵有效秩内；不足的候选删去并记录。基底只用原始训练场。', '固定中心化、基底求解、观测系数最小二乘／正则化方式、观测索引和边界；各候选共用同一掩膜。'],
    ['领域程序、K-means与kNN补充用途', '本轮沿用已登记的固定程序、5簇K-means、k=20异常评分。新数据适配需要独立登记，不做额外模型扩充。', '领域程序的单位与有效掩膜；新K-means单次初始化；异常阈值仅用原始开发集。历史已保存模型不重新拟合。'],
])


def decision(t):
    tid, d = t['task_id'], t['dataset_id']
    if t['admission']['role'] == '结构诊断':
        return '诊断', '保留诊断；不参加模型覆盖统计', '这些条目不选分类器或预测器；只解释结构变化，不作为一份额外实际用途证据。'
    if tid in {'D19-S01', 'D23-S01', 'D24-S01'}:
        return '历史训练用途', '保存历史；新批次另按统一模型集合', '历史Ridge／96树ExtraTrees及原种子结果不改写。未来按F05／F01冻结家族后，两训练分支各拟合一次。'
    if tid == 'D21-S01':
        return 'S01', '保留指定聚类用途', '固定5簇K-means及现有特征；不将聚类结果作为所有无监督模型的共同结论。'
    if tid == 'D15-S01':
        return 'S02', '保留指定异常检测用途', '保留k=20与已冻结阈值；原始正常样本范围和AP/FPR单列。'
    if tid == 'D07-T01':
        return 'F06', '保留POD；扩轨迹后补空间模型', '25%观测、75%评分保持一致。当前四条评价轨迹只支持已有配置，不能据此宣布掩膜U-Net已具备合格基线。'
    if tid == 'D20-T01':
        return 'F04', '保留逐标签逻辑回归；补1D ResNet', '保留患者划分、五标签和原阈值的历史结果。新模型阈值按同一开发规则确定，不能把旧阈值无条件复制给网络。'
    if tid in {'D14-T01','D15-T01'}:
        return 'F03', '保留特征模型；补MiniRocket与1D ResNet', '现有统计特征支持人工特征流程；新矩阵固定窗口与通道对齐，补充保留时间轴的模型。'
    if tid in {'D09-T01','D10-T01','D16-T01','D18-T01','D19-T01'}:
        extra = {'D18':'明确为16位置的时间预测，不计入完整场预测。','D19':'32日和非负截断是旧配置；新家族统一输入信息及物理输出约束。'}.get(d,'新矩阵统一该任务的历史窗口，旧滞后特征结果留在历史版本。')
        return 'F05', '保留Ridge基线；补提升树与LSTM', extra
    if tid in {'D08-T01','D13-T01','D17-T01'}:
        return 'F02', '保留Ridge家族；补两类树模型', '现有单一Ridge不足以判断用途保持是否依赖线性模型；旧alpha和结果不冒充新矩阵开发选择结果。'
    if tid in {'D01-T01','D11-T01','D12-T01','D21-T01','D23-T01','D24-T01'}:
        if d == 'D11':
            return 'F01', 'Ridge分类退出唯一主模型位置；历史保留', '统一主集合改为逻辑回归、ExtraTrees、提升树。调整依据是模型选择规则不一致，而非认定Ridge分类在数学上错误。'
        if d == 'D12':
            return 'F01', '保留ExtraTrees家族；补逻辑回归与提升树', '现有开发选择过的256树模型可作历史基线。统一矩阵按同一候选预算重新登记；其已查看评价集不能恢复为未使用测试集。'
        return 'F01', '保留逻辑回归家族；补两类树模型', '同一字段与标签比较；旧L2定义及实现须核对后迁移，不把所有写着L2=1的模型视为同一配置。'
    return 'F08', '保留固定程序；无需追加通用学习器', '按用途固定单位、评分位置和输出语义；D09/D10/D13简单派生量保留补充定位。'


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    source_paths = [BASE/'任务指标登记.json', BASE/'已通过任务.csv', BASE/'任务配置与版本.csv', BASE/'评价指标体系表.csv', ROOT/'configs/rp1/task_selection_v4_4.json']
    source_paths.append(Path('local-inputs/input-1.txt'))
    manifest = {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    reg = json.loads(source_paths[0].read_text())
    with (BASE/'已通过任务.csv').open(encoding='utf-8-sig') as f:
        passed_rows = list(csv.DictReader(f))
    passed = {r['任务编号'] for r in passed_rows}
    dataset_names = {r['任务编号']:r['数据集'] for r in passed_rows}
    changes = []
    for t in reg['tasks']:
        group, action, why = decision(t)
        changes.append(dict(任务编号=t['task_id'], 数据集与任务=dataset_names.get(t['task_id'],t['dataset_id'])+'／'+t['task'], 当前模型或程序=t['program'], 统一配置组=group, 处理决定=action, 调整依据与边界=why, 当前证据状态='已有用途通过；新模型未执行' if t['task_id'] in passed else ('结构诊断' if group=='诊断' else '历史训练分析')))
    steps = rows(['顺序', '下一步具体工作', '完成标准'], [
        ['P0-1', '把F01–F06已有任务写成共同输入和划分的配置；优先修正D11单独用Ridge分类、F02只用Ridge、信号只用统计特征的问题。', '每任务列全代表家族；冻结字段、输入窗口、划分、简单参照与选择分数；历史分数仍注明旧配置。'],
        ['P0-2', '完成神经网络结构、模型实现版本及资源预算登记；核对自编逻辑回归与库实现的正则化定义。', '所有超参数无隐式默认；无CV、无重复种子、无内部随机验证拆分；预处理与模型配置可独立复核。'],
        ['P1-1', '先查ETTh1和WeatherBench指定子集清单，再扩PDE轨迹及DEM/OISST覆盖；只引入有独特作用的配置。', '数据来源、版本、单位、许可、分组／时间索引、样本覆盖和预计资源全部登记；未完成原始质量检查前仍标候选。'],
        ['后续实验阶段', '按冻结方案先做一次原始数据的模型有效性检查，再对合格家族进行水印用途比较。', '同一配置一次拟合／一次BER条件；保存开发选型和完整测试输出。当前阶段不执行。'],
        ['P2', '主缺口补齐后再决定Energy Efficiency、EEG与CAMELS长历史是否进入。', '分别提供多目标、跨受试者脑电或长水文记忆的新覆盖；与已有任务重复则不扩充。'],
    ])
    tables = [('统一安排',FAMILIES),('现有模型处理',changes),('新增与扩展数据',CANDIDATES),('共同选择规则',RULES),('配置预算',BUDGET),('执行顺序',steps),('依据来源',REFERENCES)]
    for name, rr in tables:
        assert rr and all(all(str(v).strip() for v in r.values()) for r in rr), name
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
    plan = dict(version=VERSION, status='设计已整理；新增模型与数据未执行、未准入', active_registry_version=reg['version'], experiments_run=False, families=FAMILIES, existing_tasks=changes, candidate_datasets=CANDIDATES, rules=RULES, configuration_budget=BUDGET, next_steps=steps, references=REFERENCES, source_sha256=manifest)
    (OUT/'方案登记.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    spec=importlib.util.spec_from_file_location('metric_docs',ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename='模型与任务统一安排.xlsx',verification='workbook_verification.json')
    font=BASE/'ui_font.ttf'
    if font.exists():shutil.copy2(font,OUT/font.name)
    def cell(v):
        v=str(v)
        if v.startswith('https://'):return f'<a href="{html.escape(v,quote=True)}" target="_blank" rel="noreferrer">查看原始来源</a>'
        return html.escape(v).replace('\n','<br>')
    def table(rr):
        return '<div class="tablewrap"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rr[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(v)+'</td>' for v in r.values())+'</tr>' for r in rr)+'</tbody></table></div>'
    sections=[]
    intros=[
        '按输入结构与输出任务统一模型集合。F01–F08为主要配置组，S01/S02保留为指定补充用途。所列新模型均为拟定安排。',
        '覆盖当前登记的全部39项：28项已通过用途、8项结构诊断、3项历史训练分析。“保留家族”不等于旧模型已完成新规则核查。',
        'P1优先补关键覆盖，P2后置。N为新数据源候选，E为已有来源扩展。以下七项均未被写入当前已通过清单。',
        '规则是依据导师意见和文献形成的本研究方案；具体模型、调参预算及准入门槛不是导师的原话。',
        '给出有界的开发范围。神经网络的完整架构与实现版本仍需在下一步执行配置中冻结，不能将本表当成已可运行的实验协议。',
        '先完成配置与数据清单，后续实验阶段再建立原始基线。本轮没有训练、推理、下载数据或执行水印实验。',
        '查阅时间：2026-11-13（北京时间）。仅引用原论文、作者仓库、数据提供方及官方实现文档；来源支持事实，具体安排由本研究提出。',
    ]
    for i,((name,rr),intro) in enumerate(zip(tables,intros)):
        sections.append(f'<section id="s{i}"><h2>{name}</h2><p class="intro">{intro}</p>'+table(rr)+'</section>')
    nav=''.join(f'<a href="#s{i}">{name}</a>' for i,(name,_) in enumerate(tables))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>模型与任务统一安排</title><style>
    @font-face{font-family:doc;src:url('ui_font.ttf')}*{box-sizing:border-box}html{scroll-behavior:smooth}body{font-family:doc,'Microsoft YaHei',sans-serif;margin:0;color:#172535;background:#f2f5f8;line-height:1.65}main{max-width:1560px;margin:0 auto;padding:30px 26px}header,section{background:white;padding:25px;border:1px solid #dce3eb;border-radius:10px;margin-bottom:20px}h1{font-size:28px;margin:0 0 12px;color:#000}h2{font-size:22px;color:#000;margin:0 0 8px}p{margin:8px 0 14px}.meta{color:#526479;font-size:14px}.lead{font-size:18px;max-width:1100px}.notes{background:#edf4fc;padding:14px 18px;border-left:4px solid #3468a4}.intro{max-width:1100px;color:#425367}nav{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}a{color:#205c9a}nav a,.download{border:1px solid #c9d6e5;padding:5px 12px;border-radius:5px;text-decoration:none;background:#fff}section{scroll-margin-top:12px}.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:14px}th,td{padding:11px 12px;text-align:left;vertical-align:top;border:1px solid #dae1e9;overflow-wrap:anywhere}th{background:#edf2f7;color:#1c3854;font-weight:600}tbody tr:nth-child(even){background:#f8fafc}td:first-child,th:first-child{width:11%;font-weight:600}#s1 table{font-size:13px}#s1 td:first-child{width:8%}#s3 td:first-child,#s4 td:first-child,#s5 td:first-child{width:18%}#s6 td:nth-child(3),#s6 th:nth-child(3){width:12%}li{margin:6px 0}.filter{margin:15px 0;padding:10px;width:min(600px,100%);font:inherit;border:1px solid #bdcddd;border-radius:5px}@media(max-width:850px){main{padding:12px}header,section{padding:16px}table{min-width:1050px}#s3 table,#s4 table,#s5 table{min-width:700px}h1{font-size:24px}}@media print{body{background:white}main{padding:0}section{break-before:page;border:0;padding:0}nav,.filter,.download{display:none}.tablewrap{overflow:visible}table{font-size:9px}th,td{padding:5px}header{border:0}@page{size:A3 landscape;margin:12mm}}
    </style><main><header><div class="meta">'''+VERSION+''' · 对应现有任务登记 v4.4</div><h1>数据结构、任务与代表性模型的统一安排</h1><p class="lead">当前最重要的调整：表格任务统一覆盖线性模型与两类树模型；序列任务补充保留时间结构的模型；单独建立完整网格场预测；POD与固定领域程序按自身输入、输出和评分规则评价。</p><div class="notes"><strong>导师意见的落实</strong><p>录音05:47–07:21强调：先分析数据特性和支持的任务，再选代表性算法并统一安排。本方案将其落实为同类任务共享模型家族、每家族按原始开发集定配置、各家族分别比较水印影响。</p><p>当前39项登记保持原状。新增模型和7项数据候选／扩展尚未建立新基线，本轮不运行实验。D03、D22及已移除D19累计径流任务不恢复到当前清单。</p></div><nav>'''+nav+'''</nav><a class="download" href="模型与任务统一安排.xlsx">下载Excel（7张工作表）</a> <a class="download" href="方案登记.json">查看方案登记</a><p class="meta">表中R编号对应末尾原始来源；N为新增候选，E为已有来源扩展。下方搜索可同时筛选全部表格。</p><input class="filter" type="search" placeholder="搜索数据集、模型或任务编号，例如 D20、POD、ETTh1" aria-label="筛选表格"><span id="searchstatus" aria-live="polite"></span></header>'''+''.join(sections)+'''</main><script>const q=document.querySelector('.filter');q.addEventListener('input',()=>{let n=0;document.querySelectorAll('tbody tr').forEach(r=>{r.hidden=!r.textContent.toLowerCase().includes(q.value.trim().toLowerCase());if(!r.hidden)n++});document.querySelector('#searchstatus').textContent=q.value?'匹配 '+n+' 行':''});</script></html>'''
    (OUT/'模型与任务统一安排.html').write_text(page,encoding='utf-8')
    checks=[]
    def ck(name, ok):
        checks.append(dict(check=name,passed=bool(ok)))
        assert ok,name
    ck('覆盖39项且任务ID不重复',len(changes)==39 and len({r['任务编号'] for r in changes})==39)
    ck('覆盖全部28项已通过用途',passed <= {r['任务编号'] for r in changes})
    ck('诊断8项、历史训练3项独立登记',sum(r['统一配置组']=='诊断' for r in changes)==8 and sum(r['统一配置组']=='历史训练用途' for r in changes)==3)
    ck('未恢复已移除项目',not any(r['任务编号'].startswith(('D03-','D22-')) or r['任务编号']=='D19-T02' for r in changes))
    ck('所有输入文件内容未改变',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in manifest.items()))
    for name,rr in tables:
        with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:ck(name+' CSV内容一致',list(csv.DictReader(f))==rr)
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/'模型与任务统一安排.xlsx') as z:
        for i,(name,rr) in enumerate(tables,1):
            root=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[ ''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in root.findall('s:sheetData/s:row',ns)]
            ck(name+' XLSX逐单元格一致',back==[list(rr[0])]+[[str(v) for v in r.values()] for r in rr])
            cols=root.findall('s:cols/s:col',ns)
            ck(name+' 右侧空列隐藏',cols[-1].attrib.get('hidden')=='1')
    (OUT/'verification.json').write_text(json.dumps(dict(status='passed',scope='文档、任务覆盖、CSV与XLSX一致性；非实验验证',checks=checks),ensure_ascii=False,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    research_log = dict(date='2026-11-13 Asia/Shanghai', method='针对现有缺口查阅原论文摘要、作者仓库、数据提供方页面与官方实现文档；非系统综述', topics=['表格模型代表性与集成方法','序列分类与PTB-XL','CAMELS的LSTM水文模型','PDEBench与缺测场POD','ETTh1、WeatherBench、Energy Efficiency、EEG候选数据'], scope='核对任务、模型家族和数据特性；未逐篇复现方法或审计全部代码', sources=REFERENCES, rejected_sources=['CAMELS cosmology文档与水文CAMELS不同，不使用','第三方博客、论坛及聚合转述未用于支持方案'], teacher_evidence='录音05:47–07:21；具体模型与开发规则为本研究方案，并非导师原话')
    (OUT/'research_log.json').write_text(json.dumps(research_log,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(OUT),tables=len(tables),tasks=len(changes),checks=len(checks),status='passed'),ensure_ascii=False))


if __name__=='__main__':
    build()
