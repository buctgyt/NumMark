"""Document-only selection and model rules; does not prepare data or run models."""
from pathlib import Path
import csv, hashlib, html, importlib.util, json, re, zipfile
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_four_task_selection_20261114_v1'
CONFIG=ROOT/'configs/rp1/four_task_dataset_algorithm_rules_v1.json'
TITLE='数据集筛选与共同算法规则_四项任务版'
def rows(keys,values):return [dict(zip(keys,v)) for v in values]

SOURCES=rows(['编号','来源与核对内容','链接'],[
 ('S01','UCI Dry Bean：13611粒、7类、16特征；Area/ConvexArea为像素计数；CC BY 4.0。','https://archive.ics.uci.edu/dataset/602/dry+bean+dataset'),
 ('S02','UCI ElectricityLoadDiagrams：370客户、15分钟kW、启用前零值、葡萄牙时标与夏令时处理；CC BY 4.0。','https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014'),
 ('S03','NOAA OISST：0.25°逐日分析产品，v2.1及后续生产更新；产品版本与下载日期须登记。','https://www.ncei.noaa.gov/products/optimum-interpolation-sst'),
 ('S04','Manohar等：稀疏观测重建及海温算例；固定空间基底的用途依据。','https://arxiv.org/pdf/1701.07569'),
 ('S05','marineHeatWaves作者实现：detect参数、alternateClimatology与事件合并规则。','https://github.com/ecjoliver/marineHeatWaves/blob/master/marineHeatWaves.py'),
 ('S06','UCI WDBC：569记录、30连续特征、二分类；CC BY 4.0。','https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic'),
 ('S07','UCI RNA-Seq：801记录、20531实值表达特征；并非原始整数计数表。','https://archive.ics.uci.edu/dataset/401/gene+expression+cancer+rna+seq'),
 ('S08','UCI家庭用电：分钟观测；不能把整点一分钟读数命名为小时均值。','https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption'),
 ('S09','ETT作者数据说明：变压器负荷与油温，油温预测用途区别于客户负荷预测。','https://github.com/zhouhaoyi/ETDataset'),
 ('S10','PDEBench数据仓库：模拟数据、HDF5组织与文件版本；CC BY 4.0。','https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986'),
 ('S11','scikit-learn逻辑回归：多类分类、正则化和优化设置。','https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html'),
 ('S12','scikit-learn Ridge：线性回归与L2正则化。','https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html'),
 ('S13','scikit-learn直方图提升树分类器：树规模、迭代次数、早停与正则化。','https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html'),
 ('S14','scikit-learn直方图提升树回归器：连续预测与早停选项。','https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html'),
 ('S15','SciPy griddata：线性插值；凸包外填充值与最近邻方式。','https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.griddata.html'),
])

SELECTED=rows(['任务','入选数据','数据结构与特征','具体用途与参照','入选理由','算法规则','当前状态'],[
 ('K1 已知类别识别','Dry Bean／UCI 602','表格数据；整数像素计数＋连续几何测量；7类。','根据种子几何测量识别品种；原始品种标签固定。','直接落实整数与连续量混合条件；类别有实际含义，无需把处理后的表达值解释成计数。','A1：多项逻辑回归＋直方图梯度提升树。','选入方案；官方来源与字段已核对，未下载，文件质量与原始模型质量待实施检查。'),
 ('K2 未来数值预测','ElectricityLoadDiagrams20112014／UCI 321','时间序列数据；多客户功率、周期性和幅值差异。','最近168小时→下一小时平均功率；评价目标为原始未来值。','多个客户提供真实用电差异；以训练期规则选固定面板，不依赖水印结果。','A2：滞后Ridge＋滞后直方图梯度提升树；持久性及周周期参照。','选入方案；官方时间规则已核对，未下载；32客户面板和样本清单尚未生成。'),
 ('K3 稀疏观测场重建','OISST v2.1／四个固定区域','网格数据；原生0.25°海温场，含连续时间轴与海陆掩码。','同一日部分格点→其他格点；完整原始OISST场作产品级恢复参照。','有长期完整场和真实空间坐标；重建目标明确。参照是分析产品，不称独立现场观测真值。','A3：空间线性插值＋POD重建；训练均值场参照。','选入方案；本地1982—2021年932格点原始提取产物哈希已复核；新重建任务未执行。'),
 ('K4 海洋热浪识别','同一OISST来源／同四区域','时间序列数据视图；逐格点完整日序列。','固定气候参照与定义→热浪成员；对照原始程序输出。','同一数值资料进入不同实际流程；新增事件用途证据，不新增独立数据来源。','A4：Hobday定义与作者参考实现；不比较分类模型。','选入方案；长期参考期资料在本地；新评价期的程序一致性与原始事件检查待实施。'),
])

CANDIDATES=rows(['候选数据／用途','决定','比较后的理由','证据'],[
 ('Dry Bean／品种识别','主选 K1','同时含真实整数计数与连续测量；选择基本几何字段，避免衍生公式重复约束。','S01'),
 ('WDBC／良恶性分类','备选；本轮不增加实例','适合连续表格二分类，但没有整数计数；主选已承担分类，新增它主要增加医学领域与二分类条件。','S06'),
 ('Tabula Muris／细胞类型','暂不纳入','计数有意义，但需要个体、批次及注释来源核验；当前整数覆盖可由有明确几何语义的Dry Bean承担。','上一轮任务方案R10'),
 ('现有UCI RNA-Seq／肿瘤类别','不进入本轮核心；历史结果保留','是实值表达水平，不能填补整数计数覆盖；高维小样本属于后续扩展。','S07；data/derived/domain_expansion_v5/D21/metadata.json'),
 ('ElectricityLoadDiagrams／客户负荷','主选 K2','多客户与多年观测；明确处理启用前零值和夏令时，避免把文件无缺失当作时间语义无问题。','S02'),
 ('家庭用电D09／下一小时功率','备选；旧任务不直接迁入','单家庭覆盖较窄；现有整点一分钟值、旧量化与冻结模型不同于本轮小时平均功率任务。','S08；data/derived/legacy_uniform_v4/D09/metadata.json'),
 ('Appliances D16／下一10分钟能耗','暂不纳入','单住宅、约4.5个月；作为更高频传感器扩展有价值，当前多客户年度覆盖优先。','data/derived/numerical_expansion_v1/appliances/metadata.json'),
 ('ETT／变压器油温','暂不纳入','油温是设备状态变量，不直接代表客户负荷；加入会增加新的具体用途。','S09'),
 ('OISST／当前缺测场重建','主选 K3','完整海温产品与空间坐标支持明确重建；采用独立时间段建立基底与评分。','S03、S04；本地extraction.json'),
 ('PDEBench D07／速度场重建','补充候选；本轮不作为主选','模拟场有独特价值；当前提取仅16条轨迹、每阶段4条，64×64来自512×512抽取，整文件校验缺失。保留为后续模拟场扩展。','S10；data/derived/legacy_uniform_v4/D07/metadata.json'),
 ('OISST／热浪识别','主选 K4','30年气候参照与日序列能够落实，领域定义明确；与K3分别评分。','S03、S05'),
 ('周平均OISST／热浪识别','不纳入 K4','无法按逐日持续时间和两日间隔规则识别事件；不能把周数据插值成日数据凑条件。','S05中的逐日输入要求'),
])

CARDS=rows(['任务','输入与水印位置','目标与保护字段','划分与选择规则','评分范围与指标引用','待实施检查'],[
 ('K1','使用Area、ConvexArea、Perimeter、MajorAxisLength、MinorAxisLength五列；前两列为整数计数。水印作用于此五列，模型使用同一五列；不输入其余11个衍生字段。','品种标签、记录身份固定；数值为正，Area≤ConvexArea，MajorAxisLength≥MinorAxisLength。违反约束记录为违例，不事后修值掩盖。','完全相同五列组成的重复组不跨集合；若同组标签冲突则先解决。固定种子20261114，按类分组作60/20/20训练/开发/评价划分；记录实际组数。','固定七类；S1：U05宏F1下降、U08类别改变率；S2：U11a。逐类召回用于原始质量检查。','下载版本/哈希、重复组及标签冲突、五列约束、原始两类模型质量。五列任务为本项目输入定义，不引用16特征论文分数作基线。'),
 ('K2','四个连续15分钟kW读数取均值，形成以区间结束时刻标记的小时平均功率载体；不称kWh。每客户最近168小时输入，所有模型共享该输入与时钟特征。','未来小时功率的干净副本、客户标识和时间固定。历史输入在以后成为监督目标时仍使用干净标签副本；不随水印改变标签。','训练2012-01-01至2013-06-30；开发2013-07-01至12-31；评价2014全年。目标归属决定划分，过去已观测历史可跨划分边界；禁止未来输入。客户面板规则见配置。','每客户同一目标时刻；S1：U06、U07；S2：U11b。先逐客户报告kW与相对变化，不将大客户误差主导的混合RMSE作为唯一结论。','季度记录对齐；启用前零值、夏令时异常日及168小时窗口掩码；实际客户ID；简单参照及原始模型质量。'),
 ('K3','按区域重排原始格点，保留原坐标；每隔一行一列的有效海点作为固定观测位置。水印只作用于进入重建的观测表，训练完整场及评价真值为独立干净副本。','坐标、有效海点、观测掩码及完整原始场固定；模型不得读取评价期未观测值作为辅助信息。保留率以有效观测数/有效海点数记录，不硬写25%。','1982—2005训练，2006—2011开发，2012—2021评价。各区域分别建基底，共用算法规则；同一天整场归同一阶段。','仅非观测海点，逐区域以°C报告U06、U07；不能以已知观测位置降低总体误差。','坐标回排、邻域与凸包边界、基底秩与病态矩阵检查；插值/POD原始误差对训练均值场。观测表嵌入是本项目场景定义。'),
 ('K4','逐日海温输入；固定1982—2011气候参照。2012—2021连续宿主序列上识别，2013—2020逐日评分；不按单年截断事件。','气候参考量、海陆掩码、日期、事件定义及程序版本固定；输出为事件成员布尔值。','无需监督训练；历史参考期不混入被修改输入。区域固定，不挑选水印后变化最大的日期或格点。','全部预定有效格点×评分日；U08事件成员改变率，分子分母齐备。记录起止与宿主边界截尾供核验，不新增指标。','作者代码与本地固定参考适配的一致性；NaN与闰日处理；事件存在及边界检查。已有年度窗口结果不能改名为本次连续期结果。'),
])

ALGORITHMS=rows(['规则','共同算法集合','代表作用','统一开发规则','简单参照与原始质量','水印对照'],[
 ('A1 分类','标准化多项逻辑回归；HistGradientBoostingClassifier。','线性判别与非线性阈值/交互关系；两家族都保留结果。','各家族仅在原始开发集按宏F1选择配置；同分取登记顺序靠前者。所有方法共享五列、标签与划分。','多数类参照；所用家族须在开发集优于该参照且每类召回>0。评价集表现如实报告，不按评价集换模型。','S1固定原始模型与预处理；S2同配置原始/水印输入分别训练，原始已拟合模型复用。'),
 ('A2 预测','标准化滞后Ridge；HistGradientBoostingRegressor。','相同历史窗口下比较线性关系与非线性关系；本轮不增加深度序列模型。','各客户、各家族在原始开发集按RMSE选择；同一搜索空间、预算与时钟特征。关闭树模型随机内部早停划分。','持久性y(t)与一周前y(t+1−168h)；开发集须优于两者中误差更低者。未达标家族列不合格，不静默删除。','S1固定模型；S2每客户各分支一次，评价输入与标签均干净；不因水印换输入长度或再调参。'),
 ('A3 重建','坐标线性插值（凸包外最近邻）；训练基底POD＋观测系数求解。','局部空间插值与数据驱动低维结构两种机制。插值无需训练模型，POD需训练场建立基底。','共享观测位置、参考场与评分掩码；仅POD在原始开发场按RMSE选秩和正则化；每区域相同网格。','固定训练均值场；开发期需优于该参照。原始完整场是OISST产品参照，不验证实际传感器布点优劣。','固定插值几何、基底与均值；只改观测值。允许随输入重求系数，不重新训练基底或改变位置。'),
 ('A4 事件','Hobday定义；marineHeatWaves参考实现及固定气候参照适配。','规范性领域程序；无需凑线性或树模型。','第90百分位；日历窗口±5日；31日平滑；至少5日；间隔≤2日合并。参数由定义给出，不按输出一致性调参。','核验原始事件与固定参考计算；无监督准确率基线。缺少独立事件标签时结论为输出保持。','同一版本程序处理原始/水印序列；气候参照保持原始值，缺测不由程序静默替换。'),
])

GRID={
 'A1_logistic':{'C':[0.1,1,10,100],'solver':'lbfgs','max_iter':5000,'tol':1e-6,'class_weight':None,'standardize':'fit on training input only','note':'K1为七类；使用多项损失。按执行环境的固定API显式实现，不依赖版本默认值。'},
 'A1_hgb':{'max_leaf_nodes':[7,15,31],'l2_regularization':[0,1],'learning_rate':0.1,'max_iter':200,'min_samples_leaf':20,'early_stopping':False,'random_state':20261114},
 'A2_ridge':{'alpha':[0.1,1,10,100],'fit_intercept':True,'solver':'svd','standardize':'per-client training inputs; zero scale -> 1'},
 'A2_hgb':{'max_leaf_nodes':[7,15,31],'l2_regularization':[0,1],'learning_rate':0.1,'max_iter':200,'min_samples_leaf':20,'early_stopping':False,'loss':'squared_error','random_state':20261114},
 'A3_pod':{'rank':[4,8,16,32],'relative_ridge':[1e-6,1e-4,1e-2],'basis':'center each cell by training time mean; deterministic SVD; raw physical SST units','solve':'A = observed rows of basis; lambda=relative_ridge*sigma_max(A)^2; solve min ||Aa-(x_obs-mean_obs)||^2+lambda||a||^2','invalid':'rank exceeds training matrix rank or number of observed positions, or sigma_max(A)=0 -> invalid configuration, report explicitly'},
 'A3_interpolation':{'method':'linear','outside_convex_hull':'nearest','coordinates':'within each small region use longitude*cos(region-center latitude), latitude; fixed triangulation and nearest ties by source cell order'},
 'A4_mhw':{'climatology_years':[1982,2011],'percentile':90,'window_half_width_days':5,'smooth_days':31,'min_duration_days':5,'max_gap_days':2,'leap':'366 day calendar; interpolate Feb29 then smooth cyclically','missing':'reject missing eligible input; no interpolation or climatology fill','reference':'independent original climatology; alternateClimatology or verified equivalent adapter'},
}

GENERAL=rows(['主题','规则'],[
 ('三来源、四任务','Dry Bean、ElectricityLoadDiagrams和OISST是三个来源；K3/K4共用OISST，不能计为两套独立数据来源。地区和客户属于来源内部条件。'),
 ('K3的方法属性','空间插值属于固定程序输入，POD属于固定重建模型输入；两者回答同一个观测场重建问题。固定观测布局是用途条件，不是研究内容一的裁剪攻击或最小可恢复比例测试。'),
 ('数据入选与实验合格分开','本轮确定来源和任务配置。新数据文件核验、原始模型质量、实现一致性在实施阶段检查；本轮没有“新基线已通过”的结果。'),
 ('先选配置，再看水印','只使用原始开发集；每家族选一配置，所有预定家族分别报告。测试集和水印结果均不得用于调参、挑模型或删样本。'),
 ('一次条件，一次执行','固定随机配置20261114用于数据分组/模型；消息、密钥与水印配置执行前另行登记。同一配置不重复拟合、多种子或重复BER；不同超参数是开发候选，不是重复抽样。'),
 ('S2训练细节','冻结划分、输入、标签、算法配置与预算；各分支从各自训练输入拟合预处理。干净原始已拟合分支复用；不再合并开发集重拟合，不改变训练样本量。'),
 ('资源与搜索预算','K1：4线性＋6树配置；K2：每客户4＋6，最多32客户；K3：每区域最多12个POD配置，基底分解可复用。每配置一次；单进程上限8 GiB、单拟合30分钟，超限报告未完成，不偷偷缩样本或增加尝试。预算为本方案设计，耗时尚未测量。'),
 ('不把弱基线当用途保持','原始开发质量不达标时记录原因；评价集性能退化或无效照实报告，不能重新选模型抹掉。最低有效性检查不等于领域可用性容差。'),
 ('字段与载体','K1五列、K2小时表、K3观测位置表、K4日序列为四种明确载体。不得为了算法可用复制字段、改变整数语义或偷偷把另一载体结果合入。'),
 ('误差与保存','数值比较从定义好的原始载体到嵌入后保存重读载体；记录格式、dtype、精度转换。BER、擦除与原论文ECC规则沿用metric_test_rules_v4_1.json。'),
 ('版本引用','来源DOI/产品版本、文件哈希、字段与划分清单、程序commit及环境锁文件共同确定运行版本。当前默认Python环境缺少numpy/scipy/sklearn，本轮不安装；实施时锁定专用环境。在线stable文档不是环境锁文件。'),
 ('历史结果','旧POD rank8、旧Ridge/ExtraTrees参数及年度热浪窗口保留原名原结果。共同规则下的配置需重新登记，不能仅改名称迁入。旧配置中重复种子、额外CRC等不沿用。'),
 ('已知历史数据','OISST评价年份包含过去研究使用过的年份；本方案按新任务规则登记，不将其称为全新未见盲测资料。'),
 ('结论层级','K1/K2/K3区分真实标签或产品参照下的质量变化与输出变化；K4只作固定程序输出比较。有来源的用途容差落实前，不给出“已满足实际用途”的验收结论。'),
])

NEXT=rows(['实施项','本轮已经确定','尚待实施的具体产物'],[
 ('新来源数据','Dry Bean、ElectricityLoadDiagrams官方来源、许可和筛选理由。','官方文件下载回执、哈希、字段核对、K1分组清单、K2客户及时间掩码。'),
 ('OISST数据','原始提取回执、数组和坐标哈希匹配；两项用途及新时间范围已明确。','K3网格回排与观测位置清单；K4固定参照与作者程序适配核验。'),
 ('共同算法','家族、搜索空间、选择准则、预算、固定对照及不合格处理已登记。','程序commit、依赖锁文件；未来授权实施后产生原始开发与评价结果。'),
 ('正式指标表衔接','K1 U05/U08/U11a；K2 U06/U07/U11b；K3 U06/U07；K4 U08。','形成实例产物后，将确切版本和有效样本数回填；指标数量不扩充。'),
])

def build():
 current=ROOT/'configs/rp1/four_task_protocol_current.json'
 if current.exists() and json.loads(current.read_text()).get('version') != 'v1.0':
  raise SystemExit('v1已由任务协议审查v2替代。请运行 scripts/rp1/build_task_protocol_audit_v2.py；不再用v1覆盖当前入口。')
 OUT.mkdir(parents=True,exist_ok=True)
 protected=[ROOT/'configs/rp1/metric_test_rules_v4_1.json',ROOT/'configs/rp1/task_metric_registry_v4_2.json',ROOT/'reports/rp1_metric_framework_20261112_v4/数据集与任务选取依据表.html']
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
 extraction=json.loads((ROOT/'results/rp1_daily_mhw_dhw_v1/extraction.json').read_text())
 receipts={}
 for name,key in [('original_packed.npy','packed_sha256'),('dates.npy','dates_sha256'),('coordinates.npz','coordinates_sha256')]:
  p=ROOT/'results/rp1_daily_mhw_dhw_v1'/name
  digest=hashlib.sha256(p.read_bytes()).hexdigest()
  receipts[str(p.relative_to(ROOT))]={'sha256':digest,'matches_receipt':digest==extraction[key]}
 assert all(x['matches_receipt'] for x in receipts.values())
 regions=json.loads((ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json').read_text())['regions']
 panel={'max_clients':32,'eligibility':'at least one positive original reading in 2011; positive mean over eligible training hours; no future-value eligibility filter','selection':'sort eligible clients by original training mean kW, tie by client ID; split ordered list into four near-equal groups; each group take first 8 under SHA256("K2-v1|"+client_id); smaller groups keep all; no replacement from other groups','why':'covers training load scales while fixing a bounded panel before watermark; not a random repeated sample','zero_policy':'zeros before first positive source reading are inactive period; zeros after activation are retained unless documented DST artifact','dst':'mark the Portuguese March and October transition dates each year as source-clock artifacts; exclude any sample whose 168h history or next-hour target intersects a marked date; retain exclusion counts','scoring':'fixed client and target lists shared by all methods; changing inputs does not change eligibility','status':'rule fixed; client list not instantiated'}
 payload={'version':'v1.0','date':'2026-11-14','status':'source_and_protocol_selected_not_experimentally_validated','experiments_run':False,'new_data_downloaded':False,'independent_sources':3,'task_instances':4,'selected':SELECTED,'candidates':CANDIDATES,'task_cards':CARDS,'algorithm_rules':ALGORITHMS,'search_spaces':GRID,'general_rules':GENERAL,'electricity_panel':panel,'regions':regions,'region_reason':'固定四个区域涵盖热带/中纬与不同有效海点几何；按原始坐标预设，全部有效点保留。区域研究盒不是全球代表性抽样，K3/K4不重复计来源。','sources':SOURCES,'local_receipts':receipts,'protected_sha256':hashes,'source_manifest':'results/rp1_daily_mhw_dhw_v1/raw_sources.jsonl','methodology_provenance':'配置网格、划分、客户面板及五字段任务由本项目制定；引用文献支持数据语义与方法，不声称这些数值由论文规定。','next':NEXT}
 CONFIG.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
 (OUT/'方案登记.json').write_text(CONFIG.read_text())
 gridrows=[{'方法':k,'固定搜索空间与配置':json.dumps(v,ensure_ascii=False)} for k,v in GRID.items()]
 panelrows=rows(['规则','规定'],[
  ('规模','最多32客户；选择规则预先固定，当前尚未生成ID清单。'),
  ('候选资格','2011年存在正值读数，且有效训练小时均值为正；不使用2014年表现筛选客户。'),
  ('分层与确定性选择','按原始训练期平均功率排序，同值按客户ID；均分四组，每组按SHA256("K2-v1|"+客户ID)排序取前8个。不足8个全保留，不跨组补选。'),
  ('选择理由','覆盖训练期不同负荷尺度，并限制开发计算量；一个固定面板，不重复抽样。'),
  ('零值','首次正值前的零值视为未启用段；启用后的零值保留，只有来源明确说明的夏令时异常另作掩码。'),
  ('夏令时','每年葡萄牙三月与十月换时日期标记为源数据异常日；168小时历史或预测目标触及该日的样本均不评分，记录排除数。'),
  ('固定评价','全部方法共用客户和目标清单；水印后不能重新筛选有效样本。'),
 ])
 regionrows=[{'区域':r['name'],'纬度范围':str(r['bounds'][:2]),'经度范围（0—360°）':str(r['bounds'][2:])} for r in regions]
 tables=[('入选数据与任务',SELECTED),('候选取舍',CANDIDATES),('任务配置卡',CARDS),('共同算法规则',ALGORITHMS),('通用实施规则',GENERAL),('下一步实施清单',NEXT),('来源',SOURCES),('参数网格',gridrows),('客户面板',panelrows),('区域',regionrows)]
 for name,rr in tables:
  with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
 lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
 esc=html.escape
 def text(v):return re.sub(r'S\d{2}',lambda m:f'<a href="#ref-{m[0]}">{m[0]}</a>',esc(str(v)))
 def table(rr):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in rr[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+text(v)+'</td>' for v in r.values())+'</tr>' for r in rr)+'</tbody></table></div>'
 def cards(rr):return ''.join('<article><h3>'+esc(r['任务'])+'</h3><dl>'+''.join('<dt>'+esc(k)+'</dt><dd>'+text(v)+'</dd>' for k,v in r.items() if k!='任务')+'</dl></article>' for r in rr)
 sections=''
 for i,(name,rr) in enumerate(tables[:7]):
  if name=='来源':content='<ol>'+''.join(f'<li id="ref-{r["编号"]}"><a href="{esc(r["链接"],quote=True)}">{r["编号"]} {esc(r["来源与核对内容"])}</a></li>' for r in rr)+'</ol>'
  elif name=='任务配置卡':content=cards(rr)
  else:content=table(rr)
  sections+=f'<section id="s{i}"><h2>{name}</h2>{content}</section>'
 sections+='<section id="grid"><h2>配置网格（项目规定，尚未运行）</h2>'+table(gridrows)+'</section>'
 sections+='<section id="panel"><h2>电力客户面板与时间规则</h2>'+table(panelrows)+'</section>'
 sections+='<section id="region"><h2>OISST区域与数据核验</h2>'+table(regionrows)+'<p>'+esc(payload['region_reason'])+'</p><p>已复核原始压缩数组、日期与坐标三个产物，哈希均与原提取回执一致。932个格点、1982—2021年日序列；这项核验只检查产物身份，不构成新任务质量结果。</p></section>'
 css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#25313b;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1500px;margin:auto;padding:24px}header,section{background:white;padding:24px;border:1px solid #dce3e8;border-radius:8px;margin-bottom:20px}h1,h2,h3{color:#000}h1{font-size:27px}h2{font-size:22px}h3{font-size:18px}a{color:#245f8a}nav{display:flex;gap:16px;flex-wrap:wrap}.lead{background:#edf4f9;padding:14px}.scroll{overflow-x:auto}table{width:100%;min-width:900px;border-collapse:collapse;font-size:14px}th,td{vertical-align:top;text-align:left;padding:12px;border:1px solid #dce3e8;min-width:110px;overflow-wrap:anywhere}th{background:#edf3f7}tbody tr:nth-child(even){background:#fafbfc}article{border-top:2px solid #dce3e8;margin-top:24px;padding-top:10px}dl{display:grid;grid-template-columns:190px 1fr;gap:12px 20px}dt{font-weight:bold}dd{margin:0}li{margin:12px 0}small,footer{font-size:13px;color:#526372}@media(max-width:800px){main{padding:10px}header,section{padding:16px}dl{grid-template-columns:1fr}dd{margin-bottom:10px}}@media print{nav{display:none}body{background:white}main{padding:0}section{border:0}.scroll{overflow:visible}table{min-width:0;font-size:10px}@page{size:A3 landscape;margin:12mm}}"""
 nav=''.join(f'<a href="#s{i}">{name}</a>' for i,(name,_) in enumerate(tables[:6]))
 page=f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{TITLE}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · v1.0 · 筛选与算法规则</small><h1>数据集筛选与共同算法规则</h1><p class="lead"><b>主选：Dry Bean、ElectricityLoadDiagrams、OISST。</b>三个数据来源承担四项任务；OISST分别用于空间重建与热浪识别。共同算法、输入范围、划分、选择准则和搜索预算已写定。</p><p>本轮完成来源筛选与协议设计。新文件质量、原始模型质量和程序一致性仍需实施检查；未下载新数据，未运行模型或水印实验。</p><nav>{nav}<a href="#grid">参数网格</a><a href="#panel">客户面板</a><a href="#region">区域与核验</a><a href="{TITLE}.xlsx">Excel</a></nav></header>{sections}<footer>依据上一轮四任务方案推进；本方案为当前筛选结果，旧任务与指标登记保持原状。<a href="方案登记.json">完整结构化规则</a>。原始开发结果产生后再回填合格状态，不把文档检查计为实验。</footer></main></body></html>'
 (OUT/(TITLE+'.html')).write_text(page)
 # A clearly named entry beside the user's established tables, with no overwrite.
 entry=ROOT/'reports/rp1_metric_framework_20261112_v4/数据集与任务表_四项任务版.html'
 entry.write_text(page.replace("../rp1_metric_framework_20261112_v4/ui_font.ttf","ui_font.ttf").replace('href="'+TITLE+'.xlsx"','href="../'+OUT.name+'/'+TITLE+'.xlsx"').replace('href="方案登记.json"','href="../'+OUT.name+'/方案登记.json"'))
 checks=[]
 def check(name,ok):checks.append({'check':name,'passed':bool(ok)});assert ok,name
 check('四任务三来源',len(SELECTED)==4 and payload['independent_sources']==3)
 check('字段完整',all(str(v).strip() for _,rr in tables for r in rr for v in r.values()))
 check('未运行实验或下载数据',not payload['experiments_run'] and not payload['new_data_downloaded'])
 check('OISST产物与回执一致',all(x['matches_receipt'] for x in receipts.values()))
 check('旧规则与表格未覆盖',all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items()))
 check('配置与报告登记一致',json.loads(CONFIG.read_text())==json.loads((OUT/'方案登记.json').read_text()))
 ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
 with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
  for i,(name,rr) in enumerate(tables,1):
   x=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'));back=[[''.join(c.itertext()) for c in row.findall('s:c/s:is',ns)] for row in x.findall('s:sheetData/s:row',ns)]
   check(name+' Excel一致',back==[list(rr[0])]+[list(r.values()) for r in rr])
   with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:check(name+' CSV一致',list(csv.DictReader(f))==rr)
 (OUT/'verification.json').write_text(json.dumps({'passed':True,'checks':checks,'experiments_run':False},ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'output':str(OUT),'config':str(CONFIG),'checks':len(checks),'experiments_run':False},ensure_ascii=False))

if __name__=='__main__':build()
