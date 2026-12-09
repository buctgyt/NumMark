"""Publish purpose protocol and evidence report from the independently saved tables."""
from pathlib import Path
import json,sys
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1.utility_framework_v1 import read,sha
P=ROOT/'reports/rp1_utility_framework_v1'

def f(v):return 'NA' if pd.isna(v) else f'{v:.6g}' if isinstance(v,(float,int)) else str(v)
def table(df):
 cols=list(df.columns);rows=['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']
 for _,r in df.iterrows():rows.append('| '+' | '.join(f(r[k]).replace('|','／').replace('\n',' ') for k in cols)+' |')
 return '\n'.join(rows)

def main():
 summary=read(P/'summary.json');m=pd.read_csv(P/'metric_mapping.csv').fillna('');df=pd.read_csv(P/'configuration_metrics.csv')
 pairs=pd.read_csv(P/'distortion_task_pairs.csv');choices=pd.read_csv(P/'selection_comparison.csv');science=pd.read_csv(P/'model_science_comparison.csv')
 train=pd.read_csv(P/'current_training_probe.csv');ts=read(ROOT/'results/rp1_utility_framework_v1/training_probe/summary.json');pkf=read(P/'pkf_identity_probe.json')
 protocol='''# RP1 用途评价体系与比较协议

更新：2026-11-03。状态：现有指标整理与回顾性分析协议；不是实验前注册，也不是新增水印算法。

## 1. 评价对象与结构

**评价某个具体用途，而不是给数据一个通用“可用性分数”。** 三个核心实验保留；本协议整理实验二，并与实验一的水印功能、实验三的攻击结果连接。

| 类别 | 使用场景 | 主指标 | 解释指标／限制 |
|---|---|---|---|
| 基础数值与统计 | 说明改变多少、改变哪些字段 | 不作为用途合格主指标 | NRMSE、均值／方差变化、实际修改比例、字段约束；不能替代任务评价 |
| 固定模型预测 | 使用者已有模型，输入水印数据 | 宏F1下降、RMSE增加；异常排序AP、固定规则FPR、固定中心ARI各有用途 | 预测标签／概率变化、类别召回率；性能相同不等于输出相同 |
| 模型训练 | 使用水印数据训练新模型 | 相同干净测试集的宏F1下降／RMSE增加 | 配对模型随机种子；干净测试不参与选参 |
| 科学计算与信号 | 使用固定计算程序处理数据 | 事件成员改变、累计量／派生量RMSE、频谱TV、Top20集合损失等 | 原输出是对照，不假定其是真实答案；信号差分是输出诊断，不能自动解释为任务错误 |
| 重新聚类 | 使用者重新拟合聚类 | 对真实类别的外部ARI下降 | 与原分组的ARI单列；不是监督模型预测，也不是监督模型训练 |

“科学计算与信号”保留已有名称，但在正文中区分实际计算输出与信号描述量。例如气体传感器排序是响应结构诊断，不是已验证的气体浓度估计任务。

## 2. 最小登记字段

每个用途必须登记：数据集、原始输入和记录索引、任务或计算程序及参数、真实目标（若有）、主指标、对照数据、评分集合及分母、单位与方向、缺失规则。每个水印配置另登记：方法身份、功能、消息长度、数值表示、参数、允许修改字段、实际修改比例、辅助信息及保存成品哈希。

输入行数、被修改行数、预测输出元素数不能互相替代。分类概率数组的元素数也不是样本数。跨用途可以复用同一成品，但各用途评分集合不同应分别说明。

## 3. 计算与比较

设 Xraw 为原始预处理数组，X0 为相同表示／导出但未嵌入的数据，Xw 为保存后的水印数据。分别报告表示影响 Xraw→X0、水印增量 X0→Xw、总影响 Xraw→Xw。本轮主比较为水印增量；数值扰动也必须使用同一对照。

- 分类：L_F1 = 100×(F1_0−F1_w)，单位百分点。
- 连续目标：ΔE = RMSE_w−RMSE_0；相对增加为100×ΔE/RMSE_0。分母为0时记NA，接近0时同时解释绝对差。
- 计算输出：R = sqrt(mean((g(Xw)−g(X0))²))，保留单位；离散输出另报100×改变数/共同评分数。
- Top20集合损失：100×(1−mean(|T0∩Tw|/20))。
- 本轮扰动代理：NRMSE_full = sqrt(mean_j((RMSE_j/s_j)²))，s_j为冻结训练尺度；在完整数值验证范围计算。均值代理为mean_j(|Δμ_j|/s_j)，方差代理为mean_j(|Δv_j|/s_j²)。这些跨字段平均只是描述量，不是新的用途总分。零尺度字段从归一化中排除，原始字段诊断保留。

先逐份成品计算，再汇总三个已有密钥／消息的均值和最小—最大范围。范围不是置信区间，不把成品重复或两两方法比较当独立数据集。保留负值表示性能改善；选择检查中的“损失”仅把配置平均性能变化截为max(0,平均变化)，科学输出变化不截负。

## 4. 允许放在一起比较的条件

**基础条件组**：同数据集、输入数组及索引、消息位数、固定评分程序与范围、无水印参考结果。比较的是已冻结配置的实际表现；没有把不同方法内部参数当共同扰动预算。

**进一步限制的条件组**：再核对原始数据访问、数值导出策略、显式字段子集和辅助文件是否为空。辅助文件均非空也不代表信息量相同；实际字节数仍单列。原始访问未知记未知。原算法内部选取规则不同，不能据此作单因素因果归因。

只支持存在性检测的方法与消息恢复方法不合并排名；零水印核验另表。本轮当前成功配置仅覆盖29种消息／指纹方法，不能说已验证全部40种实现。每组中消息位数相同，不表示各方法的消息字节和密钥也相同。

无攻击BER=0是当前消息配置的基础条件，不证明鲁棒性或用途合格。低用途变化不覆盖水印失败。没有用途容差时，不报告可用／不可用，不设全局合格阈值。

## 5. 四项必要性验证

| 比较 | 操作 | 支持什么／不支持什么 |
|---|---|---|
| 数值／统计变化与任务影响 | 同条件组内相关性、两两次序与实际差异；同时保留同序、反序和并列 | 判断代理指标是否足以反映所测用途；不把相关性当因果 |
| 模型性能与科学输出 | 同一成品分别评价；报告模型分数相同但科学输出变化、以及两者均不变 | 判断评价内容是否互补；不能把非零输出变化自动叫严重损害 |
| 固定预测与训练用途 | 先核对旧训练成品；再复用4种方法的当前成品开展有限训练验证 | 验证不同使用方式的得分变化；不把历史全量训练与本轮512条训练混合 |
| 指标是否改变选择 | 比较按数值误差、统计量、任务主指标得到的候选；保留所有并列和用途差值 | 回顾性检验选择是否相同；不是新数据上的指南预测准确率 |

程序用1e−12识别浮点并列，不是领域容差；结果表保留原数值。严禁将差异极小的名次变化解释成显著优势。

## 6. 52项定义映射与去重

E2-25与E2-03为同一MHW成员用途，E2-36与E2-22为同一DEM坡度用途，改为引用同一主结果；历史编号不删除。其余指标可作为不同用途或解释指标，**50个去重编号仍不等于50个独立实验**。例如重新聚类质量与分组保持共享同一次计算；模型训练条目还包含多个数据集。

完整公式、评分范围及适用限制沿用[指标定义](RP1_Experiment2_Metric_Definitions.md)。以下为精简映射；[机器可读表](../reports/rp1_utility_framework_v1/metric_mapping.csv)保留全部原字段。

'''
 cols=m[['definition_id','use','family','role','duplicate_of','current_result_status']].copy()
 cols.columns=['编号','用途','类别','角色','去重引用','当前成功配置证据']
 protocol+=table(cols)+'''

## 7. 训练补充的适用范围

Forest CoverType的QIM、HGW、NSHGW、SCPW共12份现有成品。每份包含相同512条记录，本轮将其作为新的小样本训练输入；干净测试使用不重叠的原split=2记录。没有修改原始划分，原split=3记录仅在本补充实验中承担训练角色。

模型固定为逻辑回归和ExtraTrees；后者使用两个已有模型种子，前者是固定求解。特征标准化只拟合各训练分支。测试记录未用于本次调参，但曾用于水印校准，因此不是从未看过的盲测数据。此设计适用于无时序依赖的Forest数值表，不能直接套用于CAMELS的时间序列。

实验检查的是“同一批现有成品作为训练数据的影响”，不代表原完整训练集，不解决全部数据集／全部方法的训练用途覆盖。参数和模型不根据本次结果调整。

来源：[补充协议](../results/rp1_utility_framework_v1/training_probe/protocol.json)。结果和限制见[必要性验证报告](RP1_Utility_Necessity_Validation.md)。
'''
 (ROOT/'docs/RP1_Utility_Evaluation_Framework.md').write_text(protocol)

 # A retrospective three-experiment join; no new attack or cost run.
 robust=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
 cost=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/cost_comparison.csv')
 joint=[]
 for n in ['QIM','HGW','NSHGW','SCPW']:
  r=read(ROOT/f'results/rp1_recovery_evaluation_v1/uses/D24/{n}/record.json')
  a=read(ROOT/f'results/rp1_recovery_evaluation_v1/robustness/{n}/record.json')
  assert r['input_sha256']==a['input_sha256'] and r['message_bits']==a['message_bits']
  rr=robust[(robust.method==n)&(robust.configuration=='selected')&(robust.attack=='update')&(robust.level==50)].iloc[0]
  cc=cost[(cost.method==n)&(cost.dataset=='D24')&cost.scale_rows.isna()].iloc[0]
  assert cc.input_sha256==a['input_sha256'] and cc.message_bits==64
  tt=train[(train.method==n)&(train.model=='ExtraTrees')]
  row=dict(method=n,rows=512,message_bits=64,unattacked_BER=0,update50_BER=rr.BER_mean,
           decoder_failure_fraction=rr.decoder_failure_fraction,
           inference_drop_pp=float(tt.fixed_drop_pp.mean()),training_ET_drop_pp=float(tt.training_drop_pp.mean()),
           training_ET_min=float(tt.training_drop_pp.min()),training_ET_max=float(tt.training_drop_pp.max()),
           embed_seconds=cc.embed_seconds_median,extract_seconds=cc.extract_seconds_median)
  joint.append(row)
 pd.DataFrame(joint).to_csv(P/'joint_scenario_example.csv',index=False,encoding='utf-8-sig')
 report='''# RP1 用途评价必要性验证：结果与边界

更新：2026-11-03。**四类比较已完成第一轮：529个当前成功配置的结果复用、训练成品匹配核查、4种方法的有限训练补充，以及PKF身份诊断。** 没有新增数据集、参数搜索、正式水印成品或攻击曲线。

本报告提供的是条件性实证，不宣称新指标公式、通用可用标准或已验证的跨数据集选择指南。

## 1. 结果是否可以合并

'''
 report+=f'''- 核对29种方法、22个数据集、{summary['current_configurations']}个配置，逐一校验{summary['verified_artifacts']}份成品与冻结登记的SHA-256；三种对照不混合。
- 得到{summary['multi_method_groups']}个多方法基础条件组。再核对原始数据访问、导出规则、显式修改字段及辅助文件类别后，得到{summary['restricted_multi_method_groups']}个多方法子组。子组数量可增加，是因为一个基础组可拆成多个多方法子组；它不是新增实验。
- 当前科学计算与信号评价覆盖12个数据集；其中OISST与DEM的主任务本身就是科学计算，不能把它们重复当作“机器学习对科学计算”的证据。该项比较使用其余10个数据集、{summary['model_science_configurations']}个配置的代表性科学指标。
- 36份历史训练成品均不等于当前成品，不能直接更新为当前配置的训练结果。旧结果保留，未删除。

完整记录：[比较条件](../reports/rp1_utility_framework_v1/comparison_audit.csv)、[配置指标](../reports/rp1_utility_framework_v1/configuration_metrics.csv)、[历史训练核查](../reports/rp1_utility_framework_v1/training_reuse_audit.csv)。本轮重算比较和汇总，不宣称对全部已有模型重新训练或全部科学程序重新运行。

## 2. 数值误差能否代替任务评价

进一步限制条件后，625个方法对中：251个数值误差与任务损失同序、97个反序、277个因某项相同而并列。这是共享配置的成对描述，**不能当625次独立实验，也不能据97个反序就声称影响严重**。

保留三个已有凭据的任务变化范围不重叠这一更强条件后，反序仍存在。在本批回归RMSE相对增加指标的这类方法对中，最大截断后任务损失差约0.009526个百分点；分类、事件和坡度指标不与它比较差值大小。主要证据是“不能保证严格同序”，不是“大量错误选择”。

一个可核查例子：Appliances中GAHSW的NRMSE为0.004325，NSHGW为0.014960；前者预测RMSE相对增加0.009526%，后者相对变化−0.059216%。NRMSE更低没有保证预测损失更低，但二者变化都很小。

**结论：数值误差是有用的描述指标，不能普遍替代任务指标；当前反序证据主要是小效应，不应夸大成严重用途损害。** 同序的251个方法对同时保留，说明数值误差也不是毫无参考价值。

来源：[全部方法对](../reports/rp1_utility_framework_v1/distortion_task_pairs.csv)、[组内相关性](../reports/rp1_utility_framework_v1/within_group_correlations.csv)。NRMSE在相同完整数值评分范围计算；没有把较小嵌入范围的输入NRMSE与全范围任务评分直接混用。

## 3. 模型得分不变，科学输出是否也不变

248个配置中，46个在三个现有成品上主任务得分均不变，但所选科学指标均发生变化；15个两类指标均不变。其他配置可能性能退化、改善，或者重复间方向不同，完整保留在CSV。

以下RNA-Seq例子属于同一个进一步限制的条件组：相同801条输入、64位消息、相同表示对照、无需原始数据提取、无额外非空辅助文件；任务评分仍是同一120条验证记录，不是801条全部输入。

'''
 ex=df[(df.dataset=='D21')&df.method.isin(['Sion','Li2005-adapted','Zhang2011-numeric-adapted'])][['method','task_change','science_change','science_min','science_max']].copy()
 ex.columns=['方法','宏F1下降／百分点','Top20集合损失／%','最小／%','最大／%'];report+=table(ex)
 report+='''

**结论：分类性能相同，不足以判断表达排序保持；增加排序指标能区分原本并列的配置。** 这不是癌症分类错误增加，也不是数据不可用结论。Li2005的两项结果均不变，是必须保留的对照；不是所有水印都会改变排序。

HAR、PTB-XL、Gas Sensor Drift还有模型得分不变而频谱、时间差分或传感器排序变化的例子。不过连续信号指标非零本身只说明变化，不能作为重要损害的证据。科学主列、单位和完整范围见[模型与科学计算对照](../reports/rp1_utility_framework_v1/model_science_comparison.csv)。本轮这些代表指标用于分析，不覆盖所有科学用途的独立验证。

## 4. 固定预测能否替代训练用途

为避免混用旧参数，本轮仅补Forest CoverType的QIM、HGW、NSHGW、SCPW，读取12份现有成品；每份相同512条记录用于训练，58,102条不重叠的干净记录用于测试。共39次模型拟合（3个无水印对照＋36个水印分支），无新增嵌入。

先检查原始任务：逻辑回归宏F1为0.422140；ExtraTrees两个种子的平均宏F1为0.457579；多数类参照为0.093649。模型能够学习到分类信息，但小样本训练性能有限，不应当作完整训练规模的高质量最终模型。所有7个类别均在训练和测试中存在。

'''
 tr=train.groupby(['method','model']).agg(fixed=('fixed_drop_pp','mean'),loss=('training_drop_pp','mean'),low=('training_drop_pp','min'),high=('training_drop_pp','max')).reset_index()
 tr.columns=['方法','训练模型','固定预测宏F1下降／百分点','训练后宏F1平均下降／百分点','最小下降','最大下降'];report+=table(tr)
 report+='''

**结论：同一成品在固定模型下得分不变，不保证训练用途得分也完全不变；但本轮大多数变化很小，且ExtraTrees各配置的变化范围存在重叠，不能据均值给出稳定优劣排名。** HGW和QIM的逻辑回归结果还表现为小幅改善，不把改善计作性能损害。

这里固定模型评分在相同512条记录进行；训练用途评分在58,102条干净记录进行，二者分母与目标使用方式不同。逻辑回归提供相同模型家族参照，但原模型与新模型训练样本不同，因此本轮仍不是“仅改变用途、其余所有条件相同”的因果实验。

来源：[逐次训练结果](../reports/rp1_utility_framework_v1/current_training_probe.csv)、[冻结补充协议](../results/rp1_utility_framework_v1/training_probe/protocol.json)。三组水印凭据与两组ExtraTrees种子分别保留，不将六个分数都当作独立数据集。

## 5. 增加用途评价是否改变选择

在69个基础条件组中，按NRMSE最小选择的配置，在20组中没有达到本组最低观测任务损失；按均值变化最小选择有20组，按方差变化最小选择有25组。它们是相同结果表上的回顾性比较，且部分差异很小；**不称为20次实际错误选择，也不是推荐准确率**。所有并列候选都保留，不用字母顺序选冠军。

在32个同时有模型任务和科学代表指标的多方法组中，仅按任务损失选出的全部并列候选，有23组不能保证达到本组最小科学输出变化；其中8组连这些候选中的最佳科学结果也不是全组最佳。它说明两个用途的目标不同，并非必须把它们加权成一个总分。

RNA-Seq表已经给出直接的选择价值：若目标是保留Top20表达排序，分类F1无法区分Sion与Li2005，排序指标可以；若只关注既定分类器，这个例子支持它们在已测分类性能上并列，而不是强行推荐一个。

下面连接三项核心实验：相同Forest输入512条、64位消息、当前成功参数，复用50%记录更新攻击和当前成本记录。

'''
 jt=pd.DataFrame(joint)[['method','unattacked_BER','update50_BER','inference_drop_pp','training_ET_drop_pp','embed_seconds','extract_seconds']]
 jt.columns=['方法','无攻击BER','50%更新BER','固定预测F1下降／百分点','训练ExtraTrees平均下降／百分点','嵌入／秒','提取／秒'];report+=table(jt)
 report+='''

若仅看固定预测，四种配置并列；若还要求承受该更新攻击，则观察到的BER有明显差异。若数据用于训练，另外保留训练变化范围，而不是用固定预测的0变化代替。攻击BER来自现有成品的原输入，并非对新训练模型攻击；攻击没有与训练过程组合重跑。辅助信息、字段修改差异仍需结合条件表，不能把上表当全算法冠军榜。

来源：[选择比较](../reports/rp1_utility_framework_v1/selection_comparison.csv)、[联合场景示例](../reports/rp1_utility_framework_v1/joint_scenario_example.csv)。该联合表覆盖四个配置和一种代表攻击；完整五种攻击仍保留在原鲁棒性结果中。

## 6. PKF：先分清实现身份

已固定作者仓库提交并读取嵌入与提取源码。作者将每条记录的多个字段投影，本地旧适配将同一字段的不同记录配对；作者最终检测值为1−FAP，本地为分块PSD平均，不能直接等同。

Forest真实输入的机制诊断中，作者行投影在记录重排前后嵌入结果（恢复原行序后）完全相同；本地配对实现不具备这一性质。诊断只核查数值机制，未执行作者最终FAP检测、AUC校准，也未把作者浮点输出强制转换为当前整数约束后的正式成品。

**处理：本轮选择和必要性结论不引用旧适配作为“原论文PKF”的证据；旧结果保留并在本报告中明确标作PKF-pair-adapted。** 作者版本进入正式比较仍需独立核查字段精度约束和检测校准；不能以本次数值诊断代替完整接入。详见[PKF身份核查](RP1_PKF_Identity_Audit.md)。

## 7. 本轮支持什么，仍缺什么

| 主张 | 当前支持程度 | 边界 |
|---|---|---|
| 用途指标不能由数值误差完全替代 | 已有同条件反序；大部分差异较小 | 不宣称所有数据上代理指标都无效 |
| 分类指标不能替代表达排序等计算输出 | RNA-Seq存在明确区分配置的实例；其他信号诊断补充 | 输出变化不是领域不可用标准 |
| 预测用途与训练用途应分开评价 | 当前成品的有限训练补充支持 | 仅Forest、512条训练、四种方法；没有全量训练外推 |
| 用途体系可以细化选择 | 回顾性表中可解除部分用途无关的并列 | 尚未证明跨新数据集推荐优于简单策略 |

下一步不需要增加指标数量。若要提出“选择指南有效”的更强结论，应先冻结一条具体规则，再使用未参与该规则提炼的已有独立输入验证；未匹配参数的独立输入不可强行合并。若论文只主张系统比较和条件性经验结果，本轮已经提供可直接检查的证据与反例。

## 8. 可复算性与未采用的推断

脚本：[整理与四类比较](../scripts/rp1/utility_framework_v1.py)、[有限训练](../scripts/rp1/utility_training_probe_v1.py)、[PKF机制核查](../scripts/rp1/utility_pkf_identity_probe_v1.py)、[报告生成](../scripts/rp1/report_utility_framework_v1.py)。

统计解释检查：未使用p值或显著性标签；没有用“未显著”证明等价；没有把范围当置信区间；没有把重复和方法对当独立样本；没有跨单位平均；没有把输出一致性当准确性；没有把相关性当因果；主列为回顾性选择而非预注册；保留反例和缺失；声明单模型／单输入限制；同表选择检查不称独立泛化验证。
'''
 (ROOT/'docs/RP1_Utility_Necessity_Validation.md').write_text(report)
 pkfdoc=f'''# PKF原论文实现与本地适配：身份核查

更新：2026-11-03。来源：[作者仓库](https://github.com/Watermarkist/pk_free_watermark)，提交`{pkf['author_commit']}`。源码及文件SHA-256保存在[来源记录](../reports/rp1_utility_framework_v1/pkf_source/source.json)。

| 项目 | 作者代码 | 当前旧适配 |
|---|---|---|
| 基本输入 | 单条记录的多个字段 | 同一字段的相邻记录对；部分时间序列使用相邻时刻 |
| 投影 | 数据相关正交基，将m维记录投影为二维 | 每个二维配对使用密钥确定的旋转 |
| 嵌入 | 在x投影分箱后，沿正交y方向加入正弦信号 | 在各配对／分块中加入信号，另有整数表示及约束处理 |
| 检测 | 分箱均值后Lomb–Scargle；最终返回1−Baluev FAP | 各块指定频率的PSD，再平均 |
| 功能 | 存在性水印 | 存在性适配；不是消息恢复 |
| 记录重排 | 不改变行向量集合 | 会改变相邻记录配对 |

## 真实输入上的最小机制诊断

使用Forest现有512条输入的前四个数值字段；固定幅度0.1、分箱宽1、频率23、分辨率1000。使用作者原嵌入函数，关闭绘图，并以独立公式检查相等。字段选择和参数只是机制诊断，不是论文信息增益选列或任务预算复现。

| 检查 | 数值 |
|---|---:|
| 作者两个投影向量内积 | {pkf['orthogonal_dot']:.6g} |
| 作者：重排后嵌入、恢复行序的最大差 | {pkf['author_reordered_embedding_max_difference']:.6g} |
| 本地：重排后嵌入、恢复行序的最大差 | {pkf['local_reordered_embedding_max_difference']:.6g} |
| 作者行投影：同一水印输入重排前／后PSD | {pkf['author_projection_score_before_shuffle']:.6g}／{pkf['author_projection_score_after_shuffle']:.6g} |
| 本地配对：同一水印输入重排前／后PSD | {pkf['local_pair_score_before_shuffle']:.6g}／{pkf['local_pair_score_after_shuffle']:.6g} |

PSD数值是机制对照，不能跨两种投影直接比较优劣。本次未执行作者1−FAP最终检测，未计算检测AUC。作者浮点输出未经Forest整数约束导出，不能算正式兼容性成功。

结论：旧实现应称为**PKF-pair-adapted**，不得直接继承作者行重排性质。必要性报告排除它对原生PKF的推断；未改写历史方法ID和结果。若接入作者版本，下一项必要验证是保持原行投影机制并检查整数保存对分箱及检测的影响，再确定检测评价，不能通过改成消息算法填BER。

[诊断结果JSON](../reports/rp1_utility_framework_v1/pkf_identity_probe.json)；[原论文及参考文献核查](RP1_Reference_Benchmarks_Review.md)。
'''
 (ROOT/'docs/RP1_PKF_Identity_Audit.md').write_text(pkfdoc)
 delivery=dict(reanalysis=summary,training=ts,pkf=dict(author_commit=pkf['author_commit'],full_author_detector_validated=False),
               production_embeddings=0,mechanism_embedding_function_calls=10,parameter_searches=0,new_attack_runs=0,
               new_datasets=0,formal_method_registry_unchanged=True)
 (P/'delivery_summary.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n')
 print('published framework, necessity report, PKF audit')

if __name__=='__main__':main()
