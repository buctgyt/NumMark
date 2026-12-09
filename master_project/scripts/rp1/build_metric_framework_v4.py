"""Build the BER-focused metric definition workbook; leave experiment results intact."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import importlib.util
import json
import math
import shutil
import unicodedata
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'reports/rp1_teacher_delivery_20261112_v3'
OUT = ROOT / 'reports/rp1_metric_framework_20261112_v4'
SOURCES = {}


def read_csv(path):
    data = path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return list(csv.DictReader(data.decode('utf-8-sig').splitlines()))


def records(headers, values):
    assert all(len(v) == len(headers) for v in values)
    return [dict(zip(headers, v)) for v in values]


def build(sync_task_table=True):
    OUT.mkdir(parents=True, exist_ok=True)
    old = read_csv(OLD / '指标定义与状态.csv')
    audit = read_csv(ROOT / 'reports/rp1_selection_guide_v2/method_function_audit.csv')
    master = read_csv(ROOT / 'reports/rp1_meeting_tables_20261112_v1/results_master_unified.csv')
    core = records(['编号', '研究归属与维度', '评价指标', '计算方式', '单位与方向', '评价用途', '证据状态'], [
        ('P02', '研究内容一／水印兼容性', '无攻击误码率 BER', '提取水印与原始水印在对应位置上不一致的比特数，占水印总比特数的比例。BER=Σ_i I(w_i≠ŵ_i)/L；擦除位按不一致计入分子，分母L固定。保存重读后评分。', '0—1；越低越好', 'BER=0表示消息完全恢复；擦除位直接计为误码，不另定义失败状态。无攻击BER>0的配置不准入。', 'BER定义依据HGW（2019）§3.3式(3.2)，PDF第12页；擦除位计为误码是本项目统一规则。本轮未重跑实验。'),
        ('P05', '研究内容一／水印鲁棒性', '攻击后误码率 BER', 'BER=Σ_i I(w_i≠ŵ_i)/L；判错位和擦除位均按不一致计入分子，分母为原始水印总比特数。逐个攻击条件报告一次BER；执行异常单列。', '0—1；越低越好', '固定消息长度、输入、攻击与预算；含擦除位的结果正常计入BER；同一条件只执行一次。', '定义依据HGW式(3.2)与RCW（2020）式(19)；擦除位按本项目规则计入BER，不另设扩展指标。'),
        ('P11', '研究内容一／消息承载能力', '有效消息容量', 'C_eff=max{L∈Λ：无攻击BER(L)=0，NRMSE(L)≤B且满足字段约束}。Λ为预先登记的可测试信息位长度；原生纠错、CRC等冗余不计入L。', '信息位 bit；同条件下越高越好', '固定数据、字段、精度、保存格式、预算B与算法配置，逐长度测试一次。达到测试上限仍可恢复时报告“至少L位”；实现固定长度时标注支持上限。', '已确定纳入；本版补齐定义与测试规则T06—T07，尚未开展容量实验。'),
        ('P12', '研究内容一／截取鲁棒性', '最小可恢复数据保留比例', 'r_min=min{n_r/N：BER(r)=0}。N为原数据评价单元数，n_r为截取后实际保留数；按预定截取档位求最小值。', '比例0—1；同条件下越低越好', '固定64位消息、配置与同一水印产物，直接从保留数据提取；记录子集、连续时间窗或空间矩形规则。结果限于已测档位，不代表任意截取均可恢复。', '已确定纳入；本版补齐分母、截取方式与测试规则T08—T09，尚未开展相关实验。'),
        ('S01', '研究内容一为主；研究内容二共用／数据失真', '均方误差 MSE', 'MSE_j=mean_i[(Xw_ij−Xraw_ij)^2]；逐字段、同一评分范围计算。', '字段单位平方；越低越好', '报告各字段绝对数值失真；不同物理单位分别呈现。', '已有定义；当前统一MSE结果列待汇总。'),
        ('U01', '研究内容一为主；研究内容二共用／数据失真', '归一化均方根误差 NRMSE', 'sqrt(mean_j[MSE_j/s_j^2])；s_j为冻结的原始参考数据标准差（ddof=0），仅汇总s_j>0字段。常量字段单列MSE并检查是否改变。', '无量纲；越低越好', '比较同一数据与字段范围内的总体失真。', '须匹配同一保存产物、范围与参考尺度；参考数据规则见测试规则T03。'),
        ('U04', '研究内容一为主；研究内容二共用／修改范围', '实际修改比例', '100×mean_j[sum_i I(Xw_ij≠Xraw_ij)/n_j]；按原定导出数值类型逐字段比较，再对字段等权平均。', '%；描述修改范围', '区分集中修改与广泛修改；同时查看修改幅度。', '已有结果；与BER、NRMSE关联到同一产物。'),
        ('U02', '研究内容二／数据性质保持', '归一化均值变化', 'mean_j[abs(mean(Xw_j)−mean(Xraw_j))/s_j]，j取s_j>0字段；原单位差值同时保留。', '无量纲；越低越好', '评价字段均值的保持程度。', '已有总影响结果。'),
        ('U03', '研究内容二／数据性质保持', '归一化方差变化', 'mean_j[abs(var(Xw_j)−var(Xraw_j))/s_j^2]，j取s_j>0字段；方差统一ddof=0。', '无量纲；越低越好', '评价字段波动程度的保持。', '已有结果；历史字段最大值不并入字段平均。'),
        ('U05', '研究内容二／下游用途：任务性能变化', '分类任务宏F1下降', '100×(F1macro_raw−F1macro_w)；模型、真实标签、类别集合及评分样本固定；多标签任务逐标签计算F1后取宏平均，阈值冻结。', '百分点；正值退化', '评价分类性能变化；保留负值和0。', '已有结果；仅使用通过任务基线检查的模型。'),
        ('U06', '研究内容二／下游用途：任务性能变化', '预测与重建RMSE相对增加', '100×(RMSE_w−RMSE_raw)/RMSE_raw；两项RMSE均对同一真实目标计算，固定模型或重建基底及评分位置。基线为0时报告绝对差。', '%；正值退化', '评价回归、时序预测与固定重建的性能变化；分别比较，不限定实现方法为机器学习。', '已有结果；固定POD基底重建按独立任务标注。'),
        ('U07', '研究内容二／下游用途：任务输出保持', '连续任务输出RMSE', 'sqrt(mean[d_g(g(Xw),g(Xraw))²])；普通量d_g为直接差，角度采用环形差。固定程序、输出分量与评分位置，按分量报告。', '输出原单位；越低越好', '评价派生量或结构诊断输出的保持；原始输出是参照，不等于真实答案。直接输入误差并入S01／U01。', '统一为全评分元素RMSE；历史逐窗RMSE均值单列，不能直接换名合并。'),
        ('U08', '研究内容二／下游用途：任务输出保持', '离散输出改变率', '100×sum I[h(Xw)≠h(Xraw)]/N；h为固定事件成员、峰值位置等离散输出；N为共同评分单元数。', '%；越低越好', '评价事件成员、主峰或离散结果的保持；任务表登记输出定义、并列及无定义规则，保留分母。', '已有部分改变次数与比例；补齐分母。事件个数、持续时间另作任务指标。'),
        ('U09', '研究内容二／下游用途：任务输出保持', 'Top20集合重合率', 'mean_i[|Top20_raw,i∩Top20_w,i|/20]；字段集合固定，并列按固定字段顺序处理。', '比例；越高越好', '用于D21-T02的集合结构诊断；K=20及512字段固定，不直接代表生物学用途保持。', '已有结果；原损失%=100×(1−重合率)，两者不重复计分。'),
        ('U10', '研究内容二／下游用途：任务输出保持', '排序Spearman相关', '同一对象集合分别取秩并计算Spearman相关；并列取平均秩，再按样本平均；常量排序记为无定义。', '−1至1；越高越好', '用于D21-T03的排序结构诊断；不替代分类或领域应用的性能结论。', '已有相关或1−相关；按原始定义核对后统一，记录无定义样本数。'),
    ])
    extra = records(['编号', '研究归属与维度', '评价指标', '计算方式', '单位与方向', '使用条件'], [
        ('C02a', '研究内容一／计算开销', '嵌入耗时', '记录对应单次BER试验中嵌入调用的实际耗时；包含原生编码，磁盘I/O与模型加载单列。', 's；越低越好', '随后续获准的单次试验记录，不另行重复计时；已有Forest独立成本实验单列。'),
        ('C02b', '研究内容一／计算开销', '提取耗时', '记录对应单次BER试验中提取调用的实际耗时；包含原生解码与聚合，磁盘I/O与模型加载单列。', 's；越低越好', '同一硬件、线程与计时边界；不重复测量。提取接口不接收真实消息。'),
        ('C03', '研究内容一／存储开销', '辅助信息大小', '提取所需辅助文件按冻结的序列化格式统计实际总字节；原数据副本、证书、位置表和拟合参数逐项列出。', '字节；同类条件下越低越好', '固定模型权重另报；信息类型用于分组，大小用于评价。'),
        ('U11a', '研究内容二／任务性能变化（训练用途）', '重训练后宏F1下降', '分别用Xraw与Xw训练同设置分类模型，在同一干净测试集比较100×(F1_raw−F1_w)。', '百分点；正值退化', '独立于固定模型输入实验；固定训练种子、调参预算与测试集。'),
        ('U11b', '研究内容二／任务性能变化（训练用途）', '重训练后RMSE相对增加', '在同一干净测试集比较100×(RMSE_w−RMSE_raw)/RMSE_raw；基线为0时报告绝对差。', '%；正值退化', '已有小规模补充批次；不能据此替代全方法训练用途结论。'),
        ('U12a', '研究内容二／任务性能变化（聚类）', '外部聚类ARI', '分别计算ARI(c_raw,y)和ARI(c_w,y)，并报告原始值及差值。', 'ARI；越高越好', '有真实类别的任务；同一聚类设置与样本。'),
        ('U12b', '研究内容二／任务输出保持（聚类）', '前后聚类一致性ARI', 'ARI(c_raw,c_w)。', 'ARI；越高越一致', '评价输出保持；与外部聚类质量分别报告。'),
        ('U13a', '研究内容二／任务性能变化（异常检测）', '异常检测AP下降', '100×(AP_raw−AP_w)；模型与真实异常标签固定。', '百分点；正值退化', '有异常标签且冻结评分协议的任务。'),
        ('U13b', '研究内容二／任务性能变化（异常检测）', '异常检测误报率增加', '100×(FPR_w−FPR_raw)；正常样本集合和异常判决阈值固定。', '百分点；正值退化', '评价下游异常检测任务，正常样本集合与阈值固定。'),
    ])
    rules = records(['编号', '条目性质', '条件或记录', '统一规则', '判定或输出'], [
        ('R01', '研究范围', '消息恢复任务', '主比较评价预先给定消息的嵌入与恢复；存在性检测、证书特征核验退出主表。外部登记消息单列。', '消息嵌入候选／登记型候选／不纳入。候选仍须逐配置准入。'),
        ('R02', '适用条件', '输入适用性', '逐项检查表格、序列、网格结构，字段数、数值类型、稳定ID、时间或空间坐标与有效样本数。', '满足／不满足／实现不支持；记录具体原因。'),
        ('R03', '比较条件', '原始数据与辅助信息依赖', '分别登记嵌入端和提取端的信息。提取端按无原始数据、部分原始统计量、原始等价信息或完整原始数据分组。', '条件分类，不作优劣分数；侧信息字节数见C03。'),
        ('R04', '接口条件', '真实消息与提取结果分离', '提取输出bits不依赖真实消息。评价器在提取完成后比较；原生接口混合提取、评分、声明校验时拆开审计。', '通过数据流检查；SelfID等混合接口重点核对。'),
        ('R05', '比较条件', '信息位数与消息分布', '主比较固定64信息位、一个固定消息和一把固定测试密钥；消息包含0与1。容量测试只改变长度，采用同一消息序列的前缀。', '4、8、16、32、64位不得混排；长度不足不通过缩短主消息补救。'),
        ('R06', '比较条件', '编码与冗余', '除原论文中的设计外，统一不采用额外纠错编码、CRC、重复编码等设计。保留原论文明确包含的编码、重复嵌入和投票；以最终消息信息位计算BER，记录原生编码开销。', '项目额外加入编码的配置不纳入本版benchmark；历史结果归档。当前QIM的CRC16＋Rep3配置需后续调整，本轮不修改实现或重跑实验。'),
        ('R07', '适用条件', '数值精度与保存格式', '先冻结单位、定点步长、dtype、字段约束与序列化格式；嵌入、保存重读、攻击、提取使用同一协议。', '保存重读后通过；禁止为某算法单独提高输出精度而混入同组。'),
        ('R08', '准入规则', '无攻击完整恢复', '逐数据集与配置执行一次无攻击测试；BER=0、无执行异常，且满足失真预算和字段约束。不额外设置CRC通过门槛。', '擦除位按误码计入BER；无攻击BER>0不通过准入。通过后进入鲁棒性与用途主比较。'),
        ('R09', '比较条件', '失真预算与参数搜索', '先登记允许修改的字段、NRMSE预算B及逐字段界限；开发数据上选参后冻结。同一预算内比较BER、有效消息容量和最小可恢复数据保留比例。', '不同预算不直接排名；同时检查用途损失。'),
        ('R10', '实验划分', '参数选择与最终测试', '开发阶段选择参数；冻结后使用未参与选参的测试输入及一组固定消息、密钥。记录来源；不增加消息或密钥组数。', '现有低预算搜索复用了验证凭据；归为探索结果，需独立确认。'),
        ('R11', '比较条件', '攻击与威胁模型', '同一输入使用相同攻击实现、强度、随机种子及位置选择规则；声明攻击者可访问的信息。', '按攻击类型×强度报告，更新比例与噪声幅度分别定义。'),
        ('R12', '比较条件', '原始对照与评分范围', 'Xraw为原始数值，Xw为攻击前保存数据；主表统计完整处理的总影响。水印增量与表示转换损失另列。', '同一输入、字段、保存产物与评分范围关联保护和用途结果。'),
        ('R13', '比较条件', '任务、评价参照与指标', '按任务编号登记输入、模型或程序、水印作用位置、真实目标或原始输出及对应指标。数据性质与下游用途分开；任务性能和输出保持是可并用的评价视角。', '选择规则见研究内容二评价规则Q01—Q12；模型方法与应用领域不作为互斥分类。'),
        ('R14', '过程记录', '计划、执行与评分记录', '逐试验保存计划状态、消息长度L、误码数、BER及执行异常原因。原生解码后仍无法判决的位，以及能定位到原消息位置的缺位，均按擦除位计为误码。', '分母固定为L；不删除擦除位或自行填0/1。崩溃、超时或无法对齐属于执行异常，单独记录；未执行记未完成。'),
        ('R15', '执行规则', '单次试验与结果记录', '同一实验条件只执行一次；固定消息、密钥、攻击种子及数据版本。逐条件保留误码数、L与BER。', '不为均值、方差、成功率或置信区间增加重复试验；不同长度和截取强度分别记录，不重复抽样。'),
        ('R16', '比较规则', '用途综合得分', '本版采用分项损失与保护—用途对照；历史组内min-max评分退出当前主评价。', '综合分须先确定任务集合、应用容忍阈值和权重，再做敏感性分析。'),
        ('R17', '接口检查', '提取结果与数据依赖', '通过接口和数据流审计，检查输出是否依赖候选数据，以及辅助信息是否直接暴露消息答案。', '提取与评分分离；BER=0表示该条件下消息完整恢复。'),
    ])
    scope = []
    for a in audit:
        name = a['method']; rs = [r for r in master if r['method'] == name]
        lengths = sorted({int(r['message_bits']) for r in rs if r['message_bits'] and int(r['message_bits']) > 0})
        if a['payload_mode'] == 'no_independent_payload':
            decision, kind, reason = '排除出benchmark', '无独立消息BER', '当前实现没有独立指定消息接口；统计匹配或存在性核验不折算成消息BER。'
        elif a['payload_mode'] == 'feature_certificate':
            decision, kind, reason = '排除出benchmark', '特征差异不等于消息BER', '比较输入特征或证书完整性，任务目标不是恢复预先给定的消息。'
        elif a['payload_mode'] == 'external_payload':
            decision, kind, reason = '登记型消息候选，单列', '可计算外部消息BER', '通过数据特征与外部证书恢复32位消息；属于登记型任务，不能写成无法计算BER。'
        else:
            decision, kind, reason = '消息嵌入候选，待准入', '可计算消息BER', '按64位、编码、访问条件、固定预算及无攻击恢复规则逐配置筛选。'
        if name == 'SelfID':
            reason += ' 当前接口同时接收消息做声明校验；bits的投票恢复不使用消息，需拆分接口。'
        if name == 'Medical-CP':
            reason += ' 提取辅助信息含原始等价数值；不能归入无原始信息组。'
        from benchmark_contract_v1 import entry as current_entry
        try:
            current = current_entry(name)
            decision = {'admitted':'已准入指定任务','pending':'待核验，不执行','excluded':'排除出benchmark'}[current['status']]
            reason = current['reason']
        except ValueError:
            decision, reason = '待登记，不执行', '不在当前统一名单内，不能使用历史记录取得准入'
        refs = json.loads(a['legacy_reference_access'])
        access = '；'.join(refs) if refs else '见登记证书结构'
        if name == 'Zhao2024-RSD-adapted': access = '证书含部分原始数值信息'
        if name == 'CuiXu2020-adapted': access = '外部XOR证书和稳定ID'
        scope.append(dict(zip(['方法实现', 'BER性质', '本版处理', '已有信息位数', '提取访问条件', '判定依据'],
            [name, kind, decision, '、'.join(map(str, lengths)) or '不适用', access, reason])))
    issues = records(['问题', '项目证据', '处理要求', '来源'], [
        ('指标与条件混列', '原表P01、C01为条件；P09为过程记录，却与BER并列。', '移入准入与比较条件；辅助信息大小单独作为指标。', 'reports/rp1_teacher_delivery_20261112_v3/指标定义与状态.csv'),
        ('BER计分规则需统一', '文献给出逐位比较的BER定义；项目历史评分代码将负值未知位计为误码。', '统一为不一致位数除以原始水印总比特数，擦除位计为误码。核对既有结果的消息长度与评分层级；本轮不重算结果。', 'baselines_paper/HGW2019 - numerical database watermarking.pdf，§3.3式(3.2)；scripts/rp1/no_attack_recovery_v1.py:105'),
        ('信息位数不一致', '当前总表有2、4、8、16、32、64等消息长度。', '主比较固定64信息位；其他长度单列。', 'reports/rp1_meeting_tables_20261112_v1/results_master_unified.csv'),
        ('纠错与重复编码来源不同', 'QIM旧CRC16与3次重复是项目配置，分组v2已移除；Zhou2007原文明确采用BCH(7,4)，Shehab原文采用重复编码。', '保留原论文中的编码；项目额外加入编码的配置退出本版benchmark，历史结果归档。按信息位评分并计原生编码资源。', '本工作簿“论文编码核查”；src/watermark/payload.py；src/watermark/benchmark/image_payload_v4.py'),
        ('原始信息访问被压成一个布尔值', 'Medical-CP总表original_required=False，但功能审计为original_equivalent_side_information。', '按实际信息内容分组；布尔字段不能替代依赖审计。', 'reports/rp1_selection_guide_v2/method_function_audit.csv；src/watermark/benchmark/coverage4_methods.py'),
        ('参数搜索复用验证凭据', '低预算搜索协议明确复用三组验证密钥和消息进行候选筛选。', '现有结果归入探索；冻结规则后设置独立测试数据与凭据。', 'scripts/rp1/minimum_budget_v1.py:223'),
        ('科学计算指标是类别名或混合公式', '旧U07混用全元素RMSE、RMS和逐窗均值；U08混用次数和比例。', '固定每个指标的公式、评分单元与分母，历史不同聚合不得并列。', 'reports/rp1_teacher_delivery_20261112_v3/评价指标体系表.csv'),
        ('重复指标与用途合并', 'MSE与同尺度RMSE等价；Top20重合率与损失互补；聚类质量与一致性混在一行。', '等价指标不重复加权；不同评价目标拆行；训练用途单列。', 'reports/rp1_teacher_delivery_20261112_v3/评价指标体系表.csv'),
        ('历史综合分不能作为规范阈值', '旧U14按候选组min-max归一化并设ML与科学计算各50%。', '移出主指标表；先明确应用阈值与权重依据再形成综合规则。', 'reports/rp1_teacher_delivery_20261112_v3/指标定义与状态.csv'),
        ('提取与评分接口混合', 'SelfID.detect接收payload；返回bits由候选数据投票得到，payload用于评分和声明校验。', '拆开提取与评价接口；检查数据流，不因函数签名直接判定泄漏。', 'scripts/rp1/recovery_adapters_v6.py:128'),
    ])
    changes = []
    moves = {
        'P01': ('移入条件', 'R02输入适用性；按规则判定适用状态。'),
        'C01': ('拆分条件与指标', 'R03登记依赖；C03统计辅助信息大小。'),
        'P02': ('统一为标准BER', '采用逐位不一致比例；擦除位计为误码，分母固定为水印总比特数。'),
        'P03': ('移出主表', '存在性检测接口退出整个benchmark，历史结果归档。'),
        'P05': ('统一为标准BER', '逐攻击条件报告单次BER，擦除位计为误码；执行异常单列。'),
        'P06': ('移出主表', '存在性检测接口退出整个benchmark，历史结果归档。'),
        'P04': ('删除', '按用户要求从当前评价体系删除消息声明误接受率，不再列为待开展指标。'),
        'P07': ('移出主表', '篡改检出属于完整性核验任务。'),
        'P08': ('移出主表', '来源接受率退出主表；登记型消息可用BER单列。'),
        'P09': ('移入过程记录', 'R14保存计划、执行、误码数与BER；执行异常单列，不填零。'),
        'C02': ('拆分为补充指标', '嵌入与提取耗时分别随单次BER试验记录，不增加计时重复。'),
        'U07': ('明确公式', '全评分元素输出RMSE；历史逐窗均值单列。'),
        'U08': ('明确分母', '离散输出改变率；事件个数与持续时间单列。'),
        'U10': ('统一定义', '采用Spearman相关；1−相关可换算，不重复计分。'),
        'U11': ('拆分为补充指标', '重训练后的分类与回归性能分别定义。'),
        'U12': ('拆分为补充指标', '外部聚类ARI与前后聚类一致性ARI分列。'),
        'U13': ('拆分为补充指标', '异常检测AP下降与FPR增加分列。'),
        'U14': ('移出主指标表', '历史综合分归档；R16规定分项比较和后续综合条件。'),
    }
    for r in old:
        action, explanation = moves.get(r['指标编号'], ('保留并明确口径', '固定对照、评分范围、方向及聚合方式。'))
        changes.append({'原编号':r['指标编号'], '原条目':r['评价指标'], '本版处理':action, '具体调整':explanation, 'PPT对应':r['PPT对应位置']})
    notes = records(['项目', '说明'], [
        ('评价对象', '指定消息恢复型数值数据水印；主比较为嵌入式配置，登记型消息另列。当前版本是指标与协议整理，未重跑实验或重算排名。'),
        ('指标与条件', '指标给出可计算量与解释；输入、原始数据依赖、消息长度等放入条件表；异常、未执行与版本号放入过程记录。'),
        ('BER记号', 'BER：提取水印与原始水印在对应位置上不一致的比特数，占水印总比特数的比例。擦除位计为误码，分母固定为原始水印总比特数。'),
        ('统一主比较', '以64信息位、相同输入、一组固定测试消息和密钥、固定攻击与失真预算形成主比较；原始信息访问组与编码资源随结果呈现。'),
        ('算法范围', '本页备查表追踪40项历史接口。当前算法名单以benchmark_registry_v1.json为唯一来源；历史记录不提供当前准入。'),
        ('PPT衔接', '保留研究内容一的数据保护及兼容性、失真、鲁棒性；研究内容二按数据性质保持与下游用途保持整理；模型方法和应用领域分别登记。'),
        ('PPT需同步文字', '第12页“按任务采用BER、检出率和误报率等指标”改为“以无攻击与攻击后BER评价兼容性和鲁棒性，以有效消息容量和最小可恢复数据保留比例补充评价数据保护能力”。第13页分类改为“数据性质保持、下游用途保持”，后者分任务性能变化与任务输出保持；“用途综合得分”改为“分项用途影响比较”。本轮未修改PPT。'),
        ('现有结果', 'v3表格、原始实验、源码与五份材料归档保持原版本。新指标状态逐项标明；历史数据只作为核查证据，不自动成为新规范测试结果。'),
        ('定义来源', 'BER依据Li等HGW论文（2019）§3.3式(3.2)，并用RCW论文（2020）§4.2式(19)交叉核对。CRC与编码按论文逐项登记；除原论文中的设计外，统一不采用。'),
        ('本轮简化', '擦除位直接计为误码，纳入BER，不另设擦除率或失败状态。仅保留原论文中的编码与CRC设计。本轮更新表格与说明，未修改评分代码、重跑实验或重写历史结果。'),
        ('文献核对', 'TabularMark原文采用假设检验判断水印存在：https://arxiv.org/abs/2406.14841。其任务边界与当前功能审计一致。'),
        ('下一步', '本阶段同步表格与研究内容一测试规则。后续先登记数据、配置和预算并核查实现；实验执行须另行安排，本轮不运行。'),
    ])
    ber_refs = records(['条目', '定义或核查结论', '出处'], [
        ('标准定义', '提取水印与原始水印在对应位置上不一致的比特数，占水印总比特数的比例。BER=Σ_i I(w_i≠ŵ_i)/L；对二进制消息，等于逐位异或后求和除以L。', 'Yan Li, Junwei Wang, Shuangkui Ge, Xiangyang Luo, Bo Wang. A reversible database watermarking method with low distortion. Mathematical Biosciences and Engineering, 2019, 16(5):4053–4068. DOI:10.3934/mbe.2019200；§3.3，式(3.2)，期刊p.4064，PDF第12页。'),
        ('交叉核对', '同样使用原始位与提取位逐位异或后求和，再除以水印长度；式(19)未规定擦除位如何计入。', 'Yan Li, Junwei Wang, Hongyong Jia. A Robust and Reversible Watermarking Algorithm for a Relational Database Based on Continuous Columns in Histogram. Mathematics, 2020, 8(11):1994. DOI:10.3390/math8111994；§4.2，式(19)；https://www.mdpi.com/2227-7390/8/11/1994'),
        ('本项目评分层级', 'L取原始消息的信息位数；经原论文规定的聚合与纠错后逐位比较。原生CRC、重复码和纠错冗余不计入L，不额外添加这些设计。', '本项目统一评分层级：最终提取消息对应原始信息位。'),
        ('擦除位计分', '原生解码后仍无法判决的位，以及能定位到原消息位置的缺位，均计为误码。BER=(判错位数＋擦除位数)/L，两类位置不重叠；含擦除位的试验正常汇总，不另定义为失败。', '本项目统一计分规则；scripts/rp1/no_attack_recovery_v1.py已按bits≠expected将负值未知位计为误码。'),
        ('异常处理', '崩溃、超时或无法对齐记为执行异常，单独记录。BER汇总同时报告评分次数与执行异常次数；异常不填0。已对齐的擦除位直接计为误码。', '项目协议；每条件只执行一次，异常与未执行分别记录，不生成虚构BER。'),
        ('dbMark核查', 'PDF第6页B.3(c)—(d)以检出的嵌入标记数量及攻击后保留比例评价检测可靠性。该段未给出归一化汉明距离BER公式或擦除计错规则。', 'baselines_paper/benchmark/The dbMark.pdf；Kyriakopoulos, Tzouramanis, Manolopoulos，RCIS 2017。'),
        ('指纹评测论文核查', '§3.2、§4.1讨论误识别、漏检与攻击成功概率；PDF第11—13页给出相应分析。未将这些事件概率定义为消息BER。', 'baselines_paper/benchmark/An Evaluation on Robustness and Utility of Fingerprinting Schemes.pdf；Šarčević and Mayer，CD-MAKE 2019，DOI:10.1007/978-3-030-29726-8_14。'),
        ('2022比较论文核查', '§III.C及§IV.C以不同攻击强度下的检测率比较鲁棒性；该部分未给出可直接引用的BER异或公式或擦除规则。', 'baselines_paper/benchmark/【2022】Comparative Analysis of Relational Database.pdf；Rani and Halder，IEEE Access 2022，DOI:10.1109/ACCESS.2022.3157866。'),
    ])
    coding = records(['方法或机制', '论文依据', '当前实现', '本版处理'], [
        ('CRC', 'CRC用于检错；标准BER已直接比较真实消息与提取消息，不要求另加CRC。', 'QIM的64位消息后追加CRC16，再重复3次，总共240编码位；src/watermark/payload.py:28—38。', '仅保留原论文中的CRC设计。QIM当前项目额外添加的CRC16＋Rep3配置不纳入本版benchmark；历史结果归档。'),
        ('QIM', 'Chen与Wornell原文PDF第6页§V、式(21)附近同时给出有纠错编码和无编码情形，没有规定统一CRC16＋重复3次。', '旧标量QIM曾使用64位＋CRC16＋重复3次；当前QIM-grouped64-v2直接嵌入64个信息位并保留分组汇聚。', '主基线采用无额外编码的QIM；当前CRC16＋Rep3配置退出本版benchmark，历史结果保留。分组v2已完成核验；本轮只同步规范，不重跑。'),
        ('Zhou2007-BCH-core-adapted', 'An additive-attack-proof watermarking mechanism…，PDF第1—2页、§2：明确采用BCH(7,4)，插入前编码，提取后纠错。', '64信息位按每4位编码为7位，共112编码位；码多项式、序列化及歧义处理属于具体实现约定。', '保留论文原生BCH；最终BER分母是64信息位。去除BCH需作为消融配置命名。'),
        ('ECGMetadata', 'Embedding and Retrieving Private Metadata in Electrocardiograms，PDF第5页采用Hamming(7,4)，第8页使用Hamming解码器恢复数据。', '当前ECG稳健层包含Hamming编码与解码；见literature_adapters_v8.py:228—294。', '保留原生Hamming；记录信息位与编码位数量，评价解码后消息。'),
        ('Shehab', 'Watermarking Relational Databases Using Optimization Based Techniques，PDF第20—23页、§7：重复编码、投票；图14明确平票输出×。', '多个分区重复承载消息；票数相等输出None，再映射为−1；分区不足时跳过。', '保留原论文的重复和投票。×表示无法判决；最终仍为×的位计为误码，纳入BER。'),
        ('HGW', 'A reversible database watermarking method with low distortion，PDF第7—8页：按组收集0/1并多数投票，恢复最终消息位。', '当前实现通过分组与多数判决恢复位；未知结果可映射为−1。', '保留原生投票；最终提取结果与原始消息逐位比较，未知位计为误码，纳入BER。'),
    ])
    supporting = [('评价指标体系表_含核查记录',core),('BER定义与文献',ber_refs),('论文编码核查',coding),('准入与比较条件',rules),('算法范围核查',scope),('待统一问题',issues),('原表调整对照',changes),('阅读说明',notes)]
    archive = OUT / '备查材料'
    archive.mkdir(exist_ok=True)
    for name, rr in supporting:
        with (archive / (name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
        previous = OUT / (name+'.csv')
        if previous.exists():
            previous.unlink()
    tables = [('评价指标体系表',[{k:v for k,v in r.items() if k!='证据状态'} for r in core]),('补充指标',extra)]
    assert len(scope)==40 and len(changes)==26 and len(core)==15
    assert set(r['本版处理'] for r in scope) <= {'已准入指定任务','待核验，不执行','排除出benchmark','待登记，不执行'}
    assert all(all(v not in ('',None) for v in row.values()) for _, rr in tables for row in rr)
    for name,rr in tables:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
    make_workbook(tables)
    make_html(tables)
    make_test_rules()
    task_summary = '本轮未修改任务表'
    if sync_task_table:
        from build_task_registry_v4 import build as build_tasks
        task_summary = build_tasks(OUT, tables, make_workbook, SOURCES)
    SOURCES['configs/rp1/benchmark_registry_v1.json'] = hashlib.sha256((ROOT/'configs/rp1/benchmark_registry_v1.json').read_bytes()).hexdigest()
    SOURCES[str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for p in ['scripts/rp1/minimum_budget_v1.py','scripts/rp1/no_attack_recovery_v1.py','scripts/rp1/recovery_adapters_v6.py','src/watermark/benchmark/zero_numeric_v2.py','src/watermark/benchmark/zero_rsd_v1.py']:
        SOURCES[p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    for p in list((ROOT/'baselines_paper/benchmark').glob('*.pdf'))+[ROOT/'baselines_paper/HGW2019 - numerical database watermarking.pdf']:
        SOURCES[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in ['baselines_paper/Quantization Index Modulation - A Class of Provably Good Methods for Digital Watermarking and Information Embedding.pdf','baselines_paper/An additive-attack-proof watermarking mechanism for databases’ copyrights protection using image.pdf','baselines_paper/Embedding and Retrieving Private Metadata in Electrocardiograms.pdf','baselines_paper/Watermarking Relational Databases Using Optimization Based Techniques.pdf','src/watermark/payload.py','src/watermark/benchmark/image_payload_v4.py','src/watermark/benchmark/literature_adapters_v8.py']:
        SOURCES[p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    for p in [Path('local-inputs/input-1.pptx'), Path('local-inputs/input-2.txt')]:
        SOURCES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'source_manifest.json').write_text(json.dumps({'version':'v4.4','scope':'指标与协议定义；未重跑实验','sources':SOURCES},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(OUT),'sheets':{n:len(rr) for n,rr in tables},'tasks':task_summary,'scope_counts':dict(Counter(r['本版处理'] for r in scope))},ensure_ascii=False))


def make_test_rules():
    source = ROOT / 'configs/rp1/metric_test_rules_v4_1.json'
    raw = source.read_bytes()
    SOURCES[str(source.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
    protocol = json.loads(raw)
    assert protocol['defaults']['runs_per_condition'] == 1
    rr = protocol['rules']
    assert len({r['编号'] for r in rr}) == len(rr)
    (OUT / '研究内容一测试规则.json').write_bytes(raw)
    with (OUT / '研究内容一测试规则.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, list(rr[0]))
        writer.writeheader()
        writer.writerows(rr)
    esc = html.escape
    sections = ''.join(
        f'<section id="{esc(r["编号"])}"><h2>{esc(r["编号"])}　{esc(r["主题"])}</h2>'
        f'<p>{esc(r["执行规则"])}</p><p class="result">{esc(r["记录与判定"])}</p></section>'
        for r in rr)
    required = ''.join(f'<li>{esc(item)}</li>' for item in protocol['pre_execution_required_fields'])
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>研究内容一测试规则 v4.1</title>
<style>@font-face{font-family:LocalCN;src:url(ui_font.ttf)}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#213746;font:16px/1.8 LocalCN,"Microsoft YaHei",sans-serif}main{max-width:1040px;margin:auto;padding:28px 24px}h1{font-size:28px}h2{font-size:20px;margin:0 0 10px}section{background:white;padding:20px 24px;margin:20px 0;border:1px solid #dce5e9;border-radius:6px;overflow-wrap:anywhere}p{margin:8px 0}a{color:#206284}.intro,.result{color:#425b6b}.notice{background:#e9f0f4;padding:16px}nav{display:flex;flex-wrap:wrap;gap:16px}@media print{body{background:white}main{max-width:none}nav{display:none}section{break-inside:avoid}}</style>
<main><h1>研究内容一测试规则</h1><nav><a href="评价指标体系表_BER统一版.html">返回评价指标体系表</a><a href="研究内容一测试规则.csv">下载规则CSV</a><a href="研究内容一测试规则.json">下载规则JSON</a></nav>
<p class="intro">2026年11月14日 · v4.1.1 · 与评价指标体系表同步</p>
<div class="notice"><p>本轮只同步规范，不重跑实验。此前获准的K1批次已完成，仍按原协议保留。每个实验条件只执行一次。</p><p>ORIGIN</p><p>失真预算B和字段界限须在测试计划中填写。未登记数值预算的计划不能输出准入或有效容量结论。</p></div>
SECTIONS<section id="registration"><h2>执行前须登记的条件</h2><p>以下内容是每批测试的输入参数；规则文档不代表这些参数或实现已经核验完成。</p><ul>REQUIRED</ul></section></main></html>'''
    page = page.replace('ORIGIN', esc(protocol['settings_origin'])).replace('SECTIONS', sections).replace('REQUIRED', required)
    from k1_execution_notice import add_execution_notice
    (OUT / '研究内容一测试规则.html').write_text(add_execution_notice(page), encoding='utf-8')


def make_workbook(tables, filename='评价指标体系表_BER统一版.xlsx', verification='verification.json'):
    spec=importlib.util.spec_from_file_location('meeting_lib',ROOT/'scripts/rp1/build_meeting_tables_v1.py')
    lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    def sheet(rr):
        keys=list(rr[0]);end=f'{lib.col(len(keys))}{len(rr)+1}'
        widths={k:38 for k in keys}
        widths.update({'编号':10,'原编号':10,'研究归属与维度':25,'评价指标':27,'计算方式':51,'单位与方向':23,'评价用途':38,'证据状态':48,'条目性质':18,'统一规则':63,'判定或输出':49,'本版处理':28,'已有信息位数':19,'判定依据':66,'来源':65,'说明':110})
        def text_width(s):return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
        lines=[]
        for i,r in enumerate([dict(zip(keys,keys))]+rr,1):
            count=max(sum(max(1,math.ceil(text_width(t)/(widths[k]-3))) for t in str(r[k]).split('\n')) for k in keys)
            height=max(34,min(409, count*18+14))
            cells=''.join(lib.cell(r[k],f'{lib.col(j)}{i}',1 if i==1 else (2 if i%2==0 else 0),numeric=False) for j,k in enumerate(keys,1))
            lines.append(f'<row r="{i}" ht="{height}" customHeight="1">{cells}</row>')
        cols=''.join(f'<col min="{j}" max="{j}" width="{widths[k]}" customWidth="1"/>' for j,k in enumerate(keys,1))
        return ('<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
          f'<sheetPr><pageSetUpPr fitToPage="1"/></sheetPr><dimension ref="A1:{end}"/><sheetViews><sheetView workbookViewId="0" showGridLines="0" zoomScale="85"><pane xSplit="1" ySplit="1" topLeftCell="B2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><cols>{cols}'
          f'<col min="{len(keys)+1}" max="16384" width="0" hidden="1" customWidth="1"/></cols><sheetData>'+''.join(lines)+f'</sheetData><autoFilter ref="A1:{end}"/><pageMargins left="0.3" right="0.3" top="0.5" bottom="0.5" header="0.2" footer="0.2"/><pageSetup orientation="landscape" paperSize="8" fitToWidth="1" fitToHeight="0"/></worksheet>')
    lib.sheet=sheet
    path=lib.workbook(tables)
    with zipfile.ZipFile(path) as z: data={n:z.read(n) for n in z.namelist()}
    areas=''.join(f'<definedName name="_xlnm.Print_Area" localSheetId="{i}">{html.escape(chr(39)+name+chr(39))}!$A$1:${lib.col(len(rr[0]))}${len(rr)+1}</definedName>' for i,(name,rr) in enumerate(tables))
    data['xl/workbook.xml']=data['xl/workbook.xml'].decode().replace('</sheets>','</sheets><definedNames>'+areas+'</definedNames>').encode()
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in data.items(): ET.fromstring(b);z.writestr(n,b)
    path.rename(OUT/filename)
    (OUT/verification).write_text(json.dumps({'status':'passed','checks':lib.CHECKS,'scope':'工作簿XML、行数、单元格逐项回读、无公式；定义表未重算实验'},ensure_ascii=False,indent=2),encoding='utf-8')


def make_html(tables):
    font=OLD/'ui_font.ttf'
    if font.exists():shutil.copy2(font,OUT/'ui_font.ttf')
    payload=json.dumps(dict(tables),ensure_ascii=False).replace('<','\\u003c')
    text='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>评价指标体系表 BER统一版</title>
<style>@font-face{font-family:LocalCN;src:url(ui_font.ttf)}*{box-sizing:border-box}body{margin:0;color:#213746;background:#f4f6f8;font:15px/1.65 LocalCN,"Microsoft YaHei",sans-serif}header{padding:24px 30px;background:#203d50;color:white}h1{font-size:27px;margin:0 0 9px}header p{margin:5px 0}a{color:#206284}header a{color:#c9eaff}main{padding:20px 26px}nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}button,input{font:inherit;border:1px solid #b7c9d4;border-radius:5px;padding:7px 13px;background:white;color:#203d50}button{cursor:pointer}button.active{background:#203d50;color:white}.bar{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:12px}input{width:360px;max-width:85vw}.scroll{overflow:auto;max-height:72vh;background:white;border:1px solid #cbd7de}table{border-collapse:separate;border-spacing:0;table-layout:fixed;width:100%;min-width:1160px}th,td{padding:12px 14px;border-bottom:1px solid #dce5e9;vertical-align:top;text-align:left;overflow-wrap:anywhere;white-space:pre-line}th{position:sticky;top:0;background:#e2edf3;z-index:1}td{font-size:14px}tr:nth-child(even){background:#f7fafb}summary{cursor:pointer;color:#206284}details{margin-top:8px}dt{font-weight:bold;margin-top:6px}dd{margin:0}footer{margin-top:12px;color:#536c7b}.note{padding:12px 16px;background:#e9f0f4;margin-bottom:16px;max-width:1500px}</style>
<header><h1>评价指标体系表 BER统一版</h1><p>研究内容一：数据保护评价　研究内容二：数据用途评价</p><p>15项主指标 · 9项补充指标 · 2026年11月13日 v4.4 · 指标与任务同步版 · <a href="评价指标体系表_BER统一版.xlsx">下载Excel</a> · <a href="研究内容一测试规则.html">研究内容一测试规则</a> · <a href="数据集与任务表.html">数据集与任务表</a> · <a href="研究内容二评价规则.html">研究内容二评价规则</a> · <a href="任务准入审查.html">任务准入审查</a></p></header>
<main><div class="note">统一采用标准BER：提取水印与原始水印在对应位置上不一致的比特数，占水印总比特数的比例。仅保留原论文中的编码与CRC设计，不额外添加；擦除位直接计为误码，纳入BER。本轮仅更新表格与说明，未重跑实验。<details><summary>统一计算约定</summary><p>Xraw为原始数据，Xw为水印嵌入并保存重读后的数据；用途指标比较攻击前的Xw与Xraw。i为样本或评分位置，j为字段，s_j为冻结的原始参考数据标准差（ddof=0），n_j为该字段评分样本数。参考数据、固定评分掩码与常量字段处理见测试规则T03；字段等权汇总。</p><p>BER的L为原始消息信息位数；经原论文规定的解码与聚合后评分，原生CRC和纠错冗余不计入L。崩溃、超时及无法对齐的输出单列为执行异常。</p><p>无攻击BER与攻击后BER分开报告；不同攻击类型、强度和失真预算分别比较。消息长度与输入范围保持一致。同一实验条件只执行一次，记录固定消息、密钥、攻击种子与数据版本。容量和保留比例按预先登记的长度与截取档位测试，不增加随机重复。</p><p>研究内容二分为数据性质保持和下游用途保持。下游用途按评价参照分任务性能变化与任务输出保持；二者可用于同一任务。模型方法和应用领域分别记录。点击U类或S01指标编号查看关联任务，Excel中的对应关系见配套数据集与任务表。</p></details></div><nav id="tabs"></nav><div class="bar"><input id="search" placeholder="搜索指标、方法或条件" aria-label="搜索表格"><span id="count"></span><a id="csv">下载本页CSV</a></div><div class="scroll"><table><colgroup id="cols"></colgroup><thead id="head"></thead><tbody id="body"></tbody></table></div><footer>主表15项，补充表9项。文献核查、算法范围及版本对照已移至备查材料；本页集中呈现指标定义。</footer></main>
<script>const tables=PAYLOAD;let current=Object.keys(tables)[0];const $=id=>document.getElementById(id);function node(tag,text){const n=document.createElement(tag);n.textContent=text;return n}function render(){let rows=tables[current],allkeys=Object.keys(rows[0]),keys=allkeys.filter(k=>k!=='证据状态'&&k!=='来源'&&k!=='提取访问条件');$('head').replaceChildren();$('cols').replaceChildren();let widths=keys.map(k=>k==='编号'||k==='原编号'?65:k==='计算方式'||k==='统一规则'||k==='判定依据'||k==='说明'?360:k==='单位与方向'?150:220);let sum=widths.reduce((a,b)=>a+b,0);keys.forEach((k,i)=>{let c=document.createElement('col');c.style.width=(100*widths[i]/sum)+'%';$('cols').append(c)});let hr=document.createElement('tr');keys.forEach(k=>hr.append(node('th',k)));$('head').append(hr);$('body').replaceChildren();let q=$('search').value.toLowerCase(),shown=rows.filter(r=>/^(p\\d+|s\\d+|u\\d+[ab]?|c\\d+[ab]?)$/.test(q)?r['编号'].toLowerCase()===q:Object.values(r).join(' ').toLowerCase().includes(q));for(let r of shown){let tr=document.createElement('tr');keys.forEach((k,i)=>{let td=node('td',r[k]);if(k==='编号'&&/^(U|S01)/.test(r[k])){let a=node('a',r[k]);a.href='数据集与任务表.html?metric='+encodeURIComponent(r[k]);td.replaceChildren(a)}tr.append(td)});$('body').append(tr)}$('count').textContent=shown.length+' / '+rows.length+' 条';$('csv').href=current+'.csv';for(let b of $('tabs').children)b.classList.toggle('active',b.textContent===current)}Object.keys(tables).forEach(name=>{let b=node('button',name);b.onclick=()=>{current=name;$('search').value='';render()};$('tabs').append(b)});$('search').oninput=render;const initial=new URLSearchParams(location.search).get('metric');if(initial){const found=Object.keys(tables).find(n=>tables[n].some(r=>r['编号']===initial));if(found)current=found;$('search').value=initial}render();</script></html>'''.replace('PAYLOAD',payload)
    from k1_execution_notice import add_execution_notice
    (OUT/'评价指标体系表_BER统一版.html').write_text(add_execution_notice(text),encoding='utf-8')


if __name__ == '__main__':
    build()
