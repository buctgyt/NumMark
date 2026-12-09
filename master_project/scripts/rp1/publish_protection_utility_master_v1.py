"""Publish readable evidence tables and scoped experiment gaps; no new experiments."""
from pathlib import Path
import csv,json,hashlib,html,zipfile,math,statistics,re
from collections import defaultdict,Counter
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_protection_utility_master_v1'
def read(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def num(v):return float(v) if v not in ('',None) else None
def fmt(v):return f'{float(v):.6g}' if v not in ('',None) else '—'
def percent(v):return f'{100*float(v):.4f}' if v not in ('',None) else '未测'
R=read('results_master.csv');S=json.loads((OUT/'summary.json').read_text());P=read('product_links.csv')
def row(d,m,origin='当前选定',val=None):
    a=[r for r in R if r['dataset']==d and r['method']==m and r['origin']==origin and (val is None or float(r['parameter_value'])==val)]
    assert len(a)==1,(d,m,origin,val,len(a));return a[0]
def science(r,metric):return next(x['mean'] for x in json.loads(r['science_summary']) if x['metric']==metric)
def table(rows,fields):
    return '| '+' | '.join(fields)+' |\n|'+'|'.join('---' for _ in fields)+'|\n'+''.join('| '+' | '.join(str(r[k]).replace('|','/').replace('\n',' ') for k in fields)+' |\n' for r in rows)

# Coverage is a registry count, not an effectiveness rate.
coverage=[]
for d in sorted({r['dataset'] for r in R}):
    a=[r for r in R if r['dataset']==d];c=[r for r in a if r['origin']=='当前选定']
    coverage.append(dict(数据集=d+' '+a[0]['dataset_name'],登记方法数=len({r['method'] for r in a}),当前消息配置=len(c),机器学习总影响=sum(r['ML_status']=='已有总影响评分' for r in c),科学总影响=sum(r['science_status']=='已有总影响评分' for r in c),同配置攻击=sum(int(r['attack_observations'])>0 for r in a),参数与专项等全部行=len(a)))
write('dataset_coverage.csv',coverage)

# Specific claims, each tied to actual row identifiers.
claims=[];evidence=[]
def claim(cid,text,rows,limit):
    claims.append(dict(结论编号=cid,可写结论=text,适用边界=limit,配置编号=';'.join(r['config_id'] for r in rows)))
    for r in rows:
        evidence.append(dict(结论编号=cid,配置编号=r['config_id'],数据集=r['dataset_name'],方法=r['method'],参数=r['parameter_summary'],参数值=r['parameter_value'],输入形状=r['input_shape'],消息位数=r['message_bits'],无攻击BER最大值=r['clean_BER_max'],总NRMSE=r['total_NRMSE_input'],ML变化均值=r['ML_change_mean'],ML变化最小值=r['ML_change_min'],ML变化最大值=r['ML_change_max'],科学指标=r['science_summary'],删除50_BER=r['delete50_BER_mean'],更新50_BER=r['update50_BER_mean'],置零50_BER=r['zero50_BER_mean'],证据=r['sources']))
f=[row('D24',m) for m in ['HGW','QIM','SCPW','GAHSW']]
assert len({r['input_sha256'] for r in f})==1 and all(r['message_bits']=='64' for r in f)
claim('C01','Forest同一512×10输入、64位消息下，HGW总NRMSE最低于本例其余三配置，但50%更新BER最高；GAHSW总NRMSE较大，更新BER较低。可按实际保护要求选择，不存在本例所有指标同时领先的方法。',f,'只比较这四个已测配置；修改字段、辅助信息和预算不同；F1是完整验证集评分，不是512条局部评分。')
sh=[row('D24','Shehab')]+[row('D24','Shehab','既有Shehab五点扩展',v) for v in [.3125,.375,.4375]]+[row('D24','Shehab','既有参数上界',.5)]
assert len({r['input_sha256'] for r in sh})==1 and all(float(r['clean_BER_max'])==0 for r in sh)
claim('C02','Forest8192×10、64位下，Shehab参数从0.25升至0.50，50%删除平均BER由10.2604%降至3.1771%，但总NRMSE由0.074013升至0.138696，F1下降由0.021843增至0.595577个百分点；50%置零BER反而由72.2396%升至86.9792%。',sh,'五点、3组凭据；每类每强度90个攻击位置/凭据组合，非90个独立数据集；只能描述已测参数区间。')
q=[row('D04','QIM'),row('D04','QIM','既有参数上界',10)]
claim('C03','OISST的QIM强度1与10都在三份成品中完整恢复64位消息；强度1的总NRMSE、MHW成员变化和DHW变化均较小，可作为只要求无攻击恢复且重视这些科学输出时的较低影响配置。',q,'相同932×464×1输入；该组尚无同成品攻击结果，因此不能据此选择抗攻击最优强度。')
rna=[row('D21',m) for m in ['Li2005-adapted','Zhang2011-numeric-adapted','Sion']]
assert len({r['input_sha256'] for r in rna})==1
claim('C04','RNA的三配置均恢复64位消息且固定模型F1保持；在本例候选中，Li2005总NRMSE较小且Top20集合保持，可优先用于同时关注这两项用途的后续验证。',rna,'801×512嵌入输入，实际任务评分120条；仅512个已选字段；尚无该输入下的攻击验证，不推断总体生物学可用性。')
shu=[row('D12',m) for m in ['QIM','Ontology-guided']]
assert len({r['input_sha256'] for r in shu})==1
claim('C05','Shuttle同一2048×8输入、64位配置中，QIM强度1保持ExtraTrees宏F1；Ontology-guided配置仍能恢复消息，但宏F1平均下降6.40335个百分点。这个用途代价应进入配置选择。',shu,'ExtraTrees基线F1约0.940873；完整验证集14500条，少数类仅4/2条；不同方法预算不等；未重训练、未按新模型重新优化水印。')
zero=[r for r in R if r['dataset']=='D24' and r['function']=='零水印']
claim('C06','Forest零水印既有诊断中，六项实现均有原数据核验记录；单单元改动在Camara/KhanHusain中被拒绝，而BC/CuiXu/DCT的现有诊断仍接受。零扰动不能代替核验功能评价。',zero,'单单元诊断不是系统弱攻击曲线；对来源核验与脆弱完整性目标分别解释，不按同一“接受越多越好”排序；Zhao未记录相同单元测试。')
write('paper_ready_conclusions.csv',claims);write('claim_evidence.csv',evidence)

# Hash actual products referenced by paper claims, without executing any algorithm.
chosen={r['config_id'] for rr in [f,sh,q,rna,shu] for r in rr};checks=[]
for p in P:
    if p['config_id'] not in chosen or not p['artifact_sha256']:continue
    h=hashlib.sha256((ROOT/p['saved_product']).read_bytes()).hexdigest()
    checks.append(dict(config_id=p['config_id'],product=p['saved_product'],passed=h==p['artifact_sha256']))
assert checks and all(x['passed'] for x in checks)
(OUT/'claim_product_verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')

# Planned experiments only. Lack of a metric does not automatically mandate an experiment.
experiments=[]
def exp(code,priority,r,missing,reason,operation,stop,necessity):
    experiments.append(dict(任务编号=code,优先级=priority,配置编号=r['config_id'],数据集=r['dataset_name'],方法=r['method'],参数=r['parameter_summary'] or r['parameter_value'],参数JSON=r['parameters_json'],输入形状=r['input_shape'],缺什么=missing,为什么影响结论=reason,具体补做=operation,完成条件=stop,必要性=necessity,已有证据=r['sources']))
for r in zero:
    exp('E01','第一批：零水印弱攻击',r,'相同冻结证书下的分强度删除/修改曲线','现有原数据、不同内容与单元改动诊断不足以支持弱攻击下的来源或完整性结论。',
        '复用3份原证书；记录删除比例1/5/10%；记录修改比例1/5/10%，每条被选记录随机选一个可改数值字段，扰动±0.01个该字段训练标准差，整数列至少1个原单位并遵守合法范围；记录实际改动比例。每条件10个位置随机种子；来源型看保持检出，脆弱型看检出篡改；不得重新注册攻击数据。',
        '18个攻击条件×10位置=180次核验/方法，另复用3次原数据基线；失败及无法核验单列，保留错误凭据/不同内容对照。',
        '若论文保留零水印弱攻击评价，则需补；只写现有注册核验边界时可不做。')
for d,ms in [('D04',['QIM','HGW','NSHGW']),('D14',['QIM','HGW','SCPW'])]:
    for m in ms:
        r=row(d,m)
        exp('E02','第二批：科学数据保护与用途联结',r,'当前科学/时序成品的攻击结果','现有同配置鲁棒性主表集中Forest，不能把其结果直接接到OISST/HAR的用途结果后宣称兼顾保护。',
            '复用3份成品及原提取信息；OISST以原时间记录、HAR以原128采样点窗口为单位，删除或更新10/30%的记录；更新扰动±0.01个训练标准差并遵守原字段约束；每条件10个位置种子。保留时间/ID信息。遇位置映射不支持须记无法核验，不填补删除数据。',
            '每配置3凭据×2攻击×2强度×10位置=120次；汇总BER分布、异常数；不需为攻击重新嵌入。',
            '若要推荐这些科学/时序用途配置在删除或修改后仍有效，则需补；只报告无攻击用途时不必。')
write('required_experiments.csv',experiments)

analysis=[]
def action(code,scope,what,why):analysis.append(dict(任务编号=code,具体范围=scope,需要做什么=what,是否新增实验=why))
action('A01','D04/QIM，strength=2和5；配置D04-QIM-c45540df47、D04-QIM-84132af612','已有各3份成品且BER=0；先按成品哈希检索旧用途缓存，只对缺失成品补算原始→最终MHW成员和DHW指标，与强度1/10形成四点曲线。','优先复用；必要时仅6份成品的科学评分，不重新嵌入，不重新训练。')
action('A02','当前110个存在性接口组合；先从Forest的AK、TabularMark、B2Mark、PKF、MomentCorr核对','已有正例/未水印/错误密钥原始分数，先按输入、冻结参数和阈值建立检测记录表；共同比较所缺的负例家族或成品才补检测。','当前不能断言必须重嵌入；共同AUC未完成不等于没有原始数据。只比较同一任务条件；不合并不同输入成一个公平排名。')
action('A03','Gas22个当前消息配置及其旧/替代模型','维持ML排除，保留科学评价；不要为了凑22个ML数据集重训。若以后恢复Gas ML，先仅在原始训练/开发数据上验证新模型，再固定用于水印成品。','本轮方案不要求新增；排除已满足当前范围。')
action('A04','既有参数上界/搜索中的成功点，详见主表G-TASK-SCORE、G-SCI-SCORE、G-STATS-SUMMARY','只为决定展示的参数曲线补缺失评分；失败点作为边界，无须机械地给全部失败配置补任务评分。','不是所有空格都要补实验。已保存的统计优先汇总；没有成品评分时才推理/计算。')
action('A05','主表G-ATTACK，特别是Forest7200个未执行计划点','未执行原因是删除/组合攻击的接收映射不支持；先保留为方法/实现适用边界，不能填BER=0，也不通过补零或使用未经允许的原坐标把它改成通过。','不要求单为填满表格修改算法或重跑全部攻击。')
action('A06','Forest当前28个参数配置已有攻击记录、Shehab五点、Shuttle22配置ExtraTrees','直接使用已匹配结果；不重复实验，不重新做综合排名。','无需新增。')
write('reanalysis_not_new_experiments.csv',analysis)

# Separate existing batches with different inputs/conditions; never paste their BER into current rows.
other=[]
for path,why in [
('reports/rp1_scenario_comparison_v1/scenario_main.csv','双输入场景；已有用途部分是表示对照增量，输入/模型不同，不能贴到当前总影响行。'),
('reports/rp1_scenario_comparison_v1/scenario_attacks.csv','已有独立Forest攻击；保留独立场景，不增加当前同配置攻击次数。'),
('reports/rp1_scenario_comparison_v1/record_operation_diagnostics.csv','已有重排/ID诊断；接收条件测试，不把它当成当前数值攻击。'),
('reports/rp1_fair_validation_v1/scenario_conditions.csv','开发选参后的独立输入验证，部分配置无攻击已失败；不能以当前成功配置覆盖这些失败。')]:
    p=ROOT/path
    a=list(csv.DictReader(p.open(encoding='utf-8-sig')))
    other.append(dict(来源=path,行数=len(a),处理=why,SHA256=hashlib.sha256(p.read_bytes()).hexdigest()))
write('separate_historical_batches.csv',other)

# Readable conclusions document, numbers are generated from the merged table.
ft=[dict(方法=r['method'],输入总NRMSE=fmt(r['total_NRMSE_input']),F1下降百分点=fmt(r['ML_change_mean']),更新50百分比BER=percent(r['update50_BER_mean']),置零50百分比BER=percent(r['zero50_BER_mean'])) for r in f]
sht=[dict(参数=r['parameter_value'],输入总NRMSE=fmt(r['total_NRMSE_input']),F1下降百分点=fmt(r['ML_change_mean']),删除50百分比BER=percent(r['delete50_BER_mean']),更新50百分比BER=percent(r['update50_BER_mean']),置零50百分比BER=percent(r['zero50_BER_mean'])) for r in sh]
qt=[dict(强度=r['parameter_value'],无攻击BER=r['clean_BER_max'],输入总NRMSE=fmt(r['total_NRMSE_input']),MHW成员变化百分比=fmt(100*science(r,'MHW成员改变比例')),DHW变化RMSE=fmt(science(r,'DHW变化RMSE'))) for r in q]
rt=[dict(方法=r['method'],输入总NRMSE=fmt(r['total_NRMSE_input']),F1下降百分点=fmt(r['ML_change_mean']),Top20集合损失百分比=fmt(100*(1-science(r,'Top20平均重合率')))) for r in rna]
sut=[dict(方法=r['method'],输入总NRMSE=fmt(r['total_NRMSE_input']),原始宏F1=fmt(r['ML_baseline_mean']),水印宏F1均值=fmt(r['ML_final_mean']),F1下降百分点=fmt(r['ML_change_mean']),下降范围=f"{fmt(r['ML_change_min'])}～{fmt(r['ML_change_max'])}") for r in shu]
ctext='''# 可写进论文的具体结果（现有证据版）

日期：2026-11-08。以下均来自[保护—用途合并总表](../reports/rp1_protection_utility_master_v1/完整结果总表.csv)，精确配置编号、完整参数与来源见[结论证据表](../reports/rp1_protection_utility_master_v1/claim_evidence.csv)。未新增实验、未计算综合排名。

共同边界：数值与用途均比较原始数据和最终成品，包含必要适配造成的变化；每项仅是已测实现与配置的描述性结果。BER=0指消息恢复，不证明身份误报合格。三组凭据不是三个独立数据集；负的任务损失只是本次分数改善，不据此宣称水印提升学习能力。没有实际用途容差时，不直接贴“可用/不可用”标签。

## C01：Forest中，不同保护要求对应不同候选

四配置输入哈希相同，512×10、64位，均三份无攻击BER=0。数值NRMSE在512条嵌入输入上算，F1在87151条完整验证集上算；因此两列不能解释为同一个局部评分范围。

'''+table(ft,list(ft[0]))+'''
可以写：在该组配置中，HGW对输入的总NRMSE较低且固定模型F1保持，但50%更新后平均BER约50.36%；GAHSW的总NRMSE较大，更新后平均BER约2.93%。因此，用户若主要关注这类更新攻击的恢复，应进一步考虑GAHSW/SCPW等已测配置，而不能只按最小失真选择HGW。

参数：HGW profile=A、support_scalars=512；QIM strength=1；SCPW residual_fraction=0.00075、budget_ticks=2；GAHSW residual_fraction=0.1、budget_ticks=1。完整修改字段/辅助信息见总表。预算并不相同，不能写成等失真条件下GAHSW普遍优于HGW。部分删除/组合攻击接口不支持，未执行，不记为恢复成功。

## C02：Shehab五点结果可以直接说明参数选择的代价

固定Forest8192×10、64位、字段Horizontal_Distance_To_Roadways、256分区、最少分区10条、max_sweeps=64，改变budget_training_sd_fraction。

'''+table(sht,list(sht[0]))+'''
可以写：在已测区间内，提高此参数改善删除和更新攻击下的平均消息恢复，同时增加数值变化和固定模型损失；置零攻击未获得相同收益，BER反而上升。

示例选择：如果用户把“50%删除后的**平均**BER低于5%”作为示例要求，0.375是这五个已测点中首个满足的值，其F1下降约0.439个百分点；这不是每次攻击都低于5%的保证，也不是论文设定的普遍合格门槛。无攻击五点均BER=0。每攻击/强度是3凭据×30位置，端点复用而非重新增加独立样本。

## C03：OISST的QIM已有可用的低强度选择证据

同一932×464×1输入，64位，强度1/10均三份完整恢复。MHW成员变化按完整登记科学评分范围计算，DHW单位为℃·周。

'''+table(qt,list(qt[0]))+'''
可以写：对于只要求无攻击消息完整恢复、同时关注这些海洋热浪输出的场景，强度1比10造成更小的总数值和科学输出变化。尚无该组同成品攻击记录，不能进一步写成强度1在抗攻击条件下也更优。强度2/5的成品和BER已存在，科学用途评分尚未在本批关联，可按需要补评分而不重新嵌入。

## C04：RNA可以给出针对具体用途的候选，而不必研究抽象的“指标替代性”

同一801×512输入、64位，三种配置均三份无攻击BER=0；固定模型在120个验证样本上宏F1均保持约0.992924。

'''+table(rt,list(rt[0]))+'''
可以写：在这三个候选配置中，Li2005同时具有较小总NRMSE并保持所测Top20集合，可作为关注表达集合保持的后续验证候选。Zhang2011也保持分类F1，但Top20出现小幅变化；Sion当前bound_C=1250的总失真和集合变化更大。仅对所选512个特征成立，不等于完整基因排序不变或生物学结论保持；没有同输入攻击结果，不能承诺该选择的抗攻击性。

## C05：使用合格Shuttle模型后，能够量化具体配置的用途代价

旧Ridge已排除；采用现有冻结ExtraTrees。QIM与Ontology-guided均使用相同2048×8输入、64位、三份无攻击BER=0，完整验证集14500条。

'''+table(sut,list(sut[0]))+'''
可以写：在此输入上，QIM strength=1保持ExtraTrees的宏F1；Ontology-guided ratio=1.001、budget_ticks=7等既有参数仍能恢复消息，但宏F1平均下降约6.40个百分点。此差异能用于模型推理场景的候选筛选。模型少数类验证样本仅4条和2条，且两方法失真预算不同；不作普适算法优劣或所有分类器结论。

## C06：零水印已有明确的功能边界结果，但还不是弱攻击曲线

Forest六项零水印实现的三份原数据核验均通过。Camara与KhanHusain的单单元改动诊断为0/3接受；BC、CuiXu与DCT为3/3接受；Zhao没有同一诊断记录。这些结果应结合完整性检测/来源核验目标解释，不按“攻击后接受越多越好”统一排序。零扰动是机制特点，不能用于证明身份核验可靠。

该结论只是既有诊断；若论文要给零水印弱攻击下的选择依据，还需[实验清单E01](RP1_Required_Experiments.md)。

## 目前不要写的结论

- “40种方法均经过统一检测与全部攻击验证”：不成立，存在接口不兼容、检测任务不一致及未执行攻击。
- “某方法整体最优”：本轮没有共同预算的全局比较，也没有综合排名。
- “科学数据上的低用途影响意味着攻击后仍可恢复”：目前多数此类配置只具备无攻击证据。
- “Gas分类用途保持良好”：两个现有模型均已排除；其科学输出结果继续保留。
- “192个失败参数点证明对应方法不适用”：失败发生于特定参数和输入，部分首份失败后停止，不能扩大到整类方法。

Verification Status：ANALYZED。主表重新汇总已保存评分；本文件所引用的消息配置成品另核对实际文件SHA-256，见[逐份核查](../reports/rp1_protection_utility_master_v1/claim_product_verification.json)。没有新增嵌入、攻击或模型推理。
'''
(ROOT/'docs/RP1_Paper_Ready_Conclusions.md').write_text(ctext)

etext='''# 具体实验缺口：补什么，以及不必补什么

日期：2026-11-08。本文件只列计划，**本轮未执行新实验**。完整配置编号、参数JSON与来源见[逐方法实验清单](../reports/rp1_protection_utility_master_v1/required_experiments.csv)。

现有证据已足够写无攻击用途结果、Forest的限定鲁棒性结果、Shehab五点参数结果。不存在“为了写任何论文就必须把所有缺项补齐”的要求。下面两组实验，是要把论文结论扩展到所写目标时需要补的最小代表验证；可以通过收窄结论避免不必要的实验。

## E01：给零水印增加可解释的弱攻击结果

**对象明确：** Forest上的BC2009-int64、Camara2014、CuiXu2020、DCT2018、KhanHusain2013、Zhao2024-RSD六项当前适配；直接使用总表所列冻结登记参数和各3份证书，不改注册输入、不重新注册。

**缺什么：** 目前有原数据/不同内容和部分单元改动诊断，没有成体系的弱攻击曲线。

**具体补做：** 删除1%、5%、10%的记录；另修改1%、5%、10%的记录。修改时每条抽一个可改数值字段，扰动±0.01个训练标准差；整数列按原单位处理、幅度至少1，遵守字段范围，报告实际改动数量。每种条件10组位置，3份证书，六种方法合计1080次攻击后核验；另18次无攻击基线可复用。新攻击的尺度属于计划，不能写成现有已测结果。

**怎样判读：** 来源核验型看正确身份保留与错误身份拒绝；脆弱完整性型看能否发现篡改。保留原有错误凭据/不同内容对照，失败和无法核验分别记录。不要把两类目标合成同一“鲁棒性冠军”。

**什么情况下必须做：** 正文承诺比较零水印弱攻击性能；如果只写已有核验能力与限制，可以不做。

## E02：把科学/时序用途较好的配置与同成品攻击结果接起来

**对象及固定参数：**

| 数据集 | 方法与参数 | 现有成品 |
|---|---|---|
| OISST | QIM strength=1；HGW profile=A/support_scalars=16384；NSHGW quantum=1/budget_ticks=10 | 各3份，932×464×1，64位 |
| HAR | QIM strength=1；HGW profile=A/support_scalars=16384；SCPW residual_fraction=0.0125/budget_ticks=10/amplitude_ticks=5 | 各3份，2947×128×6，64位 |

**缺什么：** 已有用途和无攻击恢复，但当前成品没有可直接匹配的攻击曲线。不能借Forest的攻击结果证明这些科学配置鲁棒。

**具体补做：** 删除或更新10%、30%的原记录。OISST单位是原时间记录；HAR单位是完整128采样点窗口，不把窗口内采样点和记录混为同一攻击强度。更新幅度±0.01训练标准差，遵守字段约束；保留原ID/时间条件。每条件10个位置种子，总计6配置×3凭据×2攻击×2强度×10位置=720次。复用当前成品，无需重新嵌入。

**停止条件：** 每配置都明确给出BER分布/解码失败/无法核验，而不是必须得到好结果。依赖位置映射的接收端如不支持删行，记录为不支持，不用补零或额外原坐标让结果“通过”。

**什么情况下必须做：** 要为这些科学用途推荐兼顾删除/修改攻击的水印配置；如果正文仅报告无攻击用途，可以不做。这里只是代表验证，不足以宣称22数据集全覆盖鲁棒。

## A01—A06：这些不是“必须重做实验”

'''+table(analysis,['任务编号','具体范围','需要做什么','是否新增实验'])+'''

### 最值得先补的现有结果缺项

OISST/QIM强度2和5各有3份成品、BER均为0；强度1和10已有完整总影响科学评分。先查已有同成品缓存，若没有，仅补这6份成品的MHW/DHW评分，便能把现有两端点补成四点科学用途曲线。不要重新嵌入或训练，也不要把其他输入批次的强度2结果直接贴过来。

## 不列为必要新增实验的事项

- Gas再训练：当前已决定剔除不合格ML模型；科学结果保留，不必为追求22/22模型覆盖重新训练。
- 全部失败参数点补用途：无攻击已恢复失败的配置可作为参数边界，没有必要机械补齐。
- 所有方法、所有数据集、所有攻击的全组合：当前结论不需要这一规模。
- 数据转换影响分解、嵌入时间比较、综合排名、系统验证：本轮任务范围不包含。
- Forest已有28组参数配置的55800条攻击观察、Shuttle22个ExtraTrees配置、Shehab五点：证据已存在，无需重复。

注意：55800条包括历史复用结果；Shehab五点端点的4500条与Forest已有记录重叠，本表已去重，只新增关联其余三点的6750条既有记录。这里的“新增关联”不是新执行攻击。
'''
(ROOT/'docs/RP1_Required_Experiments.md').write_text(etext)

mtext=f'''# 保护结果与用途结果合并总表

日期：2026-11-08。**本轮仅整理已保存结果：没有新嵌入、攻击、模型训练/推理，也没有计算综合排名。**

## 三份交付

1. [完整结果总表Excel](../reports/rp1_protection_utility_master_v1/保护与用途结果总表.xlsx)：可筛选，包含总表、数据集覆盖、论文结论、攻击明细、实验清单和仅需整理的任务；另有[中文CSV](../reports/rp1_protection_utility_master_v1/完整结果总表.csv)与[全部技术字段CSV](../reports/rp1_protection_utility_master_v1/results_master.csv)。
2. [可写入论文的六条具体结论](RP1_Paper_Ready_Conclusions.md)：每条都有实际数值、参数、适用范围和配置编号。
3. [具体实验缺口](RP1_Required_Experiments.md)：明确数据集、方法、参数、攻击、数量与何时需要补；区分新实验、补评分和无需补做。

## 总表范围

总表共**{S['total_rows']}行**，覆盖22数据集×40项实现的880个登记组合，并展开已有参数点。每个实测配置一行；输入、参数、导出策略或批次不同不拼接。登记缺项也保留，但明确标为登记行，不能计成成功实验。

| 行的来源 | 数量 | 含义 |
|---|---:|---|
| 当前消息/指纹配置 | 529 | 三份选定成品均BER=0；不是未经筛选的成功率 |
| 既有参数上界 | 120 | 当前参数以外的原成功上界；对应各自成品和用途 |
| 其他既有参数搜索点 | 331 | 含139个三份完整恢复点及192个已测恢复失败点；失败可能首份即停止 |
| Shehab中间三点 | 3 | 加上已包含端点形成五点，不重复端点 |
| 存在性/零水印专项登记 | 242 | 110个当前分数接口组合、132个零水印登记；功能和评价协议另列，含退化记录 |
| 输入/实现不兼容登记 | 109 | 不存在可合并的当前有效配置，不伪造参数或结果 |

“完整”指以上当前登记与关联参数系列，不是把仓库所有历史调试版本混成一套实验。[其他既有批次索引](../reports/rp1_protection_utility_master_v1/separate_historical_batches.csv)保留双输入场景、独立验证和重排诊断；它们的输入/参数/评分对照不同，不能覆盖当前行的缺项。

当前529配置中，**457个有合格模型总影响评分（19数据集），298个有科学总影响评分（12数据集）**。两者重叠，不能相加作配置数。Shuttle采用ExtraTrees，Gas排除ML但保留科学评价。

同配置攻击共28个参数配置、620个类型—强度条件、55800条既有观察，集中于Forest；180次解码异常保留，7200个原计划点未执行，单列而非填BER=0。

## 怎样读表

- 先筛“当前选定”，得到529个当前消息配置；查看某方法参数曲线时，再加入对应上界和搜索点。
- 看“无攻击结果”是否完成该方法功能，再看数值、用途、攻击；不要只按失真或某一个任务分数选方法。
- 主表的数值和用途一律采用**原始数据→最终成品的总影响**，包含必要适配；不单独研究转换影响。
- 输入总NRMSE在嵌入输入上计算；完整验证指标单独保留。NRMSE为各字段误差除以相同训练标准差后求均方根，不是原单位RMSE。
- 均值变化列为各字段绝对均值变化/训练标准差的均值；方差变化列为绝对方差变化/训练方差的均值。两列已从total记录重新汇总，不能再使用旧表仅嵌入增量列。
- BER数值0.05表示5%；F1变化单位是百分点；RMSE相对变化单位是百分数；负任务变化是本次评分改善。科学指标另附单位。
- 三凭据结果取均值并保留范围，不能把重复数说成独立数据集数；同一成品复用不增加独立样本。
- 空白数值必须连同状态列阅读：“未测”“不适用”“模型剔除”“恢复失败”“无成品记录”含义不同，空白绝不代表零。
- “可写限定配置结果”只支持列出的结果；不自动代表可靠身份验证、一般鲁棒性、统计显著性或实际用途可接受。

## 如何避免错配

当前529配置逐一核对选定配置登记、用途记录的成品路径和记录哈希；Shuttle另核对替代模型评分对应同一成品。攻击按输入哈希、载荷、参数与冻结攻击代码的selected/upper成品来源对应；原攻击逐条没有存成品哈希，已在匹配说明中披露这一历史限制。论文代表结论引用的消息成品另核对实际文件SHA-256。

不能把低强度用途与高强度攻击合成一行；不能将Forest攻击填到其他数据集；不能将仅嵌入增量改名为总影响。科学明细、字段统计和所有攻击强度都在以下附表中，不只保留正文所选指标。

## 明细与复算

- [逐成品对应](../reports/rp1_protection_utility_master_v1/product_links.csv)
- [总影响逐字段统计](../reports/rp1_protection_utility_master_v1/statistics_total_by_field.csv)
- [总影响科学指标](../reports/rp1_protection_utility_master_v1/science_total_details.csv)
- [同配置全攻击条件](../reports/rp1_protection_utility_master_v1/attacks_by_configuration.csv)
- [来源SHA-256快照](../reports/rp1_protection_utility_master_v1/source_manifest.json)、[一致性检查](../reports/rp1_protection_utility_master_v1/verification.json)、[结论成品实际哈希核查](../reports/rp1_protection_utility_master_v1/claim_product_verification.json)
- [合并脚本](../scripts/rp1/build_protection_utility_master_v1.py)、[文档与工作簿生成脚本](../scripts/rp1/publish_protection_utility_master_v1.py)

Verification Status：ANALYZED。检查通过说明已有记录之间的对应和算术一致，不表示重新复现了水印算法、攻击或任务实验。结果来源包含历史选择，因此不将当前成功集合解释为独立验证成功率。
'''
(ROOT/'docs/RP1_Protection_Utility_Results_Master.md').write_text(mtext)

# Minimal OOXML workbook using stdlib; avoids modifying the experiment environment.
def col(n):
    s=''
    while n:n,r=divmod(n-1,26);s=chr(65+r)+s
    return s
def cell(v,coord,style):
    if v in ('',None):return f'<c r="{coord}" s="{style}"/>'
    text=str(v)
    if len(text)<40 and re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?',text) and math.isfinite(float(text)):
        return f'<c r="{coord}" s="{style}"><v>{text}</v></c>'
    # CSV content is treated as text; no formulas are emitted.
    return f'<c r="{coord}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{html.escape(text[:32760])}</t></is></c>'
def sheet(rows):
    fields=list(rows[0]);end=f'{col(len(fields))}{len(rows)+1}'
    body=[]
    for i,r in enumerate([dict(zip(fields,fields))]+rows,1):
        body.append(f'<row r="{i}" ht="{32 if i==1 else 48}" customHeight="1">'+''.join(cell(r.get(k,''),f'{col(j)}{i}',1 if i==1 else 0) for j,k in enumerate(fields,1))+'</row>')
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><dimension ref="A1:'+end+'"/><sheetViews><sheetView workbookViewId="0"><pane xSplit="3" ySplit="1" topLeftCell="D2" activePane="bottomRight" state="frozen"/></sheetView></sheetViews><cols>'+''.join(f'<col min="{j}" max="{j}" width="{18 if j>3 else 24}" customWidth="1"/>' for j in range(1,len(fields)+1))+'</cols><sheetData>'+''.join(body)+'</sheetData><autoFilter ref="A1:'+end+'"/></worksheet>'
compact=read('完整结果总表.csv')
for r in compact:
    s=r['科学计算总变化']
    if s:
        r['科学计算总变化']='；'.join(f"{x['metric']}={fmt(x['mean'])} {x.get('unit','')}" for x in json.loads(s))
sheets=[('完整结果总表',compact),('22数据集覆盖',coverage),('论文结论',claims),('结论数值',evidence),('攻击明细',read('attacks_by_configuration.csv')),('需补实验',experiments),('只需整理或不必补',analysis),('其他历史批次',other)]
with zipfile.ZipFile(OUT/'保护与用途结果总表.xlsx','w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml','<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'+''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1,len(sheets)+1))+'</Types>')
    z.writestr('_rels/.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    z.writestr('xl/workbook.xml','<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'+''.join(f'<sheet name="{html.escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i,(name,_) in enumerate(sheets,1))+'</sheets></workbook>')
    z.writestr('xl/_rels/workbook.xml.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1,len(sheets)+1))+f'<Relationship Id="rId{len(sheets)+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
    z.writestr('xl/styles.xml','<?xml version="1.0"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="微软雅黑"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="微软雅黑"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF23485B"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border/></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="top" wrapText="1"/></xf><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyAlignment="1"><alignment vertical="center" wrapText="1"/></xf></cellXfs></styleSheet>')
    for i,(_,rows) in enumerate(sheets,1):z.writestr(f'xl/worksheets/sheet{i}.xml',sheet(rows))
with zipfile.ZipFile(OUT/'保护与用途结果总表.xlsx') as z:
    for name in z.namelist():ET.fromstring(z.read(name))
print(json.dumps(dict(workbook_sheets=len(sheets),main_rows=len(R),claims=len(claims),claim_products_hashed=len(checks),experiment_target_rows=len(experiments),documents=3),ensure_ascii=False))
