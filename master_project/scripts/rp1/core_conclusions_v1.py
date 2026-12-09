"""Display-name registry and six bounded empirical findings; no new experiments."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_core_conclusions_v1'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(df):
 lines=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
 for _,r in df.iterrows():
  def fmt(v):return 'NA' if pd.isna(v) else f'{v:.6g}' if isinstance(v,(float,int)) else str(v).replace('|','／')
  lines.append('| '+' | '.join(fmt(v) for v in r)+' |')
 return '\n'.join(lines)

def names():
 text=(ROOT/'docs/RP1_All_Method_Function_Audit_v2.md').read_text()
 section=text.split('## 3. 文献与代码依据')[1].split('## 4.')[0]
 sources={}
 for line in section.splitlines():
  match=re.match(r'\| ([^|]+) \| \[([^]]+)\]\(([^)]+)\)',line)
  if match:sources[match[1].strip()]=(match[2],match[3])
 assert len(sources)==40,len(sources)
 # A display name is not a claim of full paper fidelity. † marks this benchmark implementation.
 checked={
 'Li2005-adapted':('Li et al. (2005)†','作者—年份','li2005','第2节指纹嵌入／提取核心；不是完整抗合谋与追踪系统'),
 'Zhang2011-numeric-adapted':('Zhang et al. (2011)†','作者—年份','zhang2011','只实现数值分支，未实现文本分支'),
 'ATBaM-adapted':('ATBaM†','原文明确专名','atbam','Arnold置乱与数值嵌入的本地适配'),
 'DCT2010-relational-adapted':('Song et al. (2010), DCT†','作者—年份＋机制说明','dct2010','关系表DCT方法，不是DEM-DCT'),
 'Huang2009-cluster-adapted':('Huang et al. (2009)†','作者—年份','huang2009','聚类分配及数值分支适配'),
 'Sardroudi2010-adapted':('Sardroudi & Ibrahim (2010)†','作者—年份','sardroudi2010','图案恢复先验与任意消息恢复分开'),
 'HGW':('HGW†','原文明确专名','hgw','当前可逆数据恢复能力未系统验证'),
 'SCPW':('SCPW†','原文明确专名','scpw','本地配对、分组、保存约束适配'),
 'Sion':('Sion et al. (2004)†','作者—年份','sion','wmdb.*是论文的完整实验系统名，不直接用它替代本地算法适配名'),
 'Shehab':('Shehab et al. (2008)†','作者—年份','shehab','本地PDF为2006技术报告；期刊正式卷期2008，后续PKF文献称OBT；不称OBT为本轮核实的原文自命名'),
 'NSHGW':('NSHGW†','出版社正文使用的名称','https://journals.sagepub.com/doi/10.1177/1550147720921769','本地整数与分组实现，不能省略适配说明'),
 'QIM':('QIM†','原论文题名中的术语','../baselines_paper/Quantization%20Index%20Modulation%20-%20A%20Class%20of%20Provably%20Good%20Methods%20for%20Digital%20Watermarking%20and%20Information%20Embedding.pdf','本地标量QIM＋CRC16＋重复编码，不代表所有QIM算法'),
 'PKF':('PKF-pair-adapted','区别原论文与实质不同适配','../docs/RP1_PKF_Identity_Audit.md','不能使用原生PKF名称暗示作者的行重排性质；作者版未完成正式接入'),
 }
 rows=[]
 for method,(title,source) in sources.items():
  label,basis,evidence,boundary=checked.get(method,(method+'†','沿用项目标识，未确认原论文专名','','本轮未定稿；不能把项目简称称为原文方法名'))
  rows.append(dict(method_id=method,display_name=label,name_basis=basis,
                   review_status='本轮核查／明确身份' if method in checked else '暂用，投稿前需核准',
                   paper_title=title,paper_source=source,name_evidence=evidence,implementation_boundary=boundary))
 df=pd.DataFrame(rows);df.to_csv(OUT/'baseline_display_names.csv',index=False,encoding='utf-8-sig')
 assert df.method_id.nunique()==40 and df.display_name.nunique()==40
 (OUT/'baseline_display_names.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
 doc='''# RP1 Baseline论文展示名称与适配身份

更新：2026-11-03。名称映射用于论文／报告展示，内部方法ID、文件路径与历史CSV保持不变。本轮不全局替换旧图表。

## 1. 统一规则

1. 原论文有明确方法名，采用原名和大小写，例如ATBaM、HGW、SCPW。
2. 没有查到独立方法名，使用“作者 et al.（年份）＋引用”，必要时加机制说明。作者—年份本身是正常的学术标识；不需要自行编造缩写。
3. 图中较长的作者—年份可缩短为“Li et al.”，在图注或方法表给出年份和引用。不能把内部ID如Li2005-adapted原样当作唯一文献标识。
4. †表示本benchmark的适配实现。全表均有适配时，可在表注统一说明，不必让每个图标签都很长。具体分支、编码、辅助信息和缺失功能仍在方法表登记。
5. 实质改变输入机制的版本必须显式区分，如PKF-pair-adapted；仅加一个不解释的†不足以消除混淆。
6. 论文的系统名称、他人比较中使用的简称、原作者的算法名称分开。例如wmdb.*是Sion论文的实验系统；OBT是PKF论文对Shehab方法的称呼，不能据此宣称本地已复现完整系统或原文自称OBT。

## 2. 本轮已核查、用于结论的名称

'''
 t=df[df.method_id.isin(checked)][['method_id','display_name','name_basis','implementation_boundary']].copy();t.columns=['内部ID','论文展示名','名称依据','适配说明'];doc+=table(t)
 doc+='''

Li与Zhang的本地全文分别使用一般性的指纹方案、嵌入／提取算法表述，本轮未发现独立专名。因此“Li et al. (2005)”和“Zhang et al. (2011), numerical branch”比自造缩写更准确。ATBaM则在题名和正文明确命名。

Shehab年份：作者机构登记正式期刊为2008年20(1):116–129；本地文件含2006技术报告封面，DOI及部分后续引用含2007，不能由文件或DOI数字直接定出版年。[作者机构记录](https://docs.lib.purdue.edu/ccpubs/175/)。Li期刊记录：[IEEE](https://ieeexplore.ieee.org/document/1416863/)。

## 3. 全40项名称登记

以下是展示候选登记，**不表示40项原文名称都已重新核实**。本轮核查13项；其余27项保留明确的暂用状态，不能把本表当作投稿名称全部定稿。原有完整文献及实现边界见[全方法功能核查](RP1_All_Method_Function_Audit_v2.md)。

'''
 tt=df[['method_id','display_name','review_status']].copy();tt.columns=['内部ID','展示名／暂名','状态'];doc+=table(tt)
 doc+='''

[CSV映射](../reports/rp1_core_conclusions_v1/baseline_display_names.csv) · [JSON映射](../reports/rp1_core_conclusions_v1/baseline_display_names.json)。

本轮对10份本地论文进行了正文名称检索，提取记录和SHA-256见[来源清单](../reports/rp1_core_conclusions_v1/sources/extraction.json)。NSHGW沿用出版社正文；QIM术语来自题名；PKF依据上一轮作者代码核查。命名核查不是方法逐式复现核查。
'''
 (ROOT/'docs/RP1_Baseline_Publication_Names.md').write_text(doc)
 return dict(zip(df.method_id,df.display_name))

def main():
 OUT.mkdir(parents=True,exist_ok=True);labels=names()
 cost=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/cost_comparison.csv')
 scale=cost[cost.scale_rows.notna()].copy()
 for size,g in scale.groupby('input_rows'):
  assert g.input_sha256.nunique()==g.indices_sha256.nunique()==g.message_bits.nunique()==1
 assert scale.message_bits.eq(64).all()
 comp=[]
 for method,g in scale.groupby('method'):
  a=g[g.input_rows==512].iloc[0];b=g[g.input_rows==8192].iloc[0]
  comp.append(dict(method_id=method,method=labels[method],embed512=a.embed_seconds_median,embed8192=b.embed_seconds_median,
                   embed_ratio=b.embed_seconds_median/a.embed_seconds_median,
                   extract512=a.extract_seconds_median,extract8192=b.extract_seconds_median,
                   BER512=a.ber_max,BER8192=b.ber_max))
 sc=pd.DataFrame(comp);sc.to_csv(OUT/'cost_scale_evidence.csv',index=False,encoding='utf-8-sig')
 capacity=[]
 for size in [512,2048,8192]:
  for i in range(3):
   path=ROOT/f'results/rp1_recovery_evaluation_v1/cost/D24/DCT2010-relational-adapted/{size}/r{i}.json';r=read(path)
   capacity.append(dict(rows=size,timing_repeat=i,groups=r['diagnostics']['groups'],erased_bits=r['erased_bits'],BER=r['ber'],message_bits=r['message_bits'],source=str(path.relative_to(ROOT))))
 cap=pd.DataFrame(capacity);assert (cap[cap.rows==512].erased_bits==48).all()
 assert (cap[cap.rows==512].groups==16).all()
 assert (cap[cap.rows>=2048].BER==0).all()
 cap.to_csv(OUT/'capacity_evidence.csv',index=False,encoding='utf-8-sig')
 utility=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/configuration_metrics.csv')
 rna=utility[(utility.dataset=='D21')&utility.method.isin(['Li2005-adapted','Zhang2011-numeric-adapted','Sion'])].copy()
 assert rna.restricted_group_id.nunique()==1 and rna.task_change.eq(0).all()
 rna.to_csv(OUT/'purpose_evidence.csv',index=False,encoding='utf-8-sig')
 robust=pd.read_csv(ROOT/'reports/rp1_recovery_evaluation_v1/robustness_summary.csv')
 update=robust[(robust.configuration=='selected')&robust.method.isin(['QIM','HGW','NSHGW','SCPW'])&(robust.attack=='update')].copy()
 assert update.input_rows.eq(512).all() and update.message_bits.eq(64).all()
 inputhashes=[]
 for n in update.method.unique():
  a=read(ROOT/f'results/rp1_recovery_evaluation_v1/robustness/{n}/record.json');b=read(ROOT/f'results/rp1_recovery_evaluation_v1/uses/D24/{n}/record.json')
  assert a['input_sha256']==b['input_sha256'];inputhashes.append(a['input_sha256'])
 assert len(set(inputhashes))==1
 update.to_csv(OUT/'update_attack_evidence.csv',index=False,encoding='utf-8-sig')
 params=[];registry=read(ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json')['configurations']
 for n in ['Shehab','SCPW']:
  r=read(ROOT/f'results/rp1_recovery_evaluation_v1/uses/D24/{n}/record.json')
  reg=next(x for x in registry if x['dataset']=='D24' and x['method']==n)
  for conf in ['upper','selected']:
   ar=robust[(robust.method==n)&(robust.configuration==conf)&(robust.attack=='update')&(robust.level==50)].iloc[0]
   vals=[c['upper_task' if conf=='upper' else 'task']['watermark']['primary'] for c in r['checks']]
   params.append(dict(method_id=n,method=labels[n],configuration=conf,parameter=r['parameter'],value=reg['baseline_value' if conf=='upper' else 'selected_value'],
                      rows=r['input_shape'][0],message_bits=r['message_bits'],macro_f1_drop_pp=float(np.mean(vals)),
                      update50_BER=ar.BER_mean,update50_BER_min=ar.BER_min,update50_BER_max=ar.BER_max))
 pd.DataFrame(params).to_csv(OUT/'parameter_evidence.csv',index=False,encoding='utf-8-sig')
 claims=[
  dict(id='E1-A',experiment=1,conclusion='兼容性依赖具体输入规模与容量，不能只按数据集名称判断。',conditions='Forest；64位消息；冻结DCT分组参数；512/2048/8192条真实记录',
       difference='512条仅16组，48位擦除，BER=0.75；2048/8192条BER=0',recommendation='先按实际发布规模核查容量；当前512条配置不能作为成功候选',
       counterexample='相同三档规模下ATBaM、QIM、Li等当前配置BER=0；DCT不是在整个Forest上不兼容',limits='当前DCT适配分组参数；3次为计时重复，不是3组独立消息；未重新调消息或分组参数',source='capacity_evidence.csv',strength='有机制诊断支持'),
  dict(id='E1-B',experiment=1,conclusion='运行时间排序随输入规模变化，不能用一个规模选出最快方法。',conditions='Forest；相同真实输入、64位消息；一核串行；3次计时中位数',
       difference='512条ATBaM嵌入0.005626s、QIM0.034809s；8192条ATBaM0.065886s、QIM0.049664s',recommendation='按预计处理规模分别比较嵌入和提取成本，先排除恢复失败配置',
       counterexample='本地QIM增长较慢也可能来自固定载荷和修改位置规则；不是所有方法都处理相同数量位置',limits='仅512—8192条、单机；不推导复杂度或GB级性能；载荷编码、修改比例、辅助信息仍不同',source='cost_scale_evidence.csv',strength='条件性成本实测'),
  dict(id='E2-A',experiment=2,conclusion='同一分类得分可对应不同的科学计算保持程度。',conditions='RNA-Seq；相同801条输入、64位消息；共同120条评分记录；匹配表示与接收端条件',
       difference='Li、Zhang、Sion宏F1下降均0；Top20表达集合损失分别0%、0.166667%、2.375%',recommendation='关注表达排序时按集合保持选择；只关注该分类器时保持分类指标并列',
       counterexample='Li分类和Top20均不变；并非所有嵌入都破坏排序',limits='不是临床或普遍可用判断；单输入与既定分类器；不覆盖所有生物分析用途',source='purpose_evidence.csv',strength='直接支持用途区分'),
  dict(id='E2-B',experiment=2,conclusion='固定预测结果不能替代训练用途评价，但当前训练差异不足以形成稳定排名。',conditions='Forest当前4种方法12份成品；512条训练、58102条不重叠干净测试；LR与ExtraTrees',
       difference='固定预测F1均不变；ExtraTrees平均下降0.002742—0.097132个百分点，范围重叠',recommendation='数据用于模型训练时查看训练用途结果；这四项不因小幅均值差强排先后',
       counterexample='HGW、QIM在LR上轻微改善；模型不同可改变变化方向',limits='小样本训练；不是原完整训练集；评分样本、拟合模型不同；不作单因素因果结论',source='../rp1_utility_framework_v1/current_training_probe.csv',strength='补充证据，非稳定优劣结论'),
  dict(id='E3-A',experiment=3,conclusion='无攻击恢复相同的配置，在记录更新后的恢复能力仍有明显差异。',conditions='Forest相同512条输入、64位消息；更新保留ID；强度10/30/50/70/90%；共享攻击规则',
       difference='50%更新BER：SCPW0.050174、QIM0.148611、NSHGW0.351562、HGW0.503646；无攻击均0',recommendation='若主要威胁是该更新操作，在这四个已测配置中优先考虑SCPW，再结合用途和成本',
       counterexample='90%时SCPW与QIM均约0.4且区间重叠；SCPW不保证任意强度完整恢复',limits='仅此数据、攻击定义和参数；不同实际修改范围与辅助信息，不是同扰动预算算法排名',source='update_attack_evidence.csv',strength='跨五档更新强度的条件性结果'),
  dict(id='E3-B',experiment=3,conclusion='最低已验证恢复参数不一定是鲁棒性较好的参数。',conditions='Forest；同一方法、输入、64位消息、已有密钥；仅比较选中参数和已有成功上界',
       difference='Shehab参数0.5→0.25，F1下降0.595577→0.021843个百分点，但50%更新BER0.323090→0.486979',recommendation='只要求未攻击恢复可用低参数起点；要求更新鲁棒性应联合查看已有较高参数与用途代价',
       counterexample='SCPW参数0.001→0.00075，F1均不变，50%BER仅0.049479→0.050174，不能说降参数必然明显损害鲁棒性',limits='只有两个已测参数；不称最优曲线或全局最低扰动；本地参数尺度不能跨方法等同',source='parameter_evidence.csv',strength='配对参数权衡及反例')]
 pd.DataFrame(claims).to_csv(OUT/'conclusions.csv',index=False,encoding='utf-8-sig')
 doc='''# RP1 三个核心实验：经验性结论与选择依据

更新：2026-11-03。**本轮从现有结果提炼每个实验两条结论，五条可作为主要条件性发现，一条训练用途结果作为补充。** 不新增嵌入、训练、攻击或参数搜索；数值均由已有记录读取。

所有方法均指本benchmark的适配实现。†标明适配；内部ID与[论文展示名](RP1_Baseline_Publication_Names.md)对应。未在本次条件中比较的方法不据此排除；不生成跨用途的万能冠军。

## 1. 六条结论概览

'''
 overview=pd.DataFrame([{'实验':x['experiment'],'编号':x['id'],'结论':x['conclusion'],'选择用途':x['recommendation']} for x in claims]);doc+=table(overview)
 for c in claims:
  doc+=f"\n\n## {c['id']}：{c['conclusion']}\n\n- **什么条件：** {c['conditions']}。\n- **观察到什么：** {c['difference']}。\n- **因此怎样选择：** {c['recommendation']}。\n- **反例：** {c['counterexample']}。\n- **不能推广到哪里：** {c['limits']}。\n"
  if c['id']=='E1-A':
   t=cap.groupby('rows').first().reset_index()[['rows','groups','message_bits','erased_bits','BER']];t.columns=['记录数','有效分组数','消息位数','未恢复位数','BER'];doc+='\n'+table(t)+'\n'
   doc+='\n机制核查：当前执行的是`DCTGroups`适配，平均每组32条记录。512条只形成16组，每组对应一个消息位置，只覆盖64位中的16位；48位未恢复正好对应本例BER=0.75。不能把底层旧实现的每组16条误当当前参数。2048条出现64组并在本次输入上恢复成功，不等于任何2048条数据都必然成功。该512条是固定参数缩小规模的诊断，不是当前选中的成功配置，不能据此否定原529个成功配置。\n'
  if c['id']=='E1-B':
   t=sc[['method','embed512','embed8192','embed_ratio','extract512','extract8192','BER512','BER8192']].copy();t.columns=['方法','嵌入512／s','嵌入8192／s','嵌入增长倍数','提取512／s','提取8192／s','BER512','BER8192'];doc+='\n'+table(t)+'\n'
   doc+='\n数据规模增加16倍，时间增长并不一致。计时不含模型训练、构造输入、磁盘读写；采用原生选择位置和编码规则，并非同修改比例下的纯计算复杂度实验。嵌入和提取分列，不能只依据其中一个时间给所有使用场景排名。\n'
  if c['id']=='E2-A':
   t=rna[['method','task_change','science_change','science_min','science_max']].copy();t['method']=t.method.map(labels);t.columns=['方法','宏F1下降／百分点','Top20集合损失／%','最小／%','最大／%'];doc+='\n'+table(t)+'\n'
   doc+='\n集合损失不是改变样本比例：它是每个评分样本Top20集合的不重合比例，再对样本和已有成品汇总。分类宏F1相同也不自动证明每条预测标签相同。此例选择依据来自用途目标不同，不需要人为定义可用阈值。\n'
  if c['id']=='E2-B':
   tr=pd.read_csv(ROOT/'reports/rp1_utility_framework_v1/current_training_probe.csv')
   t=tr.groupby(['method','model']).agg(mean=('training_drop_pp','mean'),minimum=('training_drop_pp','min'),maximum=('training_drop_pp','max')).reset_index();t['method']=t.method.map(labels);t.columns=['方法','模型','平均F1下降／百分点','最小','最大'];doc+='\n'+table(t)+'\n'
   doc+='\n正数表示下降，负数表示改善。范围为已有凭据／模型种子分数范围，不是置信区间。当前只能据此保留训练用途评价，不能称NSHGW在训练用途上稳定最差。\n'
  if c['id']=='E3-A':
   t=update.pivot(index='method',columns='level',values='BER_mean').reset_index();t['method']=t.method.map(labels);t.columns=['方法','10%更新','30%更新','50%更新','70%更新','90%更新'];doc+='\n'+table(t)+'\n'
   doc+='\nBER按现有协议包含未恢复位；HGW的0.50不应直接等同随机猜测的0.50。每个强度沿用三份已有成品与30个攻击掩码；这些不是独立数据集。更新是按比例选记录，用开发数据数值替换，保留原ID和标签；不是论文中的均匀噪声幅度。90%更新下SCPW范围0.265625—0.578125，QIM为0.28125—0.53125，不能从均值的小差距声称稳定优势。\n'
  if c['id']=='E3-B':
   t=pd.DataFrame(params)[['method','rows','parameter','value','macro_f1_drop_pp','update50_BER']].copy();t.columns=['方法','输入记录数','本地参数','参数值','F1下降／百分点','50%更新BER'];doc+='\n'+table(t)+'\n'
   doc+='\nShehab参数是相对训练标准差的扰动上限比例，SCPW参数是其残差比例；不能把0.25和0.00075当作共同预算比较。这里比较同一方法的两个已有参数，不增加新的搜索。\n'
  doc+=f"\n依据：[数值记录](../reports/rp1_core_conclusions_v1/{c['source']})。\n"
 doc+='''

## 2. 用于论文或组会的表达

可以这样概括：

> 本benchmark发现，水印选择取决于发布规模、实际用途和预期数据修改操作。相同数据集上的方法可随输入规模出现容量或成本排序变化；相同分类性能可对应不同的表达排序保持程度；无攻击恢复相同的配置在更新攻击后表现不同，降低恢复参数也可能牺牲鲁棒性。因此，方法选择应先验证当前输入上的兼容性，再按用途和威胁条件联合比较。

它是上述实测条件的总结，不能改写成“首次发现”“所有数据都如此”或“给出了普遍最优方法”。E2-B只作评价设计必要性的补充，不用很小的训练差异充当主要性能突破。

**本轮没有证明的内容：** 全部40项实现的统一优劣、新数据集上的推荐准确率、共同消息与共同扰动预算下的全方法排名、GB级成本、原生PKF的完整复现。这些不妨碍当前报告有明确边界的经验结论。

## 3. 复算与来源

[结论CSV](../reports/rp1_core_conclusions_v1/conclusions.csv)逐条保存条件、差异、建议、反例与边界；[生成脚本](../scripts/rp1/core_conclusions_v1.py)直接读取当前结果，不手工替换实验数值。方法身份以[功能核查](RP1_All_Method_Function_Audit_v2.md)、[成功配置评价](RP1_Recovery_Configuration_Evaluation.md)、[用途必要性报告](RP1_Utility_Necessity_Validation.md)为依据。

'''
 target=ROOT/'docs/RP1_Three_Core_Empirical_Conclusions.md'
 # Preserve the user's subsequent review and corrected interpretation.
 if target.exists() and 'RP1_Three_Core_Review_v2.md' in target.read_text():
  (OUT/'initial_conclusions_generated.md').write_text(doc)
 else:
  target.write_text(doc)
 sources=[ROOT/'reports/rp1_recovery_evaluation_v1/cost_comparison.csv',ROOT/'reports/rp1_recovery_evaluation_v1/robustness_summary.csv',
          ROOT/'reports/rp1_utility_framework_v1/configuration_metrics.csv',ROOT/'reports/rp1_utility_framework_v1/current_training_probe.csv',
          ROOT/'configs/rp1/minimum_budget_v1/selected_configurations.json',Path(__file__)]
 missing=[]
 for name in ['RP1_Baseline_Publication_Names.md','RP1_Three_Core_Empirical_Conclusions.md']:
  p=ROOT/'docs'/name
  for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   if not link.startswith(('http','#')) and not (p.parent/link).exists():missing.append((name,link))
 assert not missing,missing
 verification=dict(status='verified',claims=6,main_claims=5,supplemental_claims=1,display_names=40,names_reviewed=13,names_provisional=27,
                   capacity_records=len(cap),scale_conditions=len(scale),matched_RNA_configurations=len(rna),update_curve_rows=len(update),
                   parameter_points=len(params),new_experiments=0,internal_ids_unchanged=True,
                   source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
 (OUT/'verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
