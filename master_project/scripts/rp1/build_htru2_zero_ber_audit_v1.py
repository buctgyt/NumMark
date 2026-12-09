"""Publish interpretation of the saved-result audit; do not rerun experiments."""
import csv,hashlib,html,json,os
from pathlib import Path
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_htru2_zero_ber_audit_20261115_v1'
def read(p):return json.loads(p.read_text())
def dump(name,d):(OUT/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(p.relative_to(ROOT))
def link(p,label):return '<a href="'+html.escape(os.path.relpath(p,OUT),quote=True)+'">'+html.escape(label)+'</a>'
def table(rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table></div>'
v=read(OUT/'verification.json');assert v['status']=='PASS'
support=read(OUT/'deletion_support.json');phi=read(OUT/'phimark_structure.json');sources=read(OUT/'sources_reviewed.json');rows=[]
names={'Li-T-lattice64':'Li-T','QIM-grouped64-v2':'QIM','ATBaM-lattice64-v1':'ATBaM','Li2005-lattice64-v1':'Li2005','Gort2017-lattice64-v1':'Gort2017','Hu2009-k1-v7':'Hu2009','SelfID-k1-v7':'SelfID','SCPW-k1-v8':'SCPW'}
for r in support:
 if r['deleted_fraction']!=.9:continue
 hu=r['method'].startswith('Hu2009')
 rows.append({'算法':names[r['method']],'全零BER范围':'删除10%—90%','删除90%后的证据':f"{r['covered_bits']}/{r['information_bits']}位有载体，每位{r['min_support']}—{r['max_support']}个",'复查判断':'1位无票，默认输出碰巧正确；需纠正完整恢复的解释' if hu else '剩余载体覆盖全部消息位，定位保持一致；结果有机制依据'})
rows.append({'算法':'PhiMark（零水印）','全零BER范围':'删除10%—90%','删除90%后的证据':'476个注册分区；每位最多232个分区的占位特征改变，小于半数238','复查判断':'跨分区多数表决可以解释零误码；42个空分区仍参与原生表决，需注明机制'})
rows.append({'算法':'CuiXu2020（零水印）','全零BER范围':'噪声、量化全部档位；删除10%—70%','删除90%后的证据':'删除90% BER=0.1875；原始32位特征全0，18/19攻击后仍全0','复查判断':'确认特征退化；稳定输出不构成有效区分数据的证据，继续单列'})
# Hu: infer the no-vote branch from saved positioning and the explicit native rule.
hu=next(r for r in support if r['method']=='Hu2009-k1-v7' and r['deleted_fraction']==.9);missing=[i for i,n in enumerate(hu['support_per_bit']) if n==0];assert missing==[4]
key=hashlib.sha256(b'K1-utility-20261114/key').digest();stream=np.unpackbits(np.frombuffer(hashlib.sha256(key+b'Hu-XOR-stream').digest()[:8],np.uint8));truth=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:8],np.uint8));saved=read(ROOT/'reports/rp1_robustness_20261115_v1/conditions/s040/delete_random_0.9/result.json')['recovery']
assert int(stream[4])==saved['extracted_bits'][4]==int(truth[4]);paper=read(ROOT/'reports/rp1_htru2_parameter_audit_20261115_v1/evidence/paper_7.json');p2=next(p for p in paper['pages'] if p['pdf_page']==2)['text'];assert 'count[s][0]>=count[s][1]' in p2
hu_detail=dict(method='Hu2009-k1-v7',deleted_fraction=.9,missing_zero_based=missing,missing_one_based=[5],counts=[0,0],native_encoded_default=0,post_XOR_default=int(stream[4]),saved_returned_bit=saved['extracted_bits'][4],truth_bit=int(truth[4]),current_saved_BER=saved['ber'],paper=paper['source'],paper_pdf_page=2,paper_rule='extraction steps13–14: count0>=count1 returns0, including0:0',finding='63 bits have surviving carriers; one native default happens to match truth; not a scoring mismatch',action='retain saved BER and version; annotate no-vote default; no retrospective erasure substitution')
dump('hu_no_vote_evidence.json',hu_detail)
findings=[{'问题':'Hu2009删除90%：零误码含1位默认值','判断':'第5位没有剩余载体；原文第2页提取算法13—14行在0:0时也输出编码位0，当前适配解密后碰巧等于真值。不是64位均由幸存数据支持。','后续处理':'保留原生BER=0，标注63/64位有载体、1位默认值；不自动改写已完成分数或更换接收规则。','依据':'hu_no_vote_evidence.json；原文第2页；image_payload_v4.py:304–308'},
 {'问题':'CuiXu2020特征退化','判断':'原始特征全0，掩码等于消息；18/19攻击条件恢复位未变。攻击数组真实改变，但特征没有有效响应。','后续处理':'继续单列特征退化案例，不纳入“鲁棒性优异”的结论。','依据':'cuixu_evidence.json；attacks_checked.json'},
 {'问题':'其余8种全零现象有机制依据','判断':'7种修改型在删除90%后仍覆盖全部消息位；PhiMark每位最多232/476个分区特征改变，仍有多数一致。','后续处理':'保留固定配置结果与参数、辅助信息说明，不为制造误码调整参数。','依据':'deletion_support.json；phimark_structure.json'}]
lead='10种方法、190份攻击数组已复查。新发现Hu2009删除90%的零误码包含1位无票默认输出；CuiXu2020确认特征退化。其余8种方法的全零现象有对应机制依据。'
dump('display_summary.json',dict(lead=lead,rows=rows,findings=findings,report=rel(OUT/'HTRU2_全零BER复查.html'),new_experiments=0,new_extractions=0,hu_default_positions=1,cuixu_feature_degenerate=True,explained_methods=8))
fallacies=[('辛普森悖论','各算法、攻击类型、强度分别检查，不用聚合趋势替代逐条件结果'),('生态谬误','结论限定HTRU2登记配置，不外推整类算法'),('伯克森偏差','按全零曲线选取审查对象，不据此估计算法总体比例'),('碰撞变量偏差','未开展因果回归或协变量控制，不适用'),('忽视基准率','BER为单条件位错误比例，不表述为成功概率'),('均值回归','没有重复测量、选优重跑或均值改善结论'),('幸存者偏差','误码位与原始位数逐项核对，未删去失败攻击；无攻击准入范围明确'),('多重寻找效应','既保留全部190项原分数，也检查非零攻击，不做显著性检验'),('分析路径选择','只读冻结条件，未按BER重调参数；Hu和Cui问题显式报告'),('相关当因果','定位覆盖只说明机制解释；不把跨算法BER差异归因于单个参数'),('反向因果','攻击先于保存的提取结果；无观察性因果推断')]
dump('interpretation_scan.json',dict(verification_status='ANALYZED',checked_types=11,items=[dict(type=k,assessment=v) for k,v in fallacies]))
with (OUT/'全零BER复查.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
wb=Workbook();wb.remove(wb.active)
for title,data in [('逐算法结论',rows),('需要处理的问题',findings)]:
 ws=wb.create_sheet(title);ws.append(list(data[0]));[ws.append(list(r.values())) for r in data];ws.freeze_panes='A2'
 for cells in ws:
  ws.row_dimensions[cells[0].row].height=100
  for c in cells:c.alignment=Alignment(wrap_text=True,vertical='top');c.font=Font(name='微软雅黑',size=11,bold=c.row==1)
 for c in ws[1]:c.fill=PatternFill('solid',fgColor='EAF0F5')
 for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=46
wb.save(OUT/'HTRU2_全零BER复查.xlsx')
css='body{font:16px/1.7 "Microsoft YaHei",sans-serif;background:#f4f6f8;color:#24313e;margin:0}main{max-width:1320px;margin:auto;padding:28px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#111}h1{margin-top:0}.lead{font-size:19px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #dce3e9;padding:12px;text-align:left;vertical-align:top}th{background:#eaf0f5}a{color:#175e91}summary{font-weight:bold;cursor:pointer}'
body='<header><h1>HTRU2：全零BER结果复查</h1><p class="lead">'+lead+'</p><p>逐份检查攻击数组、冻结公式、消息位与BER对应，另核对删除后位置覆盖及接收端代码。没有重新嵌入、提取水印、生成攻击或训练；定位统计不产生新BER结果。</p>'+link(OUT/'HTRU2_全零BER复查.xlsx','下载Excel')+' · '+link(OUT/'verification.json','检查记录')+'</header>'
body+='<section><h2>最需要处理的两项</h2>'+table(findings[:2])+'<p>Hu2009的默认值行为在原文伪代码中存在，当前代码也按该规则返回。现行规范保留原生最终信息位，因此旧BER不改；“有数据证据支持全部64位”的解释必须更正。若后续要求所有无载体位置统一返回擦除，需要事前修订接收规则，不能把两种口径混在一张比较表中。</p>'+link(ROOT/paper['source'],'Hu原文PDF：第2页提取算法')+'</section>'
body+='<section><h2>十种方法逐项结论</h2>'+table(rows)+'</section>'
body+='<section><h2>排除了哪些常见错误</h2><p>190份保存攻击数组均与冻结攻击公式相符，噪声与量化确实改变数值；删除档位的记录数正确。当前分数与来源一致，BER分母仍为32或64个原始信息位。删除定位检查未发现新的位置漂移。</p><p>接收调用链未向这些方法直接传入真实消息或原始数值。SelfID使用独立恢复候选消息的适配入口，没有调用旧版需要payload参数的检测函数。CuiXu掩码等于消息是特征退化后的实际辅助信息问题，已单列。</p><p>QIM接收端还保存完整公开ID登记；零水印使用各自登记凭据。这些依赖属于当前实验条件，不能省略后仍沿用本次结论。</p></section>'
body+='<details><summary>PhiMark为什么删除90%仍为0</summary><p>原生规则对476个注册分区的解码结果逐位表决。删除后有42个空分区，仍按源码参与表决；每个消息位最多有232个分区占位特征变化，低于半数238，因此剩余一致分区保持多数。</p><p>直接对保存登记码做多数统计只有18/32位与消息一致。这排除了“登记码直接多数就是完整消息”这一解释，不作为安全性证明，也未执行新的空数据或错误数据实验。</p>'+link(OUT/'phimark_structure.json','分区变化统计')+'</details>'
body+='<details><summary>证据、范围与统计解释</summary><p>载体覆盖通过公开ID、字段位置及高位字等定位规则核对，没有再次读取低位消息并调用接收器。QIM直接引用上轮保存的逐位支持数。对没有保存原生逐位票矩阵的方法，本轮补充的是位置覆盖统计，不补造原生提取日志。</p><p>记录级随机删除保留幸存数值和ID，当前结论不扩展到修改主键、字段重排或任意数据。单条件一次；不增加随机种子，不根据本轮结果调参。</p>'+link(OUT/'attacks_checked.json','190项攻击检查')+' · '+link(OUT/'deletion_support.json','删除后载体定位')+' · '+link(OUT/'hu_no_vote_evidence.json','Hu无票位证据')+' · '+link(OUT/'interpretation_scan.json','11项统计解释检查')+'</details>'
(OUT/'HTRU2_全零BER复查.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HTRU2全零BER复查</title><style>'+css+'</style><main>'+body+'</main></html>')
# Track the direct paper evidence and report generator without altering prior audit hashes.
m=read(OUT/'source_manifest.json')
for p in [ROOT/paper['source'],ROOT/'reports/rp1_htru2_parameter_audit_20261115_v1/evidence/paper_7.json',Path(__file__)]:m['files'][rel(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
dump('source_manifest.json',m)
print(lead)
