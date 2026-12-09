from pathlib import Path
import json,csv,html,hashlib
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_drybean_capacity_20261123_v1';I=R/'reports/rp1_priority_interfaces_20261123_v1'
def read(p):return json.loads((R/p).read_text())
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csvout(p,rows):
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def table(rr,keys=None):
 keys=keys or list(rr[0]);s='<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'
 for r in rr:s+='<tr>'+''.join('<td>'+html.escape(str(r.get(k,'—')) if r.get(k) is not None else '—')+'</td>' for k in keys)+'</tr>'
 return s+'</table></div>'
def page(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title><meta name="viewport" content="width=device-width,initial-scale=1"><style>body{max-width:1180px;margin:32px auto;padding:0 24px;font:16px/1.8 "Noto Sans CJK SC","Microsoft Yahei",sans-serif;color:#222b35}h1{font-size:27px}h2{font-size:21px;margin-top:30px}table{border-collapse:collapse;font-size:14px;width:100%}td,th{border:1px solid #d6dce2;padding:9px;vertical-align:top;text-align:left}th{background:#eef3f8}.scroll{overflow-x:auto}a{color:#145b9c}summary{cursor:pointer}</style><h1>'+title+'</h1>'+body+'</html>'
c=read('configs/rp1/drybean_capacity_v1.json');rr=read(str((O/'results.json').relative_to(R)));verify=read(str((O/'verification.json').relative_to(R)));assert verify['status']=='PASS';hist=read('reports/rp1_htru2_capacity_20261115_v1/display_summary.json')['summary'];hm={v['算法']:v for v in hist}
summary=[];detail=[];comparison=[]
for s in c['methods']:
 records=[r for r in rr if r['method']==s['method']];ok=sorted(r['information_bits'] for r in records if r['eligible']);maximum=max(ok) if ok else None;last=max(s['lengths']);best=next((r for r in records if r['information_bits']==maximum),None)
 text=(f'至少{maximum}位；测试上限仍合格' if maximum==last else f'已测网格内最大合格长度为{maximum}位') if maximum else '已测范围未发现合格长度'
 summary.append(dict(水印算法=s['algorithm'],测试长度='、'.join(map(str,s['lengths'])),合格长度='、'.join(map(str,ok)),容量结论=text,最大合格长度位=maximum,该长度NRMSE=best['budget']['nrmse'] if best else None,载体字段='Perimeter' if s['algorithm']=='ATBaM' else '8个登记数值字段'))
 h=hm['Farfoura-rowwise' if s['algorithm']=='Farfoura' else s['algorithm']]
 comparison.append(dict(水印算法=s['algorithm'],Dry_Bean=text,HTRU2=h['容量结论'],比较说明='HTRU2仅有原固定64位接口，不能将其写为容量上限或与本次变长结果排名' if s['algorithm']=='ATBaM' else '同为S1、α=B=0.01；字段约束、数据分布与原生辅助信息按各数据集登记'))
 for r in records:
  detail.append(dict(数据集='Dry Bean',用途='模型输入用途S1',水印算法=s['algorithm'],实现版本=s['method'],原始信息位数=r['information_bits'],BER=r['recovery']['ber'],错误位数=r['recovery']['errors'],擦除位数=r['recovery']['erasures_counted_as_errors'],NRMSE=r['budget']['nrmse'],预算通过=r['budget']['budget_pass'],字段约束通过=r['field_constraints_pass'],原生嵌入完成=r['native_embedding_complete'],容量条件合格=r['eligible'],执行状态='复用已有64位结果' if r['status']=='reused' else '本批单次执行',辅助文件字节=r['auxiliary_file_bytes'],结果来源=r['source_result'],含水印数据=r['source_carrier']))
csvout(O/'DryBean容量汇总.csv',summary);csvout(O/'逐长度结果.csv',detail);csvout(O/'DryBean_HTRU2容量对照.csv',comparison);save(O/'display_summary.json',dict(dataset='Dry Bean',stage='S1',alpha=.01,rule='已测长度中BER=0且预算、字段约束及原生嵌入完整性通过的最大原始信息位数',summary=summary,comparison=comparison))
choice=[]
for L in [64,128,256,512,1024]:
 exact=[s['algorithm'] for s in c['methods'] if any(r['method']==s['method'] and r['information_bits']==L and r['eligible'] for r in rr)];rejected=[s['algorithm'] for s in c['methods'] if any(r['method']==s['method'] and r['information_bits']==L and not r['eligible'] for r in rr)];untested=[s['algorithm'] for s in c['methods'] if L not in s['lengths']]
 choice.append(dict(指定消息长度位=L,该长度已合格='、'.join(exact) or '无',该长度已失败='、'.join(rejected) or '无',该长度未测='、'.join(untested) or '无'))
csvout(O/'按指定消息长度筛选.csv',choice)
intro='本批完成Dry Bean模型输入用途的容量评价，固定α=0.01、NRMSE预算B=0.01，并沿用原始训练数据的参照标准差和字段约束。QIM、HGW和NSHGW在1024位仍完整恢复；WATERMILL的已测最大合格长度为512位；Li-T、Li2005、SDHSW和ATBaM为256位；Farfoura为64位。'
body='<p>'+intro+'</p><p>这些结果提供固定预算下的消息长度选择依据。若要求512位消息完整恢复，本批有直接合格证据的算法为QIM、WATERMILL、HGW和NSHGW；若要求1024位，则为QIM、HGW和NSHGW。新长度尚未开展用途评价，因此仍需结合任务要求评价其影响，不能沿用原64位配置的分类分数。</p><h2>容量结果</h2>'+table(summary,['水印算法','测试长度','合格长度','容量结论','载体字段'])+'<p>一般算法按8、16、32、64、128、256、512、1024位测试。ATBaM保留方形二值消息，按16、64、256、1024位测试；未测试的非方形长度不记为失败。达到最高测试档的结果写为“至少”，其余结果只表示当前已测网格，不表示理论最大容量。</p><h2>按指定消息长度筛选</h2>'+table(choice)+'<p>以上只按本批无攻击恢复和载体约束筛选。相同α并不表示相同实际失真或载体覆盖；ATBaM仅修改Perimeter，其他8种算法使用原先登记的8个字段。不同字段范围应在选择时一并考虑。</p><h2>与HTRU2已有结果对照</h2>'+table(comparison)+'<p>Li-T和Li2005在HTRU2的已测最大合格长度为512位，在Dry Bean为256位；WATERMILL分别为256位和512位。这说明消息长度选择依据需要落实到具体数据与配置，不能将一个数据集的结果直接用于另一个数据集。当前结果尚不能将差异归因于某个单独的数据性质。</p><h2>核验和复用</h2><p>59个新长度条件各执行一次，9个已有64位条件直接复用。共68个条件，其中56个合格、12个存在误码；所有条件均通过失真预算和字段约束检查，无执行异常。HTRU2全部既有容量结果保持原样。独立核验只读取保存的信息位和载体，没有重新提取。</p><p>同一前缀消息、根密钥、固定种子以及数据版本均已登记；无攻击误码不通过的条件没有进入分类训练。本批新增模型训练、预测和攻击均为0。</p><p><a href="DryBean容量与HTRU2对照.xlsx">Excel汇总与逐长度结果</a> · <a href="逐长度结果.csv">逐长度CSV</a> · <a href="verification.json">核验记录</a> · <a href="../rp1_priority_interfaces_20261123_v1/优先接口核对与补齐.html">优先接口核对与补齐</a></p>'
(O/'DryBean容量实验结果.html').write_text(page('Dry Bean容量实验结果与HTRU2对照',body))
interfaces=[dict(水印算法='ATBaM',发现='8×8消息形状、哈希中的Nw、消息分组和恢复数组均固定；只改长度检查不正确。',本轮完成='对照原文第265—267页，增加方形二值消息尺寸参数；保持原生Arnold变换、Nw参与哈希和平票取1。16/64/256/1024位接口已实现。',验证='64位嵌入逐值与原生信息位逐位一致；正逆变换、非方形拒绝及空组平票检查通过；Dry Bean真实容量实验完成。',适用范围='当前新增真实准入仅Dry Bean S1；HTRU2原固定接口结果保留。',后续='按其他任务的字段映射与冻结参数单独登记，不能把Dry Bean准入自动扩展到所有数据集。'),dict(水印算法='NSHGW',发现='核心函数支持nbits，任务适配固定64组；删除后必须保留原分组及已登记预测值和峰值参数。',本轮完成='新增变长任务适配；紧凑接收端按原始公开候选掩码和原坐标恢复组归属，保留原生投票。',验证='64位任务适配逐值逐位一致；8/128/1024位及删除、乱序、空输入检查通过。Dry Bean容量使用已验证的分类变长实现。',适用范围='预测和海温的新适配仅合成验证，尚未开展真实容量或新结构攻击；分类与面板适配分开登记。',后续='逐任务核对原始候选掩码是否已作为公开模式保存，登记其来源与开销后再准入紧凑接收接口。'),dict(水印算法='Dataset-DWT',发现='核心DWT函数支持information_bits，任务适配固定64位；删除后不能按剩余数据重建窗口或重新分配消息位。',本轮完成='新增变长任务适配；紧凑接收端保留原窗口与消息映射，只使用观测齐全的原生系数帧投票；缺失帧不补值。',验证='64位嵌入与完整提取一致；8/128/1024位接口通过；缺失一个观测只移除对应系数帧的票数。',适用范围='仅合成验证，尚未开展真实容量或新结构攻击；继续保留现有固定边界数值适配未实现Barker同步的说明。',后续='登记原始公开形状、候选掩码、原坐标、尺度及窗口参数，完成逐任务接口准入。')]
save(I/'interface_audit.json',dict(status='completed_review_and_synthetic_extensions',interfaces=interfaces,new_real_capacity='Dry Bean S1 only',new_real_structural_attacks=0,capacity_tests=read(str((I/'synthetic_tests.json').relative_to(R))),structural_tests=read(str((I/'structural_synthetic_tests.json').relative_to(R))),atbam_source='reports/rp1_core_conclusions_v1/sources/atbam.txt',atbam_pages='265–267',scope='现有数值适配的长度与接收接口扩展；不声称原论文全流程复现认证'))
csvout(I/'接口核对清单.csv',interfaces)
ib='<p>三种水印算法的消息长度与必要提取接口已核对，并新增独立版本实现。ATBaM已用于本批Dry Bean容量实验；NSHGW和Dataset-DWT的预测、海温适配目前完成合成验证。</p>'+table(interfaces)+'<h2>删除和截取接口的条件</h2><p>接收端只读取保留值、原坐标、公开模式、固定参数和原生辅助信息，不读取原始数值或真实消息。原始候选掩码必须事先登记；如果原实验未保存为公开模式，需要将新增辅助信息写入新的比较条件，不能借接口修复静默加入。</p><p>本轮没有重新执行旧删除、截取或失败条件，当前攻击汇总中的缺口保持原状。合成检查证明这些接口在所测机制下可工作，尚不能替代逐数据集的真实条件验证。</p><p><a href="interface_audit.json">核对记录</a> · <a href="synthetic_tests.json">变长与64位等价检查</a> · <a href="structural_synthetic_tests.json">结构缺失接收检查</a></p>'
(I/'优先接口核对与补齐.html').write_text(page('ATBaM、NSHGW与Dataset-DWT接口核对',ib))
# Excel with Chinese labels, filter and frozen header; numeric values remain numeric.
w=Workbook();w.remove(w.active)
for name,records in [('Dry Bean容量',summary),('逐长度结果',detail),('HTRU2对照',comparison),('按长度筛选',choice),('接口核对',interfaces)]:
 sh=w.create_sheet(name);keys=list(records[0]);sh.append(keys)
 for row in records:sh.append([row[k] for k in keys])
 sh.freeze_panes='A2';sh.auto_filter.ref=sh.dimensions
 for cell in sh[1]:cell.font=Font(name='微软雅黑',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='234b63');cell.alignment=Alignment(wrap_text=True)
 for j,k in enumerate(keys,1):sh.column_dimensions[get_column_letter(j)].width=42 if any(v in k for v in ['结论','长度','来源','说明','完成','发现','验证','范围','后续']) else 24
 for row in sh.iter_rows(min_row=2):
  for cell in row:
   cell.font=Font(name='微软雅黑',size=10);cell.alignment=Alignment(vertical='top',wrap_text=True)
   if isinstance(cell.value,float):cell.number_format='0.00000000'
  sh.row_dimensions[row[0].row].height=72 if name=='接口核对' else 42
w.save(O/'DryBean容量与HTRU2对照.xlsx');re=load_workbook(O/'DryBean容量与HTRU2对照.xlsx',read_only=True);assert re['逐长度结果'].max_row==69
text='在固定失真预算与字段约束下，本研究对Dry Bean的模型输入用途开展了有效消息容量评价。QIM、HGW和NSHGW在已测1024位消息下仍可完整恢复；WATERMILL的已测最大合格长度为512位，Li-T、Li2005、SDHSW和ATBaM为256位，Farfoura为64位。与HTRU2已有结果相比，部分水印算法的合格消息长度发生变化，说明容量依据需要结合具体数据与配置给出。上述结果限定于已测消息长度和无攻击条件；新增长度的用途保持尚待评价。'
(O/'中期报告可用表述.txt').write_text(text+'\n')
tracked=['scripts/rp1/atbam_capacity_v1.py','scripts/rp1/task_supplement_capacity_v2.py','scripts/rp1/priority_structural_receivers_v2.py','scripts/rp1/test_priority_structural_v2.py','reports/rp1_core_conclusions_v1/sources/atbam.txt']
save(I/'source_manifest.json',{p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in tracked})
print(O/'DryBean容量实验结果.html')
