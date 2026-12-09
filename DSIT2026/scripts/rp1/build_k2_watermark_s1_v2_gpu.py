"""Leader-facing configuration and results, rendered without executing experiments."""
from pathlib import Path
from html import escape
import csv,json,os
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
ROOT=Path(__file__).resolve().parents[2];C=json.loads((ROOT/'configs/rp1/k2_watermark_s1_v2_gpu.json').read_text());OUT=ROOT/C['output'];BASE=ROOT/C['baseline_output'];OUT.mkdir(exist_ok=True)
def load(p):return json.loads(p.read_text())
def e(v):return escape(str(v))
def link(path,label):return '<a href="'+e(os.path.relpath(ROOT/path,OUT))+'">'+e(label)+'</a>'
def table(headers,rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
run=load(OUT/'run_summary.json') if (OUT/'run_summary.json').exists() else None
verified=(OUT/'independent_verification.json').exists()
base=load(BASE/'baseline_quality.json') if (BASE/'baseline_quality.json').exists() else None
clean=load(OUT/'clean_control/scores.json') if (OUT/'clean_control/scores.json').exists() else None
rows=[]
for spec in C['methods']:
 for alpha in C['alphas']:
  p=OUT/'conditions'/spec['id']/('a'+format(alpha,'g'))/'result.json'
  if not p.exists():
   failed=p.parent/'failed.json';state='执行异常，未重试' if failed.exists() else '待执行'
   row=[spec['label'],alpha,'未产生','未产生','未评价','未评价',state]
  else:
   r=load(p);u=r['utility'];gate=r['utility_gate']['eligible']
   state='已完成用途评价' if u else ('等待预测' if gate else ('不进入用途：BER非零' if r['recovery']['ber'] else '不进入用途：载体约束不通过'))
   if r['status']=='utility_error':state='用途预测异常，未重试'
   row=[spec['label'],alpha,r['recovery']['ber'],r['input_checks']['nrmse'],u['mean_series_rmse'] if u else '未评价',u['rmse_relative_increase_percent'] if u else '未评价',state]
  rows.append(row)
headers=['水印算法','强度α','无攻击BER','实际NRMSE','预测平均RMSE','RMSE相对增加（%）','状态']
status='24个条件已登记，等待DeepAR原始基线完成' if not (OUT/'batch_started.json').exists() else '首批实验运行中'
if (OUT/'pipeline_failed.json').exists():status='执行遇到异常；已有结果保留，未自动重试'
if run:status=f"保护检查完成{run['protection_completed']}/24个；用途评分完成{run['utility_completed']}个"+('，已通过独立核验' if verified else '，待核验')
css='body{margin:0;background:#f3f5f7;color:#202b36;font:16px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1260px;margin:auto;padding:24px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:9px;padding:22px;margin-bottom:18px}h1{font-size:27px;color:#111}h2{font-size:21px;color:#111}table{width:100%;border-collapse:collapse}td,th{border:1px solid #dce3e9;padding:11px;text-align:left;vertical-align:top}th{background:#edf2f6}.scroll{overflow:auto}a{color:#175e91}summary{cursor:pointer;font-weight:bold}p{margin:10px 0}@media(max-width:650px){main{padding:10px}header,section,details{padding:15px}table{min-width:800px}}'
body='<header><h1>DeepAR：首批水印模型输入用途实验</h1><p><b>要回答：</b>给历史负荷嵌入水印后，同一个DeepAR模型预测未来一周的误差增加多少？</p><p><b>本批安排：</b>8种水印、3档强度，共24个条件；只做模型输入用途。模型保持固定，不重新训练。</p><p><b>当前状态：</b>'+e(status)+'</p></header>'
body+='<section><h2>原始基线与用途对照</h2>'+table(['对象','平均RMSE','作用'],[
 ['论文DeepAR','477.99','确定下游模型的依据'],
 ['本轮作者协议DeepAR',format(base['models']['deepar']['mean_series_rmse'],'.4f') if base else '训练中','核对原始模型复现水平'],
 ['本批干净输入对照',format(clean['mean_series_rmse'],'.4f') if clean else '待预测','水印用途比较的共同分母；同一个已训模型，固定预测随机数'],
 ['周周期参照','489.3316','复用已有结果，说明原始预测表现']])+'<p>DeepAR输出含随机采样。原始作者运行没有保存预测前的随机状态，因此本批新增一次干净输入预测，统一固定预测随机数；水印输入与转换对照均沿用同一设置。没有重训原始模型，也不对多次实验取平均。</p></section>'
body+='<section><h2>首批可执行配置</h2>'+table(['项目','规定'],[
 ['数据与任务','Electricity Hourly，321个客户；根据已观测负荷预测未来168小时'],
 ['水印作用位置','每个客户预测前的751小时负荷；客户ID、时间顺序、未来真实目标不变'],
 ['共同候选单元','原始负荷大于该客户训练标准差的5%；零值和接近零值保持原样'],
 ['水印算法','QIM、Li-T、ATBaM、Li2005、Zhang2011、Gort2017、Huang2009、DCT2010'],
 ['消息与强度','同一64位原始消息和密钥；α=0.001、0.01、0.05'],
 ['预算','逐单元变化不超过α×客户训练标准差，整体NRMSE不超过α'],
 ['先做保护检查','嵌入、保存重读、原生提取；BER=0且数据约束通过后才预测'],
 ['用途评分','平均RMSE相对干净对照的增加；正值表示误差增加，负值表示该固定评价周误差减小'],
 ['转换对照','单列数值格转换的影响；完全相同的模型输入共用一次预测'],
 ['本批边界','每条件一次；无攻击，不重训DeepAR，不开展容量和保留比例实验']])+'</section>'
body+='<section><h2>逐条件结果</h2>'+table(headers,[[format(v,'.6g') if isinstance(v,float) else v for v in row] for row in rows])+'</section>'
body+='<details><summary>数值适配、输入范围与辅助信息</summary><p>载体按“客户—时间—负荷”组织为数值记录。工作值为负荷除以该客户原始训练标准差；嵌入后还原原单位。固定候选掩码和标准差作为共同公开元数据保存，不保存原始负荷供提取使用。该掩码在所有算法和强度中相同。</p><p>QIM保留64组及组内距离汇聚；其他方法保留已有数值适配的原生机制。ATBaM使用原生paper_bits，其他方法使用已核验的最终信息位。擦除位计入误码，不添加项目纠错或CRC。时序结构专用方法需另行接入，本批不将数值适配称为时序专用论文复现。</p><p>预测仍接收完整26136小时历史，只替换末751小时；这样既保留季节滞后输入，也保留作者实现的时间与序列年龄特征。模型输入转换为原生float32，缓存按完整变化后历史的float32等价性复用。</p><p>'+link('configs/rp1/k2_watermark_s1_v2_gpu.json','固定配置')+' · '+link('scripts/rp1/run_k2_watermark_s1_v2_gpu.py','执行入口')+' · '+link(str((BASE/'电力负荷预测_DeepAR主模型.html').relative_to(ROOT)),'原始DeepAR报告')+'</p></details>'
if (OUT/'public_metadata.json').exists():
 meta=load(OUT/'public_metadata.json');body+='<details><summary>实际覆盖与核验</summary><p>全部历史单元'+str(meta['all_history_cells'])+'个，共同候选'+str(meta['eligible_cells'])+'个，占'+format(100*meta['candidate_fraction'],'.2f')+'%。实际修改数量由各算法决定并逐条件记录。</p>'
 if verified:
  v=load(OUT/'independent_verification.json');body+='<p>保存产物独立核验通过：'+str(v['checks'])+'项检查；未重新嵌入、训练或预测。</p>'+link(str((OUT/'independent_verification.json').relative_to(ROOT)),'核验记录')
 body+='</details>'
(OUT/'DeepAR_首批水印模型输入用途实验.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DeepAR首批水印用途实验</title><style>'+css+'</style><main>'+body+'</main></html>')
with (OUT/'逐条件结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(headers);w.writerows(rows)
wb=Workbook();ws=wb.active;ws.title='首批24条件';ws.append(headers)
for row in rows:ws.append(row)
ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
for col in ws.columns:
 ws.column_dimensions[col[0].column_letter].width=26 if col[0].column==7 else 21
 for cell in col:
  cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1);cell.alignment=Alignment(vertical='top',wrap_text=True)
  if cell.row==1:cell.fill=PatternFill('solid',fgColor='EDF2F6')
for i in range(1,ws.max_row+1):ws.row_dimensions[i].height=34
wb.save(OUT/'DeepAR_首批水印模型输入用途实验.xlsx')
(OUT/'display_summary.json').write_text(json.dumps({'status':status,'headers':headers,'rows':rows,'protection_completed':run['protection_completed'] if run else 0,'utility_completed':run['utility_completed'] if run else 0,'verified':verified},ensure_ascii=False,indent=2)+'\n')
print(status)
