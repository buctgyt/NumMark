"""Render completed read-only checks and explicitly scoped source-code trace evidence."""
from pathlib import Path
import csv,json,hashlib,collections,html
from openpyxl import Workbook,load_workbook
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_stage2_link_audit_v1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(n):
 with (O/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def export(n,rs):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  keys=list(dict.fromkeys(k for r in rs for k in r)) or ['对象','缺口','说明']
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
s=read(O/'summary.json');assert s['failed_checks']==0 and s['gaps']==0
# Clear stale diagnostic CSV left by intermediate schema discovery.
export('待核查项',[])
u=rows('用途保护攻击联合表');fail=rows('无攻击未通过条件');att=rows('攻击结果引用');hr=rows('文件哈希核验')
cpath=R/'reports/rp1_research_framework_stage1_v1/攻击载体索引.csv'
with cpath.open(encoding='utf-8-sig') as f:ci={x['攻击载体ID']:x for x in csv.DictReader(f)}
routes={
 'rp1_k4_mhw_20261115_v1':('run_k4_mhw_domain_v1.py','sst.npy',"calculate(region,saved,p/'utility')",'保存重读sst.npy后交给固定海洋热浪识别程序'),
 'rp1_mhw_nine_20261117_v1':('run_mhw_nine_v1.py','sst.npy',"m.calculate(c['region'],saved.T,p/'utility')",'读取sst.npy，经登记转置恢复时间×格点布局后交给固定程序'),
 'rp1_task_supplement_20261116_v1':('run_task_supplement_v1.py','watermarked.npy',"delivered=np.load(p/'watermarked.npy')",'保存watermarked.npy；海温按登记布局转置，电力将同一路径交给预测器'),
 'rp1_k3_reconstruction_20261115_v1':('run_k3_reconstruction_v1.py','observations.npy',"evaluate(received,p/'utility')",'重读observations.npy后交给固定POD重建'),
 'rp1_k3_twelve_20261117_v1':('run_k3_twelve_v1.py','observations.npy',"k.evaluate(saved,p/'utility')",'重读observations.npy后交给固定POD重建'),
 'rp1_k2_watermark_s1_20261115_v2_gpu':('run_k2_watermark_s1_v2_gpu.py','history.npy',"pred=prediction(p/'history.npy',prediction_path)",'读取history.npy；相同float32输入按登记哈希复用预测'),
 'rp1_k2_training_20261116_v1':('run_k2_training_v1.py','train.npy',"inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')",'读取train.npy构造训练任务，相同输入按登记数组哈希复用'),
 'rp1_farfoura_classification_completion_20261117_v1':('run_farfoura_classification_completion_20261117_v1.py','watermarked.npy',"np.save(dest/'watermarked.npy',saved)",'carrier.csv验证后的saved数组另存watermarked.npy，同一saved用于S1预测或S2训练'),
 'rp1_farfoura_utility_20261115_v1':('run_farfoura_utility_v1.py','watermarked.npy',"y=np.load(source/'baseline/watermarked.npy')",'读取保护批次baseline/watermarked.npy，原始固定模型对该数组预测'),
}
trace=[]
for x in u:
 if x['转换对照来源']=='待核对转换对照位置' and x['算法']=='QIM':
  x['转换对照来源']='不适用：分组QIM直接嵌入，无独立精度转换步骤；见run_k1_qim_grouped_v2.py:222'
 cid=x['攻击载体ID']
 if not cid or '待补核' not in x['载体关联核验']:continue
 group=x['结果来源'].split('/')[1];stage=x['用途阶段']
 route=routes.get(group)
 if group in ['rp1_forecast_five_20261116_v1','rp1_forecast_four_20261117_v1']:
  typ='five' if 'five' in group else 'four'
  route=(f'run_forecast_{typ}_s1_v1.py','history.npy',"wi=predict(c,y,p/'history.npy')",'读取history.npy并传递同一路径给预测器') if stage=='S1' else (f'run_electricity_{typ}_s2_v1.py','train.npy',"inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')",'读取train.npy构造训练任务；原始评价输入保持不变')
 if group=='rp1_training_supplement_20261116_v1':
  route=('run_training_supplement_v1.py','train.npy',"inp=condition/('train.npy' if role=='watermark' else 'conversion.npy')",'训练任务按train.npy数组哈希登记与复用；wrapper调用既有训练入口')
 assert route,(group,cid)
 script,basename,needle,note=route;f=R/'scripts/rp1'/script;lines=f.read_text().splitlines()
 matching=[i for i,l in enumerate(lines,1) if needle in l];assert matching,script
 cp=R/ci[cid]['含水印数据文件'];assert cp.name==basename,(cid,cp,basename)
 assert cp.is_file() and sha(cp)==ci[cid]['登记载体SHA256']
 x['载体关联核验']='冻结载体文件一致；用途读取路径经代码核对'
 x['用途读取依据']='scripts/rp1/'+script+':'+str(matching[0])
 trace.append({'用途评分ID':x['用途评分ID'],'攻击载体ID':cid,'数据集':x['数据集'],'作用阶段':stage,'实际载体文件':str(cp.relative_to(R)),'载体SHA256':ci[cid]['登记载体SHA256'],'执行代码':'scripts/rp1/'+script,'行号':matching[0],'代码SHA256':sha(f),'读取及用途处理':note,'核验范围':'保存文件哈希＋执行代码读取路径；没有重新执行模型或程序'})
export('用途保护攻击联合表',u);export('用途输入读取依据',trace)
# Condition-level failure count, avoid duplicating Tourism stage aliases.
unique={x['保护条件ID']:x for x in fail};cause=[]
for (method,why,status),n in sorted(collections.Counter((x['算法'],x['已定位现象或原因'],x['确定程度']) for x in unique.values()).items()):
 cause.append({'算法':method,'已测保护条件数':n,'已定位现象或原因':why,'确定程度':status})
coverage=[]
with (R/'reports/rp1_research_framework_stage1_v1/修改型保护条件索引.csv').open(encoding='utf-8-sig') as f:P=list(csv.DictReader(f))
for ds in dict.fromkeys(x['数据集'] for x in P):
 ps={x['保护条件ID']:x for x in P if x['数据集']==ds}
 us=[x for x in u if x['数据集']==ds];aa=[x for x in att if x['数据集']==ds]
 coverage.append({'数据集':ds,'修改型保护条件':len(ps),'无攻击BER非零':sum(x['保护检查结果']=='无攻击BER非零' for x in ps.values()),'BER为零但嵌入未完成':sum(x['保护检查结果']=='原生嵌入未完成' for x in ps.values()),'通过保护检查条件':sum(x['保护检查结果']=='通过' for x in ps.values()),'正式用途评分':len(us),'关联攻击的用途评分':sum(bool(x['攻击载体ID']) for x in us),'修改型攻击载体':len({x['攻击载体ID'] for x in us if x['攻击载体ID']}),'全部攻击条件':len(aa),'有效BER记录':sum(x['纳入当前有效BER']=='True' for x in aa)})
export('评价覆盖表',coverage);export('无攻击原因汇总',cause)
status=[{'状态':k,'条件数':v} for k,v in collections.Counter(x['状态'] for x in att).items()]
export('攻击结果状态',status)
# Evidence limitations and follow-up are part of the deliverable.
limits=[
 {'事项':'核验范围','结论':'源记录指标、保存预测改变数、保存提取位评分、冻结载体和依赖哈希、用途读取路径；不等于重新复现所有算法原论文。'},
 {'事项':'转换对照','结论':'单列原始→转换→含水印结果来源；QIM没有独立转换步骤。总影响不减去转换影响后冒充总影响。此次未重新计算全部转换预测或领域输出。'},
 {'事项':'无攻击误码归因','结论':'有保存的中间位或诊断时说明具体环节；没有直接证据的保留待核查。不统一归因为强度不足，也不从误码断言原算法普遍无效。'},
 {'事项':'用途结论范围','结论':'用途结论限于无攻击BER=0、载体约束通过及原生嵌入完整的条件。失败条件完整保留，不因无用途评分从保护总表删除。'},
 {'事项':'攻击和用途关联','结论':'攻击后的BER关联攻击前用途表现；本轮未产生攻击后用途结果，不声称攻击后任务保持。'},
 {'事项':'单条件一次','结论':'读取保存提取位重新计数不属于重新提取；没有新嵌入、提取、训练、预测或攻击。'},
 {'事项':'计数口径','结论':'548条阶段记录对应528个修改型保护条件；Tourism两用途共用20份保护产物。无攻击误码117条阶段记录对应112个保护条件。'},
 {'事项':'零水印','结论':'本轮攻击范围20条零水印登记，与187份修改型载体分列；不把原始用途证据重复计为新评分。'},
 {'事项':'参数选择','结论':'按用户要求暂缓，保留已有参数和比较限制，不进行事后调参。'},
]
export('解释范围与后续核查',limits)
def table(rs):
 return '<table><tr>'+''.join('<th>'+html.escape(str(k))+'</th>' for k in rs[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rs)+'</table>' if rs else '<p>无。</p>'
final={**s,'status':'passed_with_scoped_cause_findings','utility_attack_links':330,'modified_attack_carriers':187,'zero_attack_registrations':20,'direct_input_hash_links':210,'file_and_code_path_links':len(trace),'distinct_recorded_hash_files':len(set(x['文件'] for x in hr)),'no_attack_cause_status':dict(collections.Counter(x['确定程度'] for x in unique.values())),'limitations':limits}
(O/'verification.json').write_text(json.dumps(final,ensure_ascii=False,indent=2))
title='结果关联核验与无攻击误码说明'
body='<html lang="zh-CN"><meta charset="utf-8"><title>'+title+'</title><style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;margin:30px;color:#222}h1,h2{color:black}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}th{background:#edf2f6}p{max-width:1100px}details{margin:20px 0}</style><h1>'+title+'</h1><p>已完成现有结果的关联核验，并整理无攻击未通过条件。791项用途评分均已回到源记录核对，其中330项关联187份修改型含水印数据；20条零水印登记单列。下一步可以按三个研究问题分析这些结果。参数选择依据暂缓。</p><p>本轮检查未发现所核对的数值或冻结哈希不一致。112个修改型保护条件无攻击BER非零，另有8个条件BER为零但原生嵌入未完成。无攻击误码的发生环节已有部分直接证据，未查明项保留，不强行归因。</p><p><a href="结果关联核验与无攻击误码说明.xlsx">下载Excel完整表</a> · <a href="verification.json">核验范围与统计</a></p><h2>六套数据覆盖</h2>'+table(coverage)+'<h2>关联核验依据</h2><p>210项用途评分具有直接输入文件哈希对应；其余120项核对了冻结载体文件和执行代码读取路径。两种依据在联合表中分别标注。6510项有效攻击BER逐项比对源记录，并使用保存的提取位核对误码计数，没有重新执行提取。分类输出变化核对了保存的逐样本预测。</p><h2>无攻击误码应如何解释</h2><p>无攻击BER非零说明当前数据、实现和配置没有完整恢复消息。原因分析必须针对具体条件，不能把本地适配的表现推广为原算法的一般性质。消息位未覆盖、没有符合条件的嵌入值、原生后处理改变正确位均有保存证据；搜索未完成仅是已确认现象，还不能解释全部误码。</p>'+table(cause)+'<p>部分Zhou2007和Sardroudi2010条件保存的后处理前信息位与原消息一致，paper_bits与最终评分相符，但后处理改变了消息位。本报告保留原生最终信息位及其BER，不通过删去后处理替换结果。该现象提示需要说明消息表示与原生恢复假设的适配范围，尚不能据此断言原方法无效。</p><h2>攻击缺项与异常</h2>'+table(status)+'<p>执行异常、不支持和历史重分组诊断不作为有效BER；缺项不填零，不自动重试。</p><h2>用途筛选与结论范围</h2>'+table(limits)+'<details><summary>展开：全部无攻击未通过条件（含Tourism阶段引用）</summary>'+table(fail)+'</details><details><summary>展开：用途输入读取依据</summary>'+table(trace)+'</details></html>'
(O/(title+'.html')).write_text(body)
tabs={'评价覆盖':coverage,'无攻击原因汇总':cause,'无攻击未通过条件':fail,'用途保护攻击联合表':u,'用途输入读取依据':trace,'攻击结果引用':att,'攻击结果状态':status,'解释范围与后续核查':limits}
wb=Workbook();wb.remove(wb.active)
for name,rs in tabs.items():
 ws=wb.create_sheet(name);ks=list(dict.fromkeys(k for r in rs for k in r));ws.append(ks)
 for r in rs:ws.append([r.get(k) for k in ks])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(60,max(14,len(str(col[0].value))*2))
wb.save(O/(title+'.xlsx'))
wb=load_workbook(O/(title+'.xlsx'),read_only=True)
for name,rs in tabs.items():assert wb[name].max_row==len(rs)+1
wb.close()
# Small machine-readable handoff; frozen input/results untouched.
(R/'configs/rp1/research_stage2_audit_current.json').write_text(json.dumps({'entry':str((O/(title+'.html')).relative_to(R)),'workbook':str((O/(title+'.xlsx')).relative_to(R)),'verification':str((O/'verification.json').relative_to(R)),'parameter_selection':'deferred_by_user','scope':'只读核验与原因证据整理；无新实验'},ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in final.items() if k!='limitations'},ensure_ascii=False))
