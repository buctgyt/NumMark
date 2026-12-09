from pathlib import Path
import csv,json,hashlib,collections,math
from html.parser import HTMLParser
from openpyxl import load_workbook
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_rq123_analysis_v1';checks=[]
def ck(name,ok):checks.append({'check':name,'passed':bool(ok)});assert ok,name
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
u=rows(R/'reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv');ui={x['用途评分ID']:x for x in u}
a=rows(R/'reports/rp1_stage2_link_audit_v1/攻击结果引用.csv');ai={x['攻击条件ID']:x for x in a}
r=lambda n:rows(O/(n+'.csv'))
pts=r('RQ3逐强度联合结果');keys=set()
for x in pts:
 k=(x['用途评分ID'],x['攻击条件ID']);ck('unique join '+str(k),k not in keys);keys.add(k)
 src=ai[x['攻击条件ID']];uu=ui[x['用途评分ID']]
 ck('same carrier '+str(k),src['攻击载体ID']==uu['攻击载体ID']==x['攻击载体ID'])
 ck('valid BER only '+str(k),src['纳入当前有效BER']=='True' and x['攻击BER']==src['原记录BER'])
 ck('preserved utility '+str(k),x['性能变化']==uu['性能变化'] and x['输出变化']==uu['输出变化'])
ck('joined unique attack count',len({x['攻击条件ID'] for x in pts})==5805)
ck('joined score count',len({x['用途评分ID'] for x in pts})==330)
ck('rank group count',len(r('RQ1同预算排序'))==59)
ck('rank counterexamples',sum(int(x['较低失真反而输出变化较大对数'])>0 for x in r('RQ1同预算排序'))==47)
paired=r('RQ2全部用途配对');tour=[x for x in paired if x['数据集']=='Tourism']
ck('complete Tourism pairs',len(tour)==15 and all(x['同一保护产物']=='True' for x in tour))
ck('Tourism opposite direction',sum(float(x['S1性能变化'])*float(x['S2性能变化'])<0 for x in tour)==7)
ck('Tourism outputs',all(float(x['S2输出变化'])>float(x['S1输出变化']) for x in tour))
ck('pair partition',2*len(paired)+len(r('RQ2未配对记录'))+sum(x['用途阶段']=='S3' for x in u)==791)
for x in r('RQ3同条件配置对照'):
 n=int(x['可比较已测配置数']);ck('pair denominator',int(x['配置对数'])==n*(n-1)//2)
 ck('exclusive comparison outcomes',sum(int(x[k]) for k in ['较低BER同时较小输出变化对数','较低BER同时较大输出变化对数','至少一个维度并列对数'])==int(x['配置对数']))
for name in ['source_manifest.json','attack_bits_source_manifest.json']:
 for f,h in json.loads((O/name).read_text()).items():ck('unchanged source '+f,hashlib.sha256((R/f).read_bytes()).hexdigest()==h)
d=json.loads((O/'attack_bits_diagnostic_verification.json').read_text())
ck('all saved bits included',sum(d['output_states'].values())==6510)
ck('constant output details',len(r('RQ3保存提取位诊断'))==235+65+178)
w=load_workbook(O/'RQ1_RQ3完整分析.xlsx',read_only=True,data_only=True)
ck('workbook joint rows',w['RQ3逐强度联合结果'].max_row==len(pts)+1)
ck('workbook diagnostic rows',w['RQ3保存提取位诊断'].max_row==479)
ck('workbook cases',w['RQ1案例逐样本解释'].max_row==4)
sheet_count=len(w.sheetnames);w.close()
result={'status':'passed','checks':len(checks),'excel_sheets':sheet_count,'scope':'源表连接、去重、配对分母、关键结论、保存位诊断、Excel与源哈希；探索性分析，无显著性或因果结论。','new_embedding':0,'new_extraction':0,'new_training':0,'new_prediction':0,'new_attacks':0,'parameter_selection':'deferred','figure_review':'已目视检查用途对照和攻击热图；修正用途图图例遮挡。'}
(O/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
class Links(HTMLParser):
 def handle_starttag(self,t,attrs):
  for k,v in attrs:
   if (t=='a' and k=='href') or (t=='img' and k=='src'):
    if not v.startswith(('http','#')):assert (O/v).exists(),v
Links().feed((O/'RQ1—RQ3分析结果与研究结论.html').read_text())
print(json.dumps(result,ensure_ascii=False))
