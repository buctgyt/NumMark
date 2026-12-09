"""Read-only checks of published scores, source hashes and links."""
import csv,hashlib,json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit,unquote
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_farfoura_utility_20261115_v1';TABLE=ROOT/'reports/rp1_three_tables_20261115_v9'
def read(p):return json.loads(p.read_text())
checks=0
def check(value,label):
 global checks
 assert value,label
 checks+=1
for manifest in [OUT/'run_manifest.json',OUT/'result_manifest.json',TABLE/'source_manifest.json']:
 for p,h in read(manifest)['files'].items():check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p)
s=read(OUT/'summary.json');d=read(OUT/'display_summary.json')
check(s['new_prediction_calls']==3 and s['new_training']==s['new_embedding']==s['new_extraction']==s['new_attacks']==0,'execution counts')
for row,r in zip(d['rows'],s['results']):
 check(row['水印宏F1']==r['metrics']['macro_f1'],'macro F1 value')
 check(row['宏F1下降（百分点）']==r['macro_f1_drop_pp']==0,'macro F1 delta')
 check(row['准确率下降（百分点）']==r['accuracy_drop_pp']==0,'accuracy delta')
 check(row['预测改变（条）']==r['prediction_changed_count']==0,'unchanged predictions')
 check((OUT/r['family']/'started.json').exists() and not (OUT/r['family']/'exception.json').exists(),'single completed condition')
with (OUT/'Farfoura新版本_用途评分.csv').open(encoding='utf-8-sig',newline='') as f:cr=list(csv.DictReader(f))
check(len(cr)==3,'CSV count')
for a,b in zip(cr,d['rows']):
 for k,v in b.items():check(a[k]==str(v),'CSV values')
for p,sheet,expected in [(OUT/'Farfoura新版本_保护与用途结果.xlsx','分类用途',d['rows']),(TABLE/'实验结果汇总表.xlsx','Farfoura新版本用途',d['rows']),(TABLE/'三张表_统一工作簿.xlsx','Farfoura新版本用途',d['rows'])]:
 wb=load_workbook(p,read_only=True,data_only=True);values=list(wb[sheet].values);check(values[0]==tuple(expected[0]),'Excel headers');check(len(values)==4,'Excel rows')
 for a,b in zip(values[1:],expected):
  for x,y in zip(a,b.values()):check(abs(x-y)<1e-14 if isinstance(y,float) else x==y,'Excel values')
 wb.close()
old=read(ROOT/'reports/rp1_three_tables_20261115_v8/三表内容与汇总.json');new=read(TABLE/'三表内容与汇总.json')
for key in ['metrics','supplemental','task_details','protection_summary','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','planned']:check(new[key]==old[key],key+' original evidence unchanged')
check(new['farfoura_utility']==d,'table new evidence')
check(read(TABLE/'verification.json')['formal_classification_scores_all_versions']==579,'579 scores across versions')
check(read(OUT/'verification.json')['status']=='PASS','experiment verification')
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,tag,attrs):
  self.links.extend(v for k,v in attrs if k in ['href','src'] and v)
links=0
for p in [OUT/'Farfoura新版本_保护与用途结果.html',*TABLE.glob('*.html')]:
 h=Links();h.feed(p.read_text())
 for link in h.links:
  u=urlsplit(link)
  if u.scheme or u.netloc or not u.path:continue
  check((p.parent/unquote(u.path)).exists(),link);links+=1
report=dict(status='PASS',checks=checks,local_links=links,old_results_unchanged=True,models_unchanged=True,new_utility_scores=3,reused_control_scores=3,verification_predict_calls=0,verification_extractions=0,formal_classification_scores_all_versions=579)
(OUT/'delivery_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report))
