"""Independent read-only checks of saved scores and published tables."""
import csv,hashlib,json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_qns_deletion_reextraction_20261115_v5';TABLES=ROOT/'reports/rp1_three_tables_20261115_v7'
def read(p):return json.loads(Path(p).read_text())
checks=0
for name in ['run_manifest.json','result_manifest.json']:
 for p,h in read(OUT/name)['files'].items():
  assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p;checks+=1
main=read(OUT/'main_results.json');old=read(ROOT/'reports/rp1_htru2_robustness_20261115_v2/main_results.json')
assert len(main)==380 and len({(r['method'],r['attack'],r['level']) for r in main})==380
changed=[(a,b) for a,b in zip(main,old) if a!=b];assert len(changed)==10
assert sum(r['attack']!='baseline' for r in main)==361
for a,b in changed:
 assert a['attack']==b['attack']=='delete_random' and a['method'] in ['QIM-grouped64-v2','NSHGW-k1-v7']
 assert a['previous_source']==b['source'] and a['recovery']==read(ROOT/a['source'])['recovery'];checks+=2
for r in main:
 rec=r['recovery'];assert rec['ber']==rec['errors']/rec['information_bits'];checks+=1
csvrows=list(csv.DictReader((OUT/'HTRU2_鲁棒性修正明细.csv').open(encoding='utf-8-sig')));assert len(csvrows)==380
wb=load_workbook(OUT/'HTRU2_鲁棒性修正汇总.xlsx',read_only=True,data_only=True)
excel=[dict(zip(next(wb['全部结果'].values),r)) for r in list(wb['全部结果'].values)[1:]]
for r,c,e in zip(main,csvrows,excel):
 for row in [c,e]:
  assert row['算法']==r['method'] and row['攻击']==r['attack'] and float(row['强度'])==r['level'] and float(row['BER'])==r['recovery']['ber'];checks+=4
wb.close()
a=read(TABLES/'三表内容与汇总.json');b=read(ROOT/'reports/rp1_three_tables_20261115_v6/三表内容与汇总.json')
unchanged=['tasks','task_details','supplemental','protection_summary','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','planned']
for key in unchanged:assert a[key]==b[key],key;checks+=1
assert a['htru2_robustness']==read(OUT/'display_summary.json')
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k in ['href','src'] and v:self.links.append(v)
links=0
for root in [OUT,TABLES]:
 for p in root.glob('*.html'):
  parser=Links();parser.feed(p.read_text())
  for v in parser.links:
   u=urlsplit(v)
   if u.scheme or not u.path:continue
   target=(p.parent/unquote(u.path)).resolve();assert target.exists(),(p,v);links+=1
for attack in ['delete_random','noise','quantization']:
 for kind in ['modified','zero']:
  for ext in ['png','pdf']:assert (OUT/f'figures/{attack}_{kind}.{ext}').stat().st_size>1000;checks+=1
verification=dict(status='PASS',checks=checks,valid_local_links=links,corrected_rows=10,unchanged_rows=370,attack_conditions=361,baseline_references=19,unchanged_utility_sections=unchanged,new_extractions_during_verification=0)
(OUT/'delivery_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(verification,ensure_ascii=False))
