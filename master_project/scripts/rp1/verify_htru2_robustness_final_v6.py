"""Read-only publication consistency checks; never invokes extraction or fitting."""
import csv,hashlib,json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_farfoura_robustness_20261115_v2'
TABLE=ROOT/'reports/rp1_three_tables_20261115_v8'
OLD=ROOT/'reports/rp1_qns_deletion_reextraction_20261115_v5'
def read(p):return json.loads(p.read_text())
checks=0
def check(ok,label):
 global checks
 assert ok,label
 checks+=1
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for manifest in [OUT/'run_manifest.json',OUT/'result_manifest.json']:
 for p,h in read(manifest)['files'].items():check(sha(ROOT/p)==h,p)
for p,snapshot in read(OUT/'run_manifest.json')['historical_mutable_files'].items():check(sha(ROOT/snapshot['snapshot'])==snapshot['prior_sha256'],p+' prior copy')
old=read(OLD/'main_results.json');new=read(OUT/'main_results.json');archived=read(OUT/'archived_farfoura_v7_results.json')
check(len(new)==380,'380 rows');check(len({r['method'] for r in new})==19,'19 methods')
check(len({(r['method'],r['attack'],r['level']) for r in new})==380,'unique conditions')
check(sum(r['attack']!='baseline' for r in new)==361,'361 attacks')
check(archived==[r for r in old if r['method']=='Farfoura-PEE-k1-v7'],'old Farfoura retained')
for a,b in zip(old,new):
 if a['method']!='Farfoura-PEE-k1-v7':check(a==b,'other result unchanged')
 else:
  check(b['method']=='Farfoura-rowwise64-v2','new Farfoura profile')
  check(b['recovery']==read(ROOT/b['source'])['recovery'],'new native score')
 check(b['recovery']['ber']==b['recovery']['errors']/b['information_bits'],'BER')
with (OUT/'HTRU2_最终鲁棒性明细.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
check(len(rows)==380,'CSV rows')
for a,b in zip(rows,new):
 check(a['算法版本']==b['method'] and a['攻击']==b['attack'] and float(a['强度'])==b['level'] and float(a['BER'])==b['recovery']['ber'],'CSV value')
wb=load_workbook(OUT/'HTRU2_鲁棒性最终汇总.xlsx',read_only=True,data_only=True);ws=wb['全部结果'];values=list(ws.values)
check(len(values)==381,'Excel rows')
for a,b in zip(values[1:],rows):check(list(a)==[float(v) if k in ['强度','实际保留比例','BER'] else int(v) if k in ['信息位','误码数','擦除数'] else v for k,v in b.items()],'Excel/CSV consistency')
wb.close()
prior=read(ROOT/'reports/rp1_three_tables_20261115_v7/三表内容与汇总.json');current=read(TABLE/'三表内容与汇总.json')
for k in ['supplemental','tasks','task_details','protection_summary','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','planned']:check(prior[k]==current[k],k+' unchanged')
class Links(HTMLParser):
 def __init__(self):super().__init__();self.targets=[]
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k in ('src','href') and v:self.targets.append(v)
links=0
for p in [OUT/'HTRU2_鲁棒性最终汇总.html',*TABLE.glob('*.html')]:
 parser=Links();parser.feed(p.read_text())
 for v in parser.targets:
  u=urlsplit(v)
  if u.scheme or u.netloc or not u.path:continue
  check((p.parent/unquote(u.path)).exists(),str(p)+': '+v);links+=1
for kind in ['modified','zero']:
 for attack in ['delete_random','noise','quantization']:
  for ext in ['png','pdf']:check((OUT/'figures'/f'{attack}_{kind}.{ext}').stat().st_size>1000,'figure')
check(read(OUT/'verification.json')['status']=='PASS','run verification')
check(read(TABLE/'verification.json')['status']=='PASS','table verification')
result=dict(status='PASS',checks=checks,local_links=links,methods=19,attacks=361,baseline_conditions=19,unchanged_other_rows=360,archived_previous_farfoura_rows=20,unchanged_task_and_utility_tables=True,new_extractions=0,new_experiments=0)
(OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result))
