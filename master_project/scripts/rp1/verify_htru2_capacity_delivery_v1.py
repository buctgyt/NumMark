"""Cross-check current research tables against the capacity delivery and prior research values."""
from pathlib import Path
import json
import hashlib
from html.parser import HTMLParser
from urllib.parse import unquote,urlsplit
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_htru2_capacity_20261115_v1'
TABLE=ROOT/'reports/rp1_three_tables_20261115_v12'
def read(p):return json.loads(p.read_text())
checks=0
def ck(v,label):
    global checks
    assert v,label
    checks+=1
new=read(TABLE/'三表内容与汇总.json');old=read(ROOT/'reports/rp1_three_tables_20261115_v11/三表内容与汇总.json');cap=read(OUT/'display_summary.json')
ck(new['htru2_capacity']==cap,'capacity content')
for k in ['tasks','task_details','supplemental','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','farfoura_utility','protection_summary','planned','htru2_robustness']:
    ck(new[k]==old[k],'prior values changed: '+k)
for a,b in zip(old['metrics'],new['metrics']):
    if 'P11' in a['指标']:
        ck({k:v for k,v in a.items() if k!='怎样读结果'}=={k:v for k,v in b.items() if k!='怎样读结果'},'capacity definition unchanged')
        ck('99' in b['怎样读结果'],'capacity status updated')
    else:ck(a==b,'other metric changed')
ck(read(TABLE/'verification.json')['formal_classification_scores_all_versions']==579,'classification count')
ck(read(OUT/'verification.json')['status']=='PASS','capacity verification')
for p,h in read(TABLE/'source_manifest.json')['files'].items():
    ck(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'table source hash '+p)
for filename in ['实验结果汇总表.xlsx','三张表_统一工作簿.xlsx']:
    wb=load_workbook(TABLE/filename,read_only=True,data_only=True)
    for sheet,expected in [('HTRU2容量结论',cap['summary']),('HTRU2容量99条件',cap['details'])]:
        vals=list(wb[sheet].values)
        ck(len(vals)==len(expected)+1,'workbook rows')
        for actual,row in zip(vals[1:],expected):
            for a,b in zip(actual,row.values()):
                ck(abs(a-b)<=1e-12*max(1,abs(b)) if isinstance(b,float) else a==b,'workbook value')
    wb.close()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in ['href','src'] and v)
links=0
for folder in [OUT,TABLE]:
    for p in folder.glob('*.html'):
        parser=Links();parser.feed(p.read_text())
        for v in parser.links:
            u=urlsplit(v)
            if u.scheme or not u.path:continue
            ck((p.parent/unquote(u.path)).resolve().exists(),f'broken link {p}: {v}');links+=1
result={'status':'PASS','checks':checks,'local_links':links,'current_tables':'v12','prior_robustness_and_utility_values_unchanged':True}
(OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
