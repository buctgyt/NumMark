"""Read-only cross-format verification; never runs any scientific condition."""
import csv
import hashlib
import json
import math
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_htru2_robustness_closure_20261115_v1'
TABLES = ROOT / 'reports/rp1_three_tables_20261115_v11'
OLD = ROOT / 'reports/rp1_farfoura_robustness_20261115_v2'

def read(p): return json.loads(p.read_text())
checks = 0
def check(value, message):
    global checks
    assert value, message
    checks += 1

data = read(OUT/'main_results.json')
check(data == read(OLD/'main_results.json'), 'Complete frozen score objects changed')
check(len(data)==380, 'row count')
check(sum(r['attack']!='baseline' for r in data)==361, 'attack count')
lookup={(r['method'],r['attack'],r['level']):r for r in data}
check(len(lookup)==380, 'duplicate score keys')
for p, sha in read(OUT/'protected_inputs.json').items():
    check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha, p)

curves=read(OUT/'plot_series.json')
check(len(curves)==57, '19 methods times three attacks')
for c in curves:
    check(c['point_annotations']==[], 'point annotations')
    check(c['levels'][0]==0, 'baseline plotted')
    for level, x, ber in zip(c['levels'], c['x'], c['ber']):
        check(lookup[c['method'],'baseline' if level==0 else c['attack'],level]['recovery']['ber']==ber, 'plot BER mismatch')
        check(x==level*(100 if c['attack']=='delete_random' else 1), 'plot x mismatch')
hu=next(c for c in curves if c['method']=='Hu2009-k1-v7' and c['attack']=='delete_random')
check(hu['ber'][-1]==0 and hu['point_annotations']==[], 'Hu point changed')
check(len(list((OUT/'figures').glob('*.png')))==7, 'PNG count')
check(len(list((OUT/'figures').glob('*.pdf')))==7, 'PDF count')

attack_names={'无攻击':'baseline','随机删除':'delete_random','高斯噪声':'noise','量化舍入':'quantization'}
with (OUT/'HTRU2_最终鲁棒性明细.csv').open(encoding='utf-8-sig',newline='') as f:
    csvrows=list(csv.DictReader(f))
check(len(csvrows)==380, 'CSV count')
wb=load_workbook(OUT/'HTRU2_鲁棒性最终汇总.xlsx',read_only=True,data_only=True)
values=list(wb['380项完整明细'].values)
xlrows=[dict(zip(values[0],r)) for r in values[1:]]
check(len(xlrows)==380, 'Excel count')
for rows in [csvrows, xlrows]:
    for row in rows:
        r=lookup[row['算法版本'],attack_names[row['攻击']],float(row['强度'])]
        check(float(row['BER'])==r['recovery']['ber'], 'CSV/Excel BER')
        check(int(row['误码数'])==r['recovery']['errors'], 'CSV/Excel errors')
        check(int(row['原始信息位数'])==r['information_bits'], 'CSV/Excel bits')
        check(row['来源']==r['source'], 'source reference')
        check((row['展示分组']=='特征退化案例')==(r['method']=='CuiXu2020-k1-v7'), 'diagnostic grouping')
wb.close()

display=read(OUT/'display_summary.json')
newtables=read(TABLES/'三表内容与汇总.json')
oldtables=read(ROOT/'reports/rp1_three_tables_20261115_v10/三表内容与汇总.json')
for key in ['metrics','supplemental','tasks','task_details','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','farfoura_utility','protection_summary','planned']:
    check(newtables[key]==oldtables[key], 'unchanged research values: '+key)
check(newtables['htru2_robustness']['summary']==display['summary'],'shared conclusions')
check(newtables['htru2_robustness']['deletion']==display['deletion'],'shared deletion values')
check(read(TABLES/'verification.json')['formal_classification_scores_all_versions']==579,'utility count')
names={}
for m,a,l in lookup:
    name=m
    for suf in ['-k1-v7','-k1-v8','-k1-v9','-lattice64-v1','-lattice64']: name=name.replace(suf,'')
    names[name]=m
for row in display['deletion']:
    m=names[row['算法']]
    for pct in [10,30,50,70,90]:
        check(row[f'删{pct}%']==lookup[m,'delete_random',pct/100]['recovery']['ber'], 'display deletion')
check(next(r for r in display['deletion'] if r['算法']=='NSHGW')['删90%']==.71875, 'NSHGW final version')
for filename in ['实验结果汇总表.xlsx','三张表_统一工作簿.xlsx']:
    w=load_workbook(TABLES/filename,read_only=True,data_only=True)
    vals=list(w['HTRU2删除BER'].values)
    check([dict(zip(vals[0],r)) for r in vals[1:]]==display['deletion'], 'research workbook sync')
    w.close()

class Links(HTMLParser):
    def __init__(self): super().__init__(); self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['href','src'] and v: self.links.append(v)
links=0
for folder in [OUT,TABLES]:
    for page in folder.glob('*.html'):
        parser=Links(); parser.feed(page.read_text())
        for href in parser.links:
            url=urlsplit(href)
            if url.scheme or not url.path: continue
            check((page.parent/unquote(url.path)).resolve().exists(), f'Broken link: {page}: {href}')
            links+=1
for r in display['summary']:
    for text in r.values():
        check(text in (OUT/'HTRU2_鲁棒性一页结论.html').read_text(),'one-page conclusions')
        check(text in (OUT/'HTRU2_鲁棒性最终汇总.html').read_text(),'report conclusions')

result={'status':'PASS','verification_status':'ANALYZED','checks':checks,'local_links':links,
        'protected_files':len(read(OUT/'protected_inputs.json')),'unchanged_score_objects':380,
        'new_experiments':0,'hu_point_annotation':False,'current_tables':'v11'}
(OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
