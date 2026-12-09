"""Independent read-only checks of saved scores, predictions and publication tables."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse
import csv
import hashlib
import json
import math
import re
import numpy as np
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_htru2_joint_20261115_v1'
count=0
extra={}
def check(ok,label):
    global count
    count+=1
    if not ok:raise AssertionError(label)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):return math.isclose(a,b,abs_tol=1e-10)

d=read(OUT/'joint_results.json')
tables=read(OUT/'display_tables.json')
manifest=read(OUT/'source_manifest.json')
for p,h in manifest['files'].items():check(sha(ROOT/p)==h,'source unchanged: '+p)
check(len(d['modified'])==16,'16 current modified versions')
check(len(d['excluded'])==6,'six excluded S1 configurations')
check(len(d['zero'])==3,'three zero watermarks')
check(len(d['utility_scores'])==96,'48 S1 and 48 S2 scores')
raw=np.load(ROOT/'reports/rp1_k1_baselines_20261114/htru2/data/test.npz')
check(raw['x'].shape==(3580,8),'test shape')
check(np.count_nonzero(raw['y']==1)==328,'class support')
raw_quality=read(ROOT/'reports/rp1_k1_baselines_20261114/htru2/raw_quality.json')
base={r['family']:r for r in raw_quality['results']}
for u in d['utility_scores']:
    source=ROOT/u['source']
    parent=source.parent
    if u['method']=='Farfoura-rowwise64-v2':
        paired=parent/u['family']/'paired_predictions.csv';col='watermarked_prediction'
    else:
        paired=parent/'watermarked'/u['family']/'paired_predictions.csv';col='candidate_prediction'
    extra[str(paired.relative_to(ROOT))]=sha(paired)
    with paired.open(newline='') as f:rows=list(csv.DictReader(f))
    check(len(rows)==3580,'paired length')
    y=np.array([int(r['true_code']) for r in rows])
    yp=np.array([int(r[col]) for r in rows])
    y0=np.array([int(r['original_prediction']) for r in rows])
    ids=np.array([r['row_id'] for r in rows])
    check(np.array_equal(y,raw['y']),'true labels unchanged')
    check(np.array_equal(ids,raw['row_id']),'row IDs/order unchanged')
    cm=np.zeros((2,2),dtype=int);np.add.at(cm,(y,yp),1)
    cm0=np.zeros((2,2),dtype=int);np.add.at(cm0,(y,y0),1)
    check(cm.tolist()==u['confusion_matrix'],'saved confusion matrix')
    check(cm0.tolist()==base[u['family']]['metrics']['confusion_matrix'],'original paired predictions')
    f1s=[]
    for k in [0,1]:
        tp=cm[k,k];den=cm[k,:].sum()+cm[:,k].sum()
        f1=2*tp/den if den else 0
        f1s.append(f1)
        check(close(f1,u['per_class'][k]['f1']),'class F1')
        check(cm[k,:].sum()==u['per_class'][k]['support'],'class support')
    mf1=sum(f1s)/2;acc=np.trace(cm)/3580
    check(close(mf1,u['macro_f1']),'macro-F1 from saved predictions')
    check(close(acc,u['accuracy']),'accuracy from saved predictions')
    check(close(100*(u['original_macro_f1']-mf1),u['macro_f1_drop_pp']),'F1 drop')
    check(close(100*(u['original_accuracy']-acc),u['accuracy_drop_pp']),'accuracy drop')
    changed=int(np.count_nonzero(yp!=y0))
    check(changed==u['prediction_changed_count'],'changed labels from saved predictions')
    check(close(changed/3580*100,u['prediction_change_percent']),'changed proportion')
    if u['conversion_drop_pp'] is not None:
        check(close(u['conversion_drop_pp']+u['drop_vs_conversion_pp'],u['macro_f1_drop_pp']),'conversion decomposition')

rob=read(ROOT/'reports/rp1_htru2_robustness_closure_20261115_v1/main_results.json')
ri={(r['method'],r['attack'],r['level']):r for r in rob}
message=np.unpackbits(np.frombuffer(hashlib.sha256(b'K1-utility-20261114/message').digest()[:8],dtype=np.uint8)).tolist()
for r in rob:
    rec=r['recovery'];n=rec['information_bits']
    check(rec['errors']==sum(x!=y for x,y in zip(rec['extracted_bits'],message[:n])),'native final bits scoring')
    check(len(rec['extracted_bits'])==n,'original bit denominator')
    check(rec['ber']==rec['errors']/n,'BER ratio')
for row in d['modified']:
    m=row['method'];b=ri[m,'baseline',0.0]
    check(b['source']==row['source'],'baseline source identity')
    check(b['information_bits']==row['information_bits'],'message length identity')
    check(sha(ROOT/row['source_carrier'])==row['carrier_sha256'],'same carrier hash')
    for a,values in row['attacks'].items():
        for v in values:check(v['ber']==ri[m,a,v['level']]['recovery']['ber'],'all attack values')
    ret=min(r['actual_retained_fraction'] for r in rob if r['method']==m and r['attack'] in ['baseline','delete_random'] and r['recovery']['ber']==0)
    check(ret==row['minimum_tested_retention'],'observed retention')
check(all(r['attacks']['noise'][3]['ber']>0 for r in d['modified']),'all 16 noise .01 nonzero')
check(sum(all(x['ber']==0 for x in r['attacks']['delete_random']) for r in d['modified'])==8,'eight deletion zero')
check(len(d['unchanged_predictions'])==5,'five unchanged all models')
check(d['statistics']['HGB']['changed_conditions']==11,'HGB changed count')
check(d['statistics']['HGB']['max_changed_records']==9,'max 9 records')
check(d['statistics']['LR']['changed_conditions']==0,'LR stable')
check(d['statistics']['SVM']['changed_conditions']==1,'SVM one configuration')
for r in d['excluded']:
    check(r['无攻击BER']>0,'excluded for BER')
    check(not any(u['name']==r['算法'] and u['stage']=='S1' for u in d['utility_scores']),'no excluded S1 scores')
check(sum(r['状态']=='已评价' for r in d['s2_rows'])==16,'S2 16 eligible')
check(sum(r['状态'].startswith('不纳入') for r in d['s2_rows'])==5,'S2 five excluded')
check(next(r for r in d['s2_rows'] if r['算法']=='Farfoura-rowwise')['状态']=='新版本未开展训练用途','no old Farfoura S2 substitution')
cap=read(ROOT/'reports/rp1_htru2_capacity_20261115_v1/results.json')
cc=read(ROOT/'configs/rp1/htru2_capacity_v1.json')
cs=read(ROOT/'reports/rp1_htru2_capacity_20261115_v1/summary.json')
for m,s in zip(cc['methods'],cs['rows']):
    good=[r['information_bits'] for r in cap if r['method']==m['method'] and r['eligible']]
    group=[r for r in cap if r['method']==m['method']]
    for r in group:check(r['eligible']==(r['recovery']['ber']==0 and r['budget']['budget_pass'] and r['field_constraints_pass'] and r['native_embedding_complete']),'capacity eligibility')
    match=next((r for r in d['modified'] if r['method']==m['method']),None)
    if match:
        check(match['capacity_conclusion']==s['容量结论'],'capacity conclusion unchanged')
        original=next(r for r in group if r['information_bits']==m['original_length'])
        check(original['source_carrier']==match['source_carrier'],'capacity joins reused original length only')
        check(close(original['budget']['nrmse'],match['nrmse']),'same-length distortion')
        check(original['modified_fraction']==match['modified_fraction'],'same-length coverage')

plot=read(OUT/'plot_series.json')
for i,m in enumerate(plot['methods']):
    for j,(a,l) in enumerate(plot['attack_columns']):check(plot['ber'][i][j]==ri[m,a,l]['recovery']['ber'],'figure BER')
    for j,f in enumerate(plot['families']):
        u=next(u for u in d['utility_scores'] if u['method']==m and u['stage']=='S1' and u['family']==f)
        check(plot['f1_drop_pp'][i][j]==u['macro_f1_drop_pp'],'figure F1')
check(plot['hu2009_point_annotation'] is False,'no Hu point annotation')

wb=load_workbook(OUT/'HTRU2_保护—用途联合对照.xlsx',data_only=True,read_only=True)
for name,rows in tables.items():
    vals=list(wb[name].values);keys=list(rows[0])
    check(list(vals[0])==keys,'Excel headers')
    check(len(vals)==len(rows)+1,'Excel length')
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:csvrows=list(csv.DictReader(f))
    check(len(csvrows)==len(rows),'CSV length')
    for i,r in enumerate(rows):
        for j,k in enumerate(keys):
            actual=vals[i+1][j];wanted=r[k]
            check(actual is not None and str(actual).strip()!='','nonempty cell')
            check(close(actual,wanted) if isinstance(wanted,(float,int)) else actual==wanted,'Excel cell agrees')
            check(csvrows[i][k]==str(wanted),'CSV exact cell')
wb.close()
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links.extend(v for k,v in attrs if k in ['src','href'])
links=0
for p in OUT.glob('*.html'):
    text=p.read_text();parser=Links();parser.feed(text)
    for url in parser.links+re.findall(r'url\([\'"]?([^\)\'\"]+)',text):
        parsed=urlparse(url)
        if parsed.scheme or not parsed.path:continue
        check((p.parent/unquote(parsed.path)).resolve().exists(),'HTML link '+url);links+=1
check(len(read(OUT/'statistical_interpretation.json')['checks'])==11,'11 statistical reasoning checks')
check(all(d['scope'][k]==0 for k in ['new_experiments','new_predictions','new_training']),'no new experiments')
for p,h in manifest['files'].items():check(sha(ROOT/p)==h,'final source hash')
result={'status':'PASS','verification_status':'ANALYZED','checks':count,'protected_files':len(manifest['files']),
        'paired_prediction_files':len(extra),'local_links':links,'scope':d['scope'],
        'operations':'read saved paired predictions, compute confusion matrices and display consistency; no model calls or message extraction',
        'additional_source_hashes':extra}
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='additional_source_hashes'},ensure_ascii=False,indent=2))
