"""Verify saved carriers, constraints, messages and capacities without extraction."""
from pathlib import Path
import hashlib
import json
import math
import csv
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
import numpy as np
from openpyxl import load_workbook
from k1_data_adapter import read_carrier,check_input

ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
C=read(ROOT/'configs/rp1/htru2_capacity_v1.json');OUT=ROOT/C['output']
checks=0
def ck(value,message):
    global checks
    assert value,message
    checks+=1

with np.load(ROOT/C['data']/'test.npz') as z:x=z['x'].copy();ids=z['row_id'].copy()
with np.load(ROOT/C['data']/'train.npz') as z:sd=z['x'].std(0,ddof=0)
features=read(ROOT/C['task'])['data']['features']
manifest=read(OUT/'run_manifest.json')
for p,h in manifest['files'].items():ck(sha(ROOT/p)==h,p)
for p,h in read(OUT/'protected_inputs.json').items():ck(sha(ROOT/p)==h,p)
before=read(OUT/'before/configs/rp1/benchmark_registry_v1.json')
after=read(ROOT/'configs/rp1/benchmark_registry_v1.json')
ck(before['methods']==after['methods'],'original registry method rows unchanged')
ck(before['completed_batches']==after['completed_batches'],'historical batches unchanged')
records=read(OUT/'results.json');ck(len(records)==99,'condition count')
lookup={(r['method'],r['information_bits']):r for r in records};ck(len(lookup)==99,'unique conditions')
ck(sum(r['status']=='reused' for r in records)==22,'reuse count')
ck(sum(r['status']=='completed' for r in records)==77,'new completions')
stream=hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]+hashlib.shake_256(b'K1-capacity-20261115/message-extension').digest(120)
truth=np.unpackbits(np.frombuffer(stream,np.uint8))
summary=read(OUT/'summary.json');summaryrows=summary['rows']
eligible_count=0
for i,s in enumerate(C['methods']):
    qualified=[]
    for L in s['lengths']:
        r=lookup[s['method'],L];folder=OUT/'conditions'/s['method']/f'L{L}'
        ck(r==read(folder/'result.json'),'per-condition vs aggregate')
        ck(r['status'] in ['completed','reused'],'execution error')
        p=ROOT/r['source_carrier'];y=np.load(p) if p.suffix=='.npy' else read_carrier(p,features)
        ck(x.shape==y.shape and np.isfinite(y).all(),'carrier shape/finiteness')
        check_input('htru2',y);checks+=1
        delta=y-x;varying=sd>0
        mse=np.mean(delta**2,axis=0);nrmse=float(np.sqrt(np.mean(mse[varying]/sd[varying]**2)))
        tolerance=32*np.finfo(float).eps*np.maximum(1,np.maximum(abs(x),abs(y)))
        slack=float(np.sqrt(np.mean((tolerance[:,varying]/sd[varying])**2)))
        immutable=sorted(set(range(8))-set(s['mutable']))
        passed=bool(np.all(abs(delta)<=.01*sd+tolerance) and nrmse<=.01+slack and np.array_equal(x[:,immutable],y[:,immutable]) and np.array_equal(x[:,~varying],y[:,~varying]))
        ck(math.isclose(nrmse,r['budget']['nrmse'],rel_tol=1e-13,abs_tol=1e-15),'NRMSE')
        ck(np.allclose(mse,r['budget']['mse_by_field'],rtol=1e-13,atol=1e-15),'MSE per field')
        ck(passed==r['budget']['budget_pass'],'budget gate')
        ck(int(np.count_nonzero(delta))==r['modified_cells'],'changed cells')
        recovered=np.array(r['recovery']['extracted_bits']);ck(recovered.shape==(L,) and np.isin(recovered,[-1,0,1]).all(),'native shape')
        errors=int((recovered!=truth[:L]).sum());erasures=int((recovered==-1).sum())
        ck(errors==r['recovery']['errors'] and errors/L==r['recovery']['ber'],'independent BER')
        ck(erasures==r['recovery']['erasures_counted_as_errors'],'erasures')
        ck(r['recovery']['information_bits']==L,'denominator')
        if r['status']=='reused':
            src=read(ROOT/s['source_result']);ck(r['recovery']==src['recovery'],'reused native score')
            ck(not (folder/'started.json').exists(),'reused condition was not launched')
        else:
            ck((folder/'started.json').exists(),'single execution marker')
            ck(np.array_equal(np.load(folder/'row_ids.npy'),ids),'row ID order')
            native=read(folder/'native_extraction.json');ck(native[s['native_output']]==recovered.tolist(),'stored native output')
            ck(sha(p)==r['carrier_sha256'] and sha(folder/'native_extraction.json')==r['native_sha256'],'output hashes')
            diag=read(folder/'embedding.json')
            if s['method']=='SCPW-k1-v8':
                side=read(folder/'extraction_side.json')
                ck(side['message_length']==L,'SCPW length')
                ck(side['config']['population']==80 and side['config']['generations']==200 and side['config']['seed']==20261114,'SCPW fixed GA')
                ck(diag['complete']==(len(diag['failed_primary_keys'])==0)==r['native_embedding_complete'],'SCPW completion')
        aux=ROOT/r['auxiliary_source'] if r['auxiliary_source'] else None
        ck(r['auxiliary_file_bytes']==(aux.stat().st_size if aux else 0),'aux bytes')
        eligible=errors==0 and passed and r['field_constraints_pass'] and r['native_embedding_complete']
        ck(eligible==r['eligible'],'capacity eligibility')
        if eligible:qualified.append(L);eligible_count+=1
    row=summaryrows[i]
    ck(row['合格长度（位）']==('、'.join(map(str,qualified)) if qualified else '无'),'qualifying lengths')
    if qualified:
        maximum=max(qualified);best=lookup[s['method'],maximum]
        ck(str(maximum)+'位' in row['容量结论'],'capacity maximum')
        ck(row['对应NRMSE']==best['budget']['nrmse'],'capacity corresponding distortion')
        ck(row['对应辅助文件字节']==best['auxiliary_file_bytes'],'capacity corresponding aux')
    else:ck(row['容量结论']=='已测范围内无合格长度','no fabricated zero capacity')
ck(eligible_count==summary['qualified_conditions'],'qualified count')

series=read(OUT/'plot_series.json')
for i,m in enumerate(series['methods']):
    for j,L in enumerate(series['lengths']):ck(series['ber'][i][j]==lookup[m,L]['recovery']['ber'],'plot cells')
display=read(OUT/'display_summary.json')
wb=load_workbook(OUT/'HTRU2_有效消息容量结果.xlsx',read_only=True,data_only=True)
for sheet,rows in [('容量汇总',display['summary']),('99条件明细',display['details'])]:
    values=list(wb[sheet].values);ck(list(values[0])==list(rows[0]),'Excel headers')
    for actual,expected in zip(values[1:],rows):
        for a,b in zip(actual,expected.values()):ck(math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-15) if isinstance(b,float) else a==b,'Excel cell')
    ck(len(values)==len(rows)+1,'Excel rows')
wb.close()
for filename,rows in [('容量汇总表.csv',display['summary']),('容量逐条件结果.csv',display['details'])]:
    with (OUT/filename).open(encoding='utf-8-sig',newline='') as f:actual=list(csv.DictReader(f))
    ck(actual==[{k:str(v) for k,v in row.items()} for row in rows],'CSV values')

class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        self.links += [v for k,v in attrs if k in ['href','src'] and v]
links=0
for p in OUT.glob('*.html'):
    parser=Links();parser.feed(p.read_text())
    for v in parser.links:
        url=urlsplit(v)
        if url.scheme or not url.path:continue
        ck((p.parent/unquote(url.path)).resolve().exists(),'broken report link');links+=1
result=dict(status='PASS',verification_status='ANALYZED',checks=checks,local_links=links,conditions=99,new_conditions=77,reused_conditions=22,protected_files=len(read(OUT/'protected_inputs.json')),frozen_inputs=len(manifest['files']),verification_extractions=0,verification_embeddings=0,qualified_conditions=eligible_count)
(OUT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
