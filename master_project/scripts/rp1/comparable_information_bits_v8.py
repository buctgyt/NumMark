"""Include HGW repetition fairly alongside QIM's error-control repetition."""
import comparable_detection_v8 as n
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import hashlib,hmac
import netCDF4
b=n.b;ROOT=b.ROOT;OUT=b.OUT/'detection64_information';PID='hgw_128'

def init():
    global META,Y,THRESHOLD
    n.init();META=next(r for r in b.read(ROOT/'results/rp1_daily_remaining_v2/candidates.json') if r['point']==PID and r['year']==2021)
    assert b.sha(ROOT/META['path'])==META['sha256']
    with netCDF4.Dataset(ROOT/META['path']) as nc:Y=np.ascontiguousarray(np.asarray(nc['sst'][:]).T)
    THRESHOLD=n.THRESHOLDS[PID]

def detect(key,host):
    a=n.X if host=='Original' else Y;side=META['side'];k=n.d.yearkey(key,2021);groups=n.d.hgw.group_ids(n.d.pk_for(n.C,n.DATES),k,128)
    scale=b.read(b.REF/'extraction.json')['scale_factor'];pack=np.rint(a/scale).astype(np.int64).ravel();values=np.full(128,-1,int)
    for gs,pr in side['params'].items():
        g=int(gs);h=abs(pack[groups==g]-side['predictor']);step=1 if pr['direction']=='right' else -1
        n0,n1=int(np.sum(h==pr['peak'])),int(np.sum(h==pr['peak']+step));values[g]=-1 if n0==n1 else int(n1>n0)
    truth=np.tile(n.CLAIM,2);score=float(np.mean(values==truth));exact=bool(np.array_equal(values,truth))
    return dict(point=PID,method='HGW-OISST-adapted',host=host,score=score,exact=exact,threshold=THRESHOLD,accepted=bool(exact and score>=THRESHOLD))

def family(i):
    key=hmac.new(n.ROOTKEY,f'RP1-comparable-best-v8/null/{i:04d}'.encode(),hashlib.sha256).digest();rr=[detect(key,h) for h in ['Original','marked']]
    b.dump(OUT/'draws'/f'{i:04d}.json',dict(index=i,key_sha256=hashlib.sha256(key).hexdigest(),any_false_accept=any(r['accepted'] for r in rr),checks=rr));return i

def run():
    OUT.mkdir(parents=True,exist_ok=True);init();old=b.read(ROOT/'results/rp1_daily_remaining_v2/detection/short/summary.json');checked=[]
    for r in old['positive']+[r for r in old['nulls'] if r['stage']=='validation' and r['key_index']<3]:
        if r['point']!=PID or r['year']!=2021:continue
        key=n.KEY if r['stage']=='positive' else hmac.new(n.ROOTKEY,f"RP1-daily-remaining-v2/validation/{r['key_index']:03d}".encode(),hashlib.sha256).digest()
        got=detect(key,r['host']);assert abs(got['score']-r['score'])<1e-14 and got['accepted']==r['calibrated_accept'];checked.append(got)
    assert len(checked)==8
    b.dump(OUT/'equivalence.json',dict(status='PASS',checks=checked));positive=[detect(n.KEY,h) for h in ['Original','marked']];assert not positive[0]['accepted'] and positive[1]['accepted'];b.dump(OUT/'positive.json',positive)
    todo=[i for i in range(300) if not (OUT/'draws'/f'{i:04d}.json').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for j,i in enumerate(pool.map(family,todo),1):
            if j%50==0:print('HGW repeated64',j,'/',len(todo),flush=True)
    oldsum=b.read(b.OUT/'detection64/summary.json');assert oldsum['status']=='COMPLETE';k=0;kh=0
    for i in range(300):
        a=b.read(b.OUT/'detection64/draws'/f'{i:04d}.json');z=b.read(OUT/'draws'/f'{i:04d}.json');assert a['key_sha256']==z['key_sha256'];k+=a['any_false_accept'] or z['any_false_accept'];kh+=z['any_false_accept']
    b.dump(OUT/'summary.json',dict(status='COMPLETE',methods=4,profiles=5,information_bits=64,code_lengths={'QIM':240,'HGW64':64,'HGW128':128,'RCV':64,'GAHSW':64},
        families=300,joint_false_families=int(k),joint_upper95=b.cp_upper(k,300),target_met=b.cp_upper(k,300)<=.01,added_HGW_false_families=int(kh),positive_saved_2021_hosts=5,correct_key_Original_false_accepts=0,
        scope=oldsum['conditional_population'].replace('four methods','five profiles from four methods'),amendment_sha256=b.sha(ROOT/'configs/rp1/rp1_comparable_best_v8_information_bits_amendment.json'),script_sha256=b.sha(__file__)))
    print('COMPLETE joint five profiles',k,'/300',b.cp_upper(k,300),flush=True)

if __name__=='__main__':run()
