"""Fresh 300-family conditional check after native parameter selection.

One fixed 2021 host per selected profile. Thresholds are unchanged. A family
counts any acceptance across all selected profiles and Original/marked hosts.
"""
import native_precision_v9 as n
from concurrent.futures import ProcessPoolExecutor
import numpy as np
b=n.b;OUT=n.OUT/'detection300'

def init():
    global IDS,T
    IDS=[r['point'] for r in b.read(n.OUT/'selection.json')['selected']]
    n.init_detection(IDS);T=b.read(n.OUT/'detection/thresholds.json')

def family(i):
    key=n.hmac.new(n.ROOTKEY,f'RP1-native-precision-v9/confirm300/{i:04d}'.encode(),n.hashlib.sha256).digest()
    x=np.ascontiguousarray(n.X[n.YEARS==2021].T);cache={};rows=[]
    for pid in IDS:
        p=n.PS[pid];r=n.META[pid,2021]
        for label,y in [('Original',x),('marked',n.CACHE[pid,2021])]:
            dec=n.detect_one(y,x,p,r,key,2021,'confirmation',cache)
            rows.append(dict(point=pid,host=label,**dec,accepted=bool(dec['native'] and dec['score']>=T[pid])))
    b.dump(OUT/'draws'/f'{i:03d}.json',dict(index=i,key_sha256=n.hashlib.sha256(key).hexdigest(),checks=rows))
    return i

def run():
    init();todo=[i for i in range(300) if not (OUT/'draws'/f'{i:03d}.json').exists()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for num,i in enumerate(pool.map(family,todo),1):
            if num%25==0:print('fresh families',num,'/',len(todo),flush=True)
    draws=[b.read(OUT/'draws'/f'{i:03d}.json') for i in range(300)]
    assert len({r['key_sha256'] for r in draws})==300
    k=sum(any(c['accepted'] for c in r['checks']) for r in draws);rows=[]
    for pid in IDS:
        count=sum(any(c['accepted'] for c in r['checks'] if c['point']==pid) for r in draws)
        rows.append(dict(point=pid,method=n.PS[pid]['method'],false_families=count,families=300,upper95=b.cp_upper(count,300),target_met=b.cp_upper(count,300)<=.01))
    b.savecsv(OUT/'per_profile.csv',rows)
    b.dump(OUT/'summary.json',dict(status='COMPLETE',families=300,joint_false_families=k,joint_upper95=b.cp_upper(k,300),joint_target_met=b.cp_upper(k,300)<=.01,
        selected_sha256=b.sha(n.OUT/'selection.json'),thresholds_sha256=b.sha(n.OUT/'detection/thresholds.json'),script_sha256=b.sha(__file__),
        scope='Fresh wrong keys on fixed 2021 Original and saved native hosts, all selected profiles; thresholds unchanged. Conditional check, not independent embedding keys or new years.'))
    print('300 families complete',k,b.cp_upper(k,300),flush=True)
if __name__=='__main__':run()
