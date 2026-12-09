"""Fresh conditional null validation for changed weekly messages before tasks."""
import native_precision_weekly_detect_v9 as d
from concurrent.futures import ProcessPoolExecutor
import numpy as np
b=d.b;OUT=d.OUT/'detection_new'

def init():
    global IDS
    d.init();constraints={r['point']:r for r in b.rows(d.OUT/'constraints.csv')}
    IDS=[r['point'] for r in b.read(d.OUT/'detection/positive_summary.json') if r['new_detection'] and r['positive_hosts']==7 and constraints[r['point']]['limit2']=='满足']
    for pid in IDS:d.load(pid)

def family(arg):
    stage,i=arg;key=d.n.hmac.new(d.ROOTKEY,f'RP1-native-weekly-v9/{stage}/{i:04d}'.encode(),d.n.hashlib.sha256).digest();rows=[]
    for pid in IDS:
        y=d.YS[pid]
        for start in d.DS:
            for label,a in [('Original',d.DS[start]['x']),('marked',np.ascontiguousarray(y[start-1253:start-1253+52].T))]:
                rows.append(dict(point=pid,host=start,label=label,**d.detect(pid,a,start,key,stage,label)))
    b.dump(OUT/f'{stage}_{i:03d}.json',rows);return i

def run():
    init();thresholds={pid:float(b.read(d.OUT/'detection'/f'{pid}_positive.json')['threshold']) for pid in IDS}
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not(OUT/f'{stage}_{i:03d}.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for num,i in enumerate(pool.map(family,[(stage,i) for i in todo]),1):
                if num%10==0:print('weekly',stage,num,flush=True)
        if stage=='calibration':
            for i in range(count):
                for r in b.read(OUT/f'{stage}_{i:03d}.json'):thresholds[r['point']]=max(thresholds[r['point']],float(np.nextafter(r['score'],np.inf)))
            b.dump(OUT/'thresholds.json',thresholds)
    rows=[];passed=[]
    for pid in IDS:
        k=sum(any(r['point']==pid and r['native'] and r['score']>=thresholds[pid] for r in b.read(OUT/f'validation_{i:03d}.json')) for i in range(60))
        pp=b.read(d.OUT/'detection'/f'{pid}_positive.json');positive=sum(r['native'] and r['score']>=thresholds[pid] for r in pp['rows'] if r['label']=='marked');ok=positive==7 and b.cp_upper(k,60)<=.05
        rows.append(dict(point=pid,positive_hosts=positive,false_families=k,families=60,upper95=b.cp_upper(k,60),eligible=ok,threshold=thresholds[pid]))
        if ok:passed.append(pid)
    b.savecsv(OUT/'summary.csv',rows);b.dump(d.OUT/'new_eligible_ids.json',passed);print('weekly native eligible',passed,flush=True)
if __name__=='__main__':run()
