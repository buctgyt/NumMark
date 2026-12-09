"""Parallel independent output branch for added TabularMark parameter checks."""
import native_precision_v9 as n
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def run():
    pts=n.b.read(n.ROOT/'configs/rp1/rp1_native_precision_tabular_v9.json')['points'];ids=[p['id'] for p in pts];n.init_detection(ids)
    folder=n.OUT/'detection_tabular';folder.mkdir(exist_ok=True)
    pos=n.family(('positive',0));n.b.dump(folder/'positive.json',pos)
    for pid in ids:n.b.dump(n.OUT/'detection/positive'/f'{pid}.json',[r for r in pos if r['point']==pid])
    for stage,count in [('calibration',20),('validation',60)]:
        todo=[i for i in range(count) if not(folder/f'{stage}_{i:03d}.json').exists()]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i,rr in zip(todo,pool.map(n.family,[(stage,i) for i in todo])):
                n.b.dump(folder/f'{stage}_{i:03d}.json',rr)
        print('TabularMark',stage,'complete',flush=True)
    n.b.dump(folder/'complete.json',dict(status='COMPLETE',ids=ids))

def merge():
    folder=n.OUT/'detection_tabular';assert n.b.read(folder/'complete.json')['status']=='COMPLETE'
    for stage,count in [('calibration',20),('validation',60)]:
        for i in range(count):
            path=n.OUT/'detection'/f'{stage}_{i:03d}.json';old=n.b.read(path);known={r['point'] for r in old}
            extra=[r for r in n.b.read(folder/f'{stage}_{i:03d}.json') if r['point'] not in known];n.b.dump(path,old+extra)

if __name__=='__main__':
    import sys
    merge() if len(sys.argv)>1 and sys.argv[1]=='merge' else run()
