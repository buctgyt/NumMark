from pathlib import Path
import json,time
p=Path(__file__).resolve().parents[2]/'reports/rp1_tourism_ets_utility_20261119_v1'
r={'elapsed_minutes':round((time.time()-(p/'started.json').stat().st_mtime)/60,2),'stages':{}}
for s in ['S1','S2']:
 ds=list(p.glob(s+'_*'));ns=[len(list(d.glob('*/result.json'))) for d in ds]
 r['stages'][s]={'workloads_finished':sum(n==366 for n in ns),'total_workloads':len(ds),'series_finished':sum(ns),'active_series_counts':[n for n in ns if 0<n<366]}
r['errors']=sum(json.loads(f.read_text()).get('status')!='completed' for f in p.glob('S*_*/*/result.json'))
r['batch_completed']=(p/'completed.json').exists()
print(json.dumps(r,ensure_ascii=False))
