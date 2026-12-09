"""Existing weekly event/state tasks on new saved native candidates."""
import native_precision_weekly_tasks_v9 as t
from datetime import date
import numpy as np
b=t.b;a=t.a;OUT=t.OUT/'events'

def run():
    t.setup();points=t.POINTS;c=a.c;p=c.prior
    ref=p.read(p.OUT/'Original_reference.json');weeks=np.array(ref['iso_weeks']);dates=[date.fromisoformat(v) for v in ref['dates']]
    ds={s:p.old.load_data(s,s+52) for s in range(1253,1617,52)};pp=[]
    for q in points:
        pid=q['point_id'];science=t.OUT/'regional_events'/pid;y=a.c.load_candidate(q,ds);series={r['id']:np.array(ref['regions'][r['id']]['series']) for r in p.REGIONS}
        for start,d in ds.items():
            diff=y[start-1253:start-1253+52].T-d['x']
            for reg in p.REGIONS:
                sel,w=p.weights(d,reg);series[reg['id']][start:start+52]+=w@diff[sel]
        p.sup.START,p.sup.STOP=1253,1617
        for reg in p.REGIONS:
            rr=ref['regions'][reg['id']];original=np.array(rr['anomaly']);ca=p.sup.anomalies(series[reg['id']],weeks,{int(k):v for k,v in rr['climatology'].items()});ev=p.old.ev.episode_details(p.sup.episode_metrics(original,ca,dates,weeks),dates[1253:1617])
            regional=dict(original_anomaly=original[1253:1617],candidate_anomaly=ca[1253:1617],original_regional_series=np.array(rr['series'])[1253:1617],candidate_regional_series=series[reg['id']][1253:1617])
            b.dump(science/(reg['id']+'.json'),dict(point_id=pid,method=q['method'],region=reg['id'],regional=regional,event=ev))
        rec=b.read(t.OUT/'candidates'/f'{pid}.json')
        pp.append(dict(q,science_dir=str(science.relative_to(a.ROOT)),sources=[dict(file=rec['path'],sha256=rec['sha256'],host=[1253,1617])],detection_by_host=[True]*7))
    c.OUT=OUT;c.OUT.mkdir(exist_ok=True);c.REG=a.ROOT/'configs/rp1/rp1_native_weekly_events_v9.json';c.catalog=lambda:pp;c.run()
    r=b.read(c.REG);r.update(selection='All changed packed weekly configurations passing new constraints and detection; original weekly task definitions unchanged',reused_tasks=[],recomputed_tasks=['regional_weekly_warm','nino34_weekly_proxy','relative_nino_persistence','IOD_persistence','grid_weekly_warm'],detection='New saved-host correct-key checks and disjoint20/60 null families');b.dump(c.REG,r)
    complete=b.read(OUT/'completion.json');complete['config_sha256']=b.sha(c.REG);b.dump(OUT/'completion.json',complete)
if __name__=='__main__':run()
