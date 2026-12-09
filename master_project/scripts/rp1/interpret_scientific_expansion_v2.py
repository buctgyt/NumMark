"""Context diagnostics on saved scientific outputs; no new watermark/model runs."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import scientific_expansion_v2 as s
from wfdb.processing import xqrs_detect
io=s.io
def main():
    cfg=io.read(s.CFG)
    raw,idx,fields,_,_=io.load_dataset('D22',cfg);rows=[]
    for job in cfg['jobs']:
        if job['dataset']!='D22':continue
        pos,rep,wm,_=io.get_triplet(job,raw,idx)
        for name,x in zip(['raw','represented','watermarked'],[raw[pos],rep,wm]):
            for col in [0,1]:
                v=x.reshape(-1,16,8)[:,:,col];ties=np.array([len(np.unique(a))<16 for a in v])
                rows.append(dict(method=job['method'],repeat=job['repeat'],view=name,feature=s.FEATURES[col],support_records=len(v),
                    tied_sensor_ranking_records=int(ties.sum()),constant_sensor_ranking_records=int((np.ptp(v,axis=1)==0).sum())))
    io.csvwrite(s.REP/'gas_rank_tie_context.csv',rows)
    rows=[]
    for art in io.rows(s.REP/'artifacts_D10.csv'):
        with np.load(ROOT/art['path']) as z:
            masks=[('all_complete_days',np.ones(len(z['day_support']),bool)),('support_touched_days',z['day_support'])]
            for scope,mask in masks:
                for j,p in enumerate(s.POLLUTANTS):
                    common=np.logical_and.reduce([z[n+'__unique'][:,j] for n in ['raw','represented','watermarked']])
                    rows.append(dict(method=art['method'],repeat=art['repeat'],scope=scope,pollutant=p,total_days=int(mask.sum()),
                        all_views_unique_days=int((common&mask).sum()),
                        **{n+'_unique_days':int((z[n+'__unique'][:,j]&mask).sum()) for n in ['raw','represented','watermarked']}))
    io.csvwrite(s.REP/'air_peak_tie_context.csv',rows)
    t=np.arange(1000)/100;truth=np.arange(100,1000,100)
    sig=sum(np.exp(-.5*((t-i)/.025)**2) for i in range(1,10))
    p=xqrs_detect(sig,fs=100,learn=True,verbose=False)
    shifted=xqrs_detect(np.roll(sig,1),fs=100,learn=True,verbose=False)
    assert len(p)==len(truth) and np.array_equal(shifted-p,np.ones(len(p)))
    io.write(s.OUT/'peak_algorithm_probe.json',dict(algorithm='XQRS4.3.1 defaults',
        signal='9 unit Gaussian pulses centered at1..9s, sigma0.025s, fs100Hz,10s; not a real ECG annotation set',
        known_pulse_centers=truth,algorithm_outputs=p,absolute_offset_ms=(p-truth)*10,one_sample_shift_outputs=shifted,
        detected_count_preserved=True,known_relative_shift_ms=(shifted-p)*10,
        interpretation='Nine outputs and10ms relative shift recovered; absolute location offset -70ms on this synthetic waveform. XQRS outputs are not ground-truth R-peak positions; compare algorithm output consistency only. No retuning or correction after results.'))
    paths=[s.REP/'gas_rank_tie_context.csv',s.REP/'air_peak_tie_context.csv',s.OUT/'peak_algorithm_probe.json']
    io.write(s.OUT/'context.json',dict(status='completed',hashes={io.rel(p):io.sha(p) for p in paths},script_sha256=io.sha(Path(__file__))))
    print('CONTEXT COMPLETE')
if __name__=='__main__':main()
