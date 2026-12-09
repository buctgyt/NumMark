"""Context for HAR discrete spectral peaks, using existing computed outputs."""
from pathlib import Path
from collections import defaultdict
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import statistics_core_v1 as io
from scripts.rp1 import scientific_existing_v1 as s
def main():
    cfg=io.read(s.CFG);raw,idx,fields,_,_=io.load_dataset('D14',cfg)
    with np.load(ROOT/cfg['datasets']['D14']['prepared'],allow_pickle=False) as z:labels=z['target'][idx]
    jobs={(j['method'],str(j['repeat'])):j for j in cfg['jobs'] if j['dataset']=='D14'}
    records=[a for a in io.rows(s.REPORT/'artifact_index.csv') if a['dataset']=='D14']
    rows=[];cache={}
    for item in records:
        j=jobs[item['method'],item['repeat']]
        sig=(j['control_arrays'],tuple(io.arrays(j['candidate'],['indices'])['indices']))
        if sig not in cache:
            pos,rep,_,_=io.get_triplet(j,raw,idx)
            mag=np.stack([np.linalg.norm(rep[:,:,:3],axis=-1),np.linalg.norm(rep[:,:,3:],axis=-1)],axis=-1)
            ac=np.sqrt(np.mean((mag-mag.mean(axis=1,keepdims=True))**2,axis=1))
            cache[sig]=(pos,ac)
        pos,ac=cache[sig]
        with np.load(ROOT/item['path'],allow_pickle=False) as z:
            for group in np.unique(labels[pos]):
                mask=labels[pos]==group
                for g,key in enumerate(['acc','gyro']):
                    err=z['watermark__'+key+'_magnitude_rmse'][pos][mask]
                    freq=z['watermark__'+key+'_peak_frequency_delta'][pos][mask]
                    tv=z['watermark__'+key+'_spectrum_tv'][pos][mask]
                    signal=ac[mask,g]
                    ratio=np.divide(err,signal,out=np.full_like(err,np.nan),where=signal>0)
                    rows.append(dict(dataset='D14',method=j['method'],repeat=j['repeat'],activity_label=int(group),
                        signal=key,records=int(mask.sum()),signal_ac_rms_median=float(np.median(signal)),
                        watermark_magnitude_rmse=float(np.sqrt(np.mean(err**2))),
                        error_to_signal_rms_median=float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,
                        frequency_defined=int(np.isfinite(freq).sum()),peak_changed_records=int(np.count_nonzero(freq[np.isfinite(freq)])),
                        mean_spectrum_tv=float(np.nanmean(tv)) if np.isfinite(tv).any() else None,
                        reference='represented clean window magnitude with per-window DC removed',
                        scope='embedding support; activity grouping preexists original labels; no threshold or model fitted',
                        source_record=j['record'],metric_file=item['path']))
    io.csvwrite(s.REPORT/'har_activity_context.csv',rows)
    io.write(s.OUT/'har_context.json',dict(status='complete',rows=len(rows),new_embeddings=0,new_FFT=0,new_predictions=0,
        note='Per-activity context, not extra independent trials; no application acceptability threshold.',
        output_sha256=io.sha(s.REPORT/'har_activity_context.csv'),script_sha256=io.sha(Path(__file__))))
    print('HAR CONTEXT',len(rows),'rows',flush=True)
if __name__=='__main__':main()
