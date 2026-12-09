"""Post-hoc input-exposure and RCV encoding checks; no retuning."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v2 as run
from watermark.benchmark.common import dump


def diagnose():
    cfg=run.locked();exp=cfg['experiments']['T07'];x,ids,_=run.g.load_grid('D07','validation')
    p=run.e.positions(ids,x.shape[1:],'temporal');ot=run.g.gather(x,p);model=run.base.load_model('D07')
    mask=np.zeros(x.shape[1:],bool);mask.ravel()[model['observed']]=True
    observed=run.g.gather(np.broadcast_to(mask,x.shape),p);rows=[]
    for r in run.records('validation','T07'):
        with np.load(run.OUT/r['folder']/'candidate_tiles.npz') as z:y=z['tiles']
        changed=y!=ot;count=int(np.count_nonzero(changed&observed))
        if count==0:assert r['task']['prediction_change_rmse']==0
        rows.append(dict(method=r['method'],level=r['level'],repeat=r['repeat'],changed_values=int(changed.sum()),
            changed_pod_input_values=count,changed_hidden_values=int(np.count_nonzero(changed&~observed)),
            pod_input_exposure='none' if count==0 else 'nonzero',prediction_change_rmse=r['task']['prediction_change_rmse']))
    details=[];scale=exp['settings']['analysis_scale'];source=run.e.legacy('expanded_methods_v4')
    series=run.e.temporal_series(ot).astype(float)/scale;pairs=run.e.rcv_indices()
    for repeat in range(3):
        key,payload,_,_=run.keys(cfg,exp,'validation',repeat);bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        bids=run.e.legacy('watermark.literature_v11').rng(key,'grid2/RCV/message-map').integers(0,64,len(series)*len(pairs))
        y=series.copy();fail=degenerate=0
        for n in range(len(series)):
            for j,(a,b) in enumerate(pairs):
                z,dd=source.rcv_generate_group(series[n,b],series[n,a],key,f'grid2/RCV/{n}/{j}',int(bits[bids[n*len(pairs)+j]]))
                y[n,b]=z;fail+=not dd['success'];degenerate+=dd['degenerate']
        proposal=run.e.from_series(y*scale,ot.shape)
        prepared=run.e.prepare(proposal,None,'RCV',{},p,exp['settings'])
        decoded=run.e.detect(prepared,'RCV',key,exp['budgets'][-1],payload,exp['settings'])
        saved=[r for r in run.records('validation','T07') if r['method']=='RCV' and r['repeat']==repeat]
        assert len(saved)==4 and all(r['embedding']['groups']-r['embedding']['successful_proposal_groups']==fail for r in saved)
        details.append(dict(repeat=repeat,groups=len(bids),proposal_failed_groups=fail,degenerate_groups=degenerate,
            proposal_decoder=decoded,saved_decoder=saved[0]['positive'],
            identical_candidate_across_four_budgets=len({r['reconstructed_candidate_sha256'] for r in saved})==1))
    dump(run.OUT/'temporal_diagnostics.json',dict(scope='post-hoc existing-candidate analysis, no new validation set and no parameter changes',
        exposure=rows,rcv_encoding=details,
        interpretation='RCV edits odd-column target values only, outside the fixed even-row/even-column POD observations. Zero output change is an unexposed input condition, not robustness evidence.'))
    print('48 exposure checks and3 RCV source-stage diagnostics',flush=True)


if __name__=='__main__':diagnose()
