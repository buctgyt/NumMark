"""Post-hoc native-storage diagnostic; never changes parameters or thresholds."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v1 as run
import scientific_grid_v1 as parent
from watermark.benchmark import scientific_grid as g
from watermark.benchmark import scientific_grid_extension as e
from watermark.benchmark.common import dump


def diagnose():
    cfg=run.locked();rows=[]
    for did in cfg['datasets']:
        original,ids,_=g.load_grid(did,'validation');positions=g.tile_positions(ids,original.shape[1:],64)
        x=g.gather(original,positions)
        for r in [r for r in run.records('validation') if r['dataset']==did and r['method']=='TabularMark']:
            key,payload,_,_=parent.keys(cfg,did,'validation',r['repeat']);budget=r['budget']
            noise=e.legacy('tabularmark_v3').embed(np.zeros(4096),budget,256,key,'scientific-grid-extension-v1',500)
            proposal=x.astype(float)+noise.reshape(1,64,8,8)
            with np.load(run.OUT/r['folder']/'candidate_tiles.npz') as z:saved=z['tiles']
            before=e.decode(e.prepare(proposal,x,'TabularMark',{},positions),'TabularMark',key,budget)['score']
            after=e.decode(e.prepare(saved,x,'TabularMark',{},positions),'TabularMark',key,budget)['score']
            assert after==r['positive']['score']
            rows.append(dict(dataset=did,level=r['level'],repeat=r['repeat'],budget=budget,
                noise_bin_width=2*budget/500,proposal_score=before,saved_score=after,threshold=r['detection']['threshold'],
                detection_pass=r['detection']['detection_checks_pass'],storage=str(x.dtype),
                changed_by_storage=int(np.count_nonzero(proposal!=saved.astype(float)))))
    dump(run.OUT/'native_precision_diagnostic.json',dict(
        scope='post-hoc mechanism check on existing validation candidates; not an extra validation set or parameter search',
        comparison='same key, original values, source noise and detector; before versus after the registered native save',
        frozen_protocol_unchanged=True,rows=rows))
    print('Saved 24 native-precision diagnostics',flush=True)


if __name__=='__main__':diagnose()
