from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'src')
from watermark.s_cpw_adapter import AdapterConfig, embed, extract, calibrate_threshold, metrics

def synthetic():
    rng=np.random.default_rng(115); t,h,w=24,8,8
    field=np.zeros((t,h,w),float); field[0]=15+rng.normal(0,.4,(h,w))
    for i in range(1,t): field[i]=0.92*field[i-1]+0.08*(15+rng.normal(0,.25,(h,w)))
    field += np.linspace(-.4,.4,w)[None,None,:]+np.linspace(.2,-.2,h)[None,:,None]
    values=np.rint(field.reshape(-1)*100).astype(np.int64); pk=np.arange(len(values))
    payload=b'OW15'; out={}
    for solver in ('A','B'):
        cfg=AdapterConfig(solver=solver,n_groups=32); marked,meta=embed(values,pk,payload,cfg)
        ex=extract(marked,pk,payload,cfg,meta['salt'],meta['bit_position']); cal=calibrate_threshold(values,pk,payload,cfg,meta['salt'],meta['bit_position'])
        orig=extract(values,pk,payload,cfg,meta['salt'],meta['bit_position']); wrong=extract(marked,pk,payload,AdapterConfig(key=b'wrong',n_groups=32),meta['salt'],meta['bit_position'])
        out[solver]={"meta":meta,"metrics":metrics(values,marked),"positive":ex,"original":orig,"wrong_key":wrong,"calibration":{"threshold":cal['threshold'],"positive_accept":ex['score']>=cal['threshold'],"original_reject":orig['score']<cal['threshold'],"wrong_key_reject":wrong['score']<cal['threshold']}}
    return out

def oisst_smoke(path='data/processed/oisst_test_original.nc'):
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        v=ds.variables['sst']; v.set_auto_maskandscale(False)
        raw=np.asarray(v[:8,75:87,0:16],dtype=np.int64)
        missing=(raw==32767); vals=raw[~missing]; pk=np.flatnonzero(~missing)
    out={"source":path,"shape":list(raw.shape),"valid_count":int(len(vals))}
    payload=b'OW15'; cfg=AdapterConfig(solver='A',n_groups=32); marked,meta=embed(vals,pk,payload,cfg)
    ex=extract(marked,pk,payload,cfg,meta['salt'],meta['bit_position']); orig=extract(vals,pk,payload,cfg,meta['salt'],meta['bit_position']); wrong=extract(marked,pk,payload,AdapterConfig(key=b'wrong',n_groups=32),meta['salt'],meta['bit_position']); cal=calibrate_threshold(vals,pk,payload,cfg,meta['salt'],meta['bit_position'])
    out.update({"meta":meta,"metrics":metrics(vals,marked),"positive":ex,"original":orig,"wrong_key":wrong,"calibration":{"threshold":cal['threshold'],"positive_accept":ex['score']>=cal['threshold'],"original_reject":orig['score']<cal['threshold'],"wrong_key_reject":wrong['score']<cal['threshold']}})
    return out
if __name__=='__main__':
    out={"synthetic":synthetic(),"oisst_smoke":oisst_smoke()}
    Path('results/scpw_v1.15').mkdir(parents=True,exist_ok=True)
    Path('results/scpw_v1.15/report.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
