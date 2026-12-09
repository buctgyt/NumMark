"""Cross-check vectorized SRP/SS detectors against unchanged native implementations."""
import tempfile
from pathlib import Path
import numpy as np
import daily_remaining_v2 as m
from watermark.detect import detect_file
from owb.methods import ScalarMethod
from owb.payload import evaluate

def run():
    y=m.candidate('srp_0.03')[:104].T;checks=[]
    for stage in ['positive','validation']:
        key=m.key_for(stage,0);scores=m.srp_scores([y],key,104)[0]
        with tempfile.TemporaryDirectory(prefix='rp1_srp_native_') as td:
            path=Path(td)/'candidate.nc'
            with m.old.netCDF4.Dataset(path,'w') as nc:
                nc.createDimension('time',104);nc.createDimension('lat',932);nc.createDimension('lon',1);nc.createVariable('sst','f8',('time','lat','lon'))[:]=y.T[:,:,None]
            native=detect_file(path,key,np.arange(932),int.from_bytes(m.PAYLOAD,'big'))
        error=float(abs(scores-native['per_bit_score']).max());assert error<1e-14;checks.append(dict(method='SRP-WM',stage=stage,native_score_max_error=error,scope='first104days of saved coherent candidate'))
    import daily_ss_pkf_v3 as d
    d.configure();_,_,dates,_,_,_=m.load();sel=dates.astype('datetime64[Y]').astype(int)+1970==2013;a=m.candidate('ss_0.3')[sel].T
    for stage in ['positive','validation']:
        key=m.yearkey(m.key_for(stage,0),2013);native=ScalarMethod('SS').detect(a,key,{'strength':.3});ee=evaluate(native,m.PAYLOAD)
        path=d.OUT/'detection'/('positive.json' if stage=='positive' else 'validation_00.json');r=next(r for r in m.read(path) if r['point']=='ss_0.3' and r['host']=='marked' and r['year']==2013)
        assert r['BER']==ee['coded_BER'];assert r['accepted']==bool(native['crc_pass'] and ee['payload_recovered']);checks.append(dict(method='SS',stage=stage,native_payload_and_crc_match=True))
    out=m.ROOT/'results/rp1_remaining_source_diagnostics_v3';m.dump(out/'detector_equivalence.json',dict(status='PASS',checks=checks,script_sha256=m.sha(__file__)));print('PASS',flush=True)
if __name__=='__main__':run()
