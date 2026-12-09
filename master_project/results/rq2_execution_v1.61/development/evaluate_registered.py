"""Development-only evaluator; imports unchanged registered methods.

Reproduce with .venv/bin/python (PYTHONDONTWRITEBYTECODE=1 and BLAS threads=1).
No detector, Level1/2, confirmation, Test, or MatchedNoise call is made.
Writes measurement/provenance records, never candidate SST arrays.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import sys, json, hashlib, math, time, platform, multiprocessing, contextlib, types
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy
from scipy import linalg
import netCDF4

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT/'SciWaterBench', ROOT/'src', ROOT/'v2_srp_watermark/src'):
    sys.path.insert(0, str(_p))
from owb.keys import manifest_key
from owb.methods import Legacy
from baselines_v07.methods import AK
from watermark.hgw_adapter import core as hgw
from watermark.data import temporal_blocks, week_pairs

KEY_IDS = [f'embed_{i:03d}' for i in range(1, 21)]
PAYLOAD = bytes.fromhex('4f49535354563231')  # same pre-evaluation binding as initial run
STRATA = [('RQ2_LOW_RMSE_0005', .0005, .000475, .000525),
          ('RQ2_MAIN_RMSE_0010', .001, .00095, .00105),
          ('RQ2_HIGH_RMSE_0030', .003, .00285, .00315)]
REG = json.loads((ROOT/'results/rq2_preflight_v1.62/candidate_registry_canonical.json').read_text())
PROFILES = {'AK':'AK_oisst_packed_mapping', 'SRP-WM':'SRP-WM_oisst_representation_mapping',
            'ST-Mark':'ST-Mark_pinned_published_code_variant', 'HGW':'HGW_restricted_reversible_profile_B'}

def dump(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=lambda x: x.item() if hasattr(x, 'item') else x.tolist() if hasattr(x, 'tolist') else str(x))+'\n')

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(8<<20), b''): h.update(block)
    return h.hexdigest()

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def load_dev():
    global XP, X, IDX, LAT, LON, MASK, KEYS
    assert sha(ROOT/'docs/RQ2_Execution_Lock_v1.61.md') == 'e1b580b864e52f7c441aacb5a48b6aad8521329e43b11896dd50145e2b0e94a1'
    pre = json.loads((ROOT/'results/rq2_preflight_v1.62/preflight_summary.json').read_text())
    for p, ref in next(c for c in pre['checks'] if c['name']=='config_references')['files'].items():
        assert sha(ROOT/p)==ref['sha256'], p
    assert sha(ROOT/'results/rq2_preflight_v1.62/candidate_registry_canonical.json') == pre['candidate_registry_canonical_sha256']
    source = ROOT/'data/processed/oisst_train_original.nc'
    assert sha(source)=='e7fb6850e2e8ca4d71b6be289636eef2f3aed4af1dc6797b055ca133837e3ea5'
    assert sha(ROOT/'data/lsmask.nc')=='7f5a9e7459a42c29ec5658e1458f71205034de1a01fc30f8225d5905a8fe2078'
    with netCDF4.Dataset(source) as d, netCDF4.Dataset(ROOT/'data/lsmask.nc') as m:
        MASK = np.asarray(m.variables['mask'][0])==1
        LAT = np.asarray(d.variables['lat'][:], dtype=float)
        LON = np.asarray(d.variables['lon'][:], dtype=float)
        assert np.array_equal(LAT, m.variables['lat'][:]) and np.array_equal(LON, m.variables['lon'][:])
        tv = d.variables['time']; times=np.asarray(tv[:1566])
        dates=[str(t)[:10] for t in netCDF4.num2date(times, tv.units)]
        assert dates[0]=='1989-12-31' and dates[-1]=='2019-12-29' and np.all(np.diff(times)==7)
        v=d.variables['sst']; v.set_auto_maskandscale(False)
        packed=np.asarray(v[:1566], dtype=np.int16)  # ONLY development SST read
    IDX=np.flatnonzero(MASK.ravel()).astype(np.int64)
    XP=np.ascontiguousarray(packed.reshape(1566,-1)[:,IDX].T)
    assert XP.shape==(44219,1566) and XP.min()>=-500 and XP.max()<=4000
    X=XP.astype(np.float64)*.01  # manifest physical-domain scale; no implicit float32 decode
    assert np.array_equal(np.rint(X/.01).astype(np.int16), XP)
    assert np.all(np.diff(IDX)>0)
    assert sum(len(week_pairs(b))*2 for b in temporal_blocks(1566,52,26))==1566
    root=bytes.fromhex((ROOT/'keys/watermark_v1.key').read_text().strip())
    KEYS={k:manifest_key(root,k) for k in KEY_IDS}
    dump('support_verification.json', {
        'status':'PASS', 'split':'development', 'host_block_id':'DEV_19891231_20191229_full_ocean',
        'weeks':1566, 'ocean_points':44219, 'values_per_key':int(X.size),
        'mask_ocean_indices_sha256':array_sha(IDX), 'packed_dev_point_time_sha256':array_sha(XP),
        'decoded_dev_point_time_sha256':array_sha(X), 'dates_sha256':hashlib.sha256('\n'.join(dates).encode()).hexdigest(),
        'pk_encoding':'time*64800 + lat_index*360 + lon_index', 'pk_unique':True,
        'input_packed_roundtrip':True, 'finite_full_support':True,
        'sst_indices_read':[0,1565], 'validation_sst_read':False, 'confirmation_sst_read':False, 'test_opened':False,
        'file_hash_scope':'whole Train container for byte-integrity only; decoded SST access restricted to development',
        'key_ids':KEY_IDS, 'derived_key_sha256':{k:hashlib.sha256(v).hexdigest() for k,v in KEYS.items()},
        'root_bytes_serialized':False})

def measure(y):
    assert y.shape==X.shape and y.dtype==np.float64 and np.all(np.isfinite(y))
    sse=0.; maxd=0.
    for start in range(0,len(X),1024):
        delta=y[start:start+1024]-X[start:start+1024]
        sse+=float(np.sum(delta*delta,dtype=np.float64))
        maxd=max(maxd,float(np.max(np.abs(delta))))
    return {'sse':sse,'n':int(X.size),'rmse':math.sqrt(sse/X.size),'max_delta':maxd,'valid_support':True}

def srp_worker(kid):
    t=time.monotonic(); obj=Legacy('SRP-WM'); obj.prepare(X, KEYS[kid], PAYLOAD, CFG)
    carrier_rms=float(np.sqrt(np.mean(obj.raw**2)))
    rows={}
    for c in REG['SRP-WM']['candidates']:
        strength=float(c['strength'])
        y=obj.embed(X, PAYLOAD, KEYS[kid], {**CFG,'strength':strength})
        row=measure(y); del y
        # Independent property of registered RMS normalization. Actual values above are authoritative.
        assert abs(row['rmse']-strength) < 1e-12
        row.update(raw_carrier_rms=carrier_rms, native_embed_called=True, basis_rank=300)
        rows[c['candidate_id']]=row
    dump('srp_verified_keys/'+kid+'.json', {'key_id':kid,'runtime_s':time.monotonic()-t,'candidates':rows})
    return kid,rows

def run_srp():
    global CFG
    t=time.monotonic()
    print('SRP fitting fixed rank-300 on full development only',flush=True)
    u,s,_=linalg.svd(X-X.mean(axis=1)[:,None],full_matrices=False,check_finite=True,lapack_driver='gesdd')
    u=u[:,:300].copy()
    CFG={'basis':u,'singular':s,'indices':IDX,'lat':LAT,'nlon':360}
    # Fitted embedding reference, not a watermarked SST artifact. Frozen before candidate evaluation.
    np.save(OUT/'srp_development_basis.npy',u)
    np.save(OUT/'srp_development_singular_values.npy',s)
    dump('basis_provenance.json', {'fit_split':'development','rank':300,'weeks':1566,'ocean_points':44219,
        'recipe':'scipy.linalg.svd(X-X.mean(axis=1)[:,None],full_matrices=False,lapack_driver=gesdd)',
        'basis_sha256':sha(OUT/'srp_development_basis.npy'),'singular_values_sha256':sha(OUT/'srp_development_singular_values.npy'),
        'source_declaration':'SciWaterBench/configs/mvp_v0.2.1.json:pod_rank=300; SciWaterBench/owb/metrics.py:pod_fit recipe only',
        'level2_metrics_called':False,'legacy_full_train_basis_read':False,
        'payload_hex':PAYLOAD.hex(),'block_weeks':52,'partial_min':26,
        'basis_frozen_before_candidate_evaluation':True})
    (OUT/'srp_verified_keys').mkdir(exist_ok=True)
    per={c['candidate_id']:{} for c in REG['SRP-WM']['candidates']}
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('fork')) as pool:
        futures=[pool.submit(srp_worker,k) for k in KEY_IDS]
        for f in as_completed(futures):
            kid,rows=f.result()
            for cid,row in rows.items(): per[cid][kid]=row
            print('SRP verified',kid,flush=True)
    dump('srp_verified_measurements.json', {'method':'SRP-WM','runtime_s':time.monotonic()-t,
        'measurement':'actual registered Legacy.embed output minus Original, float64; full development support',
        'per_candidate':per})

def stmark_verify():
    # Existing snapshot imports tqdm only for progress display. No native numeric source substitution.
    try: import tqdm
    except ImportError:
        mod=types.ModuleType('tqdm');mod.tqdm=lambda iterable,**kwargs:iterable;sys.modules['tqdm']=mod
    from reproduction_phase1 import stmark_phase1 as phase
    source_manifest=json.loads((ROOT/'SciWaterBench/results/baseline_phase1/source_manifest.json').read_text())
    assert source_manifest['commit']=='18c628fe8771a3ade7e4381a25a607b3136679d8'
    for rec in source_manifest['files']: assert sha(phase.SRC/rec['file'])==rec['sha256']
    emb=phase.module('watermark_embedding_sst',1.0)
    grid=np.full((1566,180,360),np.nan,dtype=np.float64)
    grid.reshape(1566,-1)[:,IDX]=X.T
    grid=grid[:,::-1,:]; mask=MASK[::-1,:];lat=LAT[::-1]
    print('ST verifying development carriers and native arithmetic',flush=True)
    with (OUT/'stmark_verification.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        points=emb.extract_candidate_points(grid,LON,lat,None,mask)
        pa,pb=emb.find_Pa_Pb(points)
        mark=np.asarray(emb.load_watermark(str(phase.SRC/'watermark2.bin')),dtype=np.uint8)
        counts,labels,idx=phase.groups(emb,points,pa,pb,len(mark))
        assert np.all(counts>0) and len(np.unique(idx[:,0]*360+idx[:,1]))==len(idx)
        assert np.all(mask[idx[:,0],idx[:,1]])
        values=grid[:,idx[:,0],idx[:,1]];bits=mark[labels]
        othermask=mask.copy();othermask[idx[:,0],idx[:,1]]=False
        base=grid[:,othermask].astype(np.float32).astype(np.float64)-grid[:,othermask]
        base_sse=float(np.sum(base**2));base_max=float(np.max(np.abs(base)))
        old=json.loads((OUT/'st_selection.json').read_text());records=[]
        # Check source scalar arithmetic across every carrier on fixed first/last development weeks.
        sample=grid[[0,1565]]
        for c in REG['ST-Mark']['candidates']:
            delta=float(c['delta'])
            y=emb.qim_embed(sample,LON,lat,None,points,pa,pb,mark,delta,os.devnull)
            expected=sample.astype(np.float32)
            expected[:,idx[:,0],idx[:,1]]=(delta*(np.round(values[[0,1565]]/delta)+.5*bits[None])).astype(np.float32)
            assert np.array_equal(y,expected,equal_nan=True)
            d=(delta*(np.round(values/delta)+.5*bits[None])).astype(np.float32).astype(np.float64)-values
            sse=base_sse+float(np.sum(d*d));rmse=math.sqrt(sse/X.size);maxd=max(base_max,float(np.max(np.abs(d))))
            previous=next(r for r in old['candidates'] if r['candidate_id']==c['candidate_id'])
            assert abs(rmse-previous['rmse_dev_pool'])<1e-15
            assert maxd==previous['max_delta_dev_max']
            records.append({'candidate_id':c['candidate_id'],'sse':sse,'n':int(X.size),'rmse':rmse,'max_delta':maxd,
                            'native_sample_exact_match':True,'valid_support':True})
            del y,expected,d
    dump('stmark_fixed_reference.json', {'phase_commit':source_manifest['commit'],'pa':list(pa),'pb':list(pb),
        'carrier_points':points,'group_counts':counts.tolist(),'usable_carriers':len(idx),'native_mark_bits':216,
        'native_mark_sha256':sha(phase.SRC/'watermark2.bin'),'fit_split':'development','key_role':'registered_reference'})
    dump('stmark_verification.json',{'status':'PASS','native_comparison_weeks':[0,1565],
        'native_comparison_scope':'All usable carriers, all 12 registered deltas; array-exact including float32 conversion',
        'full_support_measurement_weeks':1566,'valid_support':True,'group_coverage':216,
        'fixed_reference_sha256':sha(OUT/'stmark_fixed_reference.json'),'candidates':records})
    print('ST verification PASS',flush=True)

if __name__=='__main__':
    load_dev()
    dump('verification_environment.json', {'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,
        'netCDF4':netCDF4.__version__,'platform':platform.platform(),'blas_threads':1,
        'evaluator_sha256':sha(__file__),'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    if sys.argv[1]=='srp': run_srp()
    elif sys.argv[1]=='stmark': stmark_verify()
    else: raise ValueError('Allowed stages: srp, stmark')
