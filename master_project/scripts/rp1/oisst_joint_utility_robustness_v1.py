"""Frozen OISST products: total utility and paired sparse numeric attacks.

No embedding, fitting, parameter search, or change to existing result files.
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
from scripts.rp1.recovery_robustness_v1 import clone_receiver
m, A = u.m, u.A
OUT = ROOT/'results/rp1_oisst_joint_v1'
REP = ROOT/'reports/rp1_oisst_joint_v1'
CFG = ROOT/'configs/rp1/oisst_joint_v1'
LEVELS = [1, 5, 10]
METHODS = ['HGW', 'SDHSW', 'WATERMILL', 'QIM']

def rel(p): return str(Path(p).relative_to(ROOT))
def read(p): return A.read(ROOT/p)
def write(p, x): u.write(p, x)
def digest(x): return hashlib.sha256(json.dumps(A.clean(x),sort_keys=True).encode()).hexdigest()
def master():
    with (ROOT/'reports/rp1_protection_utility_master_v1/results_master.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def source(row):
    reg, base, c, obj, policy = u.selected(row)
    return reg, base, c, obj, policy
def build_job(job):
    row = next(r for r in m.b.rows() if r['dataset']=='D04' and r['method']==job['method'])
    reg, base, c, obj, policy = source(row)
    if job['method']=='QIM': m.set_value(obj, 'QIM', job['strength'])
    return c, obj, policy
def records(job):
    if job['variant']=='current':
        reg = next(r for r in u.jobs() if r['dataset']=='D04' and r['method']==job['method'])
        return reg['configurations']
    if job['variant']=='upper': return read(job['source'])['checks']
    return next(t['checks'] for t in read(job['source'])['trials'] if t['value']==job['strength'])

def prepare():
    CFG.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
    assert not (CFG/'protocol.json').exists(), 'Protocol already exists; use --run for frozen jobs'
    mm=master(); jobs=[]; provenance={}
    for name in METHODS:
        row=next(r for r in m.b.rows() if r['dataset']=='D04' and r['method']==name)
        reg,base,c,obj,policy=source(row)
        for val in ([1.,2.,5.,10.] if name=='QIM' else [None]):
            r=next(r for r in mm if r['dataset']=='D04' and r['method']==name and
                   (float(r['parameter_value'])==val if name=='QIM' else r['origin']=='当前选定'))
            variant='current' if val in (None,1.) else 'upper' if val==10 else 'search'
            src=reg['baseline_summary'] if variant=='upper' else 'results/rp1_minimum_budget_v1/pairs/D04/QIM/search.json' if variant=='search' else 'configs/rp1/minimum_budget_v1/selected_configurations.json'
            job=dict(config_id=r['config_id'],method=name,strength=val,variant=variant,source=src,
                     input_sha256=A.fingerprint(c['raw']),indices_sha256=A.fingerprint(c['idx']),shape=c['raw'].shape,
                     policy=policy,quantum=c['rep'].quantum,training_std=c['rep'].std,lower=c['lo'],upper=c['hi'],
                     parameters=r['parameter_summary'], prior_nrmse=float(r['total_NRMSE_input']))
            recs=records(job); assert len(recs)==3
            job['products']=[]
            for rec in recs:
                for path in [rec['saved_product'],rec['side_file'],src]:provenance[path]=A.sha(ROOT/path)
                job['products'].append(dict(path=rec['saved_product'],sha256=A.sha(ROOT/rec['saved_product']),
                                            side_path=rec['side_file'],side_sha256=A.sha(ROOT/rec['side_file']),
                                            credentials_sha256=digest([rec['key_hex'],rec['payload_hex']])))
            jobs.append(A.clean(job))
    assert len({(j['input_sha256'],j['indices_sha256'],str(j['shape']),j['policy'],str(j['training_std'])) for j in jobs})==1
    valid=np.flatnonzero(np.isfinite(c['raw']).ravel()); assert len(valid)==c['raw'].size==432448
    masks=[]
    for repeat in range(3):
        for seed in range(10):
            label=f'oisst-joint-v1/{jobs[0]["input_sha256"]}/{repeat}/{seed}'
            rng=np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big'))
            positions=rng.permutation(valid)[:len(valid)*max(LEVELS)//100]
            signs=rng.choice(np.array([-1,1],np.int8),size=len(positions))
            p=OUT/'masks'/f'r{repeat}_s{seed}.npz';p.parent.mkdir(exist_ok=True)
            np.savez_compressed(p,positions=positions,signs=signs)
            masks.append(dict(repeat=repeat,seed=seed,path=rel(p),sha256=A.sha(p)))
    for path in ['scripts/rp1/oisst_joint_utility_robustness_v1.py','scripts/rp1/minimum_budget_v1.py',
                 'scripts/rp1/recovery_use_update_v1.py','scripts/rp1/no_attack_recovery_v1.py',
                 'src/watermark/benchmark/numerical_adapters_v2.py','src/watermark/benchmark/methods.py',
                 'SciWaterBench/owb/methods.py','SciWaterBench/owb/payload.py']:
        provenance[path]=A.sha(ROOT/path)
    write(CFG/'protocol.json',dict(status='frozen_before_attacks',date='2026-11-09',jobs=jobs,masks=masks,
        levels_percent=LEVELS,amplitude_training_std=.01,valid_scalar_count=len(valid),
        amplitude_celsius=float(c['rep'].std[0]*.01),unit='finite SST grid-cell/time scalar',
        randomization='3 existing credential repeats x 10 attack masks, paired across all 7 configurations; nested masks across levels',
        perturbation='add signed amplitude in physical Celsius, clip only to declared field bounds; preserve dtype, shape, indices and original decoder preprocessing',
        rounding='no attack-side requantization; native receiver restored() retains its frozen rounding',
        exact_recovery='64 payload bits all correct, no exception; CRC tracked separately',
        errors='retain decoder exceptions in denominator; BER undefined if decoder raises',
        utility='pre-attack original physical data to final saved product, fixed existing MHW/DHW evaluator',
        expected_attacks=630,expected_clean_checks=21,new_embeddings=0,new_training=0,
        cache='reuse existing full-data science cache if hash and indices match; compute only missing QIM2/5',
        source_manifest=provenance))
    print('FROZEN 7 configurations, 21 products, 30 shared masks, 630 attacks',flush=True)

def work(job):
    start=time.monotonic(); dest=OUT/'configurations'/job['config_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return read(rel(dest/'complete.json'))
    protocol=read(rel(CFG/'protocol.json')); c,obj,policy=build_job(job)
    assert A.fingerprint(c['raw'])==job['input_sha256'] and policy==job['policy']
    before_parameters=digest(m.parameters(obj)); rows=[]; utilities=[]; sources={}
    usage_path=f'results/rp1_recovery_evaluation_v1/uses/D04/{job["method"]}/record.json'
    usage=read(usage_path);sources[usage_path]=A.sha(ROOT/usage_path)
    for repeat,rec in enumerate(records(job)):
        p=ROOT/rec['saved_product']; assert A.sha(p)==job['products'][repeat]['sha256']
        assert A.sha(ROOT/rec['side_file'])==job['products'][repeat]['side_sha256']
        assert digest([rec['key_hex'],rec['payload_hex']])==job['products'][repeat]['credentials_sha256']
        w=u.load(p)['values']; whash=A.fingerprint(w)
        side=read(rec['side_file']);key=bytes.fromhex(rec['key_hex']);message=bytes.fromhex(rec['payload_hex'])
        clean=m.decode(clone_receiver(obj),c,m.restored(c,w),side,key,message)
        assert clean['ber']==0 and clean['message_bits']==64 and clean.get('crc') is not False
        d=m.b.distortion(c['_metric_context'],w,reference=c['raw']);assert d['field_constraints_pass']
        if job['variant'] in ('current','upper'):
            check=usage['checks'][repeat]
            if job['variant']=='current':assert check['saved_product']==rec['saved_product']
            scored=check['task']['total'] if job['variant']=='current' else check['upper_task']['total']
            metrics=scored['marked_metrics']; science_source=usage_path; reused=True
        else:
            sig=hashlib.sha256(('D04'+A.fingerprint(w)+A.fingerprint(np.asarray(c['idx']))).encode()).hexdigest()
            prior=ROOT/'results/rp1_recovery_evaluation_v1/task_cache/D04'/f'{sig}.json'
            if prior.exists():
                scored=read(rel(prior));assert scored['input_values_sha256']==whash and scored['indices_sha256']==job['indices_sha256']
                metrics=scored['metrics'];science_source=rel(prior);sources[science_source]=A.sha(prior);reused=True
            else:
                u.OUT=OUT/'science_evaluation'
                scored,_,reused=u.task('D04',c,w)
                metrics=scored['metrics'];science_source=rel(u.OUT/'task_cache/D04'/f'{sig}.json')
        utilities.append(dict(config_id=job['config_id'],method=job['method'],strength=job['strength'],repeat=repeat,
            product=rel(p),product_sha256=A.sha(p),array_sha256=whash,clean=clean,
            nrmse=d.get('total_nrmse',d['nrmse']),distortion=d,metrics=metrics,science_source=science_source,science_reused=reused))
        for seed in range(10):
            mask=next(x for x in protocol['masks'] if x['repeat']==repeat and x['seed']==seed)
            assert A.sha(ROOT/mask['path'])==mask['sha256']; z=u.load(ROOT/mask['path'])
            for level in LEVELS:
                count=w.size*level//100;pos=z['positions'][:count];sgn=z['signs'][:count]
                y=w.copy();flat=y.ravel();original=flat[pos].copy();proposal=original+sgn*protocol['amplitude_celsius']
                limited=np.clip(proposal,float(c['lo'][0]),float(c['hi'][0]));flat[pos]=limited
                changed=int(np.count_nonzero(flat[pos]!=original));assert changed==count
                actual=flat[pos]-original
                assert np.isfinite(y).all() and y.shape==w.shape and y.dtype==w.dtype
                out=dict(config_id=job['config_id'],method=job['method'],strength=job['strength'],repeat=repeat,seed=seed,
                    level_percent=level,selected_count=count,changed_count=changed,clipped_count=int(np.count_nonzero(limited!=proposal)),
                    actual_fraction=changed/w.size,actual_abs_delta_min=float(abs(actual).min()),actual_abs_delta_max=float(abs(actual).max()),
                    positions_sha256=A.fingerprint(pos),signs_sha256=A.fingerprint(sgn),mask_path=mask['path'],
                    attacked_sha256=A.fingerprint(y),receiver_changed_count=int(np.count_nonzero(m.restored(c,y)!=m.restored(c,w))))
                try:
                    dec=m.decode(clone_receiver(obj),c,m.restored(c,y),side,key,message)
                    assert dec['message_bits']==64 and 0<=dec['ber']<=1
                    out.update(status='evaluated',**dec,exact_recovery=dec['ber']==0,crc_pass=dec.get('crc'),
                               exact_and_crc=dec['ber']==0 and dec.get('crc') is not False)
                except Exception as e:
                    out.update(status='decoder_failure',ber=None,exact_recovery=False,crc_pass=None,exact_and_crc=False,error=repr(e))
                rows.append(out)
        write(dest/f'repeat{repeat}.json',dict(utility=utilities[-1],attacks=rows[-30:]))
        assert A.fingerprint(w)==whash
        print('PROGRESS',job['method'],job['strength'],'repeat',repeat,'attacks',len(rows),flush=True)
    assert digest(m.parameters(obj))==before_parameters
    assert math.isclose(float(np.mean([x['nrmse'] for x in utilities])),job['prior_nrmse'],abs_tol=1e-12)
    result=dict(status='complete',config_id=job['config_id'],method=job['method'],strength=job['strength'],
        utilities=utilities,attacks=rows,source_manifest=sources,seconds=time.monotonic()-start)
    write(dest/'complete.json',result);return result

def run(workers):
    p=read(rel(CFG/'protocol.json'))
    assert all(A.sha(ROOT/path)==h for path,h in p['source_manifest'].items()), 'Frozen source changed'
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(work,j) for j in p['jobs']]
        for f in as_completed(futures):
            r=f.result();print('DONE',r['method'],r['strength'],flush=True)
    print('ALL COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--run',action='store_true');ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    if args.prepare:prepare()
    if args.run:run(args.workers)
