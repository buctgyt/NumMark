"""Serial, fresh-receiver runtime/scale benchmark on real CoverType records.

No classifier training/inference and no robustness attacks. Timing replicates
reuse one credential and input; they are not independent watermark trials.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import numpy as np
from scripts.rp1 import covertype_expansion_v1 as base
from scripts.rp1 import covertype_robustness_v1 as rob
from scripts.rp1 import image_payload_v2 as im2,image_payload_v4 as im4
from watermark.benchmark import domain_methods_v5 as dm
from watermark.benchmark import zero_numeric_v8 as za,zero_numeric_v2 as zb,classic_numeric_v1 as zc,zero_rsd_v1 as zr
from watermark.benchmark.classic_execution_v2 import CachedLi2005,zero_features
from watermark.benchmark.image_payload_v3 import CachedGort
from watermark.benchmark.legacy_adapters_v4 import make_method
from watermark.benchmark.common import Incompatible

OUT=ROOT/'results/rp1_cost_scale_v1'
REPORT=ROOT/'reports/rp1_cost_scale_v1'
CFG=ROOT/'configs/rp1/cost_scale_v1/protocol.json'
ZERO=['Camara2014-adapted',zb.KH,zb.CX,zc.BC,zc.DCT,zr.NAME]
SIZES=[1024,2048,4096,8192,16384,32768,65536]
REPEATS=3
zc.zero_features=zero_features


def norm(x):
    if isinstance(x,np.ndarray):return norm(x.tolist())
    if isinstance(x,np.generic):return norm(x.item())
    if isinstance(x,dict):return {str(k):norm(v) for k,v in x.items()}
    if isinstance(x,(tuple,list,set)):return [norm(v) for v in x]
    if isinstance(x,float) and not np.isfinite(x):return str(x)
    return x


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.pending')
    tmp.write_text(json.dumps(norm(v),ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def ah(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def seed(*v):return hashlib.sha256(json.dumps(['cost-scale-v1',*v]).encode()).digest()
def folder(name,n):return OUT/'execution'/name/str(n)


def cpu_sample():
    d={}
    for line in Path('/proc/stat').read_text().splitlines():
        t=line.split()
        if t and t[0].startswith('cpu') and t[0]!='cpu':
            a=list(map(int,t[1:]));d[int(t[0][3:])]=(sum(a),a[3]+a[4])
    return d


def prepare():
    if CFG.exists():return read(CFG)
    a=cpu_sample();time.sleep(1);b=cpu_sample()
    loads={c:1-(b[c][1]-a[c][1])/max(1,b[c][0]-a[c][0]) for c in os.sched_getaffinity(0)}
    cpu=min(loads,key=loads.get)
    data,meta=base.data('D24');rep,fit,ints,lo,hi=base.training('D24')
    validation=np.flatnonzero(data['split']==3);development=np.flatnonzero(data['split']==1)
    assert len(validation)>=max(SIZES) and len(development)>=max(SIZES)
    ids=data['row_ids'].astype(str)
    order=np.random.default_rng(int.from_bytes(base.seed('D24','validation','support')[:8],'big')).permutation(validation)
    other=np.random.default_rng(2026102601).permutation(development)
    mapping={str(n):dict(indices=np.sort(order[:n]).tolist(),negative_indices=np.sort(other[:n]).tolist(),
        numeric_float64_bytes=n*10*8,fields=10,unique_ids=len(set(ids[order[:n]]))) for n in SIZES}
    assert all(v['unique_ids']==int(k) for k,v in mapping.items())
    write(CFG.parent/'mapping.json',mapping)
    direct=list(rob.panel());assert len(direct)==27
    sources={Path(__file__),Path(base.__file__),Path(rob.__file__),Path(im2.__file__),Path(im4.__file__),
        base.cover.DATA/'prepared.npz',base.cover.DATA/'metadata.json',rob.PDF,
        base.OUT/'training/D24/Medical-CP/fit.json',CFG.parent/'mapping.json'}
    sources.update((ROOT/'src/watermark').rglob('*.py'))
    sources.update(rob.source(n,0) for n in direct)
    # Zero methods do not inherit classification utility or robust-detection claims.
    cfg=dict(version='cost-scale-v1',dataset='D24 Forest CoverType',direct_methods=direct,zero_methods=ZERO,
        incompatible=base.INCOMPATIBLE,sizes=SIZES,common_rows=2048,fields=meta.get('field_names',base.cover.NAMES),
        source_total_rows=len(data['values']),validation_rows=len(validation),development_rows=len(development),
        scaling='Seven nested subsets of genuine validation records; no duplicated/synthetic rows; all ten numeric fields; 44 protected categorical fields and target excluded from timed payload.',
        survey=dict(path=str(rob.PDF.relative_to(ROOT)),sections='III.A and IV.A',tables=[9,12],figures=[3,6],
            source_sizes_MB=[276,532,888,1124,1338,1692,2237],
            difference='Reference experiment structure, not paper-scale or Java runtime reproduction. Our numeric payload is0.08192–5.24288 MB; actual rows and bytes reported, not inflated by file formatting.'),
        cpu=cpu,cpu_initial_busy_fraction=loads[cpu],cpu_model=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
        python=sys.version,platform=platform.platform(),numpy=np.__version__,threads=1,serial_execution=True,
        timing_repeats=REPEATS,credential='one fixed method-specific historical r0 credential for direct methods; same input/key/message across timing repeats; not3/3 independent embedding validation',
        boundaries=dict(read='prepared NPZ load, separately recorded; imports/process launch excluded',
            representation='frozen-training representation preparation and subset encoding separately recorded',
            initialization='fresh method constructor before each embedding and detection separately timed',
            embed='embed() core only; direct method message lengths retained',
            projection='existing per-field integer/range and min(10ticks,1%trainingSD) budget projection separately timed',
            detect='one positive detection on a fresh receiver, caches empty; includes native index construction inside detect, excludes negatives, I/O and classifier tasks',
            receiver_context='constructor is supplied candidate numeric values, not clean original values; only original-access methods receive clean reference in detect',
            zero='full numeric subset registration and one self-verification, no historical64/512-row prefix cap',
            serialization='canonical compact JSON serialization measured separately; on-disk writes excluded',
            resource='RSS sampler10ms during algorithm work; process high-water RSS also recorded; wall and process CPU times both reported'),
        validity='Reuse historical fixed direct threshold for descriptive transfer only; single clean/other/wrong-key diagnostics outside timed detector. No new calibration or FPR guarantee; timing-failed and detection-failed methods retained.',
        side_information='frozen training-only Medical fit and representation reused; bytes recorded separately; fitting and external service costs excluded',
        resource_policy=dict(stage_wall_seconds=60,cell_wall_seconds=300,memory_RSS_GiB=4,
            larger_policy='After an actual timeout/resource limit at n, larger sizes registered not-run under the same resource budget; never plotted as measured times'),
        no_new_tasks=True,no_zero_attacks=True,created_local_date='2026-10-26',
        frozen_files={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)})
    write(CFG,cfg);print('FROZEN',len(direct)+len(ZERO),'methods x',len(SIZES),'sizes; CPU',cpu,flush=True)
    return cfg


def instance(name,c,values=None):
    x=c['x'] if values is None else values;ids=c['ids'];rep=c['rep']
    if name=='Li2005-adapted':return CachedLi2005(ids)
    if name=='Gort2017-adapted':return CachedGort(ids,fixed_column=c['fixed_column'],budget=c['budget'],lower=rep.tick_lower,upper=rep.tick_upper)
    if name in im2.methods.NAMES:return im2.methods.ImageMessage(name,ids,fixed_column=c['fixed_column'])
    if name in im4.NAMES:return im4.instance(name,dict(c,x=x))
    if name in ('SelfID','MomentCorr'):return base.newer.make(name,center=(c['fit'][0]+c['fit'][1])/2,scale=rep.std/rep.quantum)
    if name=='HGW':return dm.HGW(x,'D24/validation')
    if name=='Medical-CP':return dm.WindowMedical(x,c['names'],'D24/validation',c['medical_fit'],None)
    return make_method(name,x,ids,c['names'],'D24/covertype-v1/validation',c['fit'],c['m'],budget_ticks=10)


def rss():
    return int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:')))*1024


class Monitor:
    def __enter__(self):
        self.baseline=rss();self.peak=self.baseline;self.stop=threading.Event()
        def sample():
            while not self.stop.wait(.01):self.peak=max(self.peak,rss())
        self.thread=threading.Thread(target=sample,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.peak=max(self.peak,rss());self.stop.set();self.thread.join()


class StageTimeout(Exception):pass


def timed(stage,fn,log):
    def timeout(*_):raise StageTimeout(stage)
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,60)
    t=time.perf_counter();cpu=time.process_time()
    try:
        result=fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        log.append(dict(stage=stage,wall_seconds=time.perf_counter()-t,cpu_seconds=time.process_time()-cpu))
    return result


def context(n,log):
    a,m=timed('data_read',lambda:base.data('D24'),log)
    rep,fit,ints,lo,hi=timed('representation_setup',lambda:base.training('D24'),log)
    mapping=read(CFG.parent/'mapping.json')[str(n)];idx=np.array(mapping['indices']);neg=np.array(mapping['negative_indices'])
    def convert():
        raw=a['values'][idx];x=rep.encode(raw)
        return raw,x,rep.decode(x),rep.encode(a['values'][neg]),a['row_ids'][idx].astype(str)
    raw,x,represented,other,ids=timed('subset_preprocess',convert,log)
    budget=np.minimum(10,np.floor(.01*rep.std/rep.quantum+1e-10))
    return dict(a=a,m=m,rep=rep,fit=fit,ints=ints,lo=lo,hi=hi,idx=idx,x=x,raw=raw,represented=represented,other=other,ids=ids,
        names=a['field_names'].astype(str).tolist(),budget=budget,fixed_column=int(np.flatnonzero(budget>=1)[0]),medical_fit=read(base.OUT/'training/D24/Medical-CP/fit.json'))


def zregister(name,x,c,key,payload):
    if name=='Camara2014-adapted':return za.register(name,x,c['ids'],key,'rp1-cost-benchmark','2026-10-26T00:00:00Z')
    if name in (zb.KH,zb.CX):return zb.register(name,x,c['ids'],key,'rp1-cost-benchmark','2026-10-26T00:00:00Z',c['names'],payload)
    if name==zr.NAME:return zr.register(x,c['ids'],c['names'],key,payload)
    return zc.register(name,x,c['ids'],key,c['names'],c['rep'].quantum)


def zverify(name,x,c,key,payload,cert):
    if name=='Camara2014-adapted':
        d=za.verify(x,c['ids'],key,cert,cert['certificate_sha256']);return dict(d,score=float(d['accepted']))
    if name in (zb.KH,zb.CX):return zb.verify(x,c['ids'],key,cert,cert['certificate_sha256'],c['names'],payload)
    if name==zr.NAME:
        d=zr.extract(x,c['ids'],c['names'],key,cert,cert['certificate_sha256']);return dict(**d,**zr.score(d,payload))
    return zc.verify(x,c['ids'],key,cert,cert['certificate_sha256'],c['names'])


def one(name,n):
    cfg=read(CFG);os.sched_setaffinity(0,{cfg['cpu']})
    dest=folder(name,n);dest.mkdir(parents=True,exist_ok=True)
    log=[];rec=dict(method=name,rows=n,fields=10,input_numeric_bytes=n*80,kind='zero' if name in ZERO else 'direct',
        protocol_sha256=sha(CFG),status='running',timings=log,timing_repeats=3,initialization_reused=False,
        timing_unit='same fixed input/credential, fresh method/receiver per timing repeat',cpu_affinity=sorted(os.sched_getaffinity(0)))
    start=time.perf_counter();stage='context'
    try:
        c=context(n,log);rec['input_sha256']=ah(c['x']);rec['indices_sha256']=ah(c['idx']);rec['public_ids_sha256']=ah(c['ids'])
        rec['field_budget_ticks']=c['budget'];rec['representation_bytes']=len(json.dumps(norm(c['rep'].to_dict())).encode())
        original_hash=ah(c['x']);results=[];digests=[];side_digests=[]
        with Monitor() as mon:
            if name in ZERO:
                key=seed('zero-key');payload=np.unpackbits(np.frombuffer(seed('zero-payload')[:4],np.uint8));x=c['raw']
                rec.update(information_bits=32 if name in (zb.CX,zr.NAME) else 0,original_reference_bytes=0,full_registered_cells=x.size,original_access=False)
                for j in range(REPEATS):
                    stage='registration';cert=timed(stage,lambda:zregister(name,x,c,key,payload),log)
                    body=timed('certificate_serialize',lambda:json.dumps(norm(cert),sort_keys=True,separators=(',',':'),allow_nan=False).encode(),log)
                    stage='verification';d=timed(stage,lambda:zverify(name,x,c,key,payload,cert),log)
                    results.append(d);digests.append(ah(x));side_digests.append(hashlib.sha256(body).hexdigest())
                    if j==0:(dest/'certificate.json').write_bytes(body)
                rec['certificate_bytes']=len(body);rec['side_bytes']=len(body);rec['modified_cells']=0;rec['modified_rows']=0
                stage='zero_diagnostics'
                negative=timed('other_content_diagnostic',lambda:zverify(name,c['rep'].decode(c['other']),c,key,payload,cert),log)
                wrong=timed('wrong_key_diagnostic',lambda:zverify(name,x,c,seed('zero-wrong'),payload,cert),log)
                rec['diagnostics']=dict(other_content=negative,wrong_key=wrong,rule='self/other/wrong-key diagnostics only; no calibrated FPR claim',degenerate=(name==zc.BC and np.all(x>=0)))
                rec['field_pass']=True;rec['budget_pass']=True
            else:
                src=read(rob.source(name,0));key=bytes.fromhex(src['key_hex']);payload=bytes.fromhex(src['payload_hex'])
                threshold=src.get('validation',src.get('detection_validation',{})).get('threshold')
                rec.update(key_hex=key.hex(),payload_hex=payload.hex(),information_bits=src['information_bits'],historical_threshold=threshold,
                    historical_source=str(rob.source(name,0).relative_to(ROOT)),threshold_scope='Transferred fixed threshold; not recalibrated for this size')
                side=None;y=None
                for j in range(REPEATS):
                    np.random.seed(20261026);random.seed(20261026)
                    stage='embedding_initialization';method=timed(stage,lambda:instance(name,c),log)
                    if j==0:
                        rec['parameters']=getattr(method,'p',{});rec['capability']=getattr(method,'capability',{})
                        rec['original_access']=bool(rec['capability'].get('original_access',False))
                        rec['original_reference_bytes']=int(c['x'].nbytes) if rec['original_access'] else 0
                        rec['training_fit_bytes']=len(json.dumps(c['medical_fit']).encode()) if name=='Medical-CP' else 0
                    stage='embedding';proposal,side,diag=timed(stage,lambda:method.embed(c['x'],key,payload),log)
                    stage='projection';y=timed(stage,lambda:c['rep'].encode(c['rep'].decode(c['rep'].project(proposal,c['x'],10))),log)
                    body=timed('side_serialize',lambda:json.dumps(norm(side),sort_keys=True,separators=(',',':'),allow_nan=False).encode(),log)
                    # Simulate receiver-loaded side information, no object identity reuse.
                    receiver_side=json.loads(body)
                    stage='receiver_initialization';receiver=timed(stage,lambda:instance(name,c,y),log)
                    stage='detection';d=timed(stage,lambda:rob.decode(receiver,c['x'],y,receiver_side,key,payload),log)
                    results.append(d);digests.append(ah(y));side_digests.append(hashlib.sha256(body).hexdigest())
                    if j==0:
                        np.savez_compressed(dest/'candidate.npz',values=y,indices=c['idx'])
                        (dest/'side.json').write_bytes(body);rec['embedding_diagnostics']=diag
                        rec['projection_changed_cells']=int(np.count_nonzero(y!=proposal))
                    del method,receiver
                rec['side_bytes']=len(body)
                delta=y-c['x'];changed=delta!=0
                rec.update(modified_cells=int(changed.sum()),modified_rows=int(np.any(changed,axis=1).sum()),modified_fraction=float(changed.mean()),
                    max_tick_change=float(np.abs(delta).max()),watermark_nrmse=float(np.sqrt(np.mean((delta*c['rep'].quantum/np.where(c['rep'].std>0,c['rep'].std,1))**2))),
                    budget_pass=bool(np.all(abs(delta)<=c['budget']+1e-9)),field_pass=bool(np.isfinite(y).all() and np.all(y>=c['rep'].tick_lower) and np.all(y<=c['rep'].tick_upper) and np.array_equal(y,np.rint(y))))
                stage='diagnostics';neg={}
                for label,values,k in [('unmarked',c['x'],key),('other_content',c['other'],key),('wrong_key',y,seed('wrong-key'))]:
                    receiver=timed(label+'_initialization',lambda:instance(name,c,values),log)
                    neg[label]=timed(label+'_diagnostic',lambda:rob.decode(receiver,c['x'],values,receiver_side,k,payload),log)
                rec['diagnostics']=neg
            rec['rss_baseline_bytes']=mon.baseline;rec['rss_sampled_peak_bytes']=mon.peak;rec['rss_increment_bytes']=max(0,mon.peak-mon.baseline)
        assert original_hash==ah(c['x']),'input was modified in place'
        rec.update(status='complete',positive_results=results,output_hashes=digests,side_hashes=side_digests,
            deterministic_output=len(set(digests))==1,deterministic_side=len(set(side_digests))==1,
            modified_scope_note='Actual modifications recorded; no assertion that all input cells were scanned by native algorithm')
    except StageTimeout as e:rec.update(status='timeout',failed_stage=str(e),reason='60 second per-call wall limit; partial timings not treated as completed repeats')
    except Incompatible as e:rec.update(status='incompatible_at_size',failed_stage=stage,reason=str(e))
    except Exception as e:rec.update(status='execution_error',failed_stage=stage,reason=repr(e),traceback=traceback.format_exc())
    rec['process_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    rec['worker_wall_seconds']=time.perf_counter()-start
    rec['artifacts']={f.name:sha(f) for f in dest.iterdir() if f.name not in ('record.json','stderr.log') and f.suffix!='.pending'}
    write(dest/'record.json',rec)
    print('CELL',name,n,rec['status'],round(rec['worker_wall_seconds'],2),flush=True)


def run():
    cfg=read(CFG)
    for p,h in cfg['frozen_files'].items():assert sha(ROOT/p)==h,p
    methods=cfg['direct_methods']+cfg['zero_methods'];done=0;limited={}
    # Same size across all methods first; deterministic shuffled order reduces family/time confounding.
    for n in SIZES:
        order=list(methods);random.Random(20261026+n).shuffle(order)
        for name in order:
            dest=folder(name,n);p=dest/'record.json'
            if p.exists():
                old=read(p);assert old['protocol_sha256']==sha(CFG)
                if old['status'] in ('timeout','resource_limit'):limited[name]=n
                done+=1;continue
            if name in limited:
                write(p,dict(method=name,rows=n,kind='zero' if name in ZERO else 'direct',status='not_run_resource_limit',
                    reason=f'Earlier size {limited[name]} reached frozen resource limit',protocol_sha256=sha(CFG),timings=[]))
                done+=1;continue
            dest.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0',TMPDIR=str(OUT/'tmp'))
            (OUT/'tmp').mkdir(exist_ok=True)
            start=time.monotonic();killed=None
            with (dest/'stderr.log').open('w') as err:
                proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'one','--method',name,'--size',str(n)],env=env,stderr=err,cwd=ROOT)
                while proc.poll() is None:
                    time.sleep(.5)
                    try:
                        txt=Path(f'/proc/{proc.pid}/status').read_text();mem=int(next(l.split()[1] for l in txt.splitlines() if l.startswith('VmRSS:')))*1024
                    except (FileNotFoundError,StopIteration):mem=0
                    if time.monotonic()-start>cfg['resource_policy']['cell_wall_seconds'] or mem>4*1024**3:
                        killed='worker wall limit' if mem<=4*1024**3 else '4GiB RSS limit';proc.kill();proc.wait();break
            if killed or not p.exists():
                write(p,dict(method=name,rows=n,kind='zero' if name in ZERO else 'direct',status='resource_limit' if killed else 'execution_error',
                    reason=killed or f'worker exit {proc.returncode}',protocol_sha256=sha(CFG),timings=[],worker_wall_seconds=time.monotonic()-start))
            rec=read(p)
            if rec['status'] in ('timeout','resource_limit'):limited[name]=n
            done+=1;write(OUT/'progress.json',dict(completed_or_registered=done,total=len(SIZES)*len(methods),last_method=name,last_rows=n,last_status=rec['status'],resource_limited=limited))
            print('PROGRESS',done,'/',len(SIZES)*len(methods),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','one']);p.add_argument('--method');p.add_argument('--size',type=int);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='run':run()
    else:one(a.method,a.size)
