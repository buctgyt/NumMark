"""Two prespecified AK single-parameter series, fixed legacy threshold and attacks."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,json,hashlib,time,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import nonqim_utility_completion_v1 as comp
from scripts.rp1 import common_attacks_v1 as attacks
u,A,m=comp.u,comp.A,comp.m
pres=comp.pres
OUT=ROOT/'results/rp1_ak_parameter_joint_v1'
CFG=ROOT/'configs/rp1/ak_parameter_joint_v1/protocol.json'
PARENT='D21-AK-b015e35866'
GRID=[(g,1) for g in (2,4,8)]+[(1,x) for x in (2,3,4)]

def prepare():
    paths=[Path(__file__),Path(comp.__file__),Path(attacks.__file__),ROOT/'src/watermark/benchmark/methods.py',ROOT/'src/watermark/benchmark/numerical_adapters_v2.py']
    for i in range(3):
        base=ROOT/f'results/rp1_domain_expansion_v5/execution/D21/AK/validation/r{i}'
        paths.extend(base/f for f in ('record.json','candidate.npz','side.json'))
        r=A.read(base/'record.json');paths.extend(ROOT/p for p in r['calibration_records'])
    paths.extend([ROOT/f'results/rp1_common_attacks_v1/execution/presence/{PARENT}/complete.json',ROOT/'results/rp1_nonqim_utility_completion_v1/complete.json'])
    p=dict(status='frozen_before_new_parameter_runs',parent_config_id=PARENT,
      jobs=[dict(config_id=f'D21-AK-g{g}-xi{x}-joint-v1',gamma=g,xi=x) for g,x in GRID],
      series={'gamma':[1,2,4,8],'xi':[1,2,3,4]},control='Vary gamma with xi=1; vary xi with gamma=1. Shared baseline (1,1) reused after exact output replay.',
      input='Existing RNA-Seq 64x512 input and public IDs, same three saved credentials, existing quantization and export projection budget10.',
      threshold=2.7500000000000004,threshold_rule='Reuse AK baseline calibration-frozen standardized-score threshold for every point; no validation/attack tuning. This is a fixed-operating-threshold comparison, not separate per-point calibration or guaranteed equal FPR.',
      attacks=attacks.ATTACKS,levels=attacks.LEVELS,seeds=attacks.SEEDS,
      negatives='One wrong key per original common-attack seed, reused across parameter values and credentials. Also clean unmarked and same 30 wrong keys. Report failures and denominators; do not claim population FPR.',
      utilities='Original raw to final saved watermarked data; training-SD NRMSE; original frozen classifier; same 120-record validation science Top20 and rank.',
      clean_failure='Retain every predeclared point and its attacked results for diagnosis; exclude clean failures from eligible candidates.',
      expected_new_embeddings=18,expected_attack_observations=13500,expected_utility_evaluations=18,new_training=0,
      sources={str(p.relative_to(ROOT)):comp.hashfile(p) for p in paths})
    if CFG.exists():assert A.read(CFG)==p
    else:u.write(CFG,p)
    print('FROZEN',len(GRID),'configurations',flush=True)

def work(job):
    start=time.monotonic();dest=OUT/job['config_id'];dest.mkdir(parents=True,exist_ok=True)
    protocol=A.read(CFG);ph=comp.hashfile(CFG)
    u.PAIRS=[('total',0,1)];u.se.PAIRS=[('total',0,1)]
    # Keep utility evaluator's products in this run's own directory.
    comp.OUT=OUT/'utilities'
    rr=[]
    for i in range(3):
        path=f'results/rp1_domain_expansion_v5/execution/D21/AK/validation/r{i}/record.json'
        c,o,r,original,side,key,payload=pres.build({'dataset':'D21','method':'AK'},path)
        c['did']='D21';c['names']=c['a']['field_names']
        node=next(n for n in m.nodes(o) if '_ak_cells' in dir(n) and 'rows' in n.__dict__)
        # Replay the parent exporter before changing any parameter.
        proposal,baseline_side,_=o.embed(c['x'],key,payload)
        replay=c['rep'].decode(c['rep'].project(proposal.reshape(c['raw'].shape),c['rep'].encode(c['raw']),10)).astype(c['raw'].dtype)
        assert np.array_equal(original,replay) and baseline_side==side
        node.p=dict(node.p,gamma=job['gamma'],xi=job['xi'])
        proposal,side,diag=o.embed(c['x'],key,payload)
        w=c['rep'].decode(c['rep'].project(proposal.reshape(c['raw'].shape),c['rep'].encode(c['raw']),10)).astype(c['raw'].dtype)
        d=dest/f'r{i}';d.mkdir(exist_ok=True)
        np.savez_compressed(d/'candidate.npz',values=w,indices=c['idx']);u.write(d/'side.json',side)
        w=u.load(d/'candidate.npz')['values']
        threshold=protocol['threshold'];assert threshold==r['detection_validation']['threshold']
        clean=pres.evaluate('AK',c,o,w,side,key,payload,threshold)
        raw=pres.evaluate('AK',c,o,c['raw'],side,key,payload,threshold)
        utility=comp.evaluate(job['config_id'],'D21',c,w,str((d/'candidate.npz').relative_to(ROOT)),path,i,clean)
        utility['experiment_protocol_sha256']=ph
        # The utility helper records its own formula protocol; preserve both.
        u.write(OUT/'utilities'/job['config_id']/f'r{i}.json',utility)
        observations=[];nulls=[]
        orig=o.ds.metadata['row_ids']
        for seed in protocol['seeds']:
            wrong=hashlib.sha256(f'common-record-attacks-v1/null/{PARENT}/{seed}'.encode()).digest()
            nulls.append(dict(seed=seed,**pres.evaluate('AK',c,o,w,side,wrong,payload,threshold)))
            z0=attacks.forest.mapping(c,'replace',90,seed)
            donor_public=attacks.donor_ids(c,orig,z0,'D21')
            for attack in protocol['attacks']:
                for level in protocol['levels']:
                    z=attacks.forest.mapping(c,attack,level,seed);v=attacks.forest.transform(c,w,z)
                    cc=dict(c);cc['x']=c['x'][attacks.flat_positions(c,z)]
                    y=c['rep'].encode(v).reshape(-1,c['x'].shape[-1])
                    receiver=attacks.presence_receiver(o,c,z,'AK','D21',donor_public)
                    positive=attacks.p_eval('AK',cc,receiver,y,side,key,payload,threshold)
                    negative=attacks.p_eval('AK',cc,receiver,y,side,wrong,payload,threshold)
                    observations.append(dict(attack=attack,level=level,seed=seed,positive=positive,wrong_key=negative,remaining_records=len(v)))
        assert len(observations)==750
        r=dict(repeat=i,source=path,product=str((d/'candidate.npz').relative_to(ROOT)),product_sha256=comp.hashfile(d/'candidate.npz'),
          input_sha256=A.fingerprint(c['raw']),indices_sha256=A.fingerprint(c['idx']),shape=list(w.shape),
          clean=clean,unmarked=raw,clean_nulls=nulls,threshold=threshold,parameters={'gamma':job['gamma'],'xi':job['xi'],'quantum':1.},
          observations=observations,utility=utility,baseline_replay_identical=True,protocol_sha256=ph)
        u.write(d/'complete.json',r);rr.append(r)
        print('ATTACKS_DONE',job['config_id'],i,flush=True)
    result=dict(status='complete',job=job,records=rr,protocol_sha256=ph,seconds=time.monotonic()-start)
    u.write(dest/'complete.json',result);return {'config_id':job['config_id'],'seconds':result['seconds']}

def main():
    prepare();p=A.read(CFG);assert all(comp.hashfile(ROOT/f)==h for f,h in p['sources'].items())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(work,j) for j in p['jobs']]):print('DONE',f.result(),flush=True)
if __name__=='__main__':main()
