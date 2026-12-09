"""Verify full measurement provenance; replay endpoint receivers, not embeddings."""
from pathlib import Path
import hashlib,json,sys,os
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import cost_scale_v1 as run


def main():
    cfg=run.read(run.CFG);os.sched_setaffinity(0,{cfg['cpu']})
    for p,h in cfg['frozen_files'].items():assert run.sha(ROOT/p)==h,p
    mapping=run.read(run.CFG.parent/'mapping.json');previous=set()
    for n in cfg['sizes']:
        v=mapping[str(n)];indices=set(v['indices'])
        assert len(indices)==n and previous<=indices and not indices&set(v['negative_indices'])
        assert v['numeric_float64_bytes']==80*n
        previous=indices
    records=[];replayed=[];artifacts=0;input_checks=0;stage_checks=0
    contexts={}
    for n in cfg['sizes']:
        c=run.context(n,[]);contexts[n]=c
        assert np.all(c['a']['split'][c['idx']]==3)
        for name in cfg['direct_methods']+cfg['zero_methods']:
            path=run.folder(name,n)/'record.json';r=run.read(path);records.append(r)
            assert r['protocol_sha256']==run.sha(run.CFG)
            if r['status']!='complete':continue
            assert r['input_sha256']==run.ah(c['x']) and r['indices_sha256']==run.ah(c['idx'])
            input_checks+=1
            for file,h in r['artifacts'].items():assert run.sha(path.parent/file)==h;artifacts+=1
            assert r['deterministic_output'] and r['deterministic_side'],(name,n,'timing output variation')
            assert len(r['positive_results'])==3
            assert all(t['wall_seconds']>=0 and t['cpu_seconds']>=0 for t in r['timings'])
            for stage in (['registration','verification'] if r['kind']=='zero' else ['embedding','embedding_initialization','projection','detection','receiver_initialization']):
                assert sum(t['stage']==stage for t in r['timings'])==3,(name,n,stage)
                stage_checks+=1
            if r['kind']=='direct':
                z=np.load(path.parent/'candidate.npz',allow_pickle=False);y=z['values']
                assert run.ah(y)==r['output_hashes'][0]
                np.testing.assert_array_equal(z['indices'],c['idx'])
                assert np.count_nonzero(y-c['x'])==r['modified_cells']
                assert np.count_nonzero(np.any(y!=c['x'],axis=1))==r['modified_rows']
                assert np.all(abs(y-c['x'])<=c['budget']+1e-9)
                assert np.all(y>=c['rep'].tick_lower) and np.all(y<=c['rep'].tick_upper)
                assert np.array_equal(y,np.rint(y))
                side=run.read(path.parent/'side.json')
            else:
                assert r['modified_cells']==0
                assert r['output_hashes'][0]==run.ah(c['raw'])
            if n not in (2048,65536):continue
            if r['kind']=='direct':
                key=bytes.fromhex(r['key_hex']);payload=bytes.fromhex(r['payload_hex']);m=run.instance(name,c,y)
                d=run.timed('replay',lambda:run.rob.decode(m,c['x'],y,side,key,payload),[])
            else:
                cert=run.read(path.parent/'certificate.json');key=run.seed('zero-key');payload=np.unpackbits(np.frombuffer(run.seed('zero-payload')[:4],np.uint8))
                d=run.timed('replay',lambda:run.zverify(name,c['raw'],c,key,payload,cert),[])
            expected=r['positive_results'][0]
            assert abs(d['score']-expected['score'])<=1e-12,(name,n,d['score'],expected['score'])
            for k in ('bits','decoded_bits','payload_match','full_message','accepted'):
                if k in expected:assert d[k]==expected[k],(name,n,k)
            replayed.append(dict(method=name,rows=n,score=d['score']))
            print('VERIFIED',name,n,flush=True)
    assert len(records)==231
    summary=dict(status='PASS',record_count=len(records),completed_input_checks=input_checks,artifact_hash_checks=artifacts,
        stage_count_checks=stage_checks,endpoint_positive_replays=len(replayed),replays=replayed,
        frozen_source_files=len(cfg['frozen_files']),nested_unique_real_record_sizes=cfg['sizes'],
        new_embeddings=0,new_tasks=0,scope='Recorded measurements and endpoint detection outputs; cannot reproduce elapsed wall time exactly or infer population FPR',
        protocol_sha256=run.sha(run.CFG),code_sha256=run.sha(Path(__file__)),
        records={str((run.folder(r['method'],r['rows'])/'record.json').relative_to(ROOT)):run.sha(run.folder(r['method'],r['rows'])/'record.json') for r in records})
    run.write(run.OUT/'verification.json',summary)
    print('VERIFIED_ALL',len(records),len(replayed),flush=True)


if __name__=='__main__':main()
