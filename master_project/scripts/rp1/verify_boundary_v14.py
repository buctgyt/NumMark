"""Check native readback, frozen provenance, embedding and science controls."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import hashlib,shutil
import numpy as np
import boundary_validation_v14 as b
g=b.g

def verify_dataset(dataset):
    s=b.state(dataset);rows=[]
    for folder in sorted((b.OUT/'runs'/dataset).glob('*/r*')):
        met=g.read(folder/'metrics.json');meta=g.read(folder/'metadata.json');z=g.base.load_candidate(folder,s['q']);p=meta['parameters'];i=met['repeat'];key=b.key(s,'embedding',i)
        for name,h in meta['files_sha256'].items():
            if name=='events.json' and not (folder/name).exists():assert h==meta['events_catalog_sha256']
            else:assert g.sha(folder/name)==h,(folder,name)
        assert g.base.arrhash(z)==meta['packed_sha256'];assert hashlib.sha256(key).hexdigest()==meta['key_sha256']
        for k,v in b.constraints(s,z).items():assert met[k]==v,(folder,k)
        for draw in g.read(folder/'detection.json'):assert 'accepted' in draw
        if i==0:
            a=g.adapter(p);x=s['q'].astype(float)*s['scale'];claim=bytes.fromhex(meta['message_hex'])
            floating,*_=a.embed(x,key,claim,p,s['c'],s['scale']);np.testing.assert_array_equal(np.rint(floating/s['scale']).astype(np.int16),z)
            threshold=g.read(g.OUT/'calibration'/s['branch']/(p['id']+'.json'))['threshold'];det=a.Detector(p,s['c'],s['scale'],g.read(folder/'side.json'),dict(np.load(folder/'aux.npz')),None)
            expected=g.read(folder/'detection.json')
            for j,(label,data) in enumerate([('marked',z.astype(float)*s['scale']),('Original',x)]):
                now=g.base.evaluate(det.decode(data,key,label=label),claim,p,threshold)
                for k in ('accepted','BER','score'):assert now[k]==expected[j][k],(folder,k)
            if s['branch']=='daily':
                temp=b.OUT/'verification_replays'/dataset/p['id'];temp.mkdir(parents=True,exist_ok=True)
                now=g.science_score(s,z,temp)
                for k,v in now.items():assert v==met[k],(folder,k)
                assert g.sha(temp/'events.json')==meta['events_catalog_sha256'];shutil.rmtree(temp)
        rows.append(dict(artifact=str(folder.relative_to(g.ROOT)),readback=True,embedding_replay=i==0,science_replay=i==0 and s['branch']=='daily'))
    if s['branch']=='daily':
        for point in b.DAILY:
            for i in range(3):
                source=g.OUT/'runs'/dataset/point/f'r{i:03d}';z=g.base.load_candidate(source,s['q'])
                for name,value,info in b.counterfactuals(s,z):
                    folder=b.OUT/'controls'/dataset/point/f'r{i:03d}'/name;actual=g.base.load_candidate(folder,s['q']);np.testing.assert_array_equal(actual,value)
                    meta=g.read(folder/'metadata.json');assert g.base.arrhash(actual)==meta['packed_sha256'];assert meta['intervention']==info
                    met=g.read(folder/'metrics.json')
                    for k,v in b.constraints(s,actual).items():assert v==met[k]
                    if name=='restore_MHW_threshold_crossings':assert met['MHW_changes']==0
                    if name=='restore_DHW_changed_output_windows':
                        yy=s['full'].copy();yy[s['ev']]=z.T*s['scale'];nd=g.science.dhw_metrics(yy,s['mmm'])[1];od=s['original_science'][3]
                        target=(((od>=4)!=(nd>=4))|((od>=8)!=(nd>=8)))&s['ev'][:,None]&(abs(s['c']['lat'])<=30)[None,:]
                        yy[s['ev']]=actual.T*s['scale'];restored=g.science.dhw_metrics(yy,s['mmm'])[1]
                        assert not np.any((((od>=4)!=(restored>=4))|((od>=8)!=(restored>=8)))&target)
        print('controls verified',dataset,48,flush=True)
    return rows

if __name__=='__main__':
    cfg=g.read(b.CFG)
    for file,h in cfg['source_sha256'].items():assert g.sha(g.ROOT/file)==h,file
    assert g.sha(b.CFG)==g.sha(b.OUT/'protocol.json')
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[]
        for f in as_completed([pool.submit(verify_dataset,d) for d in ['daily_2024','daily_2025','weekly_2019']]):rows+=f.result()
    assert len(rows)==280
    g.write_csv(b.OUT/'verification_artifacts.csv',rows)
    g.dump(b.OUT/'verification_candidates.json',dict(status='VERIFIED',readbacks=len(rows),embedding_replays=sum(r['embedding_replay'] for r in rows),
        detection_replays=2*sum(r['embedding_replay'] for r in rows),science_replays=sum(r['science_replay'] for r in rows),counterfactual_replays=96,
        DHW_targeted_window_restoration_verified=True,source_hashes_verified=True,script_sha256=g.sha(__file__)))
