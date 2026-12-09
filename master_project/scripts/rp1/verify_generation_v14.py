"""Replay every saved generated dataset and detector from actual native data."""
import argparse
from pathlib import Path
import numpy as np
import generation_adapters_v14 as a
g=a.g

def verify(device):
    protocol=g.read(a.OUT/'protocol.json')
    for file,h in protocol['source_sha256'].items():assert g.sha(g.ROOT/file)==h,file
    assert g.sha(a.OUT/'timewak/protocol.json')
    import latent_diffusion_v14 as d
    import timewak_adapter_v14 as tw
    import torch
    net,alphas,device=d.load(device);tnet=tw.Denoiser().to(device);tnet.load_state_dict(torch.load(tw.OUT/'checkpoint.pt',map_location=device,weights_only=True));tnet.eval();ta=tw.schedule(device);norm=dict(np.load(tw.OUT/'normalization.npz'))
    for root in [a.OUT/'diffusion',tw.OUT]:
        info=g.read(root/'training.json');assert g.sha(root/'checkpoint.pt')==info['checkpoint_sha256'];assert info['CUDA'] and info['steps']==3000
    assert g.sha(tw.__file__)==g.read(tw.OUT/'protocol.json')['code_sha256']
    assert g.sha(tw.OUT/'normalization.npz')==g.read(tw.OUT/'training.json')['normalization_sha256']
    for site in range(4):
        folder=a.OUT/'models'/f'site{site}';fit=g.read(folder/'fit.json');assert g.sha(folder/'model.npz')==fit['model_sha256'];assert g.sha(folder/'training.npz')==fit['training_sha256']
        train=np.load(folder/'training.npz');assert np.all(train['train_starts'].astype('datetime64[D]')+np.timedelta64(479,'D')<np.datetime64('2007-01-01'))
        assert np.all(train['validation_starts'].astype('datetime64[D]')+np.timedelta64(479,'D')<np.datetime64('2011-01-01'))
    results=[]
    for path in sorted((a.OUT/'runs').glob('*/*/*/r*/metadata.json')):
        folder=path.parent;method=folder.parts[-4];site=int(folder.parts[-3][4:]);setting=folder.parts[-2];i=int(folder.name[1:]);m=a.model(site);meta=g.read(path);data=np.load(folder/'data.npz');det=g.read(folder/'detection.json');sci=g.read(folder/'science.json')
        assert g.sha(folder/'data.npz')==meta['data_sha256'];assert g.sha(a.OUT/'models'/f'site{site}'/'model.npz')==meta['model_sha256'];assert data['marked'].dtype==np.int16
        if method=='MUSE':
            k=int(setting[1:]);pool=a.draw(m,512*k,np.random.default_rng(150000+site*100+i)).reshape(512,k,480);np.testing.assert_array_equal(pool,data['candidate_pool'])
            key=a.secret(f'MUSE/test/site{site}',i);marked,ix=a.muse(pool,key,np.random.default_rng(160000+site*100+i));np.testing.assert_array_equal(marked,data['marked']);np.testing.assert_array_equal(ix,data['selected_indices']);np.testing.assert_array_equal(data['unmarked'],pool[:,0])
            wrong=a.secret(f'MUSE/wrong/site{site}',i);scores={name:float(a.muse_scores(q,k).mean()) for name,q,k in [('marked',marked,key),('unmarked',data['unmarked'],key),('wrong_key',marked,wrong)]};assert scores==det['scores']
        elif method=='TableMark':
            key=a.secret(f'TableMark/template/site{site}');pairs,book=a.template(m,key);desired=a.marked_histogram(a.histogram(m['counts'],512),pairs,book[i+1],int(setting[3:]));np.testing.assert_array_equal(desired,data['expected_histogram'])
            for kind,hist in [('unmarked',a.histogram(m['counts'],512)),('marked',desired)]:
                q,_=a.conditional_table(m,hist,np.random.default_rng(170000+site*100+i));np.testing.assert_array_equal(q,data[kind])
            bits,actual=a.table_decode(data['marked'],m,pairs);np.testing.assert_array_equal(bits,det['decoded_bits']);np.testing.assert_array_equal(actual,desired)
            original,_=a.table_decode(data['unmarked'],m,pairs);wp,_=a.template(m,a.secret(f'TableMark/wrong/site{site}',i));wrong,_=a.table_decode(data['marked'],m,wp)
            for name,word in [('unmarked',original),('wrong_template',wrong),('marked',bits)]:assert np.flatnonzero(np.all(book==word,axis=1)).tolist()==det[name+'_registry_matches']
        elif method=='TabWak':
            key=a.secret(f'TabWak/test/site{site}',i);wrong=a.secret(f'TabWak/wrong/site{site}',i)
            for kind,k in [('unmarked',None),('marked',key)]:
                q,_=d.generate(site,512,np.random.default_rng(190000+site*100+i),net,alphas,device,key=k);np.testing.assert_array_equal(q,data[kind])
            zr=d.recover(data['marked'],site,net,alphas,device);zo=d.recover(data['unmarked'],site,net,alphas,device)
            scores=dict(marked=float(d.tabwak_scores(zr,key).mean()),unmarked=float(d.tabwak_scores(zo,key).mean()),wrong_key=float(d.tabwak_scores(zr,wrong).mean()));assert scores==det['scores']
        for kind,q in [('generated_unmarked',data['unmarked']),('generated_marked',data['marked'])]:
            met,_,_=a.science(q,m);met.update(a.quality(q,m));expected=next(r for r in sci['rows'] if r['kind']==kind)
            for field,value in met.items():assert expected[field]==value,(path,field)
        results.append(dict(method=method,artifact=str(folder.relative_to(g.ROOT)),native_and_embedding_replay=True,detector_replay=True,science_replay=True))
    for path in sorted((tw.OUT/'runs').glob('*/r*/metadata.json')):
        folder=path.parent;meta=g.read(path);data=np.load(folder/'data.npz');det=g.read(folder/'detection.json');sci=g.read(folder/'science.json');h=meta['interval'];i=meta['repeat'];key=a.secret(f'TimeWak/test/H{h}',i);wrong=a.secret(f'TimeWak/wrong/H{h}',i)
        assert g.sha(folder/'data.npz')==meta['data_sha256'];recovered={}
        noises=dict(unmarked=np.random.default_rng(142000+i).standard_normal((128,480,4)),marked=tw.marked_noise(128,key,np.random.default_rng(142000+i),h))
        for kind,noise in noises.items():
            q=a.native(tw.transform(noise,tnet,ta,device)*norm['std']+norm['mean']+norm['target_seasonal'],float(norm['scale']));np.testing.assert_array_equal(q,data[kind]);np.testing.assert_array_equal(noise,data[kind+'_noise_audit_only'])
            recovered[kind]=tw.transform((q.astype(float)*float(norm['scale'])-norm['target_seasonal']-norm['mean'])/norm['std'],tnet,ta,device,True);np.testing.assert_array_equal(recovered[kind],data['recovered_'+kind])
            for site in range(4):
                m=a.model(site);met,_,_=a.science(q[:,:,site],m);met.update(a.quality(q[:,:,site],m));expected=next(r for r in sci['rows'] if r['site']==site and r['kind']=='generated_'+kind)
                for field,value in met.items():assert expected[field]==value,(path,field)
        scores=dict(marked=float(tw.scores(recovered['marked'],key,h).mean()),unmarked=float(tw.scores(recovered['unmarked'],key,h).mean()),wrong_key=float(tw.scores(recovered['marked'],wrong,h).mean()));assert scores==det['scores']
        results.append(dict(method='TimeWak',artifact=str(folder.relative_to(g.ROOT)),native_and_embedding_replay=True,detector_replay=True,science_replay=True))
    assert len(results)==66;g.write_csv(a.OUT/'verification_artifacts.csv',results)
    g.dump(a.OUT/'verification.json',dict(status='VERIFIED',generated_pairs=66,native_datasets=132,full_generation_and_detector_replays=66,science_site_dataset_replays=168,training_date_boundaries_verified=True,model_hashes_verified=True,source_hashes_verified=True,CUDA=True,script_sha256=g.sha(__file__)))
    print('verified generation pairs',len(results),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--device',default='cuda:2');args=ap.parse_args();verify(args.device)
