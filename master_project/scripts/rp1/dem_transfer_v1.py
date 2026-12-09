"""Frozen spatial transfer and numerical zero-watermark verification for D25."""
from pathlib import Path
from functools import lru_cache
import argparse,gzip,hashlib,json,sys,time,urllib.request
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import dem_benchmark_v1 as d,evaluation_revision_v1 as u
from scripts.rp1.zero_cluster_v1 import matched_donors
from watermark.benchmark import zero_numeric_v8 as za,zero_numeric_v2 as zb,classic_numeric_v1 as zc,zero_rsd_v1 as zr
from watermark.benchmark.classic_execution_v2 import zero_features
from watermark.benchmark.detection_protocol import summarize_validation,upper_binomial
zc.zero_features=zero_features
OUT=ROOT/'results/rp1_use_unified_v1';REPORT=ROOT/'reports/rp1_use_unified_v1'
CFG=ROOT/'configs/rp1/use_unified_v1/protocol.json'
RAW=ROOT/'data/raw/dem_transfer_v1';DATA=ROOT/'data/derived/dem_transfer_v1'
METHODS=['DEM-DCT','QIM','NSHGW']
ZERO=['Camara2014-adapted',zb.KH,zb.CX,zc.BC,zc.DCT,zr.NAME]
TILES={'N39W106':(40,-106),'N40W105':(41,-105)}
REGIONS={'validation':(1024,1024,64),'negative':(2048,2048,64)}
def seed(*p):return hashlib.sha256(json.dumps(('dem-transfer-v1',*p)).encode()).digest()
def write(p,v):d.write(p,v)

def prepare():
    assert not CFG.exists(),'Already frozen'
    d.lock();RAW.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    # Select tile IDs/offsets before downloading or examining detector/task outcomes.
    selection=CFG.parent/'region_selection.json'
    if not selection.exists():write(selection,dict(tiles=TILES,regions=REGIONS,methods=METHODS,rule='fixed spatial offsets; no outcome-based selection',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    assert u.read(selection)['tiles']=={k:list(v) for k,v in TILES.items()}
    quality=[]
    for tile,(north,west) in TILES.items():
        path=RAW/(tile+'.hgt.gz');url=f'https://s3.amazonaws.com/elevation-tiles-prod/skadi/{tile[:3]}/{tile}.hgt.gz'
        if not path.exists():
            start=time.monotonic()
            with urllib.request.urlopen(url,timeout=120) as response:content=response.read()
            grid=np.frombuffer(gzip.decompress(content),dtype='>i2');assert grid.size==3601**2
            path.write_bytes(content);write(RAW/(tile+'.download.json'),dict(url=url,sha256=u.sha(path),bytes=len(content),seconds=time.monotonic()-start))
        grid=np.frombuffer(gzip.decompress(path.read_bytes()),dtype='>i2').reshape(3601,3601);a={}
        for phase,(r,c,n) in REGIONS.items():
            z=grid[r:r+n,c:c+n].astype(float);assert z.shape==(64,64) and np.isfinite(z).all() and (z!=-32768).all()
            a[phase]=z;a[phase+'_rows']=np.arange(r,r+n);a[phase+'_cols']=np.arange(c,c+n)
            a[phase+'_lat']=north-a[phase+'_rows']/3600;a[phase+'_lon']=west+a[phase+'_cols']/3600
            baseline=d.terrain(z,a[phase+'_lat'])
            quality.append(dict(tile=tile,phase=phase,min_m=float(z.min()),max_m=float(z.max()),std_m=float(z.std()),missing=0,
                slope_degrees_quantiles=np.quantile(baseline['slope'],[0,.5,.95,1]),flat_positions=int(np.isnan(baseline['aspect']).sum())))
        np.savez_compressed(DATA/(tile+'.npz'),**a)
    files=[Path(__file__),selection,d.CFG,d.DATA/'prepared.npz',d.CFG.parent/'execution_amendments.json']
    files+=list(RAW.glob('*'))+list(DATA.glob('*.npz'))+list((ROOT/'src/watermark').rglob('*.py'))
    files+=[Path(d.__file__),ROOT/'scripts/rp1/zero_cluster_v1.py']
    for name in METHODS:
        for phase in ('calibration','validation'):
            files+=list((d.OUT/'execution'/name/phase).rglob('record.json'))
    files+=list((d.REPORT).glob('*.csv'))
    write(CFG,dict(version='use-unified-v1',sources={u.rel(p):u.sha(p) for p in files},methods=METHODS,zero=ZERO,tiles=TILES,regions=REGIONS,
        quality=quality,direct=dict(new_embeddings=18,calibration='reuse original N40W106 thresholds; no recalibration',budget_m=1,
            parameters='original adapters/training ranges/context string unchanged; physical IDs changed with tile',
            credentials='same original validation keys/messages paired across3regions',negative_families=59,
            task='unchanged central differences and circular aspect; same64x64 and62x62score; no new attacks'),
        zero_protocol=dict(input='original N40W106 calibration/validation; fixed public row IDs; original integer elevation values unchanged',
            support={name:(512 if name==zb.CX else 4096 if name in (zc.BC,zc.DCT) else 64) for name in ZERO},
            phases='Cui/Zhao:3calibration+3validation; exact methods:3validation only; total24registrations',
            score_rule='exact methods use accepted flags, not score>=1; Cui/Zhao threshold nextafter max calibration negatives;39/59key-message families',
            negatives='real disjoint area retaining claimed IDs;3length-matched donor negatives;9wrongkeys for exact methods; certificate seal tampering',
            content_diagnostics='one scalar+1m and row permutation with IDs held fixed; content discrimination only, not robustness',
            scope='partial64/512/all4096records explicit; unchanged full terrain output is mathematical identity, not extra inference',robustness=False),
        geographic_limit='two additional tiles of same product; finite regions, not geographic population generalization',
        task_integration='reuse frozen baseline/main and supplementary tables; no new learning or task inference'))
    print('FROZEN:18new embeddings,24zero registrations',flush=True)

def lock():
    cfg=u.read(CFG)
    amendments=u.read(CFG.parent/'execution_amendments.json') if (CFG.parent/'execution_amendments.json').exists() else []
    for p,h in cfg['sources'].items():
        actual=u.sha(ROOT/p)
        assert actual==h or any(a['path']==p and a['original_sha256']==h and a['amended_sha256']==actual for a in amendments),p
    return cfg

@lru_cache(None)
def context(tile):
    a=u.npload(DATA/(tile+'.npz'));base=d.context('validation');grid=a['validation'];lat=a['validation_lat'];lon=a['validation_lon'];rr,cc=np.meshgrid(lat,lon,indexing='ij')
    return dict(base,x=grid.reshape(-1,1),grid=grid,lat=lat,lon=lon,coords=np.c_[cc.ravel(),rr.ravel()],
        ids=np.array([f'{tile}/{r}/{c}' for r in a['validation_rows'] for c in a['validation_cols']]),other=a['negative'].reshape(-1,1))

def direct_one(tile,name,r):
    folder=OUT/'dem_transfer'/tile/name/f'r{r}';folder.mkdir(parents=True,exist_ok=True);path=folder/'record.json'
    if path.exists():
        rec=u.read(path);assert rec['protocol_sha256']==u.sha(CFG)
        for f,h in rec['artifacts'].items():assert u.sha(folder/f)==h
        return rec
    c=context(tile);x=c['x'];m=d.instance(name,c,'validation');old=u.read(d.OUT/'execution'/name/'validation'/f'r{r}'/'record.json')
    key=bytes.fromhex(old['key_hex']);payload=bytes.fromhex(old['payload_hex'])
    assert d.clean(m.p)==old['parameters'],'Parameter transfer must not refit'
    if not (folder/'candidate.npz').exists():
        t=time.monotonic();proposal,side,diag=m.embed(x,key,payload);elapsed=time.monotonic()-t;assert np.isfinite(proposal).all()
        y=np.clip(np.clip(np.rint(proposal),x-1,x+1),-32767,32767)
        np.savez_compressed(folder/'candidate.npz',values=y.reshape(64,64),row_ids=c['ids']);write(folder/'side.json',side)
        write(folder/'embedding.json',dict(protocol_sha256=u.sha(CFG),seconds=elapsed,diagnostics=diag,proposal_max_abs_change=float(abs(proposal-x).max()),
            projected_cells=int((y!=proposal).sum()),proposal_over_budget=int((abs(proposal-x)>1+1e-10).sum())))
    emb=u.read(folder/'embedding.json');assert emb['protocol_sha256']==u.sha(CFG)
    y=u.npload(folder/'candidate.npz')['values'].reshape(-1,1);side=u.read(folder/'side.json');t=time.monotonic()
    pos=d.decode(m,x,y,side,key,payload);control=d.decode(m,x,x,side,key,payload);other=d.decode(m,x,c['other'],side,key,payload);trials=[]
    for i in range(59):
        bad=d.seed(name,'validation',r,'wrong-key',i);wrong=d.seed(name,'validation',r,'wrong-message',i)[:len(payload)]
        a=d.decode(m,x,x,side,bad,payload);b=d.decode(m,x,y,side,bad,payload);w=d.decode(m,x,y,side,key,wrong)
        if w['score']>b['score']:b=w
        for label,v in [('unmarked',a),('marked',b)]:trials.append(dict(family=i,input=label,key_sha256=hashlib.sha256(bad).hexdigest(),score=v['score'],claim_valid=v['claim_valid']))
    detection_seconds=time.monotonic()-t;threshold=old['detection_validation']['threshold'];det=summarize_validation(pos,control,trials,threshold)
    det['other_content_accepted']=bool(other['claim_valid'] and other['score']>=threshold);det['detection_checks_pass'] &= not det['other_content_accepted']
    t=time.monotonic();task,arrays=d.task(c['grid'],y.reshape(64,64),c['lat']);task_seconds=time.monotonic()-t
    np.savez_compressed(folder/'terrain.npz',**arrays)
    rec=dict(dataset='D25',tile=tile,method=name,repeat=r,protocol_sha256=u.sha(CFG),key_hex=key.hex(),payload_hex=payload.hex(),parameters=m.p,
        old_record=u.rel(d.OUT/'execution'/name/'validation'/f'r{r}'/'record.json'),old_record_sha256=u.sha(d.OUT/'execution'/name/'validation'/f'r{r}'/'record.json'),
        positive=pos,unmarked_control=control,other_content=other,null_trials=trials,detection_validation=det,task=task,
        information_bits=m.information_bits,original_required=m.capability.get('original_access',False),side_bytes=(folder/'side.json').stat().st_size,
        original_reference_bytes=x.nbytes if m.capability.get('original_access',False) else 0,field_pass=bool(np.isfinite(y).all() and np.array_equal(y,np.rint(y)) and (y>=-32767).all() and (y<=32767).all()),
        budget_pass=bool((abs(y-x)<=1).all()),input_cells=4096,embedding=emb,detection_seconds=detection_seconds,task_seconds=task_seconds)
    rec['artifacts']={p.name:u.sha(p) for p in folder.iterdir() if p.name!='record.json'};write(path,rec)
    print('TRANSFER',tile,name,r,'pass',det['detection_checks_pass'],flush=True);return rec

def zinput(name,phase):
    c=d.context(phase);n=512 if name==zb.CX else 4096 if name in (zc.BC,zc.DCT) else 64
    return c['x'][:n].copy(),c['other'][:n].copy(),c['ids'][:n].copy(),['elevation_m']

def zverify(name,x,ids,columns,key,payload,cert,seal):
    if name==zr.NAME:
        decoded=zr.extract(x,ids,columns,key,cert,seal);return dict(**decoded,**zr.score(decoded,payload))
    if name=='Camara2014-adapted':
        a=za.verify(x,ids,key,cert,seal);return dict(a,score=float(a['accepted']))
    if name in (zb.CX,zb.KH):return zb.verify(x,ids,key,cert,seal,columns,payload)
    return zc.verify(x,ids,key,cert,seal,columns)

def zero_one(name,phase,r):
    folder=OUT/'zero'/name/phase/f'r{r}';folder.mkdir(parents=True,exist_ok=True);path=folder/'record.json'
    if path.exists():
        rec=u.read(path);assert rec['protocol_sha256']==u.sha(CFG)
        for f,h in rec['artifacts'].items():assert u.sha(folder/f)==h
        return rec
    x,other,ids,columns=zinput(name,phase);before=za.content_hash(x,ids);key=seed(name,phase,r,'key');payload=np.unpackbits(np.frombuffer(seed(name,phase,r,'message')[:4],np.uint8))
    scored=name in (zb.CX,zr.NAME)
    if not (folder/'certificate.json').exists():
        t=time.monotonic()
        if name=='Camara2014-adapted':cert=za.register(name,x,ids,key,'rp1-evaluation-owner','2026-10-26T00:00:00Z')
        elif name in (zb.KH,zb.CX):cert=zb.register(name,x,ids,key,'rp1-evaluation-owner','2026-10-26T00:00:00Z',columns,payload)
        elif name==zr.NAME:cert=zr.register(x,ids,columns,key,payload)
        else:cert=zc.register(name,x,ids,key,columns,[1])
        write(folder/'certificate.json',cert);write(folder/'registration.json',dict(protocol_sha256=u.sha(CFG),seconds=time.monotonic()-t))
    reg=u.read(folder/'registration.json');assert reg['protocol_sha256']==u.sha(CFG);cert=u.read(folder/'certificate.json');seal=cert['certificate_sha256']
    def verify(a,k=key,p=payload,certificate=cert):return zverify(name,a,ids,columns,k,p,certificate,seal)
    t=time.monotonic();same=verify(x);different=verify(other);matched=[];arrays={}
    for i in range(3):
        neg,donors=matched_donors(x,other,202610260+i);arrays[f'matched{i}']=neg;arrays[f'donors{i}']=donors
        matched.append(dict(result=verify(neg),changed_cells=int((neg!=x).sum()),unmatched_cells=int((donors<0).sum())))
    changed=x.copy();changed[0,0]+=1;single=verify(changed)
    perm=x[::-1].copy();permuted=verify(perm)
    forged=dict(cert,owner='forged-owner');forged['certificate_sha256']=za.hash_json({k:v for k,v in forged.items() if k!='certificate_sha256'})
    tampered=verify(x,certificate=forged);assert not tampered['certificate_valid']
    trials=[];count=(39 if phase=='calibration' else 59) if scored else 9
    for i in range(count):
        wk=verify(x,k=seed(name,phase,r,'wrong-key',i));row=dict(family=i,wrong_key=wk)
        if scored:
            wm=verify(x,p=np.unpackbits(np.frombuffer(seed(name,phase,r,'wrong-message',i)[:4],np.uint8)))
            row.update(wrong_message=wm,score=max(wk['score'],wm['score']))
        else:row['score']=float(wk['accepted'])
        trials.append(row)
    assert before==za.content_hash(x,ids)
    np.savez_compressed(folder/'diagnostic_inputs.npz',**arrays)
    rec=dict(dataset='D25',method=name,phase=phase,repeat=r,protocol_sha256=u.sha(CFG),key_hex=key.hex(),payload_bits=payload.tolist(),
        numeric_rows=len(x),fields=1,source_cells=4096,modified_cells=0,information_bits=32 if scored else 0,certificate_bytes=(folder/'certificate.json').stat().st_size,
        same=same,other=different,length_matched=matched,one_cell=single,permuted_values_fixed_ids=permuted,permuted_changed_cells=int((perm!=x).sum()),tampered_certificate=tampered,
        null_trials=trials,registration_seconds=reg['seconds'],verification_seconds=time.monotonic()-t,data_hash=before,
        task_change=0,task_evidence='unchanged entire original DEM input; deterministic terrain outputs identical, no new task run',zero_robustness=False)
    if phase=='validation':
        threshold=1.
        if scored:
            cal=[u.read(OUT/'zero'/name/'calibration'/f'r{k}'/'record.json') for k in range(3)]
            scores=[a['other']['score'] for a in cal]+[q['score'] for a in cal for q in a['null_trials']]+[q['result']['score'] for a in cal for q in a['length_matched']]
            threshold=float(np.nextafter(max(scores),np.inf))
        accept=lambda a:bool(a['score']>=threshold) if scored else bool(a['accepted'])
        false=sum(n['score']>=threshold for n in trials);upper=upper_binomial(false,count) if scored else None
        other_accept=accept(different);matched_accept=[accept(a['result']) for a in matched]
        rec['validation']=dict(threshold=threshold,self_accepted=accept(same),other_accepted=other_accept,length_matched_accepted=matched_accept,
            wrong_families_accepted=false,families=count,conditional_upper95=upper,
            basic_checks_pass=bool(accept(same) and not other_accept and not any(matched_accept) and (upper<=.05 if scored else false==0)),
            one_cell_accepted=accept(single),permuted_values_accepted=accept(permuted),
            interpretation='basic checks exclude local/permutation probes; feature collisions remain explicit; no universal integrity guarantee')
    if name in (zc.BC,zc.DCT):
        bits=np.array([v for a in cert['features'].values() for v in a]);rec['feature_one_fraction']=float(bits.mean());rec['feature_constant']=bool(np.all(bits==bits[0]))
        rec['status']='encoding_degenerate' if name==zc.BC and rec['feature_constant'] else 'evaluated_including_failures'
    else:rec['status']='evaluated_including_failures'
    rec['artifacts']={p.name:u.sha(p) for p in folder.iterdir() if p.name!='record.json'};write(path,rec)
    print('ZERO',name,phase,r,rec.get('validation',{}),flush=True);return rec

def run():
    lock()
    for tile in TILES:
        for name in METHODS:
            for r in range(3):direct_one(tile,name,r)
    for name in ZERO:
        for phase in (('calibration','validation') if name in (zb.CX,zr.NAME) else ('validation',)):
            for r in range(3):zero_one(name,phase,r)
    write(OUT/'execution_receipt.json',dict(new_embeddings=18,new_calibration_embeddings=0,reused_baseline_validation=9,zero_registrations=24,zero_validation=18,new_models=0,new_attacks=0,zero_robustness=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);globals()[p.parse_args().action]()
