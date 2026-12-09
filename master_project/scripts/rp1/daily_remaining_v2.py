"""Daily adapters for the six remaining implemented weekly methods.

Same archived Original extraction, regions, evaluation period and event definitions.
Every saved candidate is evaluated, including failed detection. Old files are read-only.
"""
import os
for n in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='2'
import sys,json,hashlib,hmac,contextlib,io,argparse
from pathlib import Path
import numpy as np
import run_daily_watermarks_v1 as old
from prepare_daily_mhw_dhw_v1 import sha,dump,ROOT
from baselines_v07.methods import TemporalDWT
from watermark.hgw_adapter import core as hgw
from owb.payload import frame,result,evaluate
from owb.keys import derived_key
from reproduction_phase1 import stmark_phase1 as st
from shehab_v083 import method as sh
import expanded_methods_v4 as rcv
import calibrate_detection_v3 as cal
from srpwm.core import build_temporal_basis,build_spatial_basis,generate_raw_carrier,project_carrier
from watermark.carrier import carrier_vector,pair_sign
from watermark.data import temporal_blocks,week_pairs
OUT=ROOT/'results/rp1_daily_remaining_v2';REG=ROOT/'configs/rp1/rp1_daily_remaining_v2.json'
PAYLOAD=old.PAYLOAD;CLAIM=np.unpackbits(np.frombuffer(PAYLOAD,dtype=np.uint8));SH=np.array([int(c) for c in '1011001010010110'])

def load():return old.load()
def read(p):return json.loads(Path(p).read_text())
def key_for(stage,i=0):
    root=old.read_hex_root(ROOT/'keys/watermark_v1.key')
    return old.manifest_key(root,'embed_001') if stage=='positive' else hmac.new(root,f'RP1-daily-remaining-v2/{stage}/{i:03d}'.encode(),hashlib.sha256).digest()
def yearkey(key,year):return derived_key(key,f'RP1-daily-remaining-v2/year/{year}')
def pk_for(c,dd):return (c['indices'][:,None]+dd.astype(int)[None,:]*720*1440).ravel()

def points():
    p=[dict(id=f'hgw_{n}',method='HGW-OISST-adapted',payload_bits=n,profile='A') for n in [32,64,128]]
    p += [dict(id=f'tdwt_{q}',method='TemporalDWT-QIM',delta=q) for q in [.001,.01,.1]]
    p += [dict(id=f'rcv_{g}',method='RCV-adapted',group_days=g,n_pairs=400) for g in [13,26,52]]
    p += [dict(id=f'shehab_{a}',method='Shehab-sparse-adapted',bound_C=a,n_selected=8192) for a in [.3,1.,3.]]
    p += [dict(id=f'st_{n}_{q}',method='ST-Mark',payload_bits=n,delta=q) for n in [216,16] for q in [.001,.01,.1]]
    p += [dict(id=f'srp_{s}',method='SRP-WM',strength=s,rank=300) for s in [.01,.03,.1]]
    return p

def pairs(c,key,n):
    ids=c['indices'];lookup={int(v):i for i,v in enumerate(ids)}
    pp=[(lookup[int(v)],lookup[int(v)+1]) for v in ids if v%1440%2==0 and int(v)+1 in lookup and (int(v)+1)//1440==int(v)//1440]
    order=rcv.rng(key,'RCV/spatial-pair-selection').permutation(len(pp))[:n]
    return np.asarray(pp,int)[order]

def rcv_embed(x,c,dd,key,p,context):
    y=x.copy();logs=[];g=p['group_days']
    for a,z in pairs(c,key,p['n_pairs']):
        for start in range(0,x.shape[1]-g+1,g):
            stop=start+g;bid=rcv.bit_id(key,int(c['indices'][z]),dd[start:stop].astype(int),len(CLAIM))
            yy,log=rcv.rcv_generate_group(x[z,start:stop],x[a,start:stop],key,f'{context}/{c["indices"][z]}/{start}',int(CLAIM[bid]))
            y[z,start:stop]=yy
            s=x[a,start:stop];v=x[z,start:stop]
            logs.append(dict(**log,mean_error=float(abs(yy.mean()-v.mean())),variance_error=float(abs(yy.var()-v.var())),covariance_error=float(abs(np.mean((yy-yy.mean())*(s-s.mean()))-np.mean((v-v.mean())*(s-s.mean()))))))
    return y,dict(groups=len(logs),failed_groups=sum(not r['success'] for r in logs),pairs=len(pairs(c,key,p['n_pairs'])),**{k:max(r[k] for r in logs) for k in ['mean_error','variance_error','covariance_error']})

def rcv_decode(x,c,dd,key,p):
    votes=np.zeros((64,2),int);g=p['group_days']
    for _,z in pairs(c,key,p['n_pairs']):
        for start in range(0,x.shape[1]-g+1,g):
            bid=rcv.bit_id(key,int(c['indices'][z]),dd[start:start+g].astype(int),64)
            votes[bid,rcv.group_bit(x[z,start:start+g],key)]+=1
    return np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int)),votes

def selection(x,c,dd,key,n):
    ids=np.sort(rcv.rng(key,'Shehab/daily-v2/subset').choice(x.size,n,replace=False));r,t=np.unravel_index(ids,x.shape)
    return ids,np.column_stack([dd[t].astype(int),c['indices'][r]//1440,c['indices'][r]%1440])

def st_features(x,c):
    emb=st.module('watermark_embedding_sst',.25);points=[]
    for region in range(4):
        ids=np.flatnonzero(c['region_id']==region);lat=np.unique(c['lat'][ids]);lon=np.unique(c['lon'][ids]);ii=np.searchsorted(lat,c['lat'][ids]);jj=np.searchsorted(lon,c['lon'][ids])
        a=np.full((x.shape[1],len(lat),len(lon)),np.nan);a[:,ii,jj]=x[ids].T
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            pp=emb.extract_candidate_points(a,lon,lat,None,np.all(np.isfinite(a),axis=0))
        lookup={(int(i),int(j)):int(z) for i,j,z in zip(ii,jj,ids)}
        points.extend(dict(coords=p['coords'],row=lookup[tuple(p['indices'])]) for p in pp)
    return points

def st_groups(points,pa,pb,n):
    mod=st.module('watermark_embedding_sst',.25);aa=np.round(np.asarray(pa,float),2);vv=np.round(np.asarray(pb,float),2)-aa;n2=np.linalg.norm(vv);out=[]
    for p in points:
        v=np.round(np.asarray(p['coords'],float),2)-aa;n1=np.linalg.norm(v)
        out.append(-1 if n1<1e-12 or n2<1e-12 else mod.compute_geometric_signature(np.arccos(np.clip(v@vv/(n1*n2),-1,1)),n1/n2)%n)
    return np.array(out)

def st_embed(x,c,p,features=None):
    pp=features if features is not None else st_features(x,c);pa,pb=cal.fast_anchors(pp);groups=st_groups(pp,pa,pb,p['payload_bits'])
    native=np.asarray(st.module('watermark_embedding_sst',.25).load_watermark(str(st.SRC/'watermark2.bin')),int);mark=native if p['payload_bits']==216 else SH
    y=x.astype(np.float32)
    for pt,g in zip(pp,groups):
        if g>=0:y[pt['row']]=p['delta']*(np.round(x[pt['row']]/p['delta'])+.5*mark[g])
    return y.astype(float),dict(Pa=pa,Pb=pb,feature_points=len(pp),covered_groups=int(len(set(groups[groups>=0]))),payload_bits=len(mark)),dict(native_float32_all_cells=True)

def st_decode(x,c,p,side,wrong_key=None,features=None):
    pp=features if features is not None else st_features(x,c);pa,pb=np.array(side['Pa']),np.array(side['Pb'])
    if wrong_key is not None:
        rr=rcv.rng(wrong_key,'ST/reference');coords=np.array([v['coords'] for v in pp]);a,z=rr.choice(len(pp),2,replace=False);pa,pb=coords[a],coords[z]
    groups=st_groups(pp,pa,pb,p['payload_bits']);counts=np.zeros(p['payload_bits'],int);ones=counts.copy()
    for pt,g in zip(pp,groups):
        if g<0:continue
        rem=np.remainder(x[pt['row']],p['delta']);bit=np.count_nonzero(~((rem<.25*p['delta'])|(rem>.75*p['delta'])))>x.shape[1]/2
        counts[g]+=1;ones[g]+=bit
    return (ones>counts/2).astype(int),counts

def srp_scores(arrays,key,n):
    # Same candidate-only per-pair centered correlation; vectorized over candidate arrays.
    num=np.zeros((len(arrays),240));energy=num.copy();counts=np.zeros(240)
    for block_id,block in enumerate(temporal_blocks(n,52,26)):
        for pair_id,(a,z) in enumerate(week_pairs(block)):
            pp,pn=carrier_vector(key,block_id,pair_id,arrays[0].shape[0],240);q=pair_sign(key,block_id,pair_id)
            for bid,idx in enumerate(pp):
                values=np.array([(x[idx,a]-x[idx,z])*.5 for x in arrays]);values-=values.mean(axis=1,keepdims=True)
                num[:,bid]+=values@(pn[bid]*q);energy[:,bid]+=np.sum(values*values,axis=1);counts[bid]+=len(idx)
    return np.divide(num,np.sqrt(energy*counts),out=np.zeros_like(num),where=energy>0)

def generate():
    OUT.mkdir(exist_ok=True);cfg,ex,dates,packed,x,c=load();pp=points()
    if not REG.exists():
        dump(REG,dict(points=pp,reference_config='configs/rp1/rp1_daily_mhw_dhw_v1.json',reference_sha256=sha(old.REG),
          regions=cfg['regions'],evaluation_dates=cfg['evaluation_dates'],watermarked_years=[2013,2021],
          source_hashes={str(Path(p).relative_to(ROOT)):sha(p) for p in [__file__,old.__file__,st.SRC/'watermark_embedding_sst.py',st.SRC/'watermark_extraction_sst.py',hgw.__file__,sh.__file__,rcv.__file__]},
          methods={'HGW':'Native packed integers using actual source scale; 32/64/128-bit payload, profile A, reversible side information.',
          'TDWT':'Same level2 Haar-QIM on four consecutive days, not weeks; annual trailing 1/2 days left unchanged.',
          'RCV':'Disjoint genuinely adjacent native .25-degree longitude pairs; up to400; 13/26/52-day groups. Same regression/compensation/hash; trailing incomplete group unchanged.',
          'Shehab':'Same profile A and128 partitions, keyed8192 values per annual block, 16-bit message; threshold fitted during embedding only.',
          'ST':'Pinned author-code variant, .25degree resolution. Feature extraction separately per disconnected box; common geometric anchors. Native216 bits plus explicit16-bit capacity adaptation; no secret-key mechanism invented, negative tests use wrong reference anchors. Float32 arithmetic retained.',
          'SRP':'POD rank300 fitted to Original daily1982-2012 four-box932cells; native spatial/temporal projection; coherent3276-day host in2013-2021 with52-day blocks. Remaining11 end days unchanged outside evaluation. Three fieldRMS strengths. Detector candidate-only, no fitted basis or Original.'},
          science='All saved candidates including detection failures; same Original MHW/DHW climatologies and rules; no new continuous metric.',
          detection='Normal save/read plus correct-key Original and20/60 disjoint null-reference families, per-parameter threshold; no attacks, single embedding key.',RP2=False))
    else:assert read(REG)['points']==pp and read(REG)['source_hashes'][str(Path(__file__).relative_to(ROOT))]==sha(__file__)
    key=key_for('positive');years=dates.astype('datetime64[Y]').astype(int)+1970;rows=[]
    profile=read(ROOT/'SciWaterBench/results/shehab_v0.8.1/preregistration.json')['benchmark_fixed']['profiles']['A']
    for year in range(2013,2022):
        sel=years==year;dd=dates[sel];xx=np.ascontiguousarray(x[sel].T);pack=np.ascontiguousarray(packed[sel].T);k=yearkey(key,year);features=None
        for p in [p for p in pp if p['method']!='SRP-WM']:
            folder=OUT/'candidates'/p['id'];folder.mkdir(parents=True,exist_ok=True);rec=folder/f'{year}.json';path=folder/f'{year}.nc'
            if rec.exists():
                row=read(rec);assert sha(path)==row['sha256'];rows.append(row);continue
            side={};diag={}
            if p['method']=='HGW-OISST-adapted':
                payload=(PAYLOAD*2)[:p['payload_bits']//8];yy,side,diag=hgw.embed(pack.ravel(),pk_for(c,dd),payload,k,profile=p['profile']);y=yy.reshape(xx.shape)*ex['scale_factor']
                assert np.array_equal(hgw.restore(yy,pk_for(c,dd),side,k),pack.ravel());diag['restoration_exact']=True
            elif p['method']=='TemporalDWT-QIM':y=TemporalDWT().embed(xx,PAYLOAD,k,p)
            elif p['method']=='RCV-adapted':y,diag=rcv_embed(xx,c,dd,k,p,f'daily-v2/{year}/{p["id"]}')
            elif p['method']=='Shehab-sparse-adapted':
                ids,pk=selection(xx,c,dd,k,p['n_selected']);y=xx.copy();yy,side,diag=sh.embed(pk,xx.ravel()[ids],SH,k,-p['bound_C'],p['bound_C'],profile);y.ravel()[ids]=yy
            else:
                if features is None:features=st_features(xx,c)
                y,side,diag=st_embed(xx,c,p,features)
            if path.exists():
                with old.netCDF4.Dataset(path) as nc:np.testing.assert_array_equal(np.asarray(nc['sst'][:]),y.T)
            else:old.write_nc(path,y.T,dd,c)
            delta=y-xx;row=dict(point=p['id'],method=p['method'],year=year,path=str(path.relative_to(ROOT)),sha256=sha(path),roundtrip_exact=True,
                rms_C=float(np.sqrt(np.mean(delta**2))),max_abs_C=float(abs(delta).max()),changed=int(np.count_nonzero(delta)),values=int(delta.size),side=side,diagnostics=diag)
            dump(rec,row);rows.append(row);print('generated',year,p['id'],row['rms_C'],flush=True)
    n=x.shape[0]//52*52;xx=np.ascontiguousarray(x.T[:,:n]);basispath=OUT/'srp_daily_basis.npz'
    if not basispath.exists():
        all_dates=np.load(old.OUT/'dates.npy');train=np.load(old.OUT/'original_packed.npy')[all_dates<np.datetime64('2013-01-01')].astype(float).T*ex['scale_factor'];mean=train.mean(axis=1);train-=mean[:,None]
        ev,u=np.linalg.eigh(train@train.T);u=u[:,-300:][:,::-1];sing=np.sqrt(np.maximum(ev[-300:][::-1],1e-30));np.savez(basispath,basis=u,singular=sing,mean=mean,fit_end='2012-12-31')
    basis=np.load(basispath);v=(xx-xx.mean(axis=1)[:,None]).T@basis['basis']/basis['singular'];_,qt=build_temporal_basis(v);assert qt.shape[1]<n//2
    area=np.cos(np.deg2rad(c['lat']));area/=np.linalg.norm(area);qs=build_spatial_basis(basis['basis'],area)
    srp_points=[p for p in pp if p['method']=='SRP-WM'];raw=None
    for p in srp_points:
        folder=OUT/'candidates'/p['id'];folder.mkdir(parents=True,exist_ok=True)
        if all((folder/f'{yr}.json').exists() for yr in range(2013,2022)):
            for yr in range(2013,2022):
                row=read(folder/f'{yr}.json');assert sha(ROOT/row['path'])==row['sha256'];rows.append(row)
            continue
        if raw is None:
            g=generate_raw_carrier(key,xx.shape[0],n,int.from_bytes(PAYLOAD,'big'),240,52,26);raw,diag=project_carrier(g,qt,qs);assert np.linalg.norm(raw)>1e-6
            dump(OUT/'srp_projection.json',dict(host_days=n,unmodified_tail_days=len(dates)-n,temporal_removed_rank=qt.shape[1],basis_sha256=sha(basispath),**diag))
        y=x.T.copy();y[:,:n]+=raw*p['strength']/np.sqrt(np.mean(raw**2))
        for year in range(2013,2022):
            sel=years==year;path=folder/f'{year}.nc';old.write_nc(path,y[:,sel].T,dates[sel],c);diff=y[:,sel]-x[sel].T
            row=dict(point=p['id'],method=p['method'],year=year,path=str(path.relative_to(ROOT)),sha256=sha(path),roundtrip_exact=True,
                     rms_C=float(np.sqrt(np.mean(diff**2))),max_abs_C=float(abs(diff).max()),changed=int(np.count_nonzero(diff)),values=int(diff.size),side={},diagnostics={'coherent_host_days':n})
            dump(folder/f'{year}.json',row);rows.append(row)
        print('generated coherent',p['id'],flush=True)
    dump(OUT/'candidates.json',rows);dump(OUT/'generation.json',dict(status='COMPLETE',points=len(pp),files=len(rows),config_sha256=sha(REG),script_sha256=sha(__file__)))

def candidate(pid):
    rr=[r for r in read(OUT/'candidates.json') if r['point']==pid];assert len(rr)==9
    a=[]
    for r in sorted(rr,key=lambda r:r['year']):
        assert sha(ROOT/r['path'])==r['sha256']
        with old.netCDF4.Dataset(ROOT/r['path']) as nc:a.append(np.asarray(nc['sst'][:]))
    return np.concatenate(a)

if __name__=='__main__':generate()
