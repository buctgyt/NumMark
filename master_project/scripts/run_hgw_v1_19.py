"""HGW-OISST-adapted Profile-B smoke on a small train subset.
No LSTM/downstream/ranking/full benchmark."""
from __future__ import annotations
import hashlib,json,sys
from pathlib import Path
import netCDF4,numpy as np
from scipy.linalg import qr
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from watermark.hgw_adapter.core import KEY,FILL,embed,extract,restore,verify,serialize
OUT=ROOT/'results/hgw_v1.19'; OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'data/processed/oisst_train_original.nc'; MASKSRC=ROOT/'data/lsmask.nc'

def load_subset():
    ts=slice(0,32); ys=slice(60,92); xs=slice(0,48)
    with netCDF4.Dataset(SRC) as ds:
        s=ds.variables['sst']; s.set_auto_maskandscale(False); raw=np.asarray(s[ts,ys,xs],dtype=np.int64)
        time=np.asarray(ds.variables['time'][ts]); lat=np.asarray(ds.variables['lat'][ys]); lon=np.asarray(ds.variables['lon'][xs])
    with netCDF4.Dataset(MASKSRC) as ds:
        m=ds.variables['mask']; m.set_auto_maskandscale(False); land=np.asarray(m[0,ys,xs])==0
    valid=(raw!=FILL)&(~np.broadcast_to(land,raw.shape))
    # Preserve original geometry; only valid SST values enter HGW.
    flat=raw.reshape(-1); ids=np.arange(flat.size,dtype=np.int64); keep=valid.reshape(-1)
    return raw,time,lat,lon,land,flat[keep],ids[keep],keep

def metrics(orig,mark):
    d=(mark-orig).astype(np.float64); x=orig.astype(np.float64)*.01; y=mark.astype(np.float64)*.01
    vals=np.arange(-500,4002); h=np.bincount(orig+500,minlength=len(vals)); h2=np.bincount(mark+500,minlength=len(vals))
    return {'modified_fraction':float(np.mean(d!=0)),'rmse_celsius':float(np.sqrt(np.mean(d*d))*.01),'mae_celsius':float(np.mean(np.abs(d))*.01),'max_delta_celsius':float(np.max(np.abs(d))*.01),'mean_original_celsius':float(x.mean()),'mean_marked_celsius':float(y.mean()),'mean_change_celsius':float(y.mean()-x.mean()),'variance_original_celsius2':float(x.var()),'variance_marked_celsius2':float(y.var()),'variance_change_celsius2':float(y.var()-x.var()),'histogram_l1':float(np.abs(h-h2).sum()/len(orig))}

def pod_cpqr(a,b,times,n_space):
    # Independent POD fits; level-2 diagnostic only.
    xa=a.reshape(times,n_space).astype(float)*.01; xb=b.reshape(times,n_space).astype(float)*.01
    xa-=xa.mean(axis=0); xb-=xb.mean(axis=0); k=min(10,times-1,n_space); r=min(20,k,n_space)
    _,_,va=np.linalg.svd(xa,full_matrices=False); _,_,vb=np.linalg.svd(xb,full_matrices=False)
    u=va[:k].T; v=vb[:k].T; proj=float(np.linalg.norm(v-u@(u.T@v),'fro')/np.sqrt(k))
    _,_,pa=qr(u.T,pivoting=True,mode='economic'); _,_,pb=qr(v.T,pivoting=True,mode='economic')
    sa=np.sort(pa[:r]); sb=np.sort(pb[:r]); overlap=int(np.intersect1d(sa,sb).size)
    return {'pod_distance':proj,'pod_modes':k,'cpqr_sensor_count':r,'cpqr_overlap':overlap,'cpqr_overlap_fraction':overlap/r,'cpqr_jaccard':float(overlap/len(np.union1d(sa,sb)))}

def main():
    raw,time,lat,lon,land,orig,pk,keep=load_subset(); payload=b'HGW1'
    marked,meta,diag=embed(orig,pk,payload,key=KEY,profile='B')
    restored=restore(marked,pk,meta,key=KEY); ext=extract(marked,pk,meta,key=KEY); positive=verify(ext,payload)
    origdet=verify(extract(orig,pk,meta,key=KEY),payload)
    wrong=[]
    for i in range(32): wrong.append(verify(extract(marked,pk,meta,key=hashlib.sha256(b'wrong'+bytes([i])).digest()),payload))
    # Embed back into original geometry; coordinates/time/land mask are read-only and are never written.
    marked_full=raw.reshape(-1).copy(); marked_full[keep]=marked; marked_full=marked_full.reshape(raw.shape)
    restored_full=raw.reshape(-1).copy(); restored_full[keep]=restored; restored_full=restored_full.reshape(raw.shape)
    m=metrics(orig,marked); l2=pod_cpqr(orig,marked,len(time),int(keep.reshape(raw.shape).sum()/len(time)))
    sidecar=serialize(meta); (OUT/'sidecar.json').write_bytes(sidecar); np.savez_compressed(OUT/'oisst_subset_original.npz',sst=raw,time=time,lat=lat,lon=lon,land=land); np.savez_compressed(OUT/'oisst_subset_watermarked.npz',sst=marked_full,time=time,lat=lat,lon=lon,land=land)
    result={'method':'HGW-OISST-adapted (restricted reversible)','status':'ADAPTED_SYNTHETIC_PASS -> smoke evaluated','profile':'B restricted sidecar','source':str(SRC.relative_to(ROOT)),'subset':{'time_count':len(time),'lat_count':len(lat),'lon_count':len(lon),'shape':list(raw.shape),'valid_sst_count':int(len(orig)),'fill_count':int(np.sum(raw==FILL)),'land_count':int(land.sum()),'scale_celsius':.01,'valid_range_packed':[-500,4000]},'freeze':{'histogram_domain':'packed SST integer','collision_handling':'Profile B PK/sign sidecar','range_sidecar':True,'valid_range_rejection':True,'coordinates_modified':False},'embedding':m,'collision':{'count':int(diag['actual_collision_count']),'rate_valid':float(diag['actual_collision_count']/diag['valid_count']),'potential_count':int(diag['potential_collision_count']),'sidecar_bytes_total':len(sidecar),'collision_sidecar_entries':len(meta['collision_signs']),'collision_sidecar_bytes':len(serialize(meta['collision_signs']))},'reversibility':{'exact_restoration_rate':float(np.mean(restored==orig)),'mismatch_count':int(np.sum(restored!=orig)),'full_geometry_mismatch_count':int(np.sum(restored_full!=raw))},'detection':{'positive':positive,'original':origdet,'wrong_key_trials':len(wrong),'wrong_key_accepts':int(sum(x['accepted'] for x in wrong)),'tpr':float(positive['accepted']),'fpr_original':float(origdet['accepted']),'fpr_wrong_key':float(np.mean([x['accepted'] for x in wrong])),'fpr_pooled':float((origdet['accepted']+sum(x['accepted'] for x in wrong))/(1+len(wrong)))},'level1':m,'level2':l2,'controls':{'lstm':False,'downstream':False,'ranking':False,'full_dataset':False},'source_sha256':hashlib.sha256((ROOT/'src/watermark/hgw_adapter/core.py').read_bytes()).hexdigest()}
    (OUT/'report.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
