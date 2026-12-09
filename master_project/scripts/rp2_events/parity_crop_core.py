"""Public geometry-only crop plans; fast parity extraction without Original."""
import numpy as np
from subset_detection_core import decode_batch


def from_sums(sums,observations):
    scores=np.divide(sums,observations,out=np.zeros_like(sums,dtype=float),where=observations>0)
    d=decode_batch(scores,votes=observations)
    triples=d['bits'].reshape(-1,80,3)
    d['agreement']=((triples==triples[:,:,:1]).all(axis=2)&(scores.reshape(-1,80,3)!=0).all(axis=2)).mean(axis=1)
    d['eligible']=(observations>0).all(axis=1)
    d['empty_groups']=(observations==0).sum(axis=1)
    return d


def plans(coords,dates,regions,cfg):
    days=len(dates);months=dates.astype('datetime64[M]');geos={};queries=[]
    for ri,region in enumerate(regions):
        bottom,top,left,right=region['bounds']
        parent=np.flatnonzero(coords['region_id']==ri)
        for width in cfg['spatial_widths_degrees']:
            for pos in (['center'] if width==4 else cfg['spatial_positions']):
                lat=bottom+(4-width)/2 if pos=='center' else bottom if pos=='southwest' else top-width
                lon=left+(4-width)/2 if pos=='center' else left if pos=='southwest' else right-width
                cells=parent[(coords['lat'][parent]>=lat)&(coords['lat'][parent]<lat+width)&(coords['lon'][parent]>=lon)&(coords['lon'][parent]<lon+width)]
                gid=f'{region["id"]}_w{width}_{pos}'
                geos[gid]=dict(id=gid,region=ri,width=width,position=pos,bounds=[lat,lat+width,lon,lon+width],cells=cells,
                    spatially_complete=bool(np.array_equal(cells,parent)))
                windows=[]
                for m in range(1,13):
                    ii=np.flatnonzero(months.astype(int)%12+1==m)
                    windows.append(('spatial',f'M{m:02d}',int(ii[0]),int(ii[-1])+1))
                if width in (4,2,1) and pos=='center':
                    for m in cfg['temporal_anchor_months']:
                        first=int(np.flatnonzero(months.astype(int)%12+1==m)[0])
                        for offset in cfg['temporal_start_offsets_days']:
                            for length in cfg['temporal_lengths_days']:
                                lo=first+offset;hi=lo+length
                                if hi<=days:windows.append(('temporal' if width==4 else 'space_time',f'M{m:02d}_plus{offset}_{length}d',lo,hi))
                for family,label,lo,hi in windows:
                    segments=[]
                    for mm in np.unique(months[lo:hi]):
                        allidx=np.flatnonzero(months==mm);aa=max(lo,int(allidx[0]));zz=min(hi,int(allidx[-1])+1)
                        complete=geos[gid]['spatially_complete'] and aa==allidx[0] and zz==allidx[-1]+1
                        segments.append((aa,zz,bool(complete)))
                    queries.append(dict(id=f'{gid}_{label}',geometry=gid,family=family,region=ri,width=width,position=pos,
                        start=str(dates[lo]),end=str(dates[hi-1]),days=hi-lo,cells=len(cells),values=(hi-lo)*len(cells),
                        complete_blocks=sum(t[2] for t in segments),segments=segments))
    return geos,queries


def decode_crops(flat,groups,days,geos,queries):
    x=np.asarray(flat).reshape(-1,days);gg=np.asarray(groups).reshape(-1,days)
    totals=np.zeros((len(queries),240));counts=np.zeros_like(totals);whole=totals.copy();wc=counts.copy()
    for gid,geo in geos.items():
        ids=geo['cells'];qq=[i for i,q in enumerate(queries) if q['geometry']==gid]
        if not len(ids):continue
        index=(np.arange(days)[None,:]*240+gg[ids]).ravel()
        nn=np.bincount(index,minlength=days*240).reshape(days,240)
        vv=np.bincount(index,weights=(x[ids].astype(np.int64)&1).ravel(),minlength=days*240).reshape(days,240)
        pp=np.vstack([np.zeros((1,240)),vv.cumsum(axis=0)]);nc=np.vstack([np.zeros((1,240)),nn.cumsum(axis=0)])
        maxparts=max(len(queries[i]['segments']) for i in qq)
        lo=np.zeros((len(qq),maxparts),int);hi=lo.copy();good=np.zeros_like(lo,bool)
        for j,i in enumerate(qq):
            for k,(aa,zz,complete) in enumerate(queries[i]['segments']):lo[j,k]=aa;hi[j,k]=zz;good[j,k]=complete
        observed=(nc[hi]-nc[lo])>0
        bits=(pp[hi]-pp[lo]).astype(np.int64)&1
        scores=np.where(observed,2*bits-1,0)
        totals[qq]=scores.sum(axis=1);counts[qq]=observed.sum(axis=1)
        whole[qq]=(scores*good[:,:,None]).sum(axis=1);wc[qq]=(observed&good[:,:,None]).sum(axis=1)
    return from_sums(totals,counts),from_sums(whole,wc)
