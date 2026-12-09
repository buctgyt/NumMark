"""Daily Hobday MHW and OISST-adapted NOAA CRW heat-stress calculations.

No watermark-dependent climate fitting. All arrays use [day, ocean cell].
"""
from datetime import date
import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d

def calendar(dates):
    dates=np.asarray(dates,dtype='datetime64[D]')
    if len(dates)>1 and not np.all(np.diff(dates)==np.timedelta64(1,'D')):
        raise ValueError('Continuous daily series required')
    strings=dates.astype(str)
    years=np.array([int(s[:4]) for s in strings])
    months=np.array([int(s[5:7]) for s in strings])
    doy=np.array([(date(2012,int(s[5:7]),int(s[8:10]))-date(2012,1,1)).days for s in strings])
    return years,months,doy

def mhw_climatology(dates,x,baseline=(1982,2011)):
    """Author algorithm: +/-5 actual days around baseline center dates, 31-day wrap mean."""
    if x.ndim!=2 or len(dates)!=len(x) or not np.isfinite(x).all():raise ValueError('Finite daily cells required')
    years,_,doy=calendar(dates);clim=(years>=baseline[0])&(years<=baseline[1])
    mean=np.empty((366,x.shape[1]));threshold=mean.copy()
    for day in range(366):
        if day==59:continue
        centers=np.flatnonzero(clim&(doy==day))
        if len(centers)!=baseline[1]-baseline[0]+1:raise ValueError('Incomplete climate reference')
        ix=(centers[:,None]+np.arange(-5,6)).ravel();ix=ix[(ix>=0)&(ix<len(x))]
        mean[day]=x[ix].mean(axis=0);threshold[day]=np.percentile(x[ix],90,axis=0,method='linear')
    for a in [mean,threshold]:a[59]=(a[58]+a[60])/2
    mean=uniform_filter1d(mean,31,axis=0,mode='wrap');threshold=uniform_filter1d(threshold,31,axis=0,mode='wrap')
    if not np.all(threshold>mean):raise ValueError('Nonpositive category denominator')
    return mean,threshold

def runs(a):
    edges=np.diff(np.r_[False,np.asarray(a,bool),False].astype(np.int8))
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1))

def mhw_events(dates,x,mean,threshold):
    """Retrospective membership includes merged <=2-day gaps; category 0 on subthreshold gaps."""
    if not np.isfinite(x).all():raise ValueError('Missing SST not silently interpolated')
    _,_,doy=calendar(dates);mu=mean[doy];th=threshold[doy]
    membership=np.zeros(x.shape,bool);category=np.zeros(x.shape,np.int8);events=[]
    strings=np.asarray(dates).astype(str)
    for j in range(x.shape[1]):
        qualified=[(int(a),int(b)) for a,b in runs(x[:,j]>th[:,j]) if b-a+1>=5]
        merged=[]
        for a,b in qualified:
            if merged and a-merged[-1][1]-1<=2:merged[-1]=(merged[-1][0],b)
            else:merged.append((a,b))
        for a,b in merged:
            sl=slice(a,b+1);anomaly=x[sl,j]-mu[sl,j]
            cat=np.floor(anomaly/(th[sl,j]-mu[sl,j])).astype(int)
            membership[sl,j]=True;category[sl,j]=np.clip(cat,0,4)
            events.append(dict(cell=j,start=strings[a],end=strings[b],start_index=a,end_index=b,
                duration_days=b-a+1,category=int(np.clip(cat.max(),1,4)),peak_anomaly_C=float(anomaly.max()),
                mean_anomaly_C=float(anomaly.mean()),cumulative_intensity_C_days=float(anomaly.sum()),
                censored=bool(a==0 or b==len(x)-1)))
    return membership,category,events

def crw_mmm(dates,x,baseline=(1985,2012),reference=1988.285714285714):
    """CRW reference-period procedure using OISST, not CoralTemp."""
    years,months,_=calendar(dates);yr=np.arange(baseline[0],baseline[1]+1)
    monthly=np.empty((len(yr),12,x.shape[1]))
    for i,y in enumerate(yr):
        for m in range(1,13):
            sel=(years==y)&(months==m)
            if not sel.any():raise ValueError('Missing baseline month')
            monthly[i,m-1]=x[sel].mean(axis=0)
    centered=yr-yr.mean();slopes=np.einsum('y,ymc->mc',centered,monthly)/(centered@centered)
    adjusted=monthly.mean(axis=0)+(reference-yr.mean())*slopes
    return adjusted.max(axis=0),adjusted,slopes

def dhw_metrics(x,mmm):
    hs=np.maximum(x-mmm,0);effective=np.where(hs>=1,hs,0)
    sums=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(effective,axis=0)])
    dhw=np.full(x.shape,np.nan);dhw[83:]=(sums[84:]-sums[:-84])/7
    level=np.full(x.shape,-1,dtype=np.int8)
    valid=np.isfinite(dhw);level[valid]=0
    level[valid&(hs>0)&(hs<1)]=1
    hot=valid&(hs>=1);level[hot]=2+np.searchsorted([4.,8.,12.,16.,20.],dhw[hot],side='right')
    # A trailing, not centered, maximum. The first 89 days lack complete history.
    level7=maximum_filter1d(level,size=7,axis=0,origin=3,mode='constant',cval=-1);level7[:89]=-1
    return hs,dhw,level,level7

def cell_area(lat,delta=.25):
    lat=np.asarray(lat,dtype=np.float64);rad=np.pi/180;return 6371.0088**2*(delta*rad)*(np.sin((lat+delta/2)*rad)-np.sin((lat-delta/2)*rad))

def compare_catalog(original,candidate,first,last):
    """Overlap matching with splits/merges explicit; no forced nearest-event pairing."""
    def relevant(e):return e['start']<=last and e['end']>=first
    oo=[e for e in original if relevant(e)];cc=[e for e in candidate if relevant(e)]
    by_o={};by_c={}
    for i,e in enumerate(oo):by_o.setdefault(e['cell'],[]).append(i)
    for i,e in enumerate(cc):by_c.setdefault(e['cell'],[]).append(i)
    edges=[];on=np.zeros(len(oo),int);cn=np.zeros(len(cc),int)
    for cell in by_o:
        for i in by_o[cell]:
            a=oo[i]
            for j in by_c.get(cell,[]):
                b=cc[j]
                if a['start']<=b['end'] and b['start']<=a['end']:
                    edges.append((i,j));on[i]+=1;cn[j]+=1
    pairs=[]
    for i,j in edges:
        if on[i]!=1 or cn[j]!=1:continue
        a,b=oo[i],cc[j]
        pairs.append(dict(cell=a['cell'],original_start=a['start'],original_end=a['end'],candidate_start=b['start'],candidate_end=b['end'],
            start_shift_days=b['start_index']-a['start_index'],end_shift_days=b['end_index']-a['end_index'],
            duration_shift_days=b['duration_days']-a['duration_days'],original_category=a['category'],candidate_category=b['category'],
            peak_change_C=b['peak_anomaly_C']-a['peak_anomaly_C'],mean_change_C=b['mean_anomaly_C']-a['mean_anomaly_C'],
            cumulative_change_C_days=b['cumulative_intensity_C_days']-a['cumulative_intensity_C_days'],censored=a['censored'] or b['censored']))
    complete=[p for p in pairs if not p['censored']]
    summary=dict(original_events=len(oo),candidate_events=len(cc),original_censored=sum(e['censored'] for e in oo),candidate_censored=sum(e['censored'] for e in cc),
        disappeared=int(np.sum(on==0)),new=int(np.sum(cn==0)),original_split=int(np.sum(on>1)),candidate_merged=int(np.sum(cn>1)),one_to_one_complete=len(complete),
        one_to_one_boundary_changed=sum(p['start_shift_days']!=0 or p['end_shift_days']!=0 for p in complete),
        one_to_one_category_changed=sum(p['original_category']!=p['candidate_category'] for p in complete))
    for key in ['start_shift_days','end_shift_days','duration_shift_days','peak_change_C','mean_change_C','cumulative_change_C_days']:
        summary[key+'_MAE']=float(np.mean([abs(p[key]) for p in complete])) if complete else None
        summary[key+'_max_abs']=max([abs(p[key]) for p in complete],default=None)
    return summary,pairs,[e for i,e in enumerate(oo) if on[i]==0],[e for j,e in enumerate(cc) if cn[j]==0]
