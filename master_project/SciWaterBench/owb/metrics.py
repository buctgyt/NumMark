import numpy as np
import scipy.linalg
from .common import ROOT
from sdeim.sensors import cpqr_sensors
from sdeim.kernel import build_kernel

def area_weights(lat,indices,nlon):
    # Exact 1-degree spherical band area, common longitude factor cancels.
    centers=np.asarray(lat)[np.asarray(indices)//nlon]
    w=np.sin(np.deg2rad(np.minimum(90,centers+.5)))-np.sin(np.deg2rad(np.maximum(-90,centers-.5)))
    return w/w.sum()

def distortion(x,y):
    d=np.asarray(y,dtype=np.float64)-x
    return {'RMSE':float(np.sqrt(np.mean(d*d))),'MAE':float(np.mean(np.abs(d))),
            'max_abs':float(np.max(np.abs(d))),'signed_bias':float(np.mean(d))}

def level1(x,y,w):
    d=np.asarray(y,dtype=np.float64)-x;ab=np.abs(d)
    r=distortion(x,y);r.update({'p95':float(np.quantile(ab,.95,method='linear')),
        'p99':float(np.quantile(ab,.99,method='linear')),'unit':'degC',
        'area_weighted_global_mean_difference':float(np.mean(w@d)),
        'area_weighted_weekly_mean_difference':(w@d).tolist(),
        'area_weighted_max_abs_weekly_difference':float(np.max(np.abs(w@d)))})
    return r

def pod_fit(x,rank=300):
    mean=x.mean(axis=1);xc=x-mean[:,None]
    u,s,_=scipy.linalg.svd(xc,full_matrices=False,check_finite=True,lapack_driver='gesdd')
    return {'mean':mean,'u':u[:,:rank].copy(),'s':s,'cev':np.cumsum(s*s)/np.sum(s*s)}

def subspace(u,v):
    c=scipy.linalg.svdvals(u.T@v); c=np.clip(c,0,1)
    # Residual form avoids cancellation in tiny projection distances.
    residual=v-u@(u.T@v)
    distance=float(np.linalg.norm(residual,'fro')/np.sqrt(u.shape[1]))
    return {'projection_distance':distance,'principal_angles_degrees':np.rad2deg(np.arccos(c)).tolist(),
            'max_principal_angle_degrees':float(np.rad2deg(np.arccos(c.min())))}

def diff_summary(a,b):
    d=b-a
    return {'rmse':float(np.sqrt(np.mean(d*d))),'mae':float(np.mean(np.abs(d))),'max_abs':float(np.max(np.abs(d)))}

def representation(x,y,dates,ref,fit):
    r={'temporal_mean_difference':diff_summary(ref['mean'],fit['mean']),
       'variance_difference':diff_summary(x.var(axis=1),y.var(axis=1)),
       'std_difference':diff_summary(x.std(axis=1),y.std(axis=1)), 'monthly_climatology_difference':{},'ACF':{},'POD':{}}
    months=np.asarray([int(str(t)[5:7]) for t in dates])
    for m in range(1,13):r['monthly_climatology_difference'][str(m)]=diff_summary(x[:,months==m].mean(axis=1),y[:,months==m].mean(axis=1))
    xx=x-ref['mean'][:,None];yy=y-fit['mean'][:,None]
    for lag in [1,4,13,52]:
        def acf(a):
            var=np.mean(a*a,axis=1)
            return np.divide(np.mean(a[:,:-lag]*a[:,lag:],axis=1),var,out=np.full(len(a),np.nan),where=var>1e-24)
        a,b=acf(xx),acf(yy);valid=np.isfinite(a)&np.isfinite(b)
        r['ACF'][str(lag)]={**diff_summary(a[valid],b[valid]),'valid_points':int(valid.sum())}
    window=np.hanning(x.shape[1]);freq=np.fft.rfftfreq(x.shape[1],1)
    def spectrum(a):
        psd=np.zeros(len(freq))
        for start in range(0,len(a),1024):
            z=np.abs(np.fft.rfft(a[start:start+1024]*window,axis=1))**2/np.sum(window**2)
            z[:,1:-1]*=2;psd+=z.sum(axis=0)
        return psd/len(a)
    a,b=spectrum(xx),spectrum(yy)
    bands={'2_to_8_weeks':(freq>=1/8)&(freq<=.5),'8_to_26_weeks':(freq>=1/26)&(freq<1/8),
           '26_to_104_weeks':(freq>=1/104)&(freq<1/26),'over_104_weeks':(freq>0)&(freq<1/104)}
    r['temporal_spectrum']={'frequency_cycles_per_week':freq.tolist(),'original_PSD':a.tolist(),'candidate_PSD':b.tolist(),
        'bands':{k:{'original_power':float(a[q].sum()/x.shape[1]),'candidate_power':float(b[q].sum()/x.shape[1]),
                    'relative_shift':float((b[q].sum()-a[q].sum())/a[q].sum()) if a[q].sum()>0 else None} for k,q in bands.items()},
        'unit':'degC^2 per cycles/week','window':'full-series Hann; detrend temporal mean'}
    r['singular_values']={'original':ref['s'].tolist(),'candidate':fit['s'].tolist()}
    for rank in [20,100,300]:
        if rank>fit['u'].shape[1]:continue
        r['POD'][str(rank)]={**subspace(ref['u'][:,:rank],fit['u'][:,:rank]),
            'original_CEV':float(ref['cev'][rank-1]),'candidate_CEV':float(fit['cev'][rank-1]),
            'cutoff_relative_gap':float((fit['s'][rank-1]-fit['s'][rank])/fit['s'][rank-1]) if rank<len(fit['s']) else None}
    return r

def diagnostics(fit,test,reference_mean,ref_sensors=None,count=100):
    phi=fit['u'];sensors=cpqr_sensors(phi,count);b,bplus,z=build_kernel(phi,sensors)
    y=test-fit['mean'][:,None]; obs=y[sensors]
    best=phi@(phi.T@y);qd=phi@(bplus@obs);optimal=qd+phi@z@(z.T@phi.T@y)
    den=np.linalg.norm(test-reference_mean[:,None],axis=0)
    den=np.maximum(den,1e-12)
    r={'sensors':sensors.tolist(),'B_rank':int(np.linalg.matrix_rank(b)),'BZ_norm':float(np.linalg.norm(b@z)),
       'Z_orthogonality':float(np.linalg.norm(z.T@z-np.eye(z.shape[1]))),'test_weeks':test.shape[1]}
    for name,pred in [('Best-fit',best),('Optimal',optimal),('Q-DEIM',qd)]:
        error=pred-y;weekly=np.linalg.norm(error,axis=0)/den
        r[name]={'mean_RE':float(weekly.mean()),'weekly_RE':weekly.tolist(),'RMSE':float(np.sqrt(np.mean(error**2))),
                 'MAE':float(np.mean(np.abs(error))),'within_1C':float(np.mean(np.abs(error)<=1))}
    target=sensors if ref_sensors is None else np.asarray(ref_sensors)
    r['CPQR_overlap']=int(len(np.intersect1d(sensors,target)));r['CPQR_Jaccard']=float(len(np.intersect1d(sensors,target))/len(np.union1d(sensors,target)))
    return r,{'CPQR':sensors,'B':b,'B_plus':bplus,'Z':z}
