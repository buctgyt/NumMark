"""Exact sliding-window support of two compensating effective-temperature edits.

This is an elementary finite-window identity, not a new coding theorem.
Scientific feasibility still requires point constraints and all window bounds.
"""
import numpy as np


def pair_window_delta(length,first,second,effect,window=84):
    if not (0<=first<second<length) or window<1:
        raise ValueError('Ordered in-context edits and positive window required')
    ends=np.arange(length)
    a=(ends>=max(window-1,first))&(ends<first+window)
    z=(ends>=max(window-1,second))&(ends<second+window)
    return effect*(a.astype(int)-z.astype(int))


def full_context_support_size(gap,window=84):
    if gap<=0 or window<=0:raise ValueError('Positive gap/window required')
    return 2*min(gap,window)


if __name__=='__main__':
    import feasibility_diagnosis_v1 as f
    a,r,n,b,out=f.a,f.r,f.n,f.b,f.OUT
    a.initialize()
    records=[]
    for yr in b.read(out/'witnesses.json'):
        for w in yr['witnesses']:
            if len(w['edits'])!=2:continue
            e1,e2=w['edits'];t1=int(np.flatnonzero(n.DATES==np.datetime64(e1['date']))[0]);t2=int(np.flatnonzero(n.DATES==np.datetime64(e2['date']))[0]);j=e1['cell']
            assert j==e2['cell'] and e1['delta_ticks']==-e2['delta_ticks']
            x=n.X[:,j].copy();modified=x.copy()
            modified[t1]=(int(n.PACK[t1,j])+e1['delta_ticks'])*n.Q
            modified[t2]=(int(n.PACK[t2,j])+e2['delta_ticks'])*n.Q
            hs=lambda y:np.maximum(y-a.DC['mmm'][j],0)
            effective=lambda y:np.where(hs(y)>=1,hs(y),0)
            actual=effective(modified)-effective(x)
            assert np.count_nonzero(actual)==2 and abs(actual[t1]+actual[t2])<1e-12
            predicted=pair_window_delta(len(x),t1,t2,actual[t1])
            direct=np.convolve(actual,np.ones(84),'full')[:len(x)];direct[:83]=0
            np.testing.assert_allclose(predicted,direct,rtol=0,atol=1e-12)
            affected=np.flatnonzero(abs(predicted)>1e-12)
            assert len(affected)==full_context_support_size(t2-t1)==2
            old_dhw=a.r.science.dhw_metrics(x[:,None],a.DC['mmm'][[j]])[1][:,0]
            changed_dhw=a.r.science.dhw_metrics(modified[:,None],a.DC['mmm'][[j]])[1][:,0]
            assert np.nanmax(abs(changed_dhw-old_dhw-predicted/7))<1e-9
            plus=x.copy();plus[t1]=modified[t1]
            plus_dhw=a.r.science.dhw_metrics(plus[:,None],a.DC['mmm'][[j]])[1][:,0]
            ge8=np.flatnonzero((plus_dhw>=8)!=(old_dhw>=8))
            records.append(dict(year=yr['year'],cell=j,pair_edits=w['edits'],single_edit_window_count=84,
                joint_nonzero_window_count=len(affected),joint_affected_window_end_dates=n.DATES[affected].astype(str).tolist(),
                joint_DHW_change_C_weeks=(predicted[affected]/7).tolist(),
                first_edit_alone_ge8_change_dates=n.DATES[ge8].astype(str).tolist(),
                first_edit_alone_ge8_values=[dict(date=str(n.DATES[t]),Original=float(old_dhw[t]),modified=float(plus_dhw[t])) for t in ge8],
                identity_max_error=float(np.nanmax(abs(changed_dhw-old_dhw-predicted/7))),
                claim='specific saved-data witness; not a whole-message embedding failure or general algorithm advantage'))
    if (out/'temporal_pair_certificate.json').exists():raise RuntimeError('Certificate exists')
    b.dump(out/'temporal_pair_certificate.json',records)
    print(records)
