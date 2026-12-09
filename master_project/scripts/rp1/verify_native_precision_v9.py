"""Independent native-code counts and author-event/direct-window validation."""
import importlib.util
from datetime import date
import native_precision_v9 as n
import numpy as np
b=n.b

def run():
    n.setup();rows=b.read(n.OUT/'candidates.json');files=0;changed=0
    # Integer condition catches the strict equality case without floating ambiguity.
    assert not(abs(12)<12) and abs(11)<12 and not(abs(-12)<12)
    for r in rows:
        path=n.ROOT/r['path'];assert b.sha(path)==r['sha256'];z=n.read_packed(path).astype(int);sl=n.YEARS==r['year'];d=z-n.PACK[sl].astype(int);e=n.ERR[sl]
        assert int(((d!=0)&(e>=0)&(abs(d)>=e)).sum())==r['err_exceeded']
        assert int(((d!=0)&(e<0)).sum())==r['err_unknown_modified']
        assert int((d!=0).sum())==r['changed'];files+=1;changed+=r['changed']
    original=n.b.read(b.REF/'extraction.json');assert b.sha(b.REF/'original_packed.npy')==original['packed_sha256']
    src=b.REF/'sources/marineHeatWaves_numpy25_compat.py';spec=importlib.util.spec_from_file_location('author_native_v9',src);author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    all_dates=np.load(b.REF/'dates.npy');all_x=np.load(b.REF/'original_packed.npy').astype(float)*n.Q
    td=np.array([date.fromisoformat(str(d)).toordinal() for d in n.DATES]);tc=np.array([date.fromisoformat(str(d)).toordinal() for d in all_dates])
    o=np.load(b.REF/'original_mhw_arrays.npz');od=np.load(b.REF/'original_dhw_arrays.npz');mmm=np.load(b.REF/'dhw_climatology.npz')['mmm'];trop=np.isin(n.C['region_id'],[2,3]);checks=[]
    table=b.rows(n.OUT/'scientific_results.csv');selected=b.read(n.OUT/'selection.json')['selected']
    for sel in selected:
        pid=sel['point'];y=np.concatenate([n.read_packed(n.OUT/'candidates'/pid/f'{yr}.nc') for yr in range(2013,2022)]).astype(float)*n.Q
        arrays=np.load(n.OUT/'science'/pid/'arrays.npz');events=b.read(n.OUT/'science'/pid/'events.json')
        for ri in range(4):
            ids=np.flatnonzero(n.C['region_id']==ri);j=int(ids[len(ids)//2]);ref,_=author.detect(td,y[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,all_x[:,j]])
            ee=[e for e in events if e['cell']==j];assert [(e['start_index'],e['end_index']) for e in ee]==list(zip(ref['index_start'],ref['index_end']))
        maxerr=0.
        for first,last,label in [('2014-01-01','2020-12-31','selection'),('2021-01-01','2021-12-24','temporal_check')]:
            ev=(n.DATES>=np.datetime64(first))&(n.DATES<=np.datetime64(last));r=next(r for r in table if r['point']==pid and r['period']==label)
            assert int((arrays['membership'][ev]!=o['membership'][ev]).sum())==int(r['MHW_changes'])
            assert int((arrays['level'][ev][:,trop]!=od['level'][ev][:,trop]).sum())==int(r['DHW_changes'])
            tt=np.flatnonzero(ev);tt=tt[np.linspace(0,len(tt)-1,12).astype(int)]
            for t in tt:
                hot=np.maximum(y[t-83:t+1]-mmm,0);direct=np.where(hot>=1,hot,0).sum(axis=0)/7
                error=float(abs(direct-arrays['dhw'][t]).max());assert error<1e-9;maxerr=max(maxerr,error)
                today=hot[-1];level=np.zeros(len(mmm),int);level[(today>0)&(today<1)]=1;level[today>=1]=2+(direct[today>=1,None]>=np.array([4,8,12,16,20])).sum(axis=1)
                np.testing.assert_array_equal(level,arrays['level'][t]);np.testing.assert_array_equal(arrays['level'][t-6:t+1].max(axis=0),arrays['level7'][t])
        peers=[r for r in table if r['period']=='selection' and r['method']==sel['method'] and r['cohort']==sel['cohort']]
        assert pid==min(peers,key=lambda r:(float(r['worst_label_rate']),float(r['input_RMS_C']),r['point']))['point']
        checks.append(dict(point=pid,author_series=4,direct_DHW_max_error=maxerr));print('verified',pid,flush=True)
    b.dump(n.OUT/'verification.json',dict(status='PASS',packed_files=files,modified_values_recounted=changed,strict_integer_error_condition=True,Original_hash_preserved=True,
        checks=checks,selection_recount=True,scope='Selected configurations four fixed author-code grid series each;24 direct DHW windows each; all packed candidates constraints recounted',script_sha256=b.sha(__file__)))

if __name__=='__main__':run()
