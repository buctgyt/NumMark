"""Locate actual threshold/event changes, without tuning methods or thresholds."""
import native_precision_v9 as n
import numpy as np
b=n.b

def run():
    n.setup();o=dict(np.load(b.REF/'original_mhw_arrays.npz'));od=dict(np.load(b.REF/'original_dhw_arrays.npz'));cl=np.load(b.REF/'mhw_climatology.npz');dc=np.load(b.REF/'dhw_climatology.npz');_,_,doy=b.science.calendar(n.DATES)
    rows=[];sel=b.read(n.OUT/'selection.json')['selected'];regs=b.read(n.ROOT/'configs/rp1/rp1_daily_mhw_dhw_v1.json')['regions']
    for s in sel:
        pid=s['point'];y=np.concatenate([n.read_packed(n.OUT/'candidates'/pid/f'{yr}.nc') for yr in range(2013,2022)]).astype(float)*n.Q;a=np.load(n.OUT/'science'/pid/'arrays.npz')
        for label,first,last in [('selection','2014-01-01','2020-12-31'),('temporal_check','2021-01-01','2021-12-24')]:
            ev=(n.DATES>=np.datetime64(first))&(n.DATES<=np.datetime64(last))
            for kind,mask in [('MHW',a['membership']!=o['membership']),('DHW',(a['level']!=od['level'])&np.isin(n.C['region_id'],[2,3])[None,:])]:
                for ti,j in np.argwhere(mask&ev[:,None])[:4]:
                    r=dict(point=pid,period=label,task=kind,date=str(n.DATES[ti]),region=regs[int(n.C['region_id'][j])]['id'],lat=float(n.C['lat'][j]),lon=float(n.C['lon'][j]),Original_C=float(n.X[ti,j]),marked_C=float(y[ti,j]),delta_C=float(y[ti,j]-n.X[ti,j]),err_C=float(n.ERR[ti,j]*n.Q))
                    if kind=='MHW':r.update(Original_label=bool(o['membership'][ti,j]),marked_label=bool(a['membership'][ti,j]),threshold_C=float(cl['threshold'][doy[ti],j]),Original_margin_C=float(n.X[ti,j]-cl['threshold'][doy[ti],j]))
                    else:r.update(Original_label=int(od['level'][ti,j]),marked_label=int(a['level'][ti,j]),Original_DHW=float(od['dhw'][ti,j]),marked_DHW=float(a['dhw'][ti,j]),MMM_C=float(dc['mmm'][j]))
                    rows.append(r)
    b.savecsv(n.OUT/'label_change_examples.csv',rows)
if __name__=='__main__':run()
