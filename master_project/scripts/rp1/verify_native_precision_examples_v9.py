"""Author-code cross-check at the sparse AK's actual changed-event cell."""
import importlib.util
from datetime import date
import native_precision_v9 as n
import numpy as np
b=n.b

def run():
    n.setup();j=int(np.flatnonzero((n.C['lat']==19.625)&(n.C['lon']==292.875))[0]);pid='ak_gamma10001'
    path=b.REF/'sources/marineHeatWaves_numpy25_compat.py';spec=importlib.util.spec_from_file_location('mhw_v9_target',path);author=importlib.util.module_from_spec(spec);spec.loader.exec_module(author)
    dates=np.load(b.REF/'dates.npy');orig=np.load(b.REF/'original_packed.npy').astype(float)*n.Q
    td=np.array([date.fromisoformat(str(d)).toordinal() for d in n.DATES]);tc=np.array([date.fromisoformat(str(d)).toordinal() for d in dates]);y=np.concatenate([n.read_packed(n.OUT/'candidates'/pid/f'{yr}.nc') for yr in range(2013,2022)]).astype(float)*n.Q
    membership=[]
    for name,z,ep in [('Original',n.X,b.REF/'original_events.json'),('AK',y,n.OUT/'science'/pid/'events.json')]:
        ref,_=author.detect(td,z[:,j].copy(),climatologyPeriod=[1982,2011],alternateClimatology=[tc,orig[:,j]])
        ee=[e for e in b.read(ep) if e['cell']==j];assert [(e['start_index'],e['end_index']) for e in ee]==list(zip(ref['index_start'],ref['index_end']))
        labels=np.zeros(len(td),bool)
        for first,last in zip(ref['index_start'],ref['index_end']):labels[first:last+1]=True
        membership.append(labels)
    differences=[str(d) for d in n.DATES[membership[0]!=membership[1]]];assert differences==['2021-10-25','2021-10-26','2021-10-27','2021-10-28']
    b.dump(n.OUT/'example_verification.json',dict(status='PASS',point=pid,cell=j,lat=19.625,lon=292.875,author_code_exact_boundaries=True,changed_label_dates=differences,
        caveat='Original episode ends at host boundary; whole-component censoring excludes it from complete-event counts. Daily observed labels remain comparable.',source_sha256=b.sha(__file__)))
    print('AK changed-cell author check PASS',flush=True)
if __name__=='__main__':run()
