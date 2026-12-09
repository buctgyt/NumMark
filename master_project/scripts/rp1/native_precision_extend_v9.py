"""Pre-science parameter extension for native precision, no event-aware changes."""
import native_precision_v9 as n
import numpy as np
b=n.b;m=n.m;w=n.w;OUT=n.OUT

POINTS=[dict(id=f'nqim_{s}',method='QIM',strength=s) for s in [.004,.006,.008,.012,.02,.03]]
POINTS += [dict(id=f'ntm_{s}',method='TabularMark',p=s,nw=300,k=500) for s in [.02,.03,.05]]
POINTS += [dict(id=f'nwgtd_{v}',method='WGTD-float-adapted',m=v) for v in [20,100]]
POINTS += [dict(id=f'nst16_{v}',method='ST-Mark',payload_bits=16,delta=v) for v in [.02,.04]]
POINTS += [dict(id=f'nscpw_{v}',method='SCPW-OISST-adapted',payload_bits=48,residual_fraction=v) for v in [.01,.03]]
POINTS += [dict(id=f'nshehab_{v}',method='Shehab-sparse-adapted',bound_C=v,n_selected=8192) for v in [.03,.1]]
POINTS += [dict(id=f'nrcv_{v}',method='RCV-adapted',group_days=v,n_pairs=16) for v in [13,26]]
POINTS += [dict(id=f'nfarfoura_{v}',method='Farfoura-PEE-OISST-adapted',payload_bits=48,gamma=v) for v in [101,1001]]
POINTS += [dict(id=f'npkf_{v}',method='PKF-adapted',amplitude=v,width=.05) for v in [.03,.05]]

def run():
    n.setup();cfg=n.registry();reg=n.ROOT/'configs/rp1/rp1_native_precision_extension_v9.json'
    if not reg.exists():b.dump(reg,dict(points=POINTS,reason='Fill sub-centidegree transition and weaker/sparser native parameter gaps before scientific outputs; fixed list, no event-based masking or clipping',
        criteria='Same float embeddings and native detectors followed by mandatory int16 packing; same key schedule and payload as historical counterpart',RP2=False))
    assert b.read(reg)['points']==POINTS
    if not any(r['origin']=='native_extension' for r in cfg['points']):
        cfg['points'] += [dict(parameters=p,branch='rp1_native_precision_v9',origin='native_extension') for p in POINTS];b.dump(n.REG,cfg)
    profile=b.read(n.ROOT/'SciWaterBench/results/shehab_v0.8.1/preregistration.json')['benchmark_fixed']['profiles']['A']
    for yr in range(2013,2022):
        sl=n.YEARS==yr;dd=n.DATES[sl];x=np.ascontiguousarray(n.X[sl].T);c=n.C;features=None
        for p in POINTS:
            if (OUT/'candidates'/p['id']/f'{yr}.json').exists():continue
            meth=p['method'];k=n.hostkey(n.KEY,p,yr);side={};aux={}
            if meth=='QIM':y=w.ScalarMethod('QIM').prepare(x.size,k).embed(x,w.PAYLOAD,k,p)
            elif meth=='TabularMark':y=w.tm.embed(x,p['p'],p['nw'],k,f'daily/{yr}',p['k'])
            elif meth=='WGTD-float-adapted':y=w.wgtd_embed(x.ravel(),n.KEY,p['m'],f'daily/{yr}').reshape(x.shape)
            elif meth=='ST-Mark':
                if features is None:features=m.st_features(x,c)
                y,side,_=m.st_embed(x,c,p,features)
            elif meth in ['SCPW-OISST-adapted','Farfoura-PEE-OISST-adapted']:
                ctx=f'daily/{yr}/{x.shape}/'+n.hashlib.sha256(np.asarray(c['indices']).tobytes()+np.asarray(dd.astype(int)).tobytes()).hexdigest()
                y,side,aux,_=n.ad.embed(x,k,p,n.Q,ctx)
            elif meth=='RCV-adapted':y,_=m.rcv_embed(x,c,dd,k,p,f'daily-v2/{yr}/{p["id"]}')
            elif meth=='Shehab-sparse-adapted':
                ids,pk=m.selection(x,c,dd,k,p['n_selected']);y=x.copy();yy,side,_=m.sh.embed(pk,x.ravel()[ids],m.SH,k,-p['bound_C'],p['bound_C'],profile);y.ravel()[ids]=yy
            elif meth=='PKF-adapted':
                nn=x.shape[1]//2*2;y=x.copy();y[:,:nn],_=n.pkf.pkf_embed(x[:,:nn],k,p['amplitude'],p['width'])
            n.save_candidate(p,yr,y,side,aux,dict(branch='native_extension',registry=str(reg.relative_to(n.ROOT)),registry_sha256=b.sha(reg)))
        print('native extension saved',yr,flush=True)
    n.refresh_manifest()

if __name__=='__main__':run()
