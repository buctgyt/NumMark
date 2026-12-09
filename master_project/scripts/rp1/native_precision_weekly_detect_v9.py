"""Recheck changed native weekly hosts; reuse identical-host evidence explicitly."""
import native_precision_weekly_v9 as w
import native_precision_v9 as n
import calibrate_detection_v3 as cal
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import netCDF4
b=w.b;OUT=w.OUT

def init():
    global PS,DS,YS,KEY,ROOTKEY,C,FEAT,QMAP
    PS={p['point_id']:p for p in w.a.catalog()};DS={a:w.a.c.prior.old.load_data(a,a+52) for a in range(1253,1617,52)}
    ROOTKEY=n.w.read_hex_root(n.ROOT/'keys/watermark_v1.key');KEY=n.w.manifest_key(ROOTKEY,'embed_001');YS={}
    FEAT={};QMAP={}
    d=DS[1253];C=np.column_stack([d['lat'][d['idx']//360],d['lon'][d['idx']%360]])

def load(pid):
    if pid not in YS:
        with netCDF4.Dataset(OUT/'candidates'/f'{pid}.nc') as nc:
            nc['sst'].set_auto_maskandscale(False);YS[pid]=np.asarray(nc['sst'][:]).astype(float)*.01
    return YS[pid]

def detect(pid,y,start,key,stage='positive',label='unspecified'):
    p=PS[pid];par=p['parameters'];m=p['method'];x=DS[start]['x']
    if m=='QIM':
        if QMAP.get('key')!=key:
            bits,aux=n.w.ScalarMethod('QIM').prepare(y.size,key)._maps;QMAP.update(key=key,bits=bits,aux=aux,counts=np.bincount(bits,minlength=240))
        scores=np.bincount(QMAP['bits'],weights=n.w.lattice_scores(y.ravel(),par['strength'],2*par['strength']*QMAP['aux']),minlength=240)/QMAP['counts']
        dec=n.result(scores);ev=n.evaluate(dec,cal.b.PAYLOAD)
        return dict(score=float(1-ev['coded_BER']),native=bool(dec['crc_pass'] and ev['payload_recovered']))
    if m=='TabularMark':return dict(score=n.w.tm.detect(x,y,par['p_C'],par['n_w'],key,f'TabularMark:host:{start}:{start+52}',par['k'])['z'],native=True)
    if m=='WGTD-float-adapted':return dict(score=float(n.w.wgtd_membership(y.ravel(),key,par['m']).mean()),native=True)
    if m=='B2Mark-numeric-presence-adapted':return dict(n.pkf.b2_score(y,C,key,**par),native=True)
    if m=='PKF-adapted':return dict(n.pkf.pkf_score(y,key,par['width']),native=True)
    if m=='ST-Mark':
        d=DS[start];grid=np.full((52,64800),np.nan);grid[:,d['idx']]=y.T
        cachekey=(pid,start,label)
        if label=='unspecified' or cachekey not in FEAT:FEAT[cachekey]=cal.st_features(grid.reshape(52,180,360)[:,::-1],d['lat'][::-1],d['lon'])
        feat=FEAT[cachekey]
        source=n.ROOT/p['sources'][(start-1253)//52]['file'];side=b.read(source.parent/'side_information.json')
        pa,pb=side['Pa'],side['Pb']
        if stage!='positive':
            rng=np.random.default_rng(int.from_bytes(key[:8],'big'));ids=rng.choice(d['idx'],2,replace=False)
            pa=[float(d['lon'][ids[0]%360]),float(d['lat'][ids[0]//360])];pb=[float(d['lon'][ids[1]%360]),float(d['lat'][ids[1]//360])]
        bits=cal.st_decode(feat,pa,pb,par['delta']);claim=np.unpackbits(np.frombuffer((cal.b.st.SRC/'watermark2.bin').read_bytes(),np.uint8))
        return dict(score=float(np.mean(bits==claim)),native=bool(np.array_equal(bits,claim)))
    raise ValueError(m)

def positive():
    init();out=[]
    for r in b.rows(OUT/'packing_summary.csv'):
        pid=r['point'];rec=OUT/'detection'/f'{pid}_positive.json'
        if rec.exists():out.append(b.read(rec));continue
        if r['candidate_equal_to_historical']=='True':
            rr=dict(point=pid,status='IDENTICAL_VALUES_HISTORICAL_DETECTION_REUSABLE',positive_hosts=7 if r['historical_detection_reusable_by_exact_values']=='True' else 0,new_detection=False)
        elif float(r['input_RMS_C'])==0:rr=dict(point=pid,status='NO_WATERMARK_REMAINS',positive_hosts=0,new_detection=False)
        else:
            # Check changed nonzero hosts even if the perturbation constraint fails.
            if PS[pid]['method'] not in ['QIM','TabularMark','WGTD-float-adapted','B2Mark-numeric-presence-adapted','PKF-adapted','ST-Mark']:
                rr=dict(point=pid,status='CONSTRAINT_FAILED_NO_PROMOTION',positive_hosts=0,new_detection=False)
            else:
                rows=[];y=load(pid);floor={'TabularMark':4,'WGTD-float-adapted':.95,'B2Mark-numeric-presence-adapted':.95}.get(PS[pid]['method'],0)
                for start in DS:
                    for label,a in [('Original',DS[start]['x']),('marked',np.ascontiguousarray(y[start-1253:start-1253+52].T))]:rows.append(dict(host=start,label=label,**detect(pid,a,start,KEY)))
                t=max(floor,float(np.nextafter(max(r['score'] for r in rows if r['label']=='Original'),np.inf)))
                rr=dict(point=pid,status='NEW_NATIVE_POSITIVE_CHECK',positive_hosts=sum(r['native'] and r['score']>=t for r in rows if r['label']=='marked'),threshold=t,rows=rows,new_detection=True)
        b.dump(rec,rr);out.append(rr);print(pid,rr['status'],rr['positive_hosts'],flush=True)
    b.dump(OUT/'detection/positive_summary.json',out)

if __name__=='__main__':positive()
