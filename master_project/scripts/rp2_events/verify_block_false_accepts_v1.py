"""Directly re-decode held-out accepted wrong-key queries; no expected-message gate."""
import hashlib
import hmac
import numpy as np
import block_controls_v1 as v


def run():
    n,b,r,c,out=v.n,v.b,v.r,v.c,v.OUT
    if (out/'false_accept_verification.json').exists():raise RuntimeError('Already checked')
    cfg=b.read(v.REG);n.setup();rows=b.read(out/'false_accepts.json');floors=b.read(out/'thresholds.json')['thresholds']
    hosts={(int(z['year']),z['case'],z['method']):z for z in b.rows(out/'hosts.csv')};cache={}
    for z in rows:
        year=z['year'];key_id=(z['family'],year)
        if key_id not in cache:
            root=hmac.new(n.ROOTKEY,cfg['null_domain'].format(stage='validation',index=z['family']).encode(),hashlib.sha256).digest()
            key=n.m.yearkey(root,year);pk,block,specs,mem=v.layout(year);g,aux=c.coordinate_maps(pk,key)
            cache[key_id]=(key,pk,block,specs,g,aux)
        key,pk,block,specs,g,aux=cache[key_id]
        sp=next(q for q in specs if q['id']==z['query']);ids=sp['_indices']
        source=hosts[(year,z['case'],z['method'])];path=r.ROOT/source['host_path']
        x=n.read_packed(path).T.ravel() if z['host']=='marked' else n.PACK[n.YEARS==year].T.ravel()
        method=next(q for q in cfg['methods'] if q['id']==z['method'])
        meta=b.read(path.parent/'decoder_aux.json') if method['kind']=='HGW' else None
        scores=[];counts=[]
        for bid in np.unique(block[ids]):
            selected=ids[block[ids]==bid];xx=x[selected];gg=g[selected]
            # Existing independent single-block decoder, not batch aggregation.
            sc,ct=v.s.c.subset_scores(xx,gg,method['kind'],aux=aux[selected],
                qim_step=method.get('step'),scale=n.Q,lattice=n.w.lattice_scores,
                meta=meta[str(bid)] if meta else None)
            sc[ct==0]=0;scores.append(sc);counts.append(ct)
        observed=np.array(counts)>0;number=observed.sum(axis=0)
        final=np.divide(np.array(scores).sum(axis=0),number,out=np.zeros(240),where=number>0)
        dec=r.result(final);bits=final.reshape(80,3)>0
        agreement=float(((bits==bits[:,:1]).all(axis=1)&(final.reshape(80,3)!=0).all(axis=1)).mean())
        assert dec['crc_pass'] and np.all(number>0) and agreement>=floors[z['method']]
        assert dec['payload_hex']==z['payload_hex'] and abs(agreement-z['agreement'])<1e-12
    b.dump(out/'false_accept_verification.json',dict(status='PASS',directly_verified_accepted_wrong_key_queries=len(rows),
        source_sha256=b.sha(out/'false_accepts.json'),verifier_sha256=b.sha(r.Path(__file__))))
    print('Direct false accepts checked:',len(rows),flush=True)


if __name__=='__main__':run()
