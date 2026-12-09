"""Native-versus-optimized equivalence checks on archived 2013 candidates."""
import contextlib,io
import numpy as np
import daily_remaining_v2 as m

def run():
    cfg,ex,dates,packed,x,c=m.load();sel=dates.astype('datetime64[Y]').astype(int)+1970==2013;dd=dates[sel];xx=x[sel].T;k=m.yearkey(m.key_for('positive'),2013);checks=[]
    pp=m.st_features(xx,c);mod=m.st.module('watermark_embedding_sst',.25)
    for p in [q for q in m.points() if q['method']=='ST-Mark']:
        rec=m.read(m.OUT/'candidates'/p['id']/'2013.json');path=m.ROOT/rec['path'];side=rec['side']
        with m.old.netCDF4.Dataset(path) as nc:y=np.asarray(nc['sst'][:]).T
        truth=np.asarray(mod.load_watermark(str(m.st.SRC/'watermark2.bin')),int) if p['payload_bits']==216 else m.SH
        for ri in range(4):
            ids=np.flatnonzero(c['region_id']==ri);lat=np.unique(c['lat'][ids]);lon=np.unique(c['lon'][ids]);ii=np.searchsorted(lat,c['lat'][ids]);jj=np.searchsorted(lon,c['lon'][ids]);a=np.full((len(dd),len(lat),len(lon)),np.nan);a[:,ii,jj]=xx[ids].T
            lookup={int(z):(int(i),int(j)) for i,j,z in zip(ii,jj,ids)};pts=[dict(coords=q['coords'],indices=lookup[q['row']]) for q in pp if q['row'] in lookup]
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                native=mod.qim_embed(a,lon,lat,None,pts,side['Pa'],side['Pb'],truth,p['delta'],log_csv='/tmp/rp1_st_native_equivalence.csv')
            np.testing.assert_array_equal(native[:,ii,jj].T.astype(float),y[ids])
        checks.append(dict(point=p['id'],native_embedding_exact=True))
    for p in [q for q in m.points() if q['method'] in ['HGW-OISST-adapted','RCV-adapted']]:
        rec=m.read(m.OUT/'candidates'/p['id']/'2013.json')
        with m.old.netCDF4.Dataset(m.ROOT/rec['path']) as nc:a=np.asarray(nc['sst'][:]).T
        for kk in [k,m.yearkey(m.key_for('validation',0),2013)]:
            if p['method']=='HGW-OISST-adapted':
                pk=m.pk_for(c,dd);v=np.rint(a/ex['scale_factor']).astype(np.int64).ravel();native=m.hgw.extract(v,pk,rec['side'],kk)['bits'];groups=m.hgw.group_ids(pk,kk,128)%p['payload_bits'];bits=[None]*p['payload_bits']
                for gs,par in rec['side']['params'].items():
                    g=int(gs);h=abs(v[groups==g]-rec['side']['predictor']);step=1 if par['direction']=='right' else -1;n0,n1=int(np.sum(h==par['peak'])),int(np.sum(h==par['peak']+step));bits[g]=None if n0==n1 else int(n1>n0)
                assert native==bits
            else:
                native,votes=m.rcv_decode(a,c,dd,kk,p);g=p['group_days'];nn=len(dd)//g;sums=np.floor(a[:,:nn*g]).reshape(len(a),nn,g).sum(axis=2).astype(int);vv=np.zeros((64,2),int)
                for _,z in m.pairs(c,kk,p['n_pairs']):
                    for j,v in enumerate(sums[z]):
                        bid=m.rcv.bit_id(kk,int(c['indices'][z]),dd[j*g:(j+1)*g].astype(int),64);vv[bid,m.rcv.digest(kk,f'RCV/verify/{int(v)}')[0]&1]+=1
                np.testing.assert_array_equal(votes,vv)
        checks.append(dict(point=p['id'],native_detector_positive_and_wrong_key_exact=True))
    m.dump(m.OUT/'adapter_equivalence.json',dict(status='PASS',checks=checks,script_sha256=m.sha(__file__)))
    print('PASS',len(checks),flush=True)
if __name__=='__main__':run()
