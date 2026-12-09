"""Four explicit numerical adaptations; no historical source is modified.

Pair-based methods use real observations of the same field. Raw sequences
add same-entity/exact-hour constraints; SST uses genuine time neighbours.
"""
import threading
import numpy as np
from .common import Incompatible, legacy

NAMES=('Farfoura-PEE','GAHSW','SCPW','PKF')
CAPABILITIES={
 'Farfoura-PEE':dict(literature_id='N07',function='message',original_access=False,
     identity='Farfoura-fractional-PEE-both-bit-feasible-ticks-v1'),
 'GAHSW':dict(literature_id='N08',function='message',original_access=False,
     identity='GAHSW-same-field-pairs-sparse-histogram-v1'),
 'SCPW':dict(literature_id='N13',function='message',original_access=False,
     identity='SCPW-same-field-record-pairs-correlated-proposal-v1'),
 'PKF':dict(literature_id='N17',function='presence',original_access=False,
     identity='PKF-same-field-pairs-native-PSD-aggregate-v1'),
}
_EMBED_LOCK=threading.RLock()


def sparse_histogram(q,col,skip,h,length,predictor,claim):
    """Exact dense argmax result including smallest-bin ties and empty groups."""
    ad=legacy('three_adapted_methods_v4')
    rows=np.arange(len(q));e=q[rows,col]-np.asarray(predictor)[col];v=abs(e)
    groups=ad.mod_hash(h,length);span=int(v.max())+1
    packed=groups[~skip].astype(np.int64)*span+v[~skip]
    bins,counts=np.unique(packed,return_counts=True)
    peak=np.zeros(length,np.int64)
    for g in range(length):
        m=(bins//span)==g
        if m.any():
            ix=np.flatnonzero(m)
            peak[g]=bins[ix[np.argmax(counts[m])]]%span
    local=peak[groups];carrier=(~skip)&(v==local);tail=(~skip)&(v>local)
    move=tail|(carrier&(np.asarray(claim)[groups]==1))
    return groups,peak,carrier,move,np.where(e>=0,1,-1)


def real_pairs(rows,times=None):
    rows=np.asarray(rows,int)
    if times is None:
        return rows[:len(rows)//2*2].reshape(-1,2)
    rows=rows[np.argsort(times[rows],kind='stable')]
    result=[];i=0
    while i+1<len(rows):
        if times[rows[i+1]]-times[rows[i]]==1:
            result.append(rows[i:i+2]);i+=2
        else:i+=1
    return np.asarray(result,int).reshape(-1,2)


def layout_blocks(selected,name):
    n,p=selected.values.shape;grid=np.arange(n*p).reshape(n,p)
    if selected.config.get('domain')=='sst':
        ids=grid[:,:p//2*2]
        if ids.size==0:raise Incompatible('Pair methods require two real time attributes')
        return [('SST-real-time-pairs',ids)]
    entities=selected.metadata.get('entity',np.full(n,'table',dtype='<U5'))
    times=selected.metadata.get('time_hours')
    result=[]
    for entity in np.unique(entities):
        pairs=real_pairs(np.flatnonzero(entities==entity),times)
        if not len(pairs):continue
        ids=grid[pairs.ravel()].T
        if name=='SCPW':
            result.append((str(entity),ids))
        else:
            result.extend((str(entity)+'/'+str(selected.metadata['column_ids'][j]),row[None,:])
                          for j,row in enumerate(ids))
    if not result:raise Incompatible('No real same-field observation pairs')
    return result


def votes_result(votes):
    return dict(bits=np.where(votes[:,0]==votes[:,1],-1,(votes[:,1]>votes[:,0]).astype(int)).tolist(),
                valid=True,erasures=int(np.count_nonzero(votes[:,0]==votes[:,1])))


class Method:
    def __init__(self,name,p,selected,payload_bytes):
        if name not in NAMES:raise Incompatible('Method not in this four-method batch')
        if payload_bytes!=8:raise Incompatible('Main message configuration requires64 information bits')
        self.name,self.p,self.capability=name,p,CAPABILITIES[name]
        self.information_bits=0 if name=='PKF' else 64
        self.q=float(p['quantum']);self.b=int(p['budget_ticks'])
        self.context=selected.config['id']+'/coverage3'
        self.shape=selected.values.shape
        self.bounds=np.asarray(p['bounds_ticks'],np.int64)
        self._packed(selected.values)
        self.blocks=[] if name=='Farfoura-PEE' else layout_blocks(selected,name)

    def _packed(self,x):
        z=np.asarray(x)/self.q
        if not np.isfinite(z).all() or np.max(abs(z))>=2**50 or not np.allclose(z,np.rint(z),rtol=0,atol=1e-6):
            raise Incompatible('Declared scalar integer representation required')
        return np.rint(z).astype(np.int64)

    def embed(self,x,key,payload):
        ad=legacy('three_adapted_methods_v4');q=self._packed(x)
        bits=np.unpackbits(np.frombuffer(payload,np.uint8))
        if self.name=='Farfoura-PEE':
            flat=q.ravel();ids=np.arange(q.size,dtype=np.uint64)
            h=ad.hashes(ad.keyed(key,'Farfoura'),self.context,ids)
            pred=ad.mod_hash(h,100);frac=flat%100;expanded=2*frac-pred
            options=(flat//100)*100+expanded
            lo=self.bounds[ids.astype(int)%q.shape[1],0]
            hi=self.bounds[ids.astype(int)%q.shape[1],1]
            # Same carrier map for both possible bits. No payload-derived
            # success map or expected message is sent to the decoder.
            eligible=(frac>0)&(expanded>=1)&(expanded+1<=99)&(options>=lo)&(options+1<=hi)
            eligible&=(abs(options-flat)<=self.b)&(abs(options+1-flat)<=self.b)
            g=ad.mod_hash(h,64);out=flat.copy();out[eligible]=options[eligible]+bits[g[eligible]]
            side=dict(payload_bits=64,gamma=1,scale=1.,context=self.context,method='Farfoura-PEE-OISST-adapted',
                      eligible=np.flatnonzero(eligible).tolist())
            return out.reshape(q.shape)*self.q,side,dict(carriers=int(eligible.sum()),
                covered_bits=len(set(g[eligible].tolist())),eligibility_payload_independent=True,
                budget_applied_to_both_bits=True,integer_part_preserved=True)
        out=q.astype(float).copy();side=dict(blocks=[]);diagnostics=[]
        for label,indices in self.blocks:
            v=q.ravel()[indices].astype(float);context=self.context+'/'+label
            if self.name=='SCPW':
                with _EMBED_LOCK:
                    old=ad.PAYLOAD
                    try:
                        ad.PAYLOAD=bits
                        z,ss,aux,dd=ad.scpw_embed(v,key,dict(payload_bits=64,residual_fraction=self.p['residual_fraction'],
                            method='SCPW-OISST-adapted'),1.,context)
                    finally:ad.PAYLOAD=old
                ss['target_columns']='odd member of declared same-field real observation pair'
                for field in list(dd):
                    if field.endswith('_C2'):dd[field[:-3]+'_ticks2']=dd.pop(field)
                    elif field.endswith('_C'):dd[field[:-2]+'_ticks']=dd.pop(field)
                side['blocks'].append(ss)
            elif self.name=='GAHSW':
                pairs=v.astype(np.int64).reshape(-1,2)
                minimum=pairs.min(axis=0);maximum=pairs.max(axis=0);predictor=(minimum+maximum)//2
                ids=np.arange(len(pairs),dtype=np.uint64)
                sample=np.linspace(0,len(ids)-1,min(8192,len(ids))).astype(int)
                def fitness(salt):
                    h,col,skip=ad.ga_layout(pairs[sample],key,salt,context,ids[sample],minimum,maximum)
                    _,_,carrier,move,_=sparse_histogram(pairs[sample],col,skip,h,64,predictor,bits)
                    return .6*(len(sample)-carrier.sum())+.4*move.sum()
                salt,ga=ad.ga_search(fitness,key,context+'/GAHSW')
                h,col,skip=ad.ga_layout(pairs,key,salt,context,ids,minimum,maximum)
                _,peak,carrier,move,sign=sparse_histogram(pairs,col,skip,h,64,predictor,bits)
                changed=pairs.copy();rows=np.flatnonzero(move);changed[rows,col[rows]]+=sign[rows]
                z=changed.reshape(v.shape)
                side['blocks'].append(dict(salt=salt,payload_bits=64,predictor=predictor.tolist(),peak=peak.tolist(),
                    minimum=minimum.tolist(),maximum=maximum.tolist(),scale=1.,context=context,method='GAHSW-OISST-adapted',
                    column=col.tolist(),skip=skip.tolist()))
                dd=dict(ga=ga,peak_carriers=int(carrier.sum()),changed_values=len(rows),sparse_histogram_exact=True)
            else:
                z,dd=legacy('expanded_methods_v5').pkf_embed(v,key,self.p['amplitude_ticks'],self.p['width_ticks'])
            out.ravel()[indices]=z
            diagnostics.append(dict(block=label,shape=list(v.shape),**dd))
        return out*self.q,({} if self.name=='PKF' else side),dict(blocks=diagnostics,
            mapping='same-field real observation pairs; exact same-entity hour pairs where raw time exists',
            shape_preserved=True)

    def detect(self,x,key,side,original=None):
        if original is not None:raise ValueError('These four detectors do not read Original')
        ad=legacy('three_adapted_methods_v4');q=self._packed(x)
        if self.name=='Farfoura-PEE':
            ss={k:v for k,v in side.items() if k!='eligible'}
            r=ad.farfoura_detect(q.astype(float),key,ss,dict(eligible=np.asarray(side['eligible'],np.uint64)))
            return dict(r,valid=True)
        if self.name=='PKF':
            scores=[];bins=0
            for _,indices in self.blocks:
                r=legacy('expanded_methods_v5').pkf_score(q.ravel()[indices].astype(float),key,self.p['width_ticks'])
                if r['unique_bins']>=3:scores.append(r['score']);bins+=r['unique_bins']
            return dict(score=float(np.mean(scores)) if scores else 0.,valid=bool(scores),samples=bins,
                        score_scope='mean native PSD across eligible homogeneous field blocks')
        votes=np.zeros((64,2),int)
        for (_,indices),ss in zip(self.blocks,side['blocks']):
            v=q.ravel()[indices].astype(float)
            if self.name=='SCPW':
                n=v.shape[1]//2;values=v[:,1:2*n:2].ravel()
                g=ad.mod_hash(ad.hashes(ad.keyed(key,f'SCPW/group/{ss["salt"]}'),ss['context'],
                    np.arange(len(values),dtype=np.uint64)),64)
                decoded=ad.bits_of(values,1.)
                for bit in [0,1]:votes[:,bit]+=np.bincount(g[decoded==bit],minlength=64)
            else:
                pairs=v.astype(np.int64).reshape(-1,2);ids=np.arange(len(pairs),dtype=np.uint64)
                h=ad.hashes(ad.keyed(key,f'GAHSW/group/{ss["salt"]}'),ss['context'],ids,True)
                g=ad.mod_hash(h,64);col=np.asarray(ss['column'],int)
                err=pairs[np.arange(len(pairs)),col]-np.asarray(ss['predictor'])[col]
                peak=np.asarray(ss['peak'])[g];valid=~np.asarray(ss['skip'],bool)
                decoded=np.where(abs(err)==peak,0,np.where(abs(err)==peak+1,1,-1));valid&=decoded>=0
                for bit in [0,1]:votes[:,bit]+=np.bincount(g[valid&(decoded==bit)],minlength=64)
        return votes_result(votes)

    def restore(self,x,key,side):
        ad=legacy('three_adapted_methods_v4');q=self._packed(x)
        if self.name=='Farfoura-PEE':
            ss={k:v for k,v in side.items() if k!='eligible'}
            return ad.farfoura_restore(q.astype(float),key,ss,dict(eligible=np.asarray(side['eligible'],np.uint64)))*self.q
        if self.name!='GAHSW':return None
        out=q.astype(float).copy()
        for (_,indices),ss in zip(self.blocks,side['blocks']):
            aux=dict(column=np.asarray(ss['column'],np.uint8),skip=np.asarray(ss['skip'],np.uint8))
            out.ravel()[indices]=ad.gahsw_restore(q.ravel()[indices].astype(float),key,ss,aux)
        return out*self.q
