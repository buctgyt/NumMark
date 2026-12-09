"""Explicit time-series and constraint-aware adaptations for extension2.

Medical CP is supervised at development fit and uses Original-equivalent side
information. Ontology scalar states are engineering relations, not use limits.
"""
import hashlib
import numpy as np
from .common import Incompatible,quality,legacy
from .. import literature_v11 as wave
from .. import literature_v12 as constrained

NAMES=('RCV','Dataset-DWT','Ontology-guided','Medical-CP')
CAPABILITIES={
 'RCV':dict(literature_id='N12',function='message',original_access=False,comparison_group='sequence-keyed',
     identity='RCV-real-contiguous-regression-compensation-ticks-v1'),
 'Dataset-DWT':dict(literature_id='S04',function='message',original_access=False,comparison_group='sequence-keyed',
     identity='DatasetDWT-aligned-real-Haar-contiguous-ticks-v1'),
 'Ontology-guided':dict(literature_id='N14',function='message',original_access=False,comparison_group='relation-informed',
     identity='Ontology-circular-QIM-declared-state-intervals-v1'),
 'Medical-CP':dict(literature_id='S06',function='message',original_access=False,comparison_group='label-informed-original-equivalent',
     identity='MedicalCP-development-IG-PSO-tabular-proportional-v1'),
}


def derived_key(key,label):
    return hashlib.sha256(key+label.encode()).digest()


def contiguous_windows(rows,times,length):
    rows=np.asarray(rows,int);rows=rows[np.argsort(times[rows],kind='stable')]
    if not len(rows):return np.empty((0,length),int)
    if len(np.unique(times[rows]))!=len(rows):raise ValueError('Duplicate same-entity timestamps')
    breaks=np.r_[0,np.flatnonzero(np.diff(times[rows])!=1)+1,len(rows)]
    chunks=[rows[a:a+(b-a)//length*length].reshape(-1,length) for a,b in zip(breaks[:-1],breaks[1:]) if b-a>=length]
    return np.concatenate(chunks) if chunks else np.empty((0,length),int)


def sequence_blocks(selected,name,length):
    n,p=selected.values.shape;grid=np.arange(n*p).reshape(n,p)
    if selected.config['domain']=='sst':
        dates=selected.metadata['dates'].astype('datetime64[D]').astype(int)
        windows=contiguous_windows(np.arange(p),dates,length)
        if not len(windows):raise Incompatible('No complete contiguous daily windows')
        if name=='Dataset-DWT':
            return [('SST/all-real-series',grid[:,windows].reshape(-1,length))]
        lat=selected.metadata['latitude'];lon=selected.metadata['longitude'];used=set();result=[]
        for a in np.lexsort((lon,lat)):
            if int(a) in used:continue
            candidates=np.flatnonzero((lat==lat[a])&np.isclose(lon,lon[a]+.25,rtol=0,atol=1e-6))
            if not len(candidates) or int(candidates[0]) in used:continue
            b=int(candidates[0]);used.update([int(a),b])
            result.append(('SST/'+str(selected.metadata['row_ids'][b]),np.stack([grid[a,windows],grid[b,windows]],axis=1)))
        if not result:raise Incompatible('RCV requires real adjacent SST cells within the selected split')
        return result
    if 'time_hours' not in selected.metadata:
        raise Incompatible('Real ordered raw sequence required; unordered/materialized lag tables are not temporal series')
    result=[];times=selected.metadata['time_hours'];entities=selected.metadata['entity']
    for entity in np.unique(entities):
        windows=contiguous_windows(np.flatnonzero(entities==entity),times,length)
        if not len(windows):continue
        if name=='Dataset-DWT':
            for j,col in enumerate(selected.metadata['column_ids']):
                result.append((str(entity)+'/'+str(col),grid[windows,j]))
        else:
            # Regression allows different units; only the target field is edited.
            result.append((str(entity)+'/reference1-target0',np.stack([grid[windows,1],grid[windows,0]],axis=1)))
    if not result:raise Incompatible('No complete same-entity contiguous windows in this split')
    return result


def state_intervals(q,bounds,budget,cuts=None):
    """Conjunction of budget, field domain and Original scalar-state relations."""
    lo=np.maximum(q-budget,np.asarray(bounds)[:,0]);hi=np.minimum(q+budget,np.asarray(bounds)[:,1])
    # Disjoint negative / exact-zero / positive concepts; a union before the
    # observed concept is selected. This constraint is more than min/max clipping.
    lo=np.where(q>0,np.maximum(lo,1),lo);hi=np.where(q<0,np.minimum(hi,-1),hi)
    lo=np.where(q==0,0,lo);hi=np.where(q==0,0,hi)
    if cuts is not None:
        for j in range(cuts.shape[-1]):
            threshold=cuts[...,j];high=q>=threshold
            lo=np.where(high,np.maximum(lo,threshold),lo);hi=np.where(high,hi,np.minimum(hi,threshold-1))
    assert np.all(lo<=q) and np.all(q<=hi)
    return lo.astype(np.int64),hi.astype(np.int64)


def medical_fit(x,labels,p):
    """Development-only16-bin IG + weakest attributes + fixed16x24 PSO."""
    x=np.asarray(x,float);labels=np.asarray(labels,int)
    if set(np.unique(labels))!={0,1}:raise Incompatible('Medical CP requires binary development labels')
    edges=[np.unique(np.quantile(x[:,j],np.arange(1,16)/16)) for j in range(x.shape[1])]
    cp=constrained.classification_potential(x,labels,edges)
    features=np.argsort(cp,kind='stable')[:max(1,x.shape[1]//3)]
    offset=np.maximum(0.,-x.min(0))+1
    gen=np.random.default_rng(1791);ix=np.sort(gen.choice(len(x),min(1024,len(x)),replace=False))
    sample=x[ix];target=labels[ix];reference=constrained.classification_potential(sample,target,edges)
    signs=gen.choice([-1,1],(len(sample),1));bound=np.minimum(1/(1+cp[features]),
        p['budget_ticks']/np.max(abs(sample[:,features]+offset[features]),axis=0))
    def score(beta):
        y=sample.copy();eta=(sample[:,features]+offset[features])*beta
        y[:,features]=np.rint(sample[:,features]+signs*eta)
        error=float(abs(constrained.classification_potential(y,target,edges)-reference).max())
        mean=float(abs(y.mean(0)-sample.mean(0)).max());std=float(abs(y.std(0)-sample.std(0)).max())
        excess=max(0,error-.5)+100*max(0,mean-.02)+100*max(0,std-.02)
        value=float(np.mean(beta/bound))-1000*excess
        return value,dict(CP_max_difference_pp=error,mean_max_difference_ticks=mean,std_max_difference_ticks=std,
            objective=value,fit_constraints_met=excess==0)
    positions=gen.uniform(0,1,(16,len(features)))*bound;positions[0]=0
    velocities=np.zeros_like(positions);personal=positions.copy();scores=np.array([score(v)[0] for v in personal])
    best=personal[np.argmax(scores)].copy();history=[]
    for iteration in range(24):
        velocities+=1.2*gen.random(positions.shape)*(personal-positions)+1.2*gen.random(positions.shape)*(best-positions)
        velocities=np.clip(velocities,-bound/4,bound/4);positions=np.clip(positions+velocities,0,bound)
        current=np.array([score(v)[0] for v in positions]);improved=current>scores
        personal[improved]=positions[improved];scores[improved]=current[improved];best=personal[np.argmax(scores)].copy()
        history.append(dict(iteration=iteration+1,**score(best)[1]))
    beta=np.zeros(x.shape[1]);beta[features]=best
    return dict(CP_percent=cp.tolist(),edges=[e.tolist() for e in edges],selected_features=features.tolist(),
        beta=beta.tolist(),offset=offset.tolist(),PSO_particles=16,PSO_iterations=24,sample_indices=ix.tolist(),
        development_rows=len(x),fit_constraints=score(best)[1],history=history,
        constraint_role='engineering fit controls, not domain utility tolerances',labels_available_at_embedding=False)


class Method:
    def __init__(self,name,p,selected,payload_bytes,fit=None):
        if name not in NAMES or payload_bytes!=8:raise Incompatible('Extension2 uses registered methods and64 information bits')
        self.name,self.p,self.capability=name,p,CAPABILITIES[name];self.information_bits=64
        self.q=float(p['quantum']);self.b=int(p['budget_ticks']);self.shape=selected.values.shape
        self.bounds=np.asarray(p['bounds_ticks'],np.int64);self.context=selected.config['id']+'/extension2'
        self.columns=selected.metadata['column_ids'];self.fit=fit
        self.cuts=selected.metadata.get('relation_cuts');self.blocks=[]
        self._packed(selected.values)
        if name in ('RCV','Dataset-DWT'):self.blocks=sequence_blocks(selected,name,p['window_length'])
        if name=='Medical-CP' and (selected.config['id']!='D01' or fit is None):
            raise Incompatible('Medical CP currently requires D01 binary classification and a development-only IG/PSO fit')
        self.sst=selected.config['domain']=='sst'

    def _packed(self,x):
        q=np.asarray(x)/self.q
        if not np.isfinite(q).all() or not np.allclose(q,np.rint(q),rtol=0,atol=1e-6) or np.max(abs(q))>=2**50:
            raise Incompatible('Declared exact scalar integer representation required')
        return np.rint(q).astype(np.int64)

    def _groups(self,key,label,size):
        return wave.rng(derived_key(key,self.context+'/'+label),'Ontology/message-groups').integers(0,64,size)

    def embed(self,x,key,payload):
        q=self._packed(x);out=q.astype(float).copy();bits=np.unpackbits(np.frombuffer(payload,np.uint8));diag=[]
        if self.name in ('RCV','Dataset-DWT'):
            side={}
            for label,indices in self.blocks:
                k=derived_key(key,self.context+'/'+label);v=q.ravel()[indices].astype(float)
                if self.name=='Dataset-DWT':
                    z,_,_,dd=wave.dwt_embed(v,k,bits,self.p)
                    out.ravel()[indices]=z
                else:
                    ad=legacy('expanded_methods_v4');mapping=wave.rng(k,'RCV/message-map').integers(0,64,len(v))
                    success=0;errors=[]
                    for i,(reference,target) in enumerate(v):
                        z,dd=ad.rcv_generate_group(target,reference,k,self.context+'/'+label+'/'+str(i),int(bits[mapping[i]]))
                        out.ravel()[indices[i,1]]=z;success+=dd['success']
                        cov=lambda a:float(np.mean((a-a.mean())*(reference-reference.mean())))
                        errors.append([abs(z.mean()-target.mean()),abs(z.var()-target.var()),abs(cov(z)-cov(target))])
                    dd=dict(groups=len(v),successful_groups=success,unembedded_groups=len(v)-success,
                        proposal_max_mean_variance_covariance_errors=np.max(errors,axis=0).tolist(),
                        preservation_scope='before common precision/budget projection only')
                diag.append(dict(block=label,**dd))
            return out*self.q,side,dict(blocks=diag,real_contiguous_nonoverlapping_windows=True)
        if self.name=='Ontology-guided':
            lo,hi=state_intervals(q,self.bounds,self.b,self.cuts);side={'blocks':[]}
            indices=[('SST',np.arange(q.size).reshape(q.shape))] if self.sst else [
                (str(col),np.arange(q.size).reshape(q.shape)[:,j:j+1]) for j,col in enumerate(self.columns)]
            for label,ix in indices:
                v=q.ravel()[ix];lower=lo.ravel()[ix];upper=hi.ravel()[ix]
                length=max(101,int(v.max()-v.min())+2*self.b+1)
                if self.sst:length=5001
                p=dict(circle_ticks=length,rotation_ticks=self.b,max_iterations=64)
                groups=self._groups(key,label,v.size)
                z,ss,dd=constrained.ontology_embed(v,groups,bits,lower,upper,p)
                out.ravel()[ix]=z;side['blocks'].append(dict(label=label,**ss));diag.append(dict(block=label,**dd))
            return out*self.q,side,dict(blocks=diag,relations='negative/zero/positive; OISST adds exact p90 and HotSpot point states',
                states_available_at_embedding=True,domain_utility_guarantee=False,
                relation_violations=int(np.count_nonzero((out<lo)|(out>hi))))
        fit=self.fit;features=np.asarray(fit['selected_features'],int)
        beta=np.asarray(fit['beta'])[features];offset=np.asarray(fit['offset'])[features]
        rows=np.repeat(np.arange(len(q)),len(features));cols=np.tile(features,len(q))
        bs=np.tile(beta,len(q));off=np.tile(offset,len(q));original=q[rows,cols].astype(float)
        eta=bs*(original+off)
        plus=np.rint(original+eta);minus=np.rint(original-eta)
        valid=(bs>0)&(original+off>0)&(plus!=original)&(minus!=original)
        valid&=(minus>=self.bounds[cols,0])&(plus<=self.bounds[cols,1])
        bids=wave.rng(key,self.context+'/MedicalCP/map').integers(0,64,len(q))
        masks=wave.rng(key,self.context+'/MedicalCP/whitening').integers(0,2,len(q))
        wanted=(bits[bids]^masks)[rows];z=np.rint(original+(1-2*wanted.astype(int))*eta)
        out[rows[valid],cols[valid]]=z[valid]
        side=dict(rows=rows[valid].tolist(),columns=cols[valid].tolist(),beta=bs[valid].tolist(),
            eta=eta[valid].tolist(),offset=off[valid].tolist(),gamma=.9,original_equivalent=True)
        return out*self.q,side,dict(eligible_values=int(valid.sum()),selected_features=features.tolist(),
            original_equivalent_values=int(valid.sum()),eligibility_payload_independent=True,
            fit_access='development numeric fields and binary labels only; no calibration/validation labels',
            source_mechanism='IG/weakest feature selection/PSO/beta proportional change; tabular-row mapping replaces30-step SST frames')

    def detect(self,x,key,side,original=None):
        if original is not None:raise ValueError('Original array is not accepted; Medical side is explicitly Original-equivalent')
        q=self._packed(x);votes=np.zeros((64,2),int)
        if self.name in ('RCV','Dataset-DWT'):
            for label,indices in self.blocks:
                k=derived_key(key,self.context+'/'+label);v=q.ravel()[indices].astype(float)
                if self.name=='Dataset-DWT':votes+=np.asarray(wave.dwt_decode(v,k,self.p)['votes'])
                else:
                    ad=legacy('expanded_methods_v4');mapping=wave.rng(k,'RCV/message-map').integers(0,64,len(v))
                    decoded=np.array([ad.group_bit(target,k) for _,target in v]);np.add.at(votes,(mapping,decoded),1)
        elif self.name=='Ontology-guided':
            for j,ss in enumerate(side['blocks']):
                v=q if self.sst else q[:,j:j+1]
                decoded=constrained.ontology_decode(v,self._groups(key,ss['label'],v.size),ss,64)['bits']
                for bit in (0,1):votes[:,bit]+=np.asarray(decoded)==bit
        else:
            rows=np.asarray(side['rows'],int);cols=np.asarray(side['columns'],int)
            beta=np.asarray(side['beta']);eta=np.asarray(side['eta']);offset=np.asarray(side['offset'])
            bids=wave.rng(key,self.context+'/MedicalCP/map').integers(0,64,len(q))
            masks=wave.rng(key,self.context+'/MedicalCP/whitening').integers(0,2,len(q))
            diff=beta*(q[rows,cols]+offset)-eta
            decoded=np.where(diff<=0,1,np.where(diff<=beta/side['gamma'],0,-1));valid=decoded>=0
            np.add.at(votes,(bids[rows[valid]],decoded[valid]^masks[rows[valid]]),1)
        return dict(bits=wave.votes_to_bits(votes),votes=votes.tolist(),valid=True)

    def restore(self,x,key,side):
        if self.name!='Medical-CP':return None
        q=self._packed(x);rows=np.asarray(side['rows'],int);cols=np.asarray(side['columns'],int)
        q[rows,cols]=np.rint(np.asarray(side['eta'])/np.asarray(side['beta'])-np.asarray(side['offset'])).astype(np.int64)
        return q*self.q

    def audit_saved(self,original,saved):
        a=self._packed(original);b=self._packed(saved)
        if self.name=='Ontology-guided':
            lo,hi=state_intervals(a,self.bounds,self.b,self.cuts)
            return dict(relation_violations=int(np.count_nonzero((b<lo)|(b>hi))),
                scalar_sign_state_changes=int(np.count_nonzero(np.sign(a)!=np.sign(b))),
                science_point_state_changes=[] if self.cuts is None else [int(np.count_nonzero((a>=self.cuts[...,j])!=(b>=self.cuts[...,j]))) for j in range(self.cuts.shape[-1])])
        if self.name=='RCV':
            errors=[]
            for _,ix in self.blocks:
                for pair in ix:
                    ref=a.ravel()[pair[0]];before=a.ravel()[pair[1]];after=b.ravel()[pair[1]]
                    cov=lambda v:np.mean((v-v.mean())*(ref-ref.mean()))
                    errors.append([abs(before.mean()-after.mean()),abs(before.var()-after.var()),abs(cov(before)-cov(after))])
            return dict(saved_max_mean_variance_covariance_errors_ticks=np.max(errors,axis=0).tolist(),
                reference_values_preserved=all(np.array_equal(a.ravel()[ix[:,0]],b.ravel()[ix[:,0]]) for _,ix in self.blocks))
        return {}
