"""Versioned recovery configurations. Parameterized source mechanisms, not replacements.
Copied methods below keep their source calculations; message-map dimensions become N.
No expected message is passed to message extraction (SelfID claim check excepted).
"""
import numpy as np, hashlib
from functools import lru_cache
from watermark.benchmark.coverage4_methods import *
from watermark.benchmark.domain_methods_v5 import Spatial, HGW, bits
from watermark.benchmark.literature_adapters_v8 import SelfIdentifying, SensorStreams, digest, generator, recovery
from watermark.benchmark.image_payload_v4 import *
from watermark.benchmark import coverage4_methods as cp

def clone(cls,o,n):
    z=cls.__new__(cls);z.__dict__.update(o.__dict__);z.information_bits=n
    z.p=dict(getattr(o,'p',{}),information_bits=n,message_length_parameter=True)
    z.capability=getattr(o,'capability',dict(function='message',adaptation='original registered mechanism; explicit message length'))
    return z

class VariableCoverage(cp.Method):
    def _packed(self,x):
        return np.asarray(x,float)/self.q if self.name in ('RCV','Dataset-DWT') else super()._packed(x)
    def _groups(self,key,label,size):
        return wave.rng(derived_key(key,self.context+'/'+label),'Ontology/message-groups').integers(0,self.information_bits,size)

    def embed(self,x,key,payload):
        q=self._packed(x);out=q.astype(float).copy();bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:self.information_bits];diag=[]
        if self.name in ('RCV','Dataset-DWT'):
            side={}
            for label,indices in self.blocks:
                k=derived_key(key,self.context+'/'+label);v=q.ravel()[indices].astype(float)
                if self.name=='Dataset-DWT':
                    z,_,_,dd=wave.dwt_embed(v,k,bits,self.p)
                    out.ravel()[indices]=z
                else:
                    ad=legacy('expanded_methods_v4');mapping=wave.rng(k,'RCV/message-map').integers(0,self.information_bits,len(v))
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
        bids=wave.rng(key,self.context+'/MedicalCP/map').integers(0,self.information_bits,len(q))
        masks=wave.rng(key,self.context+'/MedicalCP/whitening').integers(0,2,len(q))
        wanted=(bits[bids]^masks)[rows];z=np.rint(original+(1-2*wanted.astype(int))*eta)
        out[rows[valid],cols[valid]]=z[valid]
        side=dict(rows=rows[valid].tolist(),columns=cols[valid].tolist(),beta=bs[valid].tolist(),
            eta=eta[valid].tolist(),offset=off[valid].tolist(),gamma=min(.9,1/(1+float(np.max(np.ceil(eta[valid]))))) if valid.any() else .9,original_equivalent=True)
        return out*self.q,side,dict(eligible_values=int(valid.sum()),selected_features=features.tolist(),
            original_equivalent_values=int(valid.sum()),eligibility_payload_independent=True,
            fit_access='development numeric fields and binary labels only; no calibration/validation labels',
            source_mechanism='IG/weakest feature selection/PSO/beta proportional change; tabular-row mapping replaces30-step SST frames')

    def detect(self,x,key,side,original=None):
        if original is not None:raise ValueError('Original array is not accepted; Medical side is explicitly Original-equivalent')
        q=self._packed(x);votes=np.zeros((self.information_bits,2),int)
        if self.name in ('RCV','Dataset-DWT'):
            for label,indices in self.blocks:
                k=derived_key(key,self.context+'/'+label);v=q.ravel()[indices].astype(float)
                if self.name=='Dataset-DWT':votes+=np.asarray(wave.dwt_decode(v,k,self.p)['votes'])
                else:
                    ad=legacy('expanded_methods_v4');mapping=wave.rng(k,'RCV/message-map').integers(0,self.information_bits,len(v))
                    decoded=np.array([ad.group_bit(target,k) for _,target in v]);np.add.at(votes,(mapping,decoded),1)
        elif self.name=='Ontology-guided':
            for j,ss in enumerate(side['blocks']):
                v=q if self.sst else q[:,j:j+1]
                decoded=constrained.ontology_decode(v,self._groups(key,ss['label'],v.size),ss,self.information_bits)['bits']
                for bit in (0,1):votes[:,bit]+=np.asarray(decoded)==bit
        else:
            rows=np.asarray(side['rows'],int);cols=np.asarray(side['columns'],int)
            beta=np.asarray(side['beta']);eta=np.asarray(side['eta']);offset=np.asarray(side['offset'])
            bids=wave.rng(key,self.context+'/MedicalCP/map').integers(0,self.information_bits,len(q))
            masks=wave.rng(key,self.context+'/MedicalCP/whitening').integers(0,2,len(q))
            diff=beta*(q[rows,cols]+offset)-eta
            decoded=np.where(diff<=0,1,np.where(diff<=beta/side['gamma'],0,-1));valid=decoded>=0
            np.add.at(votes,(bids[rows[valid]],decoded[valid]^masks[rows[valid]]),1)
        return dict(bits=wave.votes_to_bits(votes),votes=votes.tolist(),valid=True)


class VariableSpatial(Spatial):
    def groups(self,pa,pb,coords=None):
        a=np.round(np.asarray(pa),2);b=np.round(np.asarray(pb),2);v=np.round(self.coords if coords is None else coords,2)-a;w=b-a
        den=np.linalg.norm(w);norm=np.linalg.norm(v,axis=1);good=(norm>1e-12)&(den>1e-12);out=np.full(len(v),-1,int)
        for i in np.flatnonzero(good):
            angle=np.arccos(np.clip(v[i]@w/(norm[i]*den),-1,1));ratio=norm[i]/den
            out[i]=int(hashlib.md5(f'{angle:.6f},{ratio:.6f}'.encode()).hexdigest(),16)%self.information_bits
        return out

    def detect(self,x,key,side,original=None):
        if self.name=='ST-Mark':
            pa,pb=side['Pa'],side['Pb'];carrier=np.asarray(side['public_carrier_indices'],int);coords=np.asarray(side['public_carrier_coordinates'],float)
            if key.hex()!=side['public_reference_seed']:
                rr=wave.rng(key,'ST-Mark/alternative-public-reference');unique=np.unique(coords,axis=0);a,b=rr.choice(len(unique),2,replace=False);pa,pb=unique[a],unique[b]
            g=self.groups(pa,pb,coords);good=g>=0;rem=np.remainder(x.ravel()[carrier[good]],20);bit=((rem>=5)&(rem<=15)).astype(int);votes=np.zeros((self.information_bits,2),int);np.add.at(votes,(g[good],bit),1)
            return dict(bits=wave.votes_to_bits(votes),valid=True)
        from ..literature_v20 import zigzag,dem_carrier
        co=dctn((x-original).ravel()[self.maps],axes=(-2,-1),norm='ortho');iy=zigzag()[7:23];order,sign=dem_carrier(key,len(co),16);v=(co[:,iy[:,0],iy[:,1]]*sign).mean(0);bb=np.full(16,-1,int);bb[order]=np.where(abs(v)>1e-10,v>0,-1)
        return dict(bits=bb.tolist(),valid=True)


class VariableSelfID(SelfIdentifying):
    def embed(self, x, key, payload):
        b = bits(payload)
        if len(b) != self.information_bits:
            raise ValueError("SelfID requires 32 bits")
        q, (u, inverse) = self.components(x)
        low = np.array([(int.from_bytes(digest("piece", int(s))[:4], "big") % self.information_bits,
                         digest("pc", int(s), self.information_bits)[0] & 1,
                         digest("mc", int(s), payload.hex())[0] & 1) for s in u])
        suffix = (4*low[:, 1] + 2*low[:, 2] + b[low[:, 0]])[inverse].reshape(q.shape)
        y = ((q >> 3) << 3) + suffix - 2**46
        return y.astype(float), {"profile": "known-representation-3-low-bits", "metadata_bits": 3}, {
            "distinct_high_words": len(u), "piece_coverage": len(np.unique(low[:, 0]))}

    def detect(self, x, key, payload, side):
        q, (u, inverse) = self.components(x)
        idx = np.array([int.from_bytes(digest("piece", int(s))[:4], "big") % self.information_bits for s in u])
        pc = np.array([digest("pc", int(s), self.information_bits)[0] & 1 for s in u])[inverse].reshape(q.shape)
        mc = np.array([digest("mc", int(s), payload.hex())[0] & 1 for s in u])[inverse].reshape(q.shape)
        piece = idx[inverse].ravel()
        votes = np.bincount(piece, weights=(q.ravel() & 1)*2-1, minlength=self.information_bits)
        counts = np.bincount(piece, minlength=self.information_bits)
        out = np.where((counts == 0) | (votes == 0), -1, (votes > 0).astype(int))
        return recovery(out, bits(payload), score=np.mean(((q >> 1) & 1) == mc),
                        parameter_check=float(np.mean(((q >> 2) & 1) == pc)),
                        distinct_high_words=len(u), piece_coverage=int(np.sum(counts > 0)))


class VariableSensor(SensorStreams):
    def groups(self, x, key):
        for start, stop in self.segments:
            for col in range(x.shape[1]):
                q = np.rint(x[start:stop, col]).astype(np.int64)
                high = q // self.width
                ends = np.r_[0, np.flatnonzero(np.diff(high)) + 1, len(q)]
                vals = high[ends[:-1]]
                extremes = [k for k in range(1, len(vals)-1)
                            if (vals[k]-vals[k-1])*(vals[k+1]-vals[k]) < 0]
                for j in range(10, len(extremes)):
                    k = extremes[j]
                    prev = vals[np.array(extremes[j-10:j])]
                    label = "1" + "".join(str(int(abs(prev[t]) < abs(prev[t+2]))) for t in range(8))
                    msg_index = int.from_bytes(digest(key.hex(), "index", int(vals[k]))[:4], "big") % self.information_bits
                    rows = np.arange(ends[k], min(ends[k+1], ends[k]+4)) + start
                    yield col, rows, label, msg_index

    def embed(self, x, key, payload):
        y = x.copy()
        b = bits(payload)
        rng = generator(key, "stream-search")
        total = accepted = 0
        for col, rows, label, index in self.groups(x, key):
            total += 1
            v = x[rows, col]
            candidates = np.rint(v)[None, :] + rng.integers(-7, 8, size=(self.trials, len(rows)))
            candidates[0] = v
            candidates = np.clip(candidates, (np.floor(v/self.width)*self.width)[None, :],
                                 (np.floor(v/self.width)*self.width+self.width-1)[None, :])
            valid = np.all(self.interval_bits(candidates, key, label) == b[index], axis=1)
            valid &= np.all((candidates>=self.lower[col]) & (candidates<=self.upper[col]),axis=1)
            if valid.any():
                options = candidates[valid]
                chosen = options[np.argmin(np.sum((options-v)**2, axis=1))]
                y[rows, col] = chosen
                accepted += 1
        return y, {"profile": "coarse-extrema-local-label-bounded-multihash", "segments": self.segments}, {
            "eligible_extrema": total, "encoded_extrema": accepted, "failed_searches": total-accepted,
            "search_candidates_per_extreme": self.trials, "active_subset_max": 4}

    def detect(self, x, key, payload, side):
        votes = np.zeros(self.information_bits)
        count = np.zeros(self.information_bits, int)
        for col, rows, label, index in self.groups(x, key):
            bb = self.interval_bits(x[rows, col], key, label)[0]
            votes[index] += np.sum(2*bb-1)
            count[index] += len(bb)
        out = np.where((count == 0) | (votes == 0), -1, (votes > 0).astype(int))
        return recovery(out, bits(payload), recovered_positions=int(np.sum(count > 0)), interval_votes=int(count.sum()))


class VariableImage(NumericalImageAdaptation):
    def _cluster_positions(self, a, key, side):
        initial = np.asarray(side['initial_centers'],float)
        if initial.shape != (4,a.shape[1]): raise ValueError('Four aligned center vectors required')
        signature = hashlib.sha256(a.tobytes()+initial.tobytes()).digest()
        if signature not in self._cluster_cache:
            order = np.argsort(self.ids,kind='stable'); scale = self.scale if self.scale is not None else np.ones(a.shape[1])
            scale = np.where(scale > 0,scale,1); z = a[order]/scale; centers = initial/scale
            old = None
            for it in range(100):
                distances = (z*z).sum(1)[:,None]+(centers*centers).sum(1)[None,:]-2*z@centers.T
                labels = distances.argmin(1)
                if old is not None and np.array_equal(labels,old): break
                old = labels.copy()
                for c in range(4):
                    if np.any(labels==c): centers[c] = z[labels==c].mean(0)
            assigned = np.empty(len(a),np.int64); assigned[order] = labels
            counts = np.bincount(assigned,minlength=4)
            shares = counts*self.information_bits/max(1,len(a)); alloc = np.floor(shares).astype(int)
            for c in sorted(range(4),key=lambda c:(-(shares[c]-alloc[c]),c))[:self.information_bits-int(alloc.sum())]: alloc[c] += 1
            self._cluster_cache[signature] = assigned,counts,alloc,it+1
            if len(self._cluster_cache)>4: self._cluster_cache.pop(next(iter(self._cluster_cache)))
        assigned,counts,alloc,iterations = self._cluster_cache[signature]
        starts = np.r_[0,np.cumsum(alloc)[:-1]]; rr=[];cc=[];gg=[]
        for c in range(4):
            if counts[c] == 0 or alloc[c] == 0: continue
            fields = min(a.shape[1],max(1,int(np.ceil(alloc[c]/counts[c]))))
            cols = sorted(range(a.shape[1]),key=lambda j:hash_parts(key,'cluster-field',c,j))[:fields]
            for i in np.flatnonzero(assigned==c):
                if hash_parts(key,self.ids[i]) % self.p['gamma']: continue
                for j in cols:
                    rr.append(i);cc.append(j);gg.append(int(starts[c])+hash_parts(key,self.ids[i],c,j)%int(alloc[c]))
        arrays = tuple(np.asarray(v,np.int64) for v in (rr,cc,gg))
        return *arrays, dict(cluster_counts=counts.tolist(),cluster_message_lengths=alloc.tolist(),iterations=iterations,
            assignments_sha256=hashlib.sha256(assigned.tobytes()).hexdigest())

    def embed(self,x,key,payload):
        a=self._array(x); y=a.copy(); bits=np.unpackbits(np.frombuffer(payload,np.uint8))[:self.information_bits]; side={}; extra={}
        rejected=0
        if self.name == HUANG:
            if len(a)<4: raise ValueError('Four initial center records required')
            idx=sorted(range(len(a)),key=lambda i:hash_parts(key,'center',self.ids[i]))[:4]
            side=dict(initial_centers=a[idx].tolist(),credential='private initial cluster vectors; no final labels stored')
            ii,jj,kk,extra=self._cluster_positions(a,key,side)
            y[ii,jj]=parity_modify(a[ii,jj],bits[kk]);committed=len(ii)
        elif self.name == DCT:
            side=dict(groups=max(1,int(np.ceil(len(a)/self.p.get('average_group_size',16)))),average_group_size=self.p.get('average_group_size',16))
            data,ii,jj,gg,ss,counts=self._dct_groups(a,key,side)
            coefficients=dctn(data,axes=(-2,-1),norm='ortho'); coords=np.array(self.p['medium_coefficients'])
            b=bits[np.arange(len(data))%self.information_bits];selected=coefficients[:,coords[:,0],coords[:,1]]
            coefficients[:,coords[:,0],coords[:,1]]=np.where(b[:,None]==0,abs(selected),-abs(selected))
            rebuilt=idctn(coefficients,axes=(-2,-1),norm='ortho').reshape(-1,64)*7
            low=np.clip(np.rint(rebuilt[gg,ss]),0,7).astype(np.int64)
            y[ii,jj]=(a[ii,jj]&~7)|low;kk=gg%self.information_bits;committed=len(ii)
            extra=dict(groups=side['groups'],nonempty_groups=int((counts>0).sum()),
                padding_cells=int(np.maximum(64-counts,0).sum()),truncated_rows=int(np.maximum(counts-64,0).sum()),
                reachable_message_bits=len(set((np.flatnonzero(counts)%self.information_bits).tolist())))
        else:
            ii,jj,bb,kk,masks=self._row_positions(a,key)
            if self.name==HU:
                stream=np.unpackbits(np.frombuffer(hashlib.sha256(key+b'Hu-XOR-stream').digest()[:8],np.uint8))
                encoded=bits^stream;target=encoded[kk]^masks
            elif self.name==ZHOU: target=bch_encode(bits)[kk]^masks
            else: target=bits[kk]^masks
            original=a[ii,jj];value=abs(original) if self.name==SARD else original
            updated=(value&~(1<<bb))|(target.astype(np.int64)<<bb)
            if self.name==SARD:
                best=updated.copy();distance=abs(updated-value)
                for bit in range(3):
                    proposal=updated^(1<<bit);better=(bb!=bit)&(abs(proposal-value)<distance)
                    best[better]=proposal[better];distance[better]=abs(proposal-value)[better]
                updated=np.where(original<0,-best,best)
            accepted=np.ones(len(ii),bool)
            if self.name==HU:
                if self.budget is not None: accepted &= abs(updated-original)<=self.budget[jj]
                if self.lower is not None: accepted &= updated>=self.lower[jj]
                if self.upper is not None: accepted &= updated<=self.upper[jj]
                rejected=int((~accepted).sum())
            y[ii[accepted],jj[accepted]]=updated[accepted];committed=int(accepted.sum())
        size=112 if self.name==ZHOU else self.information_bits;coverage=np.bincount(kk,minlength=size)
        return y.astype(float),side,dict(selected_cells=len(ii),committed_cells=committed,
            selected_rows=len(np.unique(ii)),rejected_by_constraints=rejected,
            votes_per_message_position=coverage.tolist(),uncovered_message_positions=int((coverage==0).sum()),
            embedding_changed_cells=int(np.count_nonzero(y!=a)),coded_bits=size,**extra)

    def detect(self,x,key,side,original=None):
        a=self._array(x);extra={}
        if self.name==HUANG:
            ii,jj,kk,extra=self._cluster_positions(a,key,side)
            bits,counts=vote(kk,abs(a[ii,jj])&1,self.information_bits);native=bits.copy()
        elif self.name==DCT:
            data,ii,jj,gg,ss,sizes=self._dct_groups(a,key,side)
            coefficients=dctn(data,axes=(-2,-1),norm='ortho');coords=np.array(self.p['medium_coefficients'])
            selected=coefficients[:,coords[:,0],coords[:,1]]
            pos=(selected>1e-12).sum(1);neg=(selected < -1e-12).sum(1)
            groupbit=np.where(pos>neg,0,np.where(neg>pos,1,-1));valid=(sizes>0)&(groupbit>=0)
            bits,counts=vote(np.flatnonzero(valid)%self.information_bits,groupbit[valid],self.information_bits);native=bits.copy()
            extra=dict(group_bit_votes=groupbit.tolist(),nonempty_groups=int((sizes>0).sum()),
                coefficient_zero_tolerance=1e-12,group_count=int(side['groups']))
        else:
            ii,jj,bb,kk,masks=self._row_positions(a,key)
            values=abs(a[ii,jj]) if self.name==SARD else a[ii,jj]
            observed=((values>>bb)&1)^masks
            raw,counts=vote(kk,observed,112 if self.name==ZHOU else self.information_bits)
            if self.name==HU:
                stream=np.unpackbits(np.frombuffer(hashlib.sha256(key+b'Hu-XOR-stream').digest()[:8],np.uint8))
                bits=np.where(raw<0,-1,raw^stream)
                native=np.where(counts[:,0]>=counts[:,1],0,1)^stream
                counts=np.where(stream[:,None]==0,counts,counts[:,::-1])
            elif self.name==ZHOU:
                bits,ambiguous=bch_decode(raw);native=image_recovery(bits,fill_missing=False)
                extra.update(coded_bits=raw.tolist(),coded_votes_zero_one=counts.tolist(),
                    coded_erased_bits=int((raw<0).sum()),ambiguous_codewords=ambiguous,
                    information_decoding='unique nearest BCH codeword on observed symbols; ties erase4information bits')
                # Per-information-bit support is the whole7-symbol codeword.
                support=np.repeat(counts.sum(1).reshape(16,7).sum(1),4)
                counts=np.stack([np.where(bits==0,support,0),np.where(bits==1,support,0)],1)
            elif self.name==SARD:
                bits=raw;native=image_recovery(bits,fill_missing=True)
            else: raise AssertionError(self.name)
        total=counts.sum(1)
        return dict(bits=bits.tolist(),paper_bits=native.tolist(),valid=True,
            votes_per_bit=total.tolist(),votes_zero_one=counts.tolist(),selected_cells=len(ii),
            tie_or_missing_bits=int((bits<0).sum()),missing_bits=int((total==0).sum()),
            tied_observed_bits=int(((bits<0)&(total>0)).sum()),
            inferred_missing_bits=int(((bits<0)&(native>=0)).sum()),
            native_changed_observed_pixels=int(((bits>=0)&(native!=bits)).sum()),**extra)


class ProfileHGW(HGW):
    def embed(self,x,key,payload):
        y,side,diag=self.core.embed(np.rint(x.ravel()[self.ix]).astype(np.int64),self.pk,payload,key,profile=self.p['profile'])
        out=x.copy();out.ravel()[self.ix]=y
        side['range_role']='generic numeric ticks';side.pop('scale_celsius',None)
        return out,side,diag

class TrainedEnergy:
    name='Energy-frequency-NN';information_bits=16
    def __init__(self,o,c,path):
        import torch
        from watermark.energy_frequency_v11 import EnergyNet
        self.o=o;self.c=c;self.data=torch.load(path,map_location='cpu',weights_only=False)
        self.information_bits=self.data.get('information_bits',16)
        if 'selected_column' in self.data:self.o.maps=self.o.maps[np.all(self.o.maps%c['x'].shape[1]==self.data['selected_column'],axis=1)]
        self.net=EnergyNet();self.net.load_state_dict(self.data['model_state_dict']);self.net.eval()
        self.p=dict(o.p,information_bits=self.information_bits,network_slots=16,padding='zero outside declared information bits',checkpoint=str(path),training_steps=self.data['training_steps'],residual_bound_training_sd=1.,rounding='trained integer ticks',field_bounds='inside forward path')
        self.capability=getattr(o,'capability',{})
    def mask(self,key,n):
        from watermark.benchmark.domain_neural_v5 import rng
        return (generator(key,'energy-interface-whitening') if hasattr(self.o,'length') else rng(key,'v5/Energy/whitening')).integers(0,2,(n,16))
    def embed(self,x,key,payload):
        import torch
        from watermark.benchmark.interface_expansion_v1 import Energy
        maps=self.o.mapping(key);cols=maps%x.shape[1];c=self.c
        v=torch.tensor(x.ravel()[maps],dtype=torch.float32)
        mean,std=self.data['mean'],self.data['std']
        bb=np.zeros((len(v),16));bb[:,:self.information_bits]=np.logical_xor(bits(payload,self.information_bits)[None],self.mask(key,len(v))[:,:self.information_bits])
        with torch.no_grad():
            enc,_=self.net.encode((Energy.spectrum(v)-mean)/std,torch.tensor(bb,dtype=torch.float32))
            raw=Energy.inverse(enc,mean,std,maps.shape[1]);scale=torch.tensor((c['rep'].std/c['rep'].quantum)[cols],dtype=torch.float32).clamp_min(1)
            y=v+scale*torch.tanh((raw-v)/scale)
            low=torch.tensor(np.ceil(c['lo']/c['rep'].quantum)[cols],dtype=torch.float32);high=torch.tensor(np.floor(c['hi']/c['rep'].quantum)[cols],dtype=torch.float32)
            y=torch.round(torch.maximum(low,torch.minimum(high,y))).numpy()
        out=x.copy();out.ravel()[maps]=y
        return out,{},dict(frames=len(maps),window_length=maps.shape[1],checkpoint=str(self.p['checkpoint']))
    def detect(self,x,key,side,original=None):
        import torch
        from watermark.benchmark.interface_expansion_v1 import Energy
        maps=self.o.mapping(key);v=torch.tensor(x.ravel()[maps],dtype=torch.float32)
        with torch.no_grad():
            logits=self.net.decode((Energy.spectrum(v)-self.data['mean'])/self.data['std']).numpy()
        logits*=1-2*self.mask(key,len(v))
        return dict(bits=(logits.mean(0)[:self.information_bits]>0).astype(int).tolist(),valid=True)

# One helper supports both native message functions without wildcard-name ambiguity.
def bits(payload,n=None):
    out=np.unpackbits(np.frombuffer(payload,np.uint8)).astype(int)
    return out if n is None else out[:n]

class SavedRCV(VariableCoverage):
    def embed(self,x,key,payload):
        q=self._packed(x);out=q.copy();bb=bits(payload,self.information_bits);diagnostics=[]
        source=legacy('expanded_methods_v4')
        for label,ix in self.blocks:
            k=derived_key(key,self.context+'/'+label);v=q.ravel()[ix]
            mapping=wave.rng(k,'RCV/message-map').integers(0,self.information_bits,len(v))
            failures=0;errors=[];attempts=[]
            for i,(reference,target) in enumerate(v):
                cols=ix[i,1]%x.shape[1];quantum=self.export_quantum[cols]
                def saved(z):
                    physical=z*quantum
                    mask=np.isin(cols,self.integer_columns);physical[mask]=np.rint(physical[mask])
                    return physical.astype(self.export_dtype).astype(float)/quantum
                def acceptable(z):
                    physical=saved(z)*quantum
                    return np.all((physical>=self.lower[cols])&(physical<=self.upper[cols])) and source.group_bit(saved(z),k)==bb[mapping[i]]
                design=np.column_stack([np.ones(len(target)),reference-reference.mean()]);fit=design@np.linalg.lstsq(design,target,rcond=None)[0]
                residual=target-fit;norm=np.linalg.norm(residual);z=target.copy();used=0
                if not acceptable(z) and norm>=1e-10:
                    u,singular,_=np.linalg.svd(np.column_stack([design,residual]),full_matrices=False);rank=int(np.sum(singular>singular[0]*1e-12));basis=u[:,:rank]
                    gen=source.rng(k,self.context+'/'+label+'/'+str(i))
                    for used in range(1,1025):
                        noise=gen.normal(size=len(target));noise-=basis@(basis.T@noise);nn=np.linalg.norm(noise)
                        if nn<1e-12:continue
                        candidate=fit+noise*(norm/nn)
                        if acceptable(candidate):z=candidate;break
                failures+=not acceptable(z);out.ravel()[ix[i,1]]=z;attempts.append(used)
                cov=lambda a:np.mean((a-a.mean())*(reference-reference.mean()))
                errors.append([abs(z.mean()-target.mean()),abs(z.var()-target.var()),abs(cov(z)-cov(target))])
            diagnostics.append(dict(block=label,failed_groups=failures,max_attempts=max(attempts),pre_export_max_mean_variance_covariance_error=np.max(errors,axis=0).tolist()))
        return out*self.q,{},dict(blocks=diagnostics,proposal_acceptance='original orthogonal Gaussian proposal; decoding and bounds checked after declared output representation',precision_limit='moment equality is before native data type conversion')

from watermark.benchmark.coverage3_methods import votes_result

_scpw_source=legacy('three_adapted_methods_v4')
bits_of=_scpw_source.bits_of
mod_hash=_scpw_source.mod_hash
hashes=_scpw_source.hashes
keyed=_scpw_source.keyed
ga_search=_scpw_source.ga_search
rng=_scpw_source.rng
def bounded_scpw_embed(x,key,p,scale,context,claim,lower,upper):
    length=p['payload_bits'];n=x.shape[1]//2;xx=x[:,1:2*n:2].copy();yy=x[:,:2*n:2];ids=np.arange(xx.size,dtype=np.uint64);sample=np.linspace(0,len(ids)-1,min(8192,len(ids))).astype(int);original_bits=bits_of(xx,scale).ravel()
    def groups(salt,ix):return mod_hash(hashes(keyed(key,f'SCPW/group/{salt}'),context,ix),length)
    def fitness(salt):return float(np.mean(original_bits[sample]!=claim[groups(salt,ids[sample])]))
    salt,ga=ga_search(fitness,key,context+'/SCPW');g=groups(salt,ids);target=claim[g];mx=xx.mean(axis=1);my=yy.mean(axis=1);dx=xx-mx[:,None];dy=yy-my[:,None];vy=np.mean(dy*dy,axis=1);cov=np.mean(dx*dy,axis=1);beta=np.divide(cov,vy,out=np.zeros_like(cov),where=vy>1e-25);res=dx-beta[:,None]*dy;ve=np.mean(res*res,axis=1)
    a=p['residual_fraction'];kx=-a*a/2;ky=-kx*beta;k1=np.sqrt(ve*(a*a-a**4/4));rr=rng(key,context+'/SCPW/noise');z=xx.copy().ravel();pending=np.flatnonzero(original_bits!=target);initial=len(pending);active=k1>1e-14
    pending=pending[active[pending//n]];trials=0
    for trials in range(1,257):
        if not len(pending):break
        row=pending//n;col=pending%n;proposal=xx[row,col]+kx*dx[row,col]+ky[row]*dy[row,col]+k1[row]*rr.normal(size=len(pending));good=(bits_of(proposal,scale)==target[pending]) & (np.rint(proposal)>=lower[row]) & (np.rint(proposal)<=upper[row]);z[pending[good]]=proposal[good];pending=pending[~good]
    out=x.copy();out[:,1:2*n:2]=z.reshape(xx.shape);modified=z.reshape(xx.shape);dm=modified-modified.mean(axis=1)[:,None]
    statistics=dict(max_mean_change_C=float(abs(modified.mean(axis=1)-mx).max()),max_variance_change_C2=float(abs(np.mean(dm*dm,axis=1)-np.mean(dx*dx,axis=1)).max()),max_covariance_change_C2=float(abs(np.mean(dm*dy,axis=1)-cov).max()))
    side=dict(salt=salt,payload_bits=length,scale=scale,context=context,target_columns='odd member of real adjacent-time pair',method=p['method'])
    diag=dict(ga=ga,initial_non_good=initial,remaining_non_good=int(np.sum(bits_of(z,scale)!=target)),already_good_unchanged=bool(np.array_equal(z[original_bits==target],xx.ravel()[original_bits==target])),iterations=trials,unmarked_tail=x.shape[1]%2,
       moment_scope='Gaussian proposal has moment-preserving population construction; keeping good values and rejecting other proposals is NOT a finite-sample equality guarantee. Measured after embedding.',**statistics)
    return out,side,{},diag

class BoundedSCPW:
    def embed(self,x,key,payload):
        q=np.rint(x).astype(np.int64);out=q.astype(float);bb=bits(payload,self.information_bits);ss=[];dd=[]
        for label,ix in self.blocks:
            values=q.ravel()[ix].astype(float);cols=ix[:,0]%x.shape[1]
            z,side,_,diag=bounded_scpw_embed(values,key,dict(payload_bits=self.information_bits,residual_fraction=self.p.get('residual_fraction',.01),method='SCPW-OISST-adapted'),1.,self.context+'/'+label,bb,self.bounds[cols,0],self.bounds[cols,1])
            out.ravel()[ix]=z;ss.append(side);dd.append(diag)
        return out,dict(blocks=ss),dict(blocks=dd,field_bounds='inside Gaussian rejection sampling')
    def _packed(self,x):return np.rint(x).astype(np.int64)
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
        votes=np.zeros((self.information_bits,2),int)
        for (_,indices),ss in zip(self.blocks,side['blocks']):
            v=q.ravel()[indices].astype(float)
            if self.name=='SCPW':
                n=v.shape[1]//2;values=v[:,1:2*n:2].ravel()
                g=ad.mod_hash(ad.hashes(ad.keyed(key,f'SCPW/group/{ss["salt"]}'),ss['context'],
                    np.arange(len(values),dtype=np.uint64)),self.information_bits)
                decoded=ad.bits_of(values,1.)
                for bit in [0,1]:votes[:,bit]+=np.bincount(g[decoded==bit],minlength=self.information_bits)
            else:
                pairs=v.astype(np.int64).reshape(-1,2);ids=np.arange(len(pairs),dtype=np.uint64)
                h=ad.hashes(ad.keyed(key,f'GAHSW/group/{ss["salt"]}'),ss['context'],ids,True)
                g=ad.mod_hash(h,64);col=np.asarray(ss['column'],int)
                err=pairs[np.arange(len(pairs)),col]-np.asarray(ss['predictor'])[col]
                peak=np.asarray(ss['peak'])[g];valid=~np.asarray(ss['skip'],bool)
                decoded=np.where(abs(err)==peak,0,np.where(abs(err)==peak+1,1,-1));valid&=decoded>=0
                for bit in [0,1]:votes[:,bit]+=np.bincount(g[valid&(decoded==bit)],minlength=self.information_bits)
        return votes_result(votes)

class ClaimFieldSubset:
    def __init__(self,inner,cols):
        self.inner=inner;self.cols=np.asarray(cols,int);self.name=inner.name;self.information_bits=inner.information_bits
        self.p=dict(inner.p,selected_original_columns=cols);self.capability=inner.capability
    def embed(self,x,key,payload):
        z,s,d=self.inner.embed(x[:,self.cols],key,payload);out=x.copy();out[:,self.cols]=z;return out,s,d
    def detect(self,x,key,payload,side):return self.inner.detect(x[:,self.cols],key,payload,side)
