"""Five source-backed numerical adaptations; see v4 mechanism_crosswalk.md.

Unspecified subroutines have explicit engineering definitions. In particular,
Zhou is the BCH embedding/extraction core, not a deployed trusted-third-party
ownership service. Protected objects are numerical matrices, not images.
"""
import hashlib
import struct
import numpy as np
from scipy.fft import dctn, idctn
from .image_payload_v2 import hash_parts

HUANG = 'Huang2009-cluster-adapted'
HU = 'Hu2009-numeric-adapted'
ZHOU = 'Zhou2007-BCH-core-adapted'
SARD = 'Sardroudi2010-adapted'
DCT = 'DCT2010-relational-adapted'
NAMES = (HUANG, HU, ZHOU, SARD, DCT)


def binary(bits):
    a = np.asarray(bits, dtype=np.int64)
    if a.shape != (64,) or not np.isin(a, [0, 1]).all():
        raise ValueError('64 binary information bits required')
    return a


def parity_modify(values, bits):
    """Huang algorithm2: nearest decimal parity; 9->8, otherwise +1."""
    a = np.asarray(values, np.int64); magnitude = abs(a)
    changed = (magnitude & 1) != bits
    out = magnitude + changed*np.where(magnitude % 10 == 9, -1, 1)
    return np.where(a < 0, -out, out)


def vote(groups, observed, size):
    counts = np.zeros((size, 2), np.int64)
    np.add.at(counts, (groups, observed), 1)
    bits = np.where(counts[:, 0] > counts[:, 1], 0, np.where(counts[:, 1] > counts[:, 0], 1, -1))
    return bits, counts


def image_recovery(bits, *, fill_missing):
    """One synchronous eight-neighbour pass; horizontal mirror for missing ties.

    This optional native image-prior view never overwrites the evidence view.
    Borders use only existing neighbours. Missing neighbours do not vote.
    """
    before = np.asarray(bits, np.int64).reshape(8, 8); after = before.copy()
    for i in range(8):
        for j in range(8):
            neighbours = [int(before[u, v]) for u in range(max(0, i-1), min(8, i+2))
                for v in range(max(0, j-1), min(8, j+2)) if (u != i or v != j) and before[u, v] >= 0]
            if not neighbours: continue
            zeros, ones = neighbours.count(0), neighbours.count(1)
            if before[i, j] < 0 and fill_missing:
                after[i, j] = 0 if zeros > ones else 1 if ones > zeros else before[i, 7-j]
            elif before[i, j] >= 0 and all(v == 1-before[i, j] for v in neighbours):
                after[i, j] = 1-before[i, j]
    return after.ravel()


def _codeword(value):
    word = int(value) << 3; remainder = word
    for bit in range(6, 2, -1):
        if remainder & (1 << bit): remainder ^= 0b1011 << (bit-3)
    return [(word | remainder) >> bit & 1 for bit in range(6, -1, -1)]


BCH_WORDS = np.asarray([_codeword(i) for i in range(16)], np.int64)
DATA_WORDS = np.asarray([[i >> bit & 1 for bit in range(3, -1, -1)] for i in range(16)], np.int64)


def bch_encode(bits):
    b = binary(bits).reshape(16, 4)
    return BCH_WORDS[b @ np.array([8, 4, 2, 1])].ravel()


def bch_decode(bits):
    words = np.asarray(bits).reshape(16, 7); decoded = np.full((16, 4), -1, np.int64)
    ambiguous = 0
    for i, b in enumerate(words):
        known = b >= 0
        distances = ((BCH_WORDS != b) & known).sum(1)
        candidates = np.flatnonzero(distances == distances.min())
        if len(candidates) == 1: decoded[i] = DATA_WORDS[candidates[0]]
        else: ambiguous += 1
    return decoded.ravel(), ambiguous


class NumericalImageAdaptation:
    information_bits = 64

    def __init__(self, name, ids, *, budget=None, lower=None, upper=None, tick_scales=None):
        if name not in NAMES: raise ValueError(name)
        self.name = name; self.ids = np.asarray(ids).astype(str)
        if len(set(self.ids.tolist())) != len(self.ids): raise ValueError('Unique public IDs required')
        self.budget = None if budget is None else np.asarray(budget)
        self.lower = None if lower is None else np.asarray(lower)
        self.upper = None if upper is None else np.asarray(upper)
        self.scale = None if tick_scales is None else np.asarray(tick_scales)
        self.p = dict(information_bits=64, message_shape=[8, 8], gamma=1, epsilon=3,
            sha256_encoding='ordered length-prefix', numeric_encoding='integer ticks')
        self.capability = dict(function='message', original_access=False, secret_key=True,
            identity=name+'/v4', counted_independent_baseline=True,
            source_status='full_original_with_declared_subroutine_and_numeric_adaptations',
            row_identity='public stable sample IDs plus numeric array coordinates', task_informed=False,
            source_crosswalk='reports/rp1_image_payload_v4/mechanism_crosswalk.md',
            side_information='public schema, representation, IDs, parameters; see method-specific auxiliary requirements')
        if name == HUANG:
            self.p.update(clusters=4, kmeans_max_iterations=100, allocation='largest-remainder64 proportional to received cluster counts',
                numeric_encoding='signed magnitude decimal last-digit parity',
                normalization='training-frozen tick standard deviations', cluster_thresholds=[0, 0])
            self.capability.update(auxiliary='initial4 center vectors taken from input, private detector credential; serialized side bytes counted',
                partial_original_values_in_auxiliary=True,
                wrong_key_scope='same initial-center auxiliary; change keyed row/field mapping only',
                declared_completion='Regulate, field/count mapping and Hash flag are not expanded in original')
        elif name == HU:
            self.p.update(message_encoding='reversible SHA256-key-stream XOR, following prose XOR branch; not literal irreversible H(key,W)',
                native_tie='zero in encoded message space')
            self.capability['constraint_policy'] = 'reject individual modifications outside fixed field/budget bounds before commit'
        elif name == ZHOU:
            self.p.update(coded_bits=112, ecc='binary BCH(7,4), systematic generator x^3+x+1',
                header='54-byte8x8 BMP metadata plus32-byte derived owner token',
                native_postprocessing='one synchronous isolated-pixel removal pass')
            self.capability.update(protocol_scope='numerical embedding/extraction core only; TTP registration/arbitration not deployed',
                private_auxiliary='header credential regenerated from key; no original data or expected message in decoder',
                coded_bits=112, declared_completion='BCH polynomial/serialization, keyed header token, tie and erasure handling')
        elif name == SARD:
            self.p.update(msb=3, numeric_encoding='signed magnitude',
                compensation='at most one unmarked low-bit flip; nearest value, ties retain unmodified candidate',
                native_postprocessing='one8-neighbour pass; horizontal symmetry on missing ties; isolated-pixel filtering')
        else:
            self.p.update(average_group_size=16, transform_shape=[8, 8], low_bits=3,
                medium_coefficients=[list(v) for v in sorted(((i,j) for i in range(8) for j in range(8)),key=lambda v:(sum(v),v))[10:25]],
                coefficient_policy='retain magnitude; bit0 positive and bit1 negative; exact zero remains zero',
                normalization='unsigned3-bit residue /7; inverse round and clip0..7')
            self.capability['auxiliary'] = 'original number of groups g retained after deletion; no original values'
        self._positions_cache = None; self._cluster_cache = {}

    def _array(self, x):
        a = np.asarray(x)
        if a.ndim != 2 or len(a) != len(self.ids) or not np.isfinite(a).all(): raise ValueError('Finite aligned numerical matrix required')
        if np.max(abs(a), initial=0) >= 2**50 or not np.array_equal(a, np.rint(a)): raise ValueError('Exactly represented integer ticks required')
        return a.astype(np.int64)

    def _header(self, key):
        public = struct.pack('<2sIHHI', b'BM', 94, 0, 0, 62)+struct.pack('<IiiHHIIiiII',40,8,8,1,1,0,32,0,0,2,0)
        assert len(public) == 54
        return public + hashlib.sha256(b'Zhou2007-private-header'+key).digest()

    def _hashes(self, key):
        return [hash_parts(key, rid) for rid in self.ids]

    def _row_positions(self, a, key):
        signature = (key, a.shape)
        if self._positions_cache is None or self._positions_cache[0] != signature:
            hashes = self._hashes(self._header(key) if self.name == ZHOU else key)
            rows = np.asarray([i for i,h in enumerate(hashes) if h % self.p['gamma'] == 0], np.int64)
            hs = [hashes[i] for i in rows]; cols = np.asarray([h % a.shape[1] for h in hs],np.int64)
            low = np.asarray([h % 3 for h in hs],np.int64)
            if self.name == SARD:
                groups = np.asarray([(hash_parts(h,8,1)%8)*8+hash_parts(h,8,2)%8 for h in hs],np.int64)
                offsets = np.asarray([h % 3 for h in hs],np.int64)
            elif self.name == ZHOU:
                groups = np.asarray([h % 112 for h in hs],np.int64)
                header = self._header(key)
                cols = np.asarray([hash_parts(header,h)%a.shape[1] for h in hs],np.int64)
                offsets = np.asarray([h % 2 for h in hs],np.int64)
            else:
                groups = np.asarray([h % 64 for h in hs],np.int64); offsets = groups % 2
            self._positions_cache = signature, (rows,cols,low,groups,offsets)
        rows,cols,low,groups,offsets = self._positions_cache[1]
        if self.name == SARD:
            values = abs(a[rows,cols]); lengths = np.zeros(len(values),np.int64)
            positive = values > 0; lengths[positive] = np.floor(np.log2(values[positive])).astype(np.int64)+1
            keep = lengths > 6
            high = lengths-1-offsets
            masks = np.zeros(len(rows),np.int64)
            masks[keep] = (values[keep] >> high[keep]) & 1
            return rows[keep],cols[keep],low[keep],groups[keep],masks[keep]
        return rows,cols,low,groups,offsets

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
            shares = counts*64/max(1,len(a)); alloc = np.floor(shares).astype(int)
            for c in sorted(range(4),key=lambda c:(-(shares[c]-alloc[c]),c))[:64-int(alloc.sum())]: alloc[c] += 1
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

    def _dct_groups(self, a, key, side):
        g = int(side['groups'])
        if g < 1: raise ValueError('Positive frozen group count required')
        signature = (key,a.shape,g)
        if self._positions_cache is None or self._positions_cache[0] != signature:
            hashes = self._hashes(key)
            groups = np.asarray([h%g for h in hashes],np.int64)
            cols = np.asarray([hash_parts(h,3)%a.shape[1] for h in hashes],np.int64)
            order = np.lexsort((self.ids,np.asarray([f'{h:064x}' for h in hashes]),groups))
            counts = np.bincount(groups,minlength=g); offsets = np.r_[0,np.cumsum(counts)[:-1]]
            slots = np.arange(len(order))-offsets[groups[order]]; keep = slots < 64
            rows = order[keep]; slots = slots[keep]
            self._positions_cache = signature, (rows,cols[rows],groups[rows],slots,counts)
        rows,cols,groups,slots,counts = self._positions_cache[1]
        data = np.zeros((g,64),float);data[groups,slots] = (a[rows,cols] & 7)/7
        return data.reshape(g,8,8),rows,cols,groups,slots,counts

    def embed(self,x,key,payload):
        a=self._array(x); y=a.copy(); bits=binary(np.unpackbits(np.frombuffer(payload,np.uint8))); side={}; extra={}
        rejected=0
        if self.name == HUANG:
            if len(a)<4: raise ValueError('Four initial center records required')
            idx=sorted(range(len(a)),key=lambda i:hash_parts(key,'center',self.ids[i]))[:4]
            side=dict(initial_centers=a[idx].tolist(),credential='private initial cluster vectors; no final labels stored')
            ii,jj,kk,extra=self._cluster_positions(a,key,side)
            y[ii,jj]=parity_modify(a[ii,jj],bits[kk]);committed=len(ii)
        elif self.name == DCT:
            side=dict(groups=max(1,int(np.ceil(len(a)/16))),average_group_size=16)
            data,ii,jj,gg,ss,counts=self._dct_groups(a,key,side)
            coefficients=dctn(data,axes=(-2,-1),norm='ortho'); coords=np.array(self.p['medium_coefficients'])
            b=bits[np.arange(len(data))%64];selected=coefficients[:,coords[:,0],coords[:,1]]
            coefficients[:,coords[:,0],coords[:,1]]=np.where(b[:,None]==0,abs(selected),-abs(selected))
            rebuilt=idctn(coefficients,axes=(-2,-1),norm='ortho').reshape(-1,64)*7
            low=np.clip(np.rint(rebuilt[gg,ss]),0,7).astype(np.int64)
            y[ii,jj]=(a[ii,jj]&~7)|low;kk=gg%64;committed=len(ii)
            extra=dict(groups=side['groups'],nonempty_groups=int((counts>0).sum()),
                padding_cells=int(np.maximum(64-counts,0).sum()),truncated_rows=int(np.maximum(counts-64,0).sum()),
                reachable_message_bits=len(set((np.flatnonzero(counts)%64).tolist())))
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
        size=112 if self.name==ZHOU else 64;coverage=np.bincount(kk,minlength=size)
        return y.astype(float),side,dict(selected_cells=len(ii),committed_cells=committed,
            selected_rows=len(np.unique(ii)),rejected_by_constraints=rejected,
            votes_per_message_position=coverage.tolist(),uncovered_message_positions=int((coverage==0).sum()),
            embedding_changed_cells=int(np.count_nonzero(y!=a)),coded_bits=size,**extra)

    def detect(self,x,key,side,original=None):
        a=self._array(x);extra={}
        if self.name==HUANG:
            ii,jj,kk,extra=self._cluster_positions(a,key,side)
            bits,counts=vote(kk,abs(a[ii,jj])&1,64);native=bits.copy()
        elif self.name==DCT:
            data,ii,jj,gg,ss,sizes=self._dct_groups(a,key,side)
            coefficients=dctn(data,axes=(-2,-1),norm='ortho');coords=np.array(self.p['medium_coefficients'])
            selected=coefficients[:,coords[:,0],coords[:,1]]
            pos=(selected>1e-12).sum(1);neg=(selected < -1e-12).sum(1)
            groupbit=np.where(pos>neg,0,np.where(neg>pos,1,-1));valid=(sizes>0)&(groupbit>=0)
            bits,counts=vote(np.flatnonzero(valid)%64,groupbit[valid],64);native=bits.copy()
            extra=dict(group_bit_votes=groupbit.tolist(),nonempty_groups=int((sizes>0).sum()),
                coefficient_zero_tolerance=1e-12,group_count=int(side['groups']))
        else:
            ii,jj,bb,kk,masks=self._row_positions(a,key)
            values=abs(a[ii,jj]) if self.name==SARD else a[ii,jj]
            observed=((values>>bb)&1)^masks
            raw,counts=vote(kk,observed,112 if self.name==ZHOU else 64)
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
