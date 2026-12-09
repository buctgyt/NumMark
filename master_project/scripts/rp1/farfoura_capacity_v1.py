"""Farfoura Algorithms 1–4 row/attribute selection, fixed numeric-lattice profile.

Budget eligibility and modulo-100 predictor representation remain explicit local
adaptations. No plaintext message or original values are stored at the receiver.
"""
import hashlib
import math
import numpy as np
METHOD='Farfoura-rowwise-capacity-v1'

def layout(ids,columns,key,gamma=1,length=64):
    ids=list(map(str,ids));columns=list(map(str,columns))
    if len(set(ids))!=len(ids) or not columns or len(set(columns))!=len(columns):raise ValueError('Unique IDs and columns required')
    if not isinstance(gamma,int) or gamma<1 or length<1:raise ValueError('Invalid fixed message/selection parameters')
    if math.gcd(gamma,length)!=1:raise ValueError('Literal shared-hash selection cannot reach every message bit for this gamma')
    out=[]
    for i,rid in enumerate(ids):
        h=int.from_bytes(hashlib.sha256(key+rid.encode('utf-8')).digest(),'big')
        if h%gamma==0:out.append((i,h%len(columns),h%length,h%100))
    return np.array(out,dtype=np.int64).reshape(-1,4)

def ticks(x,q):
    x=np.asarray(x,float);q=np.asarray(q,float)
    if x.ndim!=2 or q.shape!=(x.shape[1],) or not np.isfinite(x).all() or not np.isfinite(q).all() or (q<=0).any():raise ValueError('Finite matrix and positive column quantum required')
    a=np.rint(x/q)
    if np.max(abs(a),initial=0)>=2**45:raise ValueError('Unsafe integer lattice')
    return a.astype(np.int64)

def encode_tick(value,predictor,bit):
    integer,frac=divmod(int(value),100)
    return integer*100+2*frac-int(predictor)+int(bit)

def decode_tick(value,predictor):
    integer,frac=divmod(int(value),100)
    expanded=frac-int(predictor);bit=expanded%2
    original_frac=(expanded-bit)//2+int(predictor)
    return bit,integer*100+original_frac

def embed(x,ids,columns,key,payload,quantum,gamma=1,budget_ticks=10):
    a=ticks(x,quantum);bits=np.unpackbits(np.frombuffer(payload,np.uint8))
    length=len(bits)
    if length<1:raise ValueError('Nonempty information message required')
    positions=layout(ids,columns,key,gamma,length);y=a.copy();eligible=[];counts=np.zeros(length,int)
    for i,j,g,pred in positions:
        value=int(a[i,j]);frac=value%100;z0=encode_tick(value,pred,0);z1=encode_tick(value,pred,1)
        # Payload-independent eligibility preserves the registered bounded
        # fractional representation. This is NOT claimed as a paper subroutine.
        if not(frac>0 and 1<=2*frac-pred and 2*frac-pred+1<=99 and abs(z0-value)<=budget_ticks and abs(z1-value)<=budget_ticks):continue
        y[i,j]=z1 if bits[g] else z0;eligible.append(str(ids[i]));counts[g]+=1
    side=dict(method=METHOD,columns=list(columns),gamma=gamma,information_bits=length,tau=.5,
              eligible_ids=sorted(eligible),representation='signed lattice; floor integer and nonnegative last-two-digit fraction; predictor H mod100',
              hash_rule='SHA256(key bytes || UTF8 public ID); same integer selects row, column, message and predictor',
              eligibility='both bits fit last-two-digit range and10-tick change; saved IDs only',budget_ticks=budget_ticks)
    diag=dict(selected_records=len(positions),eligible_records=len(eligible),one_attribute_per_record=True,
              rejected_records=len(positions)-len(eligible),support_per_bit=counts.tolist(),uncovered_bits=int((counts==0).sum()),
              changed_tick_cells=int((y!=a).sum()),extra_ecc_crc=False)
    return y*np.asarray(quantum),side,diag

def extract(received,ids,columns,key,quantum,side):
    if side['method']!=METHOD or list(columns)!=side['columns'] or side['information_bits']<1 or side['tau']!=.5:raise ValueError('Receiver schema mismatch')
    q=ticks(received,quantum);positions=layout(ids,columns,key,side['gamma'],side['information_bits'])
    if q.shape!=(len(ids),len(columns)):raise ValueError('IDs do not align')
    eligible=side['eligible_ids']
    if eligible!=sorted(set(eligible)):raise ValueError('Invalid registered eligible IDs')
    allowed=set(eligible);votes=np.zeros((side['information_bits'],2),np.int64);received_carriers=0
    for i,j,g,pred in positions:
        if str(ids[i]) not in allowed:continue
        bit,_=decode_tick(q[i,j],pred);votes[g,bit]+=1;received_carriers+=1
    counts=votes.sum(1)
    # Paper Algorithm4: no votes=-1; strict >tau gives1, other observed cases0.
    bits=np.where(counts==0,-1,(votes[:,1]>votes[:,0]).astype(int))
    return dict(bits=bits.tolist(),votes=votes.tolist(),support_per_bit=counts.tolist(),
                missing_bits=int((counts==0).sum()),observed_ties=int(((counts>0)&(votes[:,0]==votes[:,1])).sum()),
                received_carriers=received_carriers,registered_carriers=len(eligible),
                aggregation='paper strict majority tau0.5; observed tie0; no votes erasure')
