"""Declared numerical adaptations of Khan-Husain2013 and Cui-Xu2020.
No changes to input values. Registration trust is emulated, not a deployed CA.
"""
import hashlib,hmac,json
from collections import Counter
from decimal import Decimal
import numpy as np
from .zero_numeric_v8 import hash_json
KH='KhanHusain2013-adapted'
CX='CuiXu2020-adapted'

def canonical(v):
    v=float(v)
    if not np.isfinite(v):raise ValueError('Finite numerical values required')
    return '0' if v==0 else format(Decimal(repr(v)).normalize(),'f')

def validate(x,ids,columns):
    a=np.asarray(x)
    if a.ndim!=2 or not len(a) or a.shape[1]!=len(columns) or len(a)!=len(ids):raise ValueError('Nonempty table and aligned schema/IDs required')
    if len(set(map(str,ids)))!=len(ids) or len(set(columns))!=len(columns) or not np.isfinite(a).all():raise ValueError('Unique IDs/columns and finite data required')
    return a

def kh_features(x):
    digits=Counter();lengths=Counter();ranges=Counter()
    for v in np.asarray(x).flat:
        s=canonical(v);d=[c for c in s if c.isdigit()];digits.update(d);lengths[len(d)]+=1
        # Fixed signed logarithmic ranges; no fitting on evaluation data.
        dv=Decimal(s)
        label='zero' if not dv else ('negative:' if dv<0 else 'positive:')+str(abs(dv).adjusted())
        ranges[label]+=1
    # Counts and totals exactly encode relative frequencies without rounding.
    return dict(digits=dict(sorted(digits.items())),lengths={str(k):v for k,v in sorted(lengths.items())},
      ranges=dict(sorted(ranges.items())),digit_total=sum(digits.values()),value_total=int(np.asarray(x).size))

def vote(groups):
    a=min(map(len,groups));bits=[]
    for group in groups:
        if not group:bits.append(0);continue
        mean=float(np.mean([x[1] for x in group]));first=group[:max(a,1)]
        votes=[int(x[1]>=mean) for x in first];bits.append(int(2*sum(votes)>=len(votes)))
    return np.array(bits,dtype=np.uint8),a

def cx_features(x,ids,columns,key,length=32):
    x=validate(x,ids,columns);m=len(x);groups=[[] for _ in range(length)]
    for i,rid in enumerate(ids):
        # Original paper leaves the balanced one-attribute-per-tuple selection unspecified.
        col=int.from_bytes(hashlib.sha256(key+str(rid).encode()).digest(),'big')%len(columns)
        tag=json.dumps([key.hex(),str(rid),columns[col],canonical(x[i,col])],separators=(',',':')).encode()
        index=int.from_bytes(hashlib.md5(tag).digest(),'big')
        groups[index%length].append((index,float(x[i,col])))
    modulus=max(1,m//length)
    for g in groups:g.sort(key=lambda z:(z[0]%modulus,z[0]))
    bits,a=vote(groups)
    return bits,dict(selected_values=m,group_sizes=[len(g) for g in groups],minimum_group_size=a,
      empty_groups=sum(not g for g in groups),one_fraction=float(bits.mean()),padding_rule='empty group bit0; first1 of other groups when minimum0')

def register(name,x,ids,key,owner,timestamp,columns,payload):
    x=validate(x,ids,columns)
    body=dict(method=name,owner=owner,registered_utc=timestamp,columns=list(columns),
       protocol='zero-expansion-v2-local-frozen-registry',original_shape=list(x.shape))
    if name==KH:
        body['features']=kh_features(x)
        # Explicit authenticated-registry adaptation of unspecified paper encryption.
        body['key_tag']=hmac.new(key,json.dumps(body['features'],sort_keys=True).encode(),'sha256').hexdigest()
        body['encryption']='not implemented; plaintext feature certificate authenticated with HMAC-SHA256; no confidentiality claim'
    elif name==CX:
        bits,diag=cx_features(x,ids,columns,key,len(payload));body['mask']=(bits^payload).tolist();body['length']=len(payload);body['diagnostics']=diag
    else:raise ValueError(name)
    return dict(body,certificate_sha256=hash_json(body))

def verify(x,ids,key,cert,expected,columns,payload,threshold=1.):
    body={k:v for k,v in cert.items() if k!='certificate_sha256'}
    intact=hash_json(body)==cert.get('certificate_sha256')==expected
    if not intact:return dict(accepted=False,certificate_valid=False,feature_score=None,score=None,payload_match=None)
    try:x=validate(x,ids,columns)
    except ValueError:return dict(accepted=False,certificate_valid=True,feature_score=None,score=None,payload_match=None,unsupported=True)
    if list(columns)!=cert['columns']:return dict(accepted=False,certificate_valid=True,feature_score=None,score=None,payload_match=None,schema_match=False)
    if cert['method']==KH:
        current=kh_features(x);eq=current==cert['features']
        auth=hmac.compare_digest(hmac.new(key,json.dumps(cert['features'],sort_keys=True).encode(),'sha256').hexdigest(),cert['key_tag'])
        delta={section:{k:current[section].get(k,0)-cert['features'][section].get(k,0) for k in sorted(set(current[section])|set(cert['features'][section]))} for section in ('digits','lengths','ranges')}
        return dict(accepted=bool(eq and auth),certificate_valid=True,key_authenticated=auth,feature_score=float(eq),score=float(eq and auth),payload_match=None,feature_delta=delta)
    bits,diag=cx_features(x,ids,columns,key,cert['length']);out=bits^np.array(cert['mask'],np.uint8)
    score=float(np.mean(out==payload))
    return dict(accepted=bool(score>=threshold),certificate_valid=True,score=score,feature_score=score,
       payload_match=bool(np.array_equal(out,payload)),message_ber=1-score,decoded_bits=out.tolist(),diagnostics=diag)
