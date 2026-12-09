"""Zhao2024 numerical zero-watermark core, with declared reproducible adaptations.

Source: doi:10.3390/electronics13030655, sections3.2–3.4.
Not a deployed provenance network. Released numeric arrays are never modified.
The certificate contains a lightly modified numeric-character sequence; it is
NOT confidential and can disclose much of the original numerical content.
"""
import base64
import hashlib
import json
import math
import numpy as np

# Stable result ID; presentation uses the paper's descriptive method name.
NAME = 'Zhao2024-RSD-adapted'
PAPER_METHOD_NAME = 'Robust Soliton Distribution-Based Zero-Watermark Scheme for Semi-Structured Power Data'
DISPLAY_NAME = '基于鲁棒孤子分布的零水印方案（数值适配）'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def feature(values, ids, columns):
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Finite numerical matrix required')
    if x.shape!=(len(ids),len(columns)):raise ValueError('Schema shape mismatch')
    if len(set(map(str,ids)))!=len(ids) or len(set(map(str,columns)))!=len(columns):
        raise ValueError('Unique row IDs and column names required')
    # JSON-path pairs avoid underscore collisions; only numerical values become Q.
    order=sorted((json.dumps([str(r),str(c)],ensure_ascii=False),i,j)
                 for i,r in enumerate(ids) for j,c in enumerate(columns))
    return ''.join(format(float(x[i,j]),'.17g') for _,i,j in order).encode('ascii')


def remainder(word):
    word=int(word)
    while word.bit_length()>3:word ^= 0b1011 << (word.bit_length()-4)
    return word


def encode(nibble):
    v=int(nibble)<<3
    return v | remainder(v)


def rsd(k=8,c=.1,delta=.5):
    d=np.arange(1,k+1,dtype=float)
    rho=1/(d*np.maximum(d-1,1));rho[0]=1/k
    R=c*math.sqrt(k)*math.log(k/delta);m=math.floor(k/R)
    tau=np.where(d<m,R/(d*k),0.)
    if 1<=m<=k:tau[m-1]=R*math.log(R/delta)/k
    p=rho+tau
    return p/p.sum()


def packet_plan(key,n,lengths):
    cdf=np.cumsum(rsd());plans=[]
    for i in range(n):
        # Fixed cryptographic counter stream replaces unspecified paper PRNG.
        def h(tag):return hashlib.sha256(key+b'/Zhao2024/'+str(i).encode()+b'/'+tag).digest()
        degree=min(8,int(np.searchsorted(cdf,(int.from_bytes(h(b'degree')[:8],'big')+.5)/2**64))+1)
        neighbors=sorted(range(8),key=lambda j:h(b'edge/'+str(j).encode()))[:degree]
        offset=int.from_bytes(h(b'offset')[:8],'big')%int(lengths[i])
        plans.append((neighbors,offset))
    return plans


def split_feature(q,n):
    lengths=np.full(n,len(q)//n,dtype=int);lengths[:len(q)%n]+=1
    return [bytearray(x) for x in np.split(np.frombuffer(q,dtype=np.uint8),np.cumsum(lengths)[:-1])],lengths


def register(values,ids,columns,key,payload):
    bits=np.asarray(payload,dtype=np.uint8)
    if bits.shape!=(32,) or not np.isin(bits,[0,1]).all():raise ValueError('32 binary message bits required')
    q=feature(values,ids,columns);n=min(128,len(q)//8)
    if n<8:raise ValueError('Insufficient feature characters for8 message blocks and7-bit cyclic packets')
    packets,lengths=split_feature(q,n)
    message=np.packbits(bits.reshape(8,4),axis=1).ravel()>>4
    for packet,(neighbors,offset) in zip(packets,packet_plan(key,n,lengths)):
        block=0
        for j in neighbors:block ^= int(message[j])
        code=encode(block)
        for j in range(7):packet[(offset+j)%len(packet)] ^= (code>>(6-j))&1
    body=dict(method=NAME,version=1,n=n,length=len(q),information_bits=32,
              coded_bits=n*7,block_bits=4,cyclic_generator='1011',rsd_c=.1,rsd_delta=.5,
              character_encoding='ascii .17g float64, lexicographic JSON paths',
              y=base64.b64encode(b''.join(packets)).decode(),
              auxiliary_content='Numerical character sequence with7 LSB positions per packet XORed; original-value information exposed')
    return dict(body,certificate_sha256=digest(body))


def peel(equations,k=8):
    equations=[(set(s),int(v)) for s,v in equations];known={};conflict=False
    for _ in range(k+1):
        reduced=[];changed=False
        for neighbors,v in equations:
            for j in list(neighbors):
                if j in known:v ^= known[j];neighbors.remove(j)
            if not neighbors:
                conflict |= v!=0
            elif len(neighbors)==1:
                j=next(iter(neighbors))
                if j in known:conflict |= known[j]!=v
                else:known[j]=v;changed=True
            else:reduced.append((neighbors,v))
        equations=reduced
        if not changed:break
    return known,conflict


def extract(values,ids,columns,key,certificate,expected_seal):
    return extract_sequence(feature(values,ids,columns),key,certificate,expected_seal)


def extract_sequence(q,key,certificate,expected_seal):
    """Reuse only a candidate's parsed feature sequence, never its expected bits."""
    body={k:v for k,v in certificate.items() if k!='certificate_sha256'}
    valid=digest(body)==expected_seal==certificate.get('certificate_sha256')
    empty=dict(bits=[-1]*32,valid=False,certificate_valid=valid,recovered_bits=0,valid_packets=0,conflict=False)
    if not valid:return dict(empty,reason='certificate_seal_mismatch')
    if len(q)!=certificate['length']:return dict(empty,reason='feature_length_mismatch')
    n=certificate['n'];packets,lengths=split_feature(q,n)
    marked,_=split_feature(base64.b64decode(certificate['y']),n)
    equations=[]
    for a,y,(neighbors,offset) in zip(packets,marked,packet_plan(key,n,lengths)):
        code=0
        for j in range(7):code=(code<<1)|((a[(offset+j)%len(a)]^y[(offset+j)%len(a)])&1)
        if remainder(code)==0:equations.append((neighbors,code>>3))
    known,conflict=peel(equations)
    bits=[-1]*32
    if not conflict:
        for i,value in known.items():bits[4*i:4*i+4]=[(value>>(3-j))&1 for j in range(4)]
    return dict(bits=bits,valid=not conflict,certificate_valid=True,recovered_bits=sum(x>=0 for x in bits),
                valid_packets=len(equations),conflict=bool(conflict),reason='contradictory_packets' if conflict else 'decoded_or_partially_decoded')


def score(decoded,payload):
    bits=np.asarray(decoded['bits']);payload=np.asarray(payload)
    accuracy=float(np.mean(bits==payload))
    return dict(score=accuracy,full_message=bool(decoded['valid'] and np.array_equal(bits,payload)),
                bit_accuracy=accuracy,erased_bits=int(np.sum(bits<0)),observed_bit_errors=int(np.sum((bits>=0)&(bits!=payload))))
