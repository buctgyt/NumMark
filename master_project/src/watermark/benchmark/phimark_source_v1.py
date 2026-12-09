"""PhiMark fixed-source numerical adapter, not yet a dataset admission.

Source: jecopeng/PhiMark b007f0b761ff2d54cafe9ae1985677dcde915c5c.
The unusual unpadded MD5-byte conversion and native tie-to-one are retained.
No paper-only mechanism is inferred. Registration never modifies the carrier.
"""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np

SOURCE_COMMIT = 'b007f0b761ff2d54cafe9ae1985677dcde915c5c'
METHOD = 'PhiMark-source-v1'
ENCODING = 'finite-float64-.17g; signed-zero=0; UTF-8'
ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / 'third_party/phimark' / SOURCE_COMMIT
CLASSES = ROOT / 'reports/rp1_phimark_preparation_20261115/runtime/classes'


def source_hash(text):
    # Util.getMd5Result converts each digest byte without zero-padding, then
    # parses the concatenation as BigInteger. Standard int(md5.hexdigest(),16)
    # differs when any byte is below 16.
    return int(''.join(format(b, 'x') for b in hashlib.md5(text.encode('utf-8')).digest()),16)


def canonical_table(values, columns, allow_empty=False):
    raw=np.asarray(values)
    if raw.dtype.kind not in 'fiu' or (raw.dtype.kind in 'iu' and np.any(np.abs(raw.astype(object))>2**53)):
        raise ValueError('Finite float64-representable numerical values required')
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=len(columns) or (not allow_empty and not len(x)):
        raise ValueError('Nonempty numerical matrix and aligned columns required')
    if not all(isinstance(c,str) and c for c in columns) or len(set(columns))!=len(columns):
        raise ValueError('Unique nonempty column names required')
    if not np.isfinite(x).all():raise ValueError('NaN/Inf unsupported; no implicit imputation')
    return [[('0' if v==0 else format(float(v),'.17g')) for v in x[:,j]] for j in range(x.shape[1])]


def _length(length):
    if type(length) is not int or length<=0 or length%8:
        raise ValueError('Message length must be a positive multiple of eight; no padding')


def _keys(key1,key2):
    if not all(isinstance(k,str) and k for k in (key1,key2)):raise ValueError('Two nonempty UTF-8 key strings required')


def _parameters(m,e):
    if type(m) is not int or type(e) is not int or not (1<=m<1000 and 1<=e<100):
        raise ValueError('Native Jenetics ranges: m in [1,1000), e in [1,100)')


def partition_masks(strings,m,e,length,key1,key2):
    _parameters(m,e);_length(length);_keys(key1,key2)
    masks=np.zeros((m,length),dtype=np.uint8);counts=[0]*m
    for value in strings:
        first=source_hash(value+key1)
        if first%e:continue
        group=source_hash(key1+str(first))%m
        position=source_hash(key2+str(source_hash(value+key2)))%length
        masks[group,position]=1;counts[group]+=1
    return masks,counts


def _message(bits):
    b=np.asarray(bits)
    if b.ndim!=1 or not np.isin(b,[0,1]).all():raise ValueError('Binary message required')
    _length(len(b));return b.astype(np.uint8)


def register(values, columns, key1, key2, message_bits, parameters):
    """Return message-bound certificate and owner-only diagnostics, no raw data."""
    strings=canonical_table(values,columns);_keys(key1,key2);bits=_message(message_bits)
    if not parameters:raise ValueError('No eligible attributes; registration cannot proceed')
    names=[p['column'] for p in parameters]
    if len(set(names))!=len(names) or any(n not in columns for n in names):raise ValueError('Invalid parameter-column mapping')
    attributes=[];diagnostics=[]
    for p in parameters:
        m,e=p['m'],p['e'];masks,counts=partition_masks(strings[columns.index(p['column'])],m,e,len(bits),key1,key2)
        codes=masks^bits
        attributes.append(dict(column=p['column'],m=m,e=e,codes_hex=[np.packbits(c).tobytes().hex() for c in codes]))
        diagnostics.append(dict(column=p['column'],selected_records=sum(counts),partition_counts=counts,
                                empty_partitions=sum(c==0 for c in counts)))
    side=dict(method=METHOD,source_commit=SOURCE_COMMIT,encoding=ENCODING,information_bits=len(bits),attributes=attributes)
    return side,dict(attributes=diagnostics,modified_cells=0,net_code_bytes=sum(p['m'] for p in parameters)*len(bits)//8)


def validate_certificate(side):
    if set(side)!={'method','source_commit','encoding','information_bits','attributes'}:
        raise ValueError('Certificate schema mismatch; truth/key/data fields forbidden')
    if side['method']!=METHOD or side['source_commit']!=SOURCE_COMMIT or side['encoding']!=ENCODING:
        raise ValueError('Unregistered source or input encoding')
    _length(side['information_bits']);seen=set()
    if not isinstance(side['attributes'],list) or not side['attributes']:raise ValueError('Empty registered attribute set')
    for p in side['attributes']:
        if set(p)!={'column','m','e','codes_hex'}:raise ValueError('Unexpected attribute metadata')
        if not isinstance(p['column'],str) or not p['column'] or p['column'] in seen:raise ValueError('Invalid registered column')
        seen.add(p['column']);_parameters(p['m'],p['e'])
        if not isinstance(p['codes_hex'],list) or len(p['codes_hex'])!=p['m']:raise ValueError('Partition/code mismatch')
        for s in p['codes_hex']:
            if not isinstance(s,str) or len(s)!=side['information_bits']//4 or any(c not in '0123456789abcdef' for c in s):
                raise ValueError('Invalid packed verification code')
    return side


def extract(values, columns, key1, key2, certificate):
    """No truth/reference argument. Native final information bits only."""
    side=validate_certificate(certificate);_keys(key1,key2)
    strings=canonical_table(values,columns,allow_empty=True);length=side['information_bits']
    votes=np.zeros(length,dtype=np.int64);total=0;missing=[];empty=0
    for p in side['attributes']:
        if p['column'] not in columns:
            missing.append(p['column']);continue  # Original Data constructor skips absent columns and their codes.
        masks,counts=partition_masks(strings[columns.index(p['column'])],p['m'],p['e'],length,key1,key2)
        codes=np.array([np.unpackbits(np.frombuffer(bytes.fromhex(c),np.uint8)) for c in p['codes_hex']])
        votes+=(masks^codes).sum(axis=0,dtype=np.int64);total+=p['m'];empty+=sum(c==0 for c in counts)
    # Native source returns 1 on ties, including the zero-surviving-column case.
    bits=(2*votes>=total).astype(np.int8)
    return dict(bits=bits.tolist(),diagnostics=dict(partitions=total,empty_partitions=empty,
                missing_columns=missing,tied_positions=np.flatnonzero(2*votes==total).tolist(),native_tie_value=1))


def java_bridge(request, timeout=180):
    """Pinned native-source oracle / seeded Jenetics bridge; never auto-retries."""
    if not (CLASSES/'PhiMark/SourceBridge.class').exists():
        raise RuntimeError('Compile pinned PhiMark bridge before use')
    with tempfile.TemporaryDirectory(prefix='phimark-bridge-') as temp:
        path=Path(temp)/'request.json';path.write_text(json.dumps(request,ensure_ascii=False),encoding='utf-8')
        result=subprocess.run(['java','-cp',str(CLASSES)+':'+str(VENDOR/'lib/*'),'PhiMark.SourceBridge',str(path)],
                              check=True,capture_output=True,text=True,timeout=timeout)
        return json.loads(result.stdout)


def select_parameters(values, columns, length, seed):
    """One fixed seeded source-objective search per column, no BER feedback."""
    _length(length)
    if type(seed) is not int or not 0<=seed<2**63-len(columns):raise ValueError('Invalid fixed seed')
    strings=canonical_table(values,columns)
    out=java_bridge(dict(operation='select',distinct_counts=[len(set(s)) for s in strings],length=length,seed=seed),timeout=600)
    rows=[dict(column=c,distinct_values=len(set(s)),**r) for c,s,r in zip(columns,strings,out['selected'])]
    parameters=[dict(column=r['column'],m=r['m'],e=r['e']) for r in rows if r['eligible']]
    return parameters,rows
