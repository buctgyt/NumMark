"""CSV adapter for the existing complete Shehab v0.8.3 local reimplementation.

The paper defines keyed partitions, constrained optimization and thresholded
statistics. SHA-256 identity encoding, solver profile and CSV bounds are explicit
local choices. This is not author code or a claim of bit-identical reproduction.
"""
import csv
import hashlib
import importlib.util
import io
from decimal import Decimal
import numpy as np
from .catalog import ROOT
from .codec import parse_csv, decimal_value, MAX_OUTPUT_BYTES
from .storage import InputError, sha

PROTOCOL='shehab-csv-v1'
CORE=ROOT/'SciWaterBench/shehab_v083/method.py'
PROFILE=dict(mesh_initial=.5,mesh_expand=2.,mesh_contract=.5,mesh_cap=1.,max_sweeps=60,
    mesh_tolerance=.0001,improvement_tolerance=1e-12,alpha_f=8.)


def core():
    spec=importlib.util.spec_from_file_location('console_shehab_v083',CORE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def primary_keys(rows,indices,col):
    values=[rows[i][col].strip() for i in indices]
    if any(not v for v in values) or len(set(values))!=len(values):raise InputError('Shehab 标识列须非空且唯一')
    hashes=[hashlib.sha256(b'DataMark/Shehab/ID/'+v.encode()).digest()[:12] for v in values]
    if len(set(hashes))!=len(hashes):raise InputError('标识散列冲突，停止执行')
    return np.array([np.frombuffer(h,dtype='>u4').astype(np.uint32) for h in hashes],dtype=np.uint32).reshape(-1,3)


def encode(raw,*,field,strength,message,key,id_field):
    h,rows,ix=parse_csv(raw)
    if len(ix)>20000 or len(message)>256:raise InputError('Shehab 当前接口上限为 20,000 行和 256 个原始消息位')
    if set(message)!={'0','1'}:raise InputError('Shehab 的阈值拟合要求消息同时包含 0 和 1；不会改写原始消息')
    pk=primary_keys(rows,ix,h.index(id_field));col=h.index(field)
    values=[decimal_value(rows[i][col]) for i in ix];x=np.array([float(v) for v in values])
    groups=max(128,len(message));m=core()
    y,side,log=m.embed(pk,x,np.array([int(b) for b in message]),key.encode(),-strength,strength,PROFILE,m=groups,c=.75,minimum=10)
    budget=Decimal(str(strength));clipped=0
    for i,a,b in zip(ix,values,y):
        if not np.isfinite(b):raise InputError('Shehab 求解器产生非有限数值')
        v=Decimal(str(float(b)));bounded=max(a-budget,min(a+budget,v));clipped+=int(v!=bounded)
        if bounded!=a:rows[i][col]=format(bounded,'f')
    stream=io.StringIO(newline='');w=csv.writer(stream,lineterminator='\n');w.writerow(h);w.writerows(rows)
    output=stream.getvalue().encode();output=(b'\xef\xbb\xbf'+output) if raw.startswith(b'\xef\xbb\xbf') else output
    if len(output)>MAX_OUTPUT_BYTES:raise InputError('水印 CSV 超过执行器上限')
    context=dict(protocol=PROTOCOL,method='Shehab',field=field,id_field=id_field,headers=h,row_count=len(ix),message_length=len(message),
        strength=str(strength),sidecar=side,solver=PROFILE,core_sha256=sha(CORE.read_bytes()),
        id_encoding='SHA256(domain || stripped UTF-8 stable ID), first 96 bits as three uint32be; collisions rejected',
        adaptation='Shehab v0.8.3 local reimplementation; raw field units, no scaling; CSV decimal bound clipping for float roundoff',
        serialization_clips=clipped,partition_count=groups,solver_terminations={t:sum(p['termination']==t for p in log['partitions']) for t in {p['termination'] for p in log['partitions']}},
        extraction_dependencies=['watermarked CSV with stable IDs','key','fitted threshold and partition settings'],
        coding='raw bits; original partition votes; no additional CRC or ECC')
    return output,context


def extract(raw,context,key):
    if context['core_sha256']!=sha(CORE.read_bytes()):raise InputError('Shehab 方法版本与提取上下文不一致')
    h,rows,ix=parse_csv(raw)
    if h!=context['headers']:raise InputError('提取表头不一致')
    pk=primary_keys(rows,ix,h.index(context['id_field']))
    try:x=np.array([float(rows[i][h.index(context['field'])]) for i in ix])
    except ValueError as e:raise InputError('Shehab 提取要求有限数值') from e
    # Entirely deleted input yields no votes, hence all erasures.
    if not len(ix):return [None]*context['message_length']
    return core().detect(pk,x,key.encode(),context['sidecar'])['bits']
