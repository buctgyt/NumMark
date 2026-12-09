"""Registered K1 numerical profiles; native recovery receives no message truth.

All record-indexed algorithms use canonical public-ID order. No completed
algorithm source is changed, and no post-embedding projection is applied.
"""
from types import SimpleNamespace
import hashlib
import numpy as np
from k1_message_extensions_v1 import ticks
from watermark.benchmark.common import json_value
from watermark.benchmark.coverage_methods import CoverageMethod
from watermark.benchmark.coverage2_methods import NewMethod, BalancedWATERMILL
from watermark.benchmark.coverage3_methods import Method as Fractional
from watermark.benchmark.domain_methods_v5 import HGW, Medical
from watermark.benchmark.recovery_foundations_v1 import ConfigurableShehab
from watermark.benchmark.image_payload_v4 import NumericalImageAdaptation, HU, ZHOU, SARD
from watermark.benchmark.literature_adapters_v8 import SelfIdentifying, digest
from watermark.benchmark import zero_numeric_v2 as cx, zero_rsd_v1 as rsd


def base(method):
    return method.split('-k1-')[0]


def instance(method, a, ids, sd, alpha, fit=None):
    b=base(method); columns=np.array([f'candidate_{j}' for j in range(a.shape[1])])
    ds=SimpleNamespace(values=a, config={'id':'K1/public-ID-order','kind':'csv'},
                       metadata={'row_ids':np.asarray(ids),'column_ids':columns})
    p={'quantum':1.,'budget_ticks':10,'bounds_ticks':[[-2**40,2**40]]*a.shape[1],
       'groups':4,'information_bits':64}
    if b=='Sion': return CoverageMethod(b,p,ds,8)
    if b=='WATERMILL': return BalancedWATERMILL(p,ds,8)
    if b in ('NSHGW','SDHSW'): return NewMethod(b,p,ds,8)
    if b in ('Farfoura-PEE','GAHSW'):
        obj=Fractional(b,p,ds,8)
        if b=='GAHSW':
            # Pair actual attributes in the SAME tuple, not unrelated rows.
            grid=np.arange(a.size).reshape(a.shape)
            obj.blocks=[(f'attributes_{j}_{j+1}',grid[:,j:j+2])
                        for j in range(0,a.shape[1]-1,2)]
        return obj
    if b=='HGW':
        obj=HGW(a,'K1');obj.ix=np.arange(a.size)
        obj.pk=np.array([int.from_bytes(hashlib.sha256(f'{rid}/field/{j}'.encode()).digest()[:8],'big')
                         for rid in ids for j in range(a.shape[1])],np.uint64)
        if len(np.unique(obj.pk))!=a.size: raise ValueError('Public identity collision')
        obj.p['support_scalars']=a.size
        return obj
    if b=='Shehab':
        return ConfigurableShehab(ids,sd,np.full(len(sd),-np.inf),np.full(len(sd),np.inf),
                                  column=0,fraction=alpha,partitions=128,max_sweeps=64,max_rows=len(ids))
    if b=='Medical-CP': return Medical(a,columns.tolist(),'K1/public-ID-order',fit)
    if b in ('Hu2009','Zhou2007','Sardroudi2010'):
        return NumericalImageAdaptation({'Hu2009':HU,'Zhou2007':ZHOU,'Sardroudi2010':SARD}[b],ids)
    if b=='SelfID': return SelfIdentifying()
    raise ValueError(f'Unregistered numerical profile: {method}')


def embed(method,x,ids,key,payload,quantum,sd,alpha,fit=None):
    order=np.argsort(ids,kind='stable');inverse=np.argsort(order)
    ids=np.asarray(ids)[order];x=np.asarray(x)[order];b=base(method)
    if b in ('CuiXu2020','Zhao2024-RSD'):
        columns=[f'candidate_{j}' for j in range(x.shape[1])]
        bb=np.unpackbits(np.frombuffer(payload,np.uint8))
        cert=(cx.register(cx.CX,x,ids,key,'K1-fixed-owner','2026-11-15',columns,bb)
              if b=='CuiXu2020' else rsd.register(x,ids,columns,key,bb))
        return x[inverse],None,json_value(cert),{'carrier_operation':'zero-watermark registration',
            'modified_cells':0,'original_information_bits':len(bb),'extra_ecc_crc':False,
            'auxiliary':('XOR feature mask' if b=='CuiXu2020' else 'original-equivalent numerical character sequence')}
    a=x if b=='Shehab' else ticks(x,quantum)
    obj=instance(method,a,ids,sd,alpha,fit)
    changed,side,diag=obj.embed(a,key,payload)
    diag.update(original_information_bits=len(payload)*8,extra_ecc_crc=False,
                candidate_scalar_cells=a.size,changed_native_cells=int(np.count_nonzero(changed!=a)),
                parameters=getattr(obj,'p',{}),order='stable public IDs; fixed registered field order')
    return ((changed if b=='Shehab' else changed*quantum)[inverse],
            None if b=='Shehab' else (a*quantum)[inverse],json_value(side),json_value(diag))


def extract(method,x,ids,key,quantum,sd,alpha,side):
    order=np.argsort(ids,kind='stable');ids=np.asarray(ids)[order];x=np.asarray(x)[order]
    b=base(method)
    if b=='CuiXu2020':
        body={k:v for k,v in side.items() if k!='certificate_sha256'}
        if cx.hash_json(body)!=side['certificate_sha256']: raise ValueError('Certificate seal mismatch')
        feature,diag=cx.cx_features(x,ids,side['columns'],key,side['length'])
        return {'bits':(feature^np.asarray(side['mask'],np.uint8)).tolist(),'diagnostics':diag}
    if b=='Zhao2024-RSD':
        return rsd.extract(x,ids,[f'candidate_{j}' for j in range(x.shape[1])],key,side,side['certificate_sha256'])
    a=x if b=='Shehab' else ticks(x,quantum)
    if b=='SelfID':
        q,(u,inverse)=SelfIdentifying.components(a)
        idx=np.array([int.from_bytes(digest('piece',int(s))[:4],'big')%32 for s in u])
        groups=idx[inverse].ravel()
        votes=np.bincount(groups,weights=(q.ravel()&1)*2-1,minlength=32)
        counts=np.bincount(groups,minlength=32)
        recovered=np.where((counts==0)|(votes==0),-1,(votes>0).astype(int))
        # Verify the original native check bits against the recovered candidate,
        # never against the true message passed to the independent scorer.
        candidate=np.packbits(np.maximum(recovered,0).astype(np.uint8)).tobytes()
        pc=np.array([digest('pc',int(s),32)[0]&1 for s in u])[inverse].reshape(q.shape)
        mc=np.array([digest('mc',int(s),candidate.hex())[0]&1 for s in u])[inverse].reshape(q.shape)
        return {'bits':recovered.tolist(),'parameter_check':float(np.mean((q>>2&1)==pc)),
                'candidate_message_check':float(np.mean((q>>1&1)==mc)),
                'candidate_complete':bool(np.all(recovered>=0))}
    # Medical extraction only reads beta/eta in the registered auxiliary file.
    obj=instance(method,a,ids,sd,alpha,{})
    return json_value(obj.detect(a,key,side))
