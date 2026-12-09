"""SDHSW original cell-by-consecutive-time matrix mapping for single-channel SST.

Only the outer layout changes; the established integer core and side information
remain intact. Public input is flattened by the unified single-physical-field
interface, then restored to independent cell rows and genuine daily columns.
"""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from watermark.benchmark.common import Incompatible,legacy

class SDHSWTemporal:
    name='SDHSW'
    def __init__(self,values,sequence_length,budget_ticks=10):
        x=np.asarray(values)
        if x.ndim!=2 or x.shape[1]!=1:raise Incompatible('Temporal SDHSW branch requires one physical SST field')
        if sequence_length is None or sequence_length<2 or len(x)%sequence_length:raise Incompatible('Complete genuine per-cell time windows required')
        self.sequence_length=int(sequence_length);self.shape=x.shape;self.information_bits=64
        self.p=dict(quantum=1.,groups=4,frequency=2,information_bits=64,budget_ticks=int(budget_ticks),sequence_length=self.sequence_length,
                    matrix_contract='rows=original cells;columns=genuine consecutive daily times')
        self.capability=dict(literature_id='N11',function='message',original_access=False,
                             identity='SDHSW-original-cell-time-two-layer-v4b',representation='bounded-training-fixed-point-v4',
                             adaptation='Invert unified flattened single-field mapping before established SDHSW core; no synthetic variables')
        self.table(values)
    def table(self,x):
        x=np.asarray(x,float)
        if x.shape!=self.shape or not np.isfinite(x).all() or not np.array_equal(x,np.rint(x)):raise ValueError('Exact complete integer tick array required')
        return x[:,0].reshape(-1,self.sequence_length).astype(np.int64)
    def flatten(self,table):
        table=np.asarray(table)
        if table.shape!=(self.shape[0]//self.sequence_length,self.sequence_length):raise ValueError('Cell-time matrix shape changed')
        return table.reshape(self.shape).astype(float)
    def embed(self,x,key,payload):
        if len(payload)!=8:raise ValueError('Registered64-bit message required')
        bits=np.unpackbits(np.frombuffer(payload,np.uint8));q=self.table(x)
        y,side,diag=legacy('watermark.literature_v9').sdhsw_embed(q,key,bits,4,2)
        diag=dict(diag,original_core='watermark.literature_v9.sdhsw_embed',matrix_mapping='rows=original cells,columns=consecutive daily samples',
                  temporal_matrix_shape=list(q.shape),physical_fields=1,information_bits=64)
        return self.flatten(y),side,diag
    def detect(self,x,key,side,original=None):
        q=self.table(x)
        if list(q.shape)!=list(side['shape']):raise ValueError('Saved SDHSW side information shape mismatch')
        bits,_,_=legacy('watermark.literature_v9').sdhsw_decode_restore(q,key,side)
        return dict(bits=bits.tolist(),valid=True)

def make_method(name,values,ids,names,context,fit_ticks,metadata,budget_ticks=10,sequence_length=None,sample_index=None):
    if name!='SDHSW' or not context.startswith('D04/'):raise Incompatible('Dedicated D04 SDHSW temporal adapter only')
    if list(map(str,names))!=['sst']:raise Incompatible('Only actual single SST field accepted')
    return SDHSWTemporal(values,sequence_length,budget_ticks)
