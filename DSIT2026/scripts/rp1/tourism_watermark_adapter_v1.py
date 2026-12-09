"""Numerical message profiles on actual tourism-series monthly observations."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import k1_qim_grouped_v2 as qim
import k1_watermark_adapter as li
import k1_message_extensions_v1 as ext1
import k1_message_extensions_v2 as ext2
from benchmark_contract_v1 import score_information_bits,budget_metrics

CONTEXT='tourism_monthly_v3/S1/history52/normalized-demand'
def credentials():return hashlib.sha256(b'K1-utility-20261114/key').digest(),hashlib.sha256(b'K1-utility-20261114/message').digest()[:8]
def identities(coords,names,start):return [str(names[int(i)])+'/t'+str(start+int(j)) for i,j in coords]
def encode(spec,x,ids,alpha,key,payload):
 parent=spec['parent'];q=np.array([alpha/spec['divisor']]);side={}
 if parent=='QIM-grouped64-v2':
  y=qim.qim_embed(x,ids,['demand_over_training_sd'],key,payload,q,CONTEXT);conversion=x.copy();diag={'aggregation':'mean normalized squared-distance evidence','candidate_scalar_cells':x.size,'selected_scalar_cells':x.size}
 elif parent=='Li-T-lattice64':y,conversion,diag=li.li_embed(x,ids,key,payload,q)
 elif parent in (ext1.AT,ext1.LI):y,conversion,diag=ext1.embed(parent,x,ids,key,payload,q)
 else:y,conversion,side,diag=ext2.embed(parent,x,ids,key,payload,q,np.ones(1))
 return y,conversion,side,diag

def decode(spec,received,ids,alpha,key,side):
 parent=spec['parent'];q=np.array([alpha/spec['divisor']])
 if parent=='QIM-grouped64-v2':result={'bits':qim.qim_extract(received,ids,['demand_over_training_sd'],key,q,CONTEXT)}
 elif parent=='Li-T-lattice64':result={'bits':li.li_extract(received,ids,key,q)}
 elif parent in (ext1.AT,ext1.LI):result=ext1.extract(parent,received,ids,key,q)
 else:result=ext2.extract(parent,received,ids,key,q,np.ones(1),side)
 field=spec['native_field']
 if field not in result:raise ValueError('Missing native output '+field)
 b=np.asarray(result[field]);assert b.shape==(64,) and np.isin(b,[-1,0,1]).all()
 return b.astype(np.int8)

def to_working(history,sd,coords):return (history[coords[:,0],coords[:,1]]/sd[coords[:,0]])[:,None]
def restore(history,sd,coords,values):
 y=history.copy();y[coords[:,0],coords[:,1]]=values[:,0]*sd[coords[:,0]];return y

def checks(original,saved,sd,mask,alpha):
 result=budget_metrics(original.T,saved.T,sd,list(np.flatnonzero(sd>0)),alpha,alpha)
 result['nonnegative']=bool((saved>=0).all());result['finite']=bool(np.isfinite(saved).all())
 result['immutable_cells_unchanged']=bool(np.array_equal(original[~mask],saved[~mask]))
 result['constraints_pass']=result['nonnegative'] and result['finite'] and result['immutable_cells_unchanged']
 result['status']='valid' if result['constraints_pass'] and result['budget_pass'] else 'invalid'
 result['modified_cells']=int(np.count_nonzero(saved!=original));result['all_history_cells']=int(original.size)
 result['eligible_cells']=int(mask.sum());result['modified_fraction']=result['modified_cells']/original.size
 return result
