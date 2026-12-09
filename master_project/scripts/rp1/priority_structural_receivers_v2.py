"""Prepared panel receivers for explicit ORIGINAL public-coordinate schemas.
No original values or expected message are accepted. This is not current dataset
attack admission: each dataset must register its original public eligibility mask.
"""
import numpy as np
import task_supplement_capacity_v2 as panel
from watermark import literature_v11 as wave
from watermark.literature_v12 import nshgw_decode

def extract_compact(method,values,flat_ids,original_mask,sd,key,p,side):
 mask=np.asarray(original_mask,bool);v=np.asarray(values,float);ids=np.asarray(flat_ids)
 if mask.ndim!=2 or list(mask.shape)!=side['shape']:raise ValueError('Original public shape mismatch')
 if ids.ndim!=1 or v.shape!=ids.shape or not np.issubdtype(ids.dtype,np.integer):raise ValueError('Values need unique integer original coordinates')
 if len(set(ids.tolist()))!=len(ids) or np.any(ids<0) or np.any(ids>=mask.size) or not np.isfinite(v).all():raise ValueError('Invalid compact observations')
 sd=np.asarray(sd,float)
 if sd.shape!=(len(mask),) or not np.isfinite(sd).all() or (sd<=0).any():raise ValueError('Original public scale required')
 L=int(p['information_bits'])
 if side['information_bits']!=L or side['method']!=method:raise ValueError('Receiver schema mismatch')
 eligible=np.flatnonzero(mask);keep=mask.ravel()[ids];ids=ids[keep];v=v[keep]/sd[ids//mask.shape[1]]
 order=np.argsort(ids);ids=ids[order];v=v[order]
 if method=='NSHGW':
  g=panel.group_map(eligible,key,L);pos=np.searchsorted(eligible,ids)
  assert np.array_equal(eligible[pos],ids)
  out=nshgw_decode(np.rint(v/p['quantum']).astype(np.int64),g[pos],side['native'],L)
  out['received_eligible_units']=len(ids);out['original_eligible_units']=len(eligible);return out
 if method!='Dataset-DWT':raise ValueError('Only the reviewed panel receivers are supported')
 windows=panel.layout(mask)
 if len(windows)!=side['window_count']:raise ValueError('Original window schema mismatch')
 cells,ncoef,bids=wave.dwt_maps((len(windows),8),key,p)
 if p['coefficient_frame']!=2 or ncoef!=4:raise ValueError('Only the frozen 8-point / 2-coefficient frame is supported')
 needed=windows[cells,:8].reshape(-1,4);positions=np.searchsorted(ids,needed);present=positions<len(ids)
 if len(ids):present&=ids[np.minimum(positions,len(ids)-1)]==needed
 else:present[:]=False
 complete=present.all(1);frame_values=v[positions[complete]];ca=(frame_values[:,::2]+frame_values[:,1::2])/np.sqrt(2)
 parity=wave.geometric_index(ca,p['ratio'],p['reference_base'])%2;local=parity.sum(1)>1
 votes=np.zeros((L,2),int);np.add.at(votes,(bids.ravel()[complete],local.astype(int)),1)
 return dict(bits=wave.votes_to_bits(votes),votes=votes.tolist(),received_complete_frames=int(complete.sum()),incomplete_frames_skipped=int((~complete).sum()),original_frames=len(needed),missing_policy='Incomplete coefficient frames contribute no votes; no imputation or regrouping')
