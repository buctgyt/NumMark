"""Compact structural receivers. No missing values are filled or reindexed.

Original array dimensions are schema, not a map of deleted values. Only methods
whose frozen auxiliary data or stable received IDs suffice are admitted here.
"""
import hashlib,math
import numpy as np
import robustness_six_numeric_adapter_v1 as base
from benchmark_contract_v1 import native_information_bits

def receiver_limit(v):
 n=v['name'];r=v['route']
 if n=='QIM':return '原分组依赖完整候选ID集合；本批不新增删前ID登记，不按剩余数据重新分组'
 if n in ['NSHGW','Sion','Dataset-DWT','SDHSW','GAHSW']:
  return '现有适配依赖原始候选顺序、完整窗口或预测邻域；缺少已冻结的公开坐标删除接口'
 if r=='k1' and n in ['WATERMILL','Medical-CP']:
  return '辅助信息按原始记录位置索引，尚无该条件已登记的紧凑接收映射'
 if r in ['panel','sea_panel'] and n=='Shehab':
  return '固定候选抽样索引未随原生辅助信息登记；不能在剩余数据上重新抽样'
 return None

def valid_lengths(v,c):
 if c['数据集']=='Tourism':return base.npz('reports/rp1_tourism_training_20261116_v1/public_metadata.npz')['lengths'].astype(int)
 return np.full(v['x'].shape[0],v['x'].shape[1],int)

def scope(v,c):
 # Same original data/version and stage, independent of watermark method.
 return v['dataset']+'/'+v['stage']+'/'+str(v['x'].shape)

def selections(v,c):
 """Yield public retained coordinates. Prediction panels are ragged flat cells."""
 ds=c['数据集'];shape=v['x'].shape;forecast=ds in ['Electricity','Tourism'];old=v['stage'] in ['S1','S3']
 s=scope(v,c);seedname=v['dataset'] if old else s
 if forecast:
  lens=valid_lengths(v,c);original=int(lens.sum());orders=[]
  for i,n in enumerate(lens):
   # Existing Electricity S1 schedule deletes the same time indices per series.
   tag=seedname if old else seedname+'/entity/'+str(i)
   orders.append(np.array(sorted(range(int(n)),key=lambda j:hashlib.sha256(f'20261112/{tag}/delete/{j}'.encode()).digest())))
  for kind,levels in [('delete_random',[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]),('crop_time',[.9,.8,.7,.6,.5,.4,.3,.2,.1])]:
   for level in levels:
    ix=[]
    for i,n in enumerate(lens):
     k=max(1,math.floor((1-level if kind=='delete_random' else level)*n+1e-9))
     t=np.sort(orders[i][:k]) if kind=='delete_random' else np.arange((n-k)//2,(n-k)//2+k)
     ix.append(i*shape[1]+t)
    yield dict(attack=kind,level=level,flat=np.concatenate(ix).astype(np.int64),original_units=original,unit='时间点')
  return
 axis=0 if ds in ['Dry Bean','HTRU2'] else 1;n=shape[axis]
 order=np.array(sorted(range(n),key=lambda i:hashlib.sha256(f'20261112/{seedname}/delete/{i}'.encode()).digest()))
 for d in [.1,.2,.3,.4,.5,.6,.7,.8,.9,.95]:
  k=max(1,math.floor((1-d)*n+1e-9));rc=[np.arange(shape[0]),np.arange(shape[1])];rc[axis]=np.sort(order[:k])
  yield dict(attack='delete_random',level=d,rows=rc[0],cols=rc[1],original_units=n,unit='记录' if axis==0 else '空间观测位置')
 for q in [.9,.8,.7,.6,.5,.4,.3,.2,.1]:
  n=shape[0];k=max(1,math.floor(q*n+1e-9));rr=np.arange((n-k)//2,(n-k)//2+k)
  yield dict(attack='crop_records_center' if ds in ['Dry Bean','HTRU2'] else 'crop_time',level=q,rows=rr,cols=np.arange(shape[1]),original_units=n,unit='记录' if ds in ['Dry Bean','HTRU2'] else '时间点')
 if ds in ['周海温','日海温']:
  meta=v.get('meta')
  if meta is None:
   meta=base.npz('reports/rp1_k3_reconstruction_20261115_v1/baseline/receiver_metadata.npz') if ds=='周海温' else base.npz('reports/rp1_k4_mhw_20261115_v1/inputs/'+c['区域']+'/public_metadata.npz')
  if ds=='周海温':g=meta['sensor_grid'];gr=g//360;gc=g%360;h,w=180,360
  else:_,gr=np.unique(meta['lat'],return_inverse=True);_,gc=np.unique(meta['lon'],return_inverse=True);h,w=int(gr.max()+1),int(gc.max()+1)
  for q in [.9,.8,.7,.6,.5,.4,.3,.2,.1]:
   hh,ww=math.ceil(math.sqrt(q)*h),math.ceil(math.sqrt(q)*w);lo,le=(h-hh)//2,(w-ww)//2
   cc=np.flatnonzero((gr>=lo)&(gr<lo+hh)&(gc>=le)&(gc<le+ww))
   yield dict(attack='crop_space',level=q,rows=np.arange(shape[0]),cols=cc,original_units=shape[1],unit='空间观测位置',rectangle=[lo,lo+hh,le,le+ww])

def compact(v,sel):
 if 'flat' in sel:return v['x'].ravel()[sel['flat']].copy()
 return v['x'][np.ix_(sel['rows'],sel['cols'])].copy()

def receive(v,y,sel):
 """v is frozen receiver metadata; caller removes source values and scored record."""
 r=v['route'];n=v['name'];side=v['side'];key=v['key'];shape=v['original_shape']
 if r=='k1':
  sub=dict(v);rr=sel['rows'];sub['ids']=v['ids'][rr];sub['rawids']=v['rawids'][rr]
  if n=='SCPW':
   raw=np.asarray(sub['rawids']);ints=raw.astype(np.int64)
   if not np.array_equal(raw.astype(str),ints.astype(str)):raise ValueError('Nonintegral SCPW public primary key')
   out=base.module('k1_scpw_adapter_v8').extract(y[:,v['ix'][0]],ints,side)
   return native_information_bits(v['impl'],out,v['bits'])
  return base.receive(sub,y)
 if 'flat' in sel:
  flat=sel['flat'];values=y;eligible=v['mask'].ravel()[flat]
 else:
  rr,cc=sel['rows'],sel['cols'];flat=(rr[:,None]*shape[1]+cc[None,:]).ravel();values=y.ravel();eligible=v['mask'].ravel()[flat]
 if r=='phi':
  use=v['valid'].ravel()[flat]
  out=base.module('watermark.benchmark.phimark_source_v1').extract(values[use,None],['value'],v['creds']['key1'],v['creds']['key2'],side)
  return native_information_bits(v['impl'],out,v['bits'])
 if r=='forecast_classic':
  # Preserve exact source ID strings; search only original candidate coordinates.
  oldflat=v['coords'][:,0]*shape[1]+v['coords'][:,1];fi=flat[eligible];idx=np.searchsorted(oldflat,fi)
  assert np.array_equal(oldflat[idx],fi)
  names=np.asarray(v['ids'])[idx];work=(values[eligible]/v['working_sd'][fi//shape[1]])[:,None]
  return base.module(v['source']).decode(v['spec'],work,names,.01,key,side)
 if r=='sea_classic':
  names=np.asarray(v['ids'])[flat];work=(values/v['working_sd'][flat%shape[1]])[:,None]
  args=[v['spec'],work,names,.01]
  if v['source']=='k4_mhw_domain_v1':args.append(v['region'])
  return base.module(v['source']).decode(*args,key,side)
 # Panel native adapters use entity x time, including sea transposition.
 if r=='sea_panel':entity=flat%shape[1];time=flat//shape[1];nt=shape[0]
 else:entity=flat//shape[1];time=flat%shape[1];nt=shape[1]
 fi=(entity*nt+time)[eligible];vals=values[eligible]/v['working_sd'][entity[eligible]];p=v['params']
 order=np.argsort(fi);fi=fi[order];vals=vals[order];names=base.module('forecast_five_adapter_v1').ids(fi,nt,p) if 'offsets' in p else None
 if n in ['Hu2009','Zhou2007','Sardroudi2010','SelfID']:
  out=base.module('k1_remaining_adapters_v7').extract(p['parent'],vals[:,None],names,key,np.array([p['quantum']]),np.ones(1),p['alpha'],side['native'])
 elif n=='Farfoura':
  ticks=np.rint(vals/p['quantum'])[:,None]
  out=base.module('farfoura_rowwise_v2').extract(ticks,names,['value'],key,np.ones(1),side['native'])
 elif n=='HGW':
  ticks=np.rint(vals/p['quantum'])[:,None];obj=base.module('forecast_five_adapter_v1').hgw_object(ticks,fi,nt,p)
  out=obj.detect(ticks,key,side['native'])
 elif n=='WATERMILL':
  # Native pair positions and original dimensions are already in frozen side.
  # Resolve received public coordinates, never reconstruct absent values.
  wave=base.module('watermark.literature_v11');pairs=np.asarray(side['pairs'],np.int64).reshape(-1,2);count=len(pairs)
  at=np.searchsorted(fi,pairs);safe=np.minimum(at,max(0,len(fi)-1));valid=(at<len(fi)).all(1)&(fi[safe]==pairs).all(1) if len(fi) else np.zeros(count,bool)
  q=np.rint(vals/p['quantum']).astype(np.int64);j=np.flatnonzero(valid);a=q[at[j,0]]&1;b=q[at[j,1]]&1;ok=a!=b
  bids=wave.rng(key,'coverage2/WATERMILL/balanced-map').permutation(np.arange(count)%64);masks=wave.rng(key,'WATERMILL/payload-mask').integers(0,2,count)
  votes=np.zeros((64,2),int);np.add.at(votes,(bids[j[ok]],(a^masks[j])[ok]),1);return np.asarray(wave.votes_to_bits(votes),int)
 else:raise ValueError('Structural receiver not admitted: '+v['source']+'/'+n)
 return native_information_bits(v['impl'],out,v['bits'])

def receiver_metadata(v):
 return {**{k:x for k,x in v.items() if k not in ['x','rec','files']},'original_shape':v['x'].shape}
