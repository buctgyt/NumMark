"""Read-only loading and receiver dispatch for saved numerical-attack products."""
from pathlib import Path
import json,hashlib,sys,importlib
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'src')]
KEY=hashlib.sha256(b'K1-utility-20261114/key').digest()
def read(p):return json.loads((R/p).read_text())
def npz(p):
 with np.load(R/p,allow_pickle=False) as a:return {k:a[k] for k in a.files}
def module(name):return importlib.import_module(name)
def load(c):
 files=[]
 def j(p):files.append(str(p));return read(p)
 def z(p):files.append(str(p));return npz(p)
 def a(p):files.append(str(p));return np.load(R/p,allow_pickle=False)
 p=c['产物目录'];ds=c['数据集'];stage=c['用途阶段'];region=c['区域'];name=c['算法'];impl=c['实现版本']
 reg=next(e for e in read('configs/rp1/benchmark_registry_v1.json')['methods'] if e['id']==impl)
 src=Path(reg['source']).stem;cfgpath=reg.get('config');cfg=j(cfgpath) if cfgpath else None
 rec=j(p+'/protection.json') if (R/p/'protection.json').exists() else j(p+'/result.json')
 bits=int(c['信息位数']);stage='S2' if ds=='Tourism' else stage
 side={}
 for n in ['extraction_side.json','side.json','receiver_certificate.json','receiver.json']:
  if (R/p/n).exists():side=j(p+'/'+n);break
 paths=c['已定位载体文件'].split(' | ');file=paths[0];files.append(file)
 if file.endswith('.csv'):x=module('k1_data_adapter').read_carrier(R/file,j(f"configs/rp1/k1_{'dry_bean' if ds=='Dry Bean' else 'htru2'}_task_v1.json")['data']['features'])
 elif file.endswith('.npz'):x=z(file)['x']
 else:x=a(file)
 v=dict(x=x,side=side,impl=impl,name=name,stage=stage,bits=bits,key=KEY,source=src,rec=rec,files=files,transpose=False)
 if ds in ['Dry Bean','HTRU2']:
  d='dry_bean' if ds=='Dry Bean' else 'htru2';base='reports/rp1_k1_baselines_20261114/'+d+'/data'
  train=z(base+'/train.npz');host=train if stage=='S2' else z(base+'/test.npz');features=j(f'configs/rp1/k1_{d}_task_v1.json')['data']['features']
  sd=train['x'].std(0);cols=[1,7,10,11,12,13,14,15] if d=='dry_bean' else [0,2,3,4,6,7]
  columns=rec.get('mutable_columns',[features[i] for i in cols]);ix=[features.index(f) for f in columns]
  mask=np.zeros(x.shape,bool);mask[:,cols]=sd[cols]>0
  assert x.shape==host['x'].shape
  ids=np.array([d+'/'+str(i) for i in host['row_id']]);q=np.array(rec.get('quantum',.01*sd[ix]/10.5 if name=='Farfoura' else []))
  v.update(route='k1',sd=sd,mask=mask,ix=ix,columns=columns,ids=ids,rawids=host['row_id'],q=q,context=d+'/'+stage,dataset=d)
 elif src=='phimark_source_v1':
  row=next(t for t in cfg['conditions'] if t['id']==Path(p).name)
  valid=a(p+'/valid_mask.npy');creds=j(p+'/private_credentials.json')
  if ds=='Electricity':meta=z('reports/rp1_k2_watermark_s1_20261115_v2_gpu/inputs.npz') if stage=='S1' else z('reports/rp1_k2_training_20261116_v1/public_metadata.npz');sd=meta.get('training_sd',meta.get('sd'));mask=meta['mask'];scale=sd[:,None]
  elif ds=='Tourism':meta=z('reports/rp1_tourism_training_20261116_v1/public_metadata.npz');sd=meta['sd'];mask=meta['mask'];scale=sd[:,None];assert x.shape==a('reports/rp1_tourism_training_20261116_v1/train.npy').shape
  elif ds=='周海温':meta=z('reports/rp1_k3_reconstruction_20261115_v1/baseline/receiver_metadata.npz');sd=meta['sd'];mask=np.ones(x.shape,bool);scale=sd
  else:meta=z('reports/rp1_k4_mhw_20261115_v1/inputs/'+region+'/public_metadata.npz');sd=meta['sd'];mask=np.ones(x.shape,bool);scale=sd
  v.update(route='phi',mask=mask,sd=scale,valid=valid,creds=creds,dataset=row['dataset'])
 else:
  if not cfg:
   cfgpath='configs/rp1/forecast_'+('five' if src=='forecast_five_adapter_v1' else 'four')+'_s1_v1.json';cfg=j(cfgpath)
  specs=cfg.get('conditions');specs=specs if isinstance(specs,list) else cfg.get('methods',[]);spec=next(t for t in specs if t['id']==impl and (not t.get('region') or t['region']==region))
  dataset=cfg.get('dataset',spec.get('dataset'))
  if ds=='日海温':dataset='oisst_v21_daily_'+region
  if ds=='周海温':dataset='oisst_v2_weekly_global_1990_2016'
  v.update(spec=spec,dataset=dataset)
  if ds in ['Electricity','Tourism']:
   if stage=='S1':meta=z('reports/rp1_k2_watermark_s1_20261115_v2_gpu/inputs.npz');sd=meta['training_sd'];mask=meta['mask']
   else:meta=z(cfg['output']+'/public_metadata.npz');sd=meta['sd'];mask=meta['mask']
   v.update(sd=sd[:,None],mask=mask,working_sd=sd)
   if src in ['k2_watermark_adapter_v1','k2_s2_watermark_adapter_v1','tourism_s2_watermark_adapter_v1']:
    coords=np.argwhere(mask)
    if stage=='S1':pub=j('reports/rp1_k2_watermark_s1_20261115_v2_gpu/public_metadata.json');names=pub['customer_names'];start=pub['start_index']
    else:names=[t['series_name'] for t in j(cfg['series_file'])];start=0
    ids=[str(names[int(i)])+'/t'+str(start+int(k)) for i,k in coords]
    v.update(route='forecast_classic',coords=coords,ids=ids)
   else:
    if stage=='S1':params=spec['params'];context=spec['context']
    else:
     pp=j(cfg['output']+'/fixed_adapter_parameters.json');params=pp if src=='task_supplement_adapter_v1' else pp[name];context=cfg['adapter_rules']['key_context']
    v.update(route='panel',params=params,key=hashlib.sha256(KEY+context.encode()).digest())
  elif ds in ['周海温','日海温']:
   if ds=='周海温':meta=z('reports/rp1_k3_reconstruction_20261115_v1/baseline/receiver_metadata.npz')
   else:meta=z('reports/rp1_k4_mhw_20261115_v1/inputs/'+region+'/public_metadata.npz')
   # The supplement saves entity x time; all other sea products save time x entity.
   if src=='task_supplement_adapter_v1':x=x.T.copy();v.update(x=x,transpose=True)
   sd=meta['sd'];v.update(sd=sd,mask=np.ones(x.shape,bool),working_sd=sd,meta=meta,region=region)
   if src in ['k3_reconstruction_v1','k4_mhw_domain_v1']:
    ids=['g'+str(int(g))+('/w' if ds=='周海温' else '/d')+str(int(t)) for t in meta['week_indices' if ds=='周海温' else 't'] for g in meta['sensor_grid' if ds=='周海温' else 'grid']]
    v.update(route='sea_classic',ids=ids)
   else:v.update(route='sea_panel',params=spec['params'],key=hashlib.sha256(KEY+spec['context'].encode()).digest())
 assert v['dataset'] in reg['datasets'] and stage in reg['stages']
 assert np.isfinite(v['x']).all() and v['mask'].shape==v['x'].shape
 assert np.all(np.broadcast_to(v['sd'],v['x'].shape)[v['mask']]>0)
 assert rec.get('recovery',{}).get('ber')==0
 checks=rec.get('input_checks',rec.get('budget',{}))
 for flag in ['budget_pass','constraints_pass','nrmse_budget_pass','per_cell_budget_pass']:
  if flag in checks:assert checks[flag],flag
 if 'complete' in rec.get('embedding',{}):assert rec['embedding']['complete']
 if 'formal_comparison_eligible' in rec:assert rec['formal_comparison_eligible']
 # Preserve native auxiliary content; it may contain original-value-equivalent data.
 return v

def receive(v,y):
 route=v['route'];m=v['impl'];k=v['key'];side=v['side'];name=v['name']
 if route=='k1':
  x=y[:,v['ix']];ids=v['ids'];q=v['q'];cols=v['columns']
  if name=='QIM':native={'bits':module('k1_qim_grouped_v2').qim_extract(x,ids,cols,k,q,v['context'])}
  elif name=='Li-T':native={'bits':module('k1_watermark_adapter').li_extract(x,ids,k,q)}
  elif name in ['ATBaM','Li2005']:native=module('k1_message_extensions_v1').extract(m,x,ids,k,q)
  elif name in ['Zhang2011','Gort2017','Huang2009','DCT2010']:native=module('k1_message_extensions_v2').extract(m,x,ids,k,q,v['sd'][v['ix']],side)
  elif name=='SCPW':native=module('k1_scpw_adapter_v8').extract(x[:,0],v['rawids'],side)
  elif name=='Farfoura':native=module('farfoura_rowwise_v2').extract(x,ids,cols,k,q,side)
  elif name=='PhiMark':native=module('k1_phimark_adapter_v1').extract(x,cols,k,side)
  else:native=module('k1_remaining_adapters_v7').extract(m,x,ids,k,q,v['sd'][v['ix']],.01,side)
 elif route=='phi':
  native=module('watermark.benchmark.phimark_source_v1').extract(y[v['valid']].reshape(-1,1),['value'],v['creds']['key1'],v['creds']['key2'],side)
 elif route=='forecast_classic':
  coords=v['coords'];work=(y[coords[:,0],coords[:,1]]/v['working_sd'][coords[:,0]])[:,None]
  return module(v['source']).decode(v['spec'],work,v['ids'],.01,k,side)
 elif route=='sea_classic':
  work=(y/v['working_sd']).reshape(-1,1)
  if v['source']=='k3_reconstruction_v1':return module(v['source']).decode(v['spec'],work,v['ids'],.01,k,side)
  return module(v['source']).decode(v['spec'],work,v['ids'],.01,v['region'],k,side)
 else:
  x=y.T if route=='sea_panel' else y;mask=v['mask'].T if route=='sea_panel' else v['mask']
  native=module(v['source']).extract(name,x,v['working_sd'],mask,k,v['params'],side)
  if isinstance(native,(list,np.ndarray)):return np.asarray(native)
 from benchmark_contract_v1 import native_information_bits
 return native_information_bits(m,native,v['bits'])
