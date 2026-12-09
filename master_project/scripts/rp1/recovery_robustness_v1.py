"""Attack frozen recovered products on CoverType only. No embedding/parameter search."""
from pathlib import Path
import sys,copy,hashlib,time,traceback,argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
m,A=u.m,u.A;OUT=u.OUT/'robustness';LEVELS=[10,30,50,70,90];ATTACKS=['delete','update','replace','zero','multifaceted'];MIX={10:(3,3,4),30:(10,10,10),50:(16,16,18),70:(20,20,30),90:(30,30,30)}
ID_METHODS={'Li2005-adapted','Zhang2011-numeric-adapted','ATBaM-adapted','Gort2017-adapted','Huang2009-cluster-adapted','Hu2009-numeric-adapted','Zhou2007-BCH-core-adapted','Sardroudi2010-adapted','DCT2010-relational-adapted'}
# Only native public-ID receivers are remapped. Positional interfaces stay explicitly unsupported for compaction.
DELETE_SUPPORTED=ID_METHODS|{'Shehab','SelfID','QIM','Sion','Ontology-guided','NSHGW'}

def mapping(c,attack,level,t):
 n=len(c['raw']);sig=A.fingerprint(np.asarray(c['idx']));g=np.random.default_rng(int.from_bytes(hashlib.sha256(('recovery-attacks-v1/'+sig+'/'+str(t)).encode()).digest()[:8],'big'));order=g.permutation(n)
 pool=np.flatnonzero(c['a']['split']==1);pool=pool[~np.isin(pool,c['idx'])];donors=g.choice(pool,n,replace=len(pool)<n)
 empty=np.array([],int);d=up=rep=z=empty;k=n*level//100
 if attack=='delete':d=order[:k]
 elif attack=='update':up=order[:k]
 elif attack=='replace':rep=order[:k]
 elif attack=='zero':z=order[:k]
 else:
  nd,nu,nr=MIX[level];width=int(.3*n);d=order[:n*nd//100];up=order[width:width+n*nu//100];rep=order[2*width:2*width+n*nr//100]
 keep=np.flatnonzero(~np.isin(np.arange(n),d));indices=c['idx'].copy();indices[rep]=donors[rep]
 return dict(deleted=d,updated=up,replaced=rep,zeroed=z,keep=keep,donors=donors,indices=indices[keep])
def transform(c,x,z):
 y=x.copy();a=c['a']['values'];y[z['updated']]=a[z['donors'][z['updated']]];y[z['replaced']]=a[z['donors'][z['replaced']]];y[z['zeroed']]=0
 return y[z['keep']]
def clone_receiver(o):
 # Shallow object-tree clone avoids NumericalMethod.__getattr__ deepcopy recursion.
 out=type(o).__new__(type(o));out.__dict__.update(o.__dict__)
 for key in ('inner','method','o'):
  child=o.__dict__.get(key)
  if child is not None and not isinstance(child,(str,int,float)):setattr(out,key,clone_receiver(child))
 for k,v in o.__dict__.items():
  if 'cache' in k: setattr(out,k,{} if isinstance(v,dict) else None)
 return out

def receiver(o,c,z,name):
 out=clone_receiver(o);keep=z['keep'];ids=np.asarray(c['ids']).copy() if 'ids' in c else None
 if ids is not None and len(z['replaced']):
  original=c['a']['row_ids'].astype(str);lookup={str(original[i]):str(v) for i,v in zip(c['idx'],ids)}
  # Preserve the existing ID formatting using an observed exact raw-ID occurrence.
  for k in z['replaced']:
   old=str(original[c['idx'][k]]);new=str(original[z['donors'][k]]);v=str(ids[k])
   if v==old:newid=new
   elif old in v:newid=v.replace(old,new,1)
   else:raise ValueError('Unsupported original ID formatting')
   ids=ids.astype(object);ids[k]=newid
 for node in m.nodes(out):
  if name in ID_METHODS and 'ids' in node.__dict__:node.ids=np.asarray(ids[keep],str)
  if name=='Shehab' and 'pk' in node.__dict__:
   pairs=sorted((hashlib.sha256(str(v).encode()).digest(),i) for i,v in enumerate(ids[keep]))[:node.p['max_rows']]
   node.indices=np.array([i for _,i in pairs],int);node.pk=np.array([np.frombuffer(h[:12],dtype='>u4') for h,_ in pairs],np.uint32)
 return out

def run(row):
 path=OUT/row['method']/'record.json'
 if path.exists() and A.read(path)['status']=='complete' and not (row['method'] in DELETE_SUPPORTED and A.read(path)['unsupported']):return A.read(path)
 start=time.monotonic();result=A.read(path) if path.exists() and A.read(path)['status']=='complete' else dict(method=row['method'],dataset='D24',status='complete',observations=[],unsupported=[],new_embeddings=0)
 result['unsupported']=[v for v in result['unsupported'] if row['method'] not in DELETE_SUPPORTED]
 existing={(v['configuration'],v['repeat'],v['attack'],v['level'],v['attack_seed']) for v in result['observations']}
 try:
  reg,base,c,o,policy=u.selected(row);n=len(c['raw']);x0=m.export(c,c['x'],policy);result.update(input_rows=n,input_sha256=A.fingerprint(c['raw']),indices_sha256=A.fingerprint(c['idx']),message_bits=reg['message_bits'],parameter=reg['parameter'],selected_value=reg['selected_value'],attacks=ATTACKS,levels=LEVELS,attack_seeds=30)
  variants=[('selected',reg['configurations'])]
  if reg['status']=='lower_budget_found':variants.append(('upper',base['checks']))
  for label,recs in variants:
   template=o if label=='selected' else m.build(row,base)[1]
   for i,rec in enumerate(recs):
    w=u.load(ROOT/rec['saved_product'])['values'];side=A.read(ROOT/rec['side_file']);key=bytes.fromhex(rec['key_hex']);msg=bytes.fromhex(rec['payload_hex'])
    none=m.decode(clone_receiver(template),c,m.restored(c,w),side,key,msg);assert none['ber']==0
    if (label,i,'none',0,0) not in existing:result['observations'].append(dict(configuration=label,repeat=i,attack='none',level=0,attack_seed=0,ber=none['ber'],erased_bits=none['erased_bits'],message_bits=none['message_bits']))
    for attack in ATTACKS:
     if attack in ('delete','multifaceted') and row['method'] not in DELETE_SUPPORTED:
      result['unsupported'].append(dict(configuration=label,repeat=i,attack=attack,reason='Native positional decoder has no verified compact-row remapping; no padding or invented IDs',planned_points=150));continue
     for level in LEVELS:
      for t in range(30):
       if (label,i,attack,level,t) in existing:continue
       z=mapping(c,attack,level,t);v=transform(c,w,z);cc=dict(c);cc['x']=c['x'][z['keep']]
       # Existing positional-ID-free algorithms keep their native positional mapping; public ID algorithms receive attacked IDs.
       ro=receiver(template,c,z,row['method']) if row['method'] in DELETE_SUPPORTED else clone_receiver(template)
       begin=time.monotonic()
       try:
        d=m.decode(ro,cc,m.restored(c,v),side,key,msg)
        item=dict(configuration=label,repeat=i,attack=attack,level=level,attack_seed=t,status='evaluated',ber=d['ber'],erased_bits=d['erased_bits'],message_bits=d['message_bits'],remaining_rows=len(v),seconds=time.monotonic()-begin)
       except Exception as e:
        item=dict(configuration=label,repeat=i,attack=attack,level=level,attack_seed=t,status='decoder_failure',ber=None,error=repr(e),remaining_rows=len(v))
        if not (row['method']=='QIM' and 'invalid coded scores' in str(e)):raise
       if t==0:
        clean=transform(c,x0,z);idx=z['indices'];a=c['a'];pp=[u.cover.cover.predict(xx,a['protected'][idx],u.cover.model()) for xx in [clean,v]];mm=[u.cover.cover.metrics(a['target'][idx],p) for p in pp]
        item['paired_task']=dict(clean=mm[0],watermarked=mm[1],macro_f1_drop_pp=100*(mm[0]['macro_f1']-mm[1]['macro_f1']),scope='remaining/replaced rows with same attack; task seed0 only')
       result['observations'].append(item)
    print('ROBUST',row['method'],label,i,len(result['observations']),flush=True)
 except Exception as e:result.update(status='error',error=repr(e),traceback=traceback.format_exc())
 result['seconds']=time.monotonic()-start;u.write(path,result);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--methods',nargs='*');args=p.parse_args();u.setup();pairs={(j['dataset'],j['method']) for j in u.jobs()};rows=[r for r in m.b.rows() if r['dataset']=='D24' and (r['dataset'],r['method']) in pairs and (not args.methods or r['method'] in args.methods)]
 u.write(u.CFG/'robustness.json',dict(attacks=ATTACKS,levels=LEVELS,mix=MIX,randomizations=30,unit='fraction of original rows',update='all ten numeric fields copied from development donor; original ID/label/protected fields retained',replacement='development donor entire record including public ID/label/protected fields',zero='all ten numeric fields set to zero, no repair',deletion='compact rows only for verified native ID receivers; others explicit NA',grouping='input index/hash, number of rows and message bits; no pooling across different supports',fixed='keys/messages/side info/parameter/output precision; native group counts in side preserved; no post-attack embedding',task='seed0 paired attack controls',new_embeddings=0))
 with ProcessPoolExecutor(max_workers=args.workers) as pool:
  for f in as_completed([pool.submit(run,r) for r in rows]):
   x=f.result();print('DONE',x['method'],x['status'],x.get('error',''),flush=True)
