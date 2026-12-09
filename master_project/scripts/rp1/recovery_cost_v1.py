"""Serial one-core timings of frozen successful configurations; no parameter selection."""
from pathlib import Path
import sys,os,time,resource,json,argparse,subprocess,io,signal,traceback,platform
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import recovery_use_update_v1 as u,recovery_robustness_v1 as rob
m,A=u.m,u.A;OUT=u.OUT/'cost'
def plan():
 seen=set();ans=[]
 for did in ['D24','D14','D04']:
  for j in u.jobs():
   if j['dataset']!=did:continue
   if j['method'] in seen and j['method']!='QIM':continue
   ans.append((did,j['method']));seen.add(j['method'])
 assert len(seen)==29
 return ans

def scaled(c,o,n):
 """Native ID methods / stateless QIM only; true validation records, fixed params."""
 name=o.name
 if name not in rob.ID_METHODS|{'QIM'}:raise ValueError('Scale adapter not audited for this method')
 c=dict(c);a=c['a'];allidx=np.flatnonzero((a['split']==3)&a.get('eligible',True));assert n<=len(allidx)
 idx=allidx[:n];oldids=np.asarray(c['ids']).astype(str);rawids=a['row_ids'].astype(str)
 # Public ID formatting remains the source adapter's format.
 old=rawids[c['idx'][0]];template=oldids[0]
 if template==old:ids=rawids[idx]
 elif old in template:ids=np.array([template.replace(old,s,1) for s in rawids[idx]])
 else:raise ValueError('Unsupported ID format')
 raw=a['values'][idx];full=c['rep'].encode(raw);o=rob.clone_receiver(o)
 c.update(raw=raw,idx=idx,ids=ids,ticks=full,represented=c['rep'].decode(full).astype(raw.dtype),x=full.reshape(-1,len(c['names'])))
 if c['_selected_cols'] is not None:c['x']=c['x'][:,c['_selected_cols']]
 for node in m.nodes(o):
  if 'ids' in node.__dict__:node.ids=ids
  if 'rows' in node.__dict__ and name=='QIM':node.rows=ids
  if 'shape' in node.__dict__:
   shape=node.shape
   if len(shape)==2:node.shape=(n,shape[1])
 cm=dict(c);cm['x']=raw.reshape(-1,len(c['names']));c['_metric_context']=cm
 return c,o

def worker(did,name,rep,n,cpu):
 os.sched_setaffinity(0,{cpu});signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('cost cell 180s')));signal.alarm(180)
 dest=OUT/did/name/('native' if n==0 else str(n))/f'r{rep}.json'
 if dest.exists() and A.read(dest)['status']=='complete':return
 r=dict(dataset=did,method=name,timing_repeat=rep,scale_rows=n or None,cpu=cpu,status='complete',threads=1)
 try:
  row=next(x for x in m.b.rows() if x['dataset']==did and x['method']==name)
  t=time.perf_counter();reg,base,c,o,policy=u.selected(row)
  if n:c,o=scaled(c,o,n)
  r['input_and_constructor_seconds']=time.perf_counter()-t
  ref=reg['configurations'][0];key=bytes.fromhex(ref['key_hex']);payload=bytes.fromhex(ref['payload_hex'])
  r.update(input_shape=c['raw'].shape,input_rows=len(c['raw']),input_cells=c['raw'].size,input_bytes=c['raw'].nbytes,input_sha256=A.fingerprint(c['raw']),indices_sha256=A.fingerprint(c['idx']),message_bits=reg['message_bits'],parameter=reg['parameter'],parameter_value=reg['selected_value'],parameters=m.parameters(o))
  t=time.perf_counter();proposal,side,diag=o.embed(c['x'],key,payload);r['embed_seconds']=time.perf_counter()-t
  t=time.perf_counter();saved=m.export(c,proposal,policy);r['export_seconds']=time.perf_counter()-t
  t=time.perf_counter();blob=json.dumps(A.clean(side),separators=(',',':'),allow_nan=False).encode();side=json.loads(blob);buf=io.BytesIO();np.savez_compressed(buf,values=saved);buf.seek(0);saved=np.load(buf,allow_pickle=False)['values'];r['memory_serialization_roundtrip_seconds']=time.perf_counter()-t
  t=time.perf_counter();_,_,dc,do,_=u.selected(row)
  if n:dc,do=scaled(dc,do,n)
  r['receiver_constructor_seconds']=time.perf_counter()-t
  t=time.perf_counter();decoded=m.decode(do,dc,m.restored(dc,saved),side,key,payload);r['extract_seconds']=time.perf_counter()-t
  r.update(ber=decoded['ber'],erased_bits=decoded['erased_bits'],side_bytes=len(blob),output_sha256=A.fingerprint(saved),distortion=m.b.distortion(c['_metric_context'],saved,reference=c['raw']),diagnostics=diag)
  if n==0:
   original=u.load(ROOT/ref['saved_product'])['values'];r['matches_registered_product']=bool(np.array_equal(saved,original));assert r['matches_registered_product'] and decoded['ber']==0
 except Exception as e:r.update(status='error',error=repr(e),traceback=traceback.format_exc())
 finally:signal.alarm(0)
 r['process_peak_RSS_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024;u.write(dest,r);print(did,name,n,rep,r['status'],r.get('ber'),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',nargs=5);p.add_argument('--fixed-only',action='store_true');a=p.parse_args()
 if a.worker:return worker(a.worker[0],a.worker[1],int(a.worker[2]),int(a.worker[3]),int(a.worker[4]))
 u.setup()
 def cpu_sample():
  out={}
  for line in Path('/proc/stat').read_text().splitlines():
   v=line.split()
   if v and v[0].startswith('cpu') and v[0]!='cpu':
    z=list(map(int,v[1:]));out[int(v[0][3:])]=(sum(z),z[3]+z[4])
  return out
 before=cpu_sample();time.sleep(1);after=cpu_sample();cpu=min(os.sched_getaffinity(0),key=lambda k:1-(after[k][1]-before[k][1])/max(1,after[k][0]-before[k][0]));pairs=plan();scale_methods=['QIM','ATBaM-adapted','Li2005-adapted','Huang2009-cluster-adapted','DCT2010-relational-adapted','Sardroudi2010-adapted'];sizes=[512,2048,8192]
 u.write(u.CFG/'cost.json',dict(pairs=pairs,scale_methods=scale_methods,scale_sizes=sizes,cpu=cpu,threads=1,repeats=3,serial=True,python=sys.version,platform=platform.platform(),cpu_model=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),scope='native successful input/configuration groups; no cross-dataset total ranking',timing='fresh subprocess each repeat; constructor/embedding/export/memory serialization/fresh receiver/extraction separated; disk I/O excluded',memory='process high-water RSS including imports and prepared data; not core-only peak',scale='six native scalable message methods, real nested validation subsets; message and selected amplitude fixed; failures reported, no retuning',credential='same existing first key/message for timing, not new recovery repetitions'))
 cells=[(d,n,0) for d,n in pairs]
 if not a.fixed_only:cells += [('D24',n,size) for n in scale_methods for size in sizes]
 for d,n,size in cells:
  for i in range(3):
   dest=OUT/d/n/('native' if size==0 else str(size))/f'r{i}.json'
   if dest.exists() and A.read(dest)['status']=='complete':continue
   proc=subprocess.run([sys.executable,__file__,'--worker',d,n,str(i),str(size),str(cpu)],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),timeout=210,capture_output=True,text=True)
   print(proc.stdout.strip(),proc.stderr[-500:] if proc.returncode else '',flush=True)
if __name__=='__main__':main()
