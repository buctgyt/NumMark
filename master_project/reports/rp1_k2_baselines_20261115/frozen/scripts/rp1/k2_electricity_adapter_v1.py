"""Source-aligned electricity loading/windowing; no model or watermark execution."""
from pathlib import Path
import csv, hashlib, json, zipfile
from datetime import datetime, timedelta, timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/rp1/k2_electricity_task_v1.json'
def load(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def parse_tsf(path):
 headers={}; attrs=[];names=[];starts=[];values=[];in_data=False
 with Path(path).open(encoding='utf-8') as f:
  for line in f:
   line=line.strip()
   if not line or line.startswith('#'):continue
   if line.startswith('@'):
    token,*rest=line[1:].split(' ',1); val=rest[0] if rest else ''
    if token=='attribute':attrs.append(val)
    elif token=='data':in_data=True
    else:headers[token]=val
    continue
   if not in_data:raise ValueError('data before @data')
   name,start,seq=line.split(':',2)
   tokens=seq.split(',')
   if any(t=='?' or not t for t in tokens):raise ValueError('missing values')
   a=np.asarray(tokens,dtype=np.float64)
   if not np.isfinite(a).all():raise ValueError('nonfinite values')
   names.append(name); starts.append(start); values.append(a)
 if len(set(names))!=len(names):raise ValueError('duplicate series names')
 if len(set(map(len,values)))!=1:raise ValueError('unequal lengths')
 return np.stack(values),names,starts,headers,attrs

def training_windows(train,lag,scales=None):
 train=np.asarray(train,dtype=np.float64)
 if scales is None:scales=np.mean(train,axis=1);scales=np.where(scales==0,1.,scales)
 normalized=train/scales[:,None]
 win=np.lib.stride_tricks.sliding_window_view(normalized,lag+1,axis=1)
 x=np.ascontiguousarray(win[:,:,:-1][:,:,::-1].reshape(-1,lag))
 y=np.ascontiguousarray(win[:,:,-1].reshape(-1))
 return x,y,scales

def recursive_forecast(predict,raw_context,scales,horizon):
 # Does not accept test labels or any future observations.
 state=np.asarray(raw_context,dtype=np.float64)[:,::-1]/scales[:,None]
 values=np.empty((len(scales),horizon)); trace=np.empty((horizon,*state.shape))
 for h in range(horizon):
  trace[h]=state
  pred=np.asarray(predict(state),dtype=np.float64).reshape(-1)
  if pred.shape!=(len(scales),) or not np.isfinite(pred).all():raise ValueError('invalid prediction')
  values[:,h]=pred*scales
  state=np.column_stack((pred,state[:,:-1]))
 return values,trace

def reference_forecasts(train,horizon):
 return {name:np.tile(train[:,-period:],(1,int(np.ceil(horizon/period))))[:,:horizon]
         for name,period in [('persistence',1),('seasonal_24',24),('seasonal_168',168)]}

def prepare():
 c=load(CONFIG); base=ROOT/c['data_dir'];out=ROOT/c['output_dir'];out.mkdir(exist_ok=True,parents=True)
 if (base/'manifest.json').exists():
  m=load(base/'manifest.json');assert m['config_sha256']==sha(CONFIG)
  assert all(sha(base/p)==s for p,s in m['files'].items());return m
 src=base/c['dataset']['zip'];assert hashlib.md5(src.read_bytes()).hexdigest()==c['dataset']['zip_md5']
 with zipfile.ZipFile(src) as z:
  assert z.namelist()==[c['dataset']['member']]
  tsf=base/'source'/c['dataset']['member'];tsf.write_bytes(z.read(c['dataset']['member']))
 data,names,starts,head,attrs=parse_tsf(tsf)
 assert data.shape==(c['dataset']['series_count'],c['dataset']['length'])
 assert head['frequency']=='hourly' and head['missing']=='false' and head['equallength']=='true'
 horizon=int(head.get('horizon',c['protocol']['horizon']));assert horizon==168
 assert (data>=0).all(); assert attrs==['series_name string','start_timestamp date']
 lag=c['protocol']['lag'];n_train=data.shape[1]-horizon
 np.save(base/'original.npy',data)
 np.save(base/'train.npy',np.ascontiguousarray(data[:,:n_train]))
 np.save(base/'targets.npy',np.ascontiguousarray(data[:,n_train:]))
 np.save(base/'context.npy',np.ascontiguousarray(data[:,n_train-lag:n_train]))
 scales=np.mean(data[:,:n_train],axis=1);scales=np.where(scales==0,1.,scales);np.save(base/'scales.npy',scales)
 dump(base/'series.json',{'names':names,'start_timestamps':starts,'header':head,'attributes':attrs})
 with (base/'split_manifest.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['series','start_timestamp_original','train_start_index','train_end_exclusive','context_start_index','test_start_index','test_end_exclusive','test_start_timestamp','last_timestamp'])
  for name,start in zip(names,starts):
   d=datetime.strptime(start,'%Y-%m-%d %H-%M-%S')
   w.writerow([name,start,0,n_train,n_train-lag,n_train,data.shape[1],(d+timedelta(hours=n_train)).isoformat(),(d+timedelta(hours=data.shape[1]-1)).isoformat()])
 files=[str(p.relative_to(base)) for p in base.rglob('*') if p.is_file()]
 m={'prepared_at':now(),'config_sha256':sha(CONFIG),'shape':list(data.shape),'train_shape':[len(names),n_train],'test_shape':[len(names),horizon],'window_count':len(names)*(n_train-lag),'horizon_header':head.get('horizon','absent; use external 168'),'missing_count':0,'negative_count':0,'zero_mean_series':int(np.sum(np.mean(data[:,:n_train],axis=1)==0)),
 'files':{p:sha(base/p) for p in files}}
 dump(base/'manifest.json',m);dump(out/'data_checks.json',m)
 print(json.dumps({k:v for k,v in m.items() if k!='files'},ensure_ascii=False),flush=True)
 return m
if __name__=='__main__':prepare()
