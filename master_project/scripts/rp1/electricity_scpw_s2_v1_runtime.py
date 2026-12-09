"""Shared fail-closed control of Tourism training-purpose jobs."""
from pathlib import Path
import json,hashlib
import numpy as np
from k1_utility_gate_v1 import utility_gate
R=Path(__file__).resolve().parents[2]
CONFIG=R/'configs/rp1/electricity_scpw_s2_v1.json'
def load(p):return json.loads(Path(p).read_text())
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 import uuid,os
 tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+'\n');os.replace(str(tmp),str(p))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def array_hash(x):
 h=hashlib.sha256()
 for row in x:h.update(np.asarray(row,dtype=np.float32).tobytes())
 return h.hexdigest()
def verify_hashes(files):
 for p,h in files.items():
  if sha(R/p)!=h:raise ValueError('Frozen file changed: '+p)
def claim(path,meta):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f:json.dump(meta,f)
def completed_job(job):
 job=Path(job)
 if (job/'completed.json').exists():
  done=load(job/'completed.json');verify_hashes(done['files']);return done
 if (job/'started.json').exists():raise RuntimeError('Started job is incomplete; automatic retry forbidden: '+str(job))
 return None
def validate_request(config,job):
 """Worker independently checks authorization, native gate, hashes and scope."""
 if not config['execution_authorized']:raise PermissionError('Real S2 execution not authorized')
 out=(R/config['output']).resolve();job=Path(job).resolve()
 if job.parent!=out/'jobs':raise ValueError('Job outside registered output')
 verify_hashes(load(out/'run_manifest.json')['files'])
 req=load(job/'request.json')
 source=(R/req['condition']).resolve()
 if source.parent.parent!=out/'conditions':raise ValueError('Condition outside batch')
 record=load(source/'protection.json')
 if not utility_gate(record)['eligible'] or not record.get('native_embedding_complete',False):raise PermissionError('Protection gate closed')
 from benchmark_contract_v1 import require_admission
 require_admission(record['method'],config['dataset'],'S2')
 verify_hashes(record['protected_files'])
 if req['role'] not in ('watermark','conversion'):raise ValueError('Unknown training role')
 allowed=source/('train.npy' if req['role']=='watermark' else 'conversion.npy')
 if (R/req['input']).resolve()!=allowed:raise ValueError('Input does not belong to gated condition')
 if sha(allowed)!=req['input_sha256']:raise ValueError('Input hash changed')
 actual=array_hash(np.load(allowed,mmap_mode='r'))
 if actual!=req['input_float32_sha256'] or job.name!=actual:raise ValueError('Job key does not match training input')
 return req
