"""Fresh candidate-only detector. No payload truth, Original, or embedding state."""
import sys,os,json
from pathlib import Path
import numpy as np
from owb.common import clean
from .methods import AK,TemporalDWT

def main():
    request=json.load(sys.stdin)
    allowed=set(os.environ['OWB_READ_FILES'].split(':'));dirs=os.environ['OWB_READ_DIRS'].split(':');opened=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=str(Path(os.fsdecode(args[0])).resolve());opened.append(p)
            if p not in allowed and not any(p==d or p.startswith(d+'/') for d in dirs):raise PermissionError('read denied '+p)
        if event in ['subprocess.Popen','os.system','socket.connect']:raise PermissionError(event)
    sys.addaudithook(audit)
    if request.get('probe'):
        try:np.load(request['probe'])
        except (PermissionError,OSError):print(json.dumps({'blocked':True}));return
        raise RuntimeError('forbidden access succeeded')
    if set(request)!={'method','candidate','key_hex','config'}:raise ValueError('unexpected request fields')
    cfg=request['config'];name=request['method']
    if name=='AK':
        if set(cfg)!={'schema_path','gamma','xi','alpha'}:raise ValueError('AK config isolation')
        schema=json.loads(Path(cfg['schema_path']).read_text());cfg={**schema,**{k:cfg[k] for k in ['gamma','xi','alpha']}}
        method=AK()
    elif name=='TemporalDWT-QIM':
        if set(cfg)!={'delta'}:raise ValueError('DWT config isolation')
        method=TemporalDWT()
    else:raise ValueError(name)
    candidate=np.load(request['candidate'],mmap_mode='r')
    result=method.detect(candidate,bytes.fromhex(request['key_hex']),cfg);result['python_open_audit']=opened
    print(json.dumps(clean(result),allow_nan=False))
if __name__=='__main__':main()
