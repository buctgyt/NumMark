"""Fresh interpreter: request contains candidate/key/config only, never payload truth."""
import sys,json,os
from pathlib import Path
import numpy as np
from .methods import method
from .common import clean

def main():
    req=json.load(sys.stdin)
    allowed={str(Path(p).resolve()) for p in os.environ['OWB_READ_FILES'].split(':')}
    dirs=[str(Path(p).resolve()) for p in os.environ['OWB_READ_DIRS'].split(':')]
    opens=[]
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)):
            p=str(Path(os.fsdecode(args[0])).resolve());opens.append(p)
            if p not in allowed and not any(p==d or p.startswith(d+'/') for d in dirs):
                raise PermissionError('detector read denied: '+p)
        if event in ('subprocess.Popen','os.system','socket.connect'):raise PermissionError(event)
    sys.addaudithook(audit)
    if req.get('audit_probe'):
        try:
            if req['audit_probe']=='native':
                import netCDF4
                with netCDF4.Dataset(req['forbidden_path']): pass
            else: np.load(req['forbidden_path'])
        except (PermissionError,OSError):
            print(json.dumps({'blocked':True}));return
        raise RuntimeError('forbidden read succeeded')
    if set(req)-{'method','candidate','key_hex','config'}:raise ValueError('unexpected request field')
    config=req['config']
    allowed_config={'strength','indices_path','basis_path'}
    if set(config)-allowed_config:raise ValueError('undeclared detector config')
    candidate=req['candidate'];obj=method(req['method'])
    y=candidate if req['method'] in ('V1','SRP-WM') else np.load(candidate)
    answer=obj.detect(y,bytes.fromhex(req['key_hex']),config)
    answer['python_open_audit']=opens
    print(json.dumps(clean(answer),allow_nan=False))
if __name__=='__main__':main()
