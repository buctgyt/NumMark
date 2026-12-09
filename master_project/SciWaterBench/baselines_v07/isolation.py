import os,sys,json,subprocess,re
from pathlib import Path
from owb.common import PROJECT,ROOT,dump

def detect(name,candidate,key,cfg,folder,label,probe=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    files=[str(Path(candidate).resolve()),str(PROJECT)]
    if 'schema_path' in cfg:files.append(str(Path(cfg['schema_path']).resolve()))
    dirs=[str(Path(sys.base_prefix)/'lib'),str(Path(sys.base_prefix)/'bin'),'/usr','/lib','/lib64','/etc','/sys','/proc','/dev',
          str(PROJECT/'owb'),str(PROJECT/'baselines_v07'),str(ROOT/'src'),str(ROOT/'downstream/sdeim_python/.venv'),
          str(ROOT/'downstream/sdeim_python/src'),str(ROOT/'v2_srp_watermark/src'),str(Path(sys.base_prefix)/'ssl')]
    env=os.environ.copy();env.update(OWB_READ_FILES=':'.join(files),OWB_READ_DIRS=':'.join(dirs),
                                   PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(PROJECT),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    req={'method':name,'candidate':str(candidate),'key_hex':key.hex(),'config':cfg}
    if probe:req['probe']=str(probe)
    trace=folder/(label+'.strace')
    command=['strace','-f','-qq','-s','4096','-e','trace=open,openat','-o',str(trace),'env',
             'LD_PRELOAD='+str(PROJECT/'owb/read_guard.so'),sys.executable,'-m','baselines_v07.worker']
    r=subprocess.run(command,input=json.dumps(req),capture_output=True,text=True,cwd=PROJECT,env=env)
    opened=[];violations=[]
    for line in trace.read_text().splitlines():
        if '= -1' in line:continue
        m=re.search(r'open(?:at)?\([^\"]*"([^\"]+)"',line)
        if not m:continue
        p=Path(m.group(1));p=str((p if p.is_absolute() else PROJECT/p).resolve());opened.append(p)
        if p not in files and not any(p==d or p.startswith(d+'/') for d in dirs):violations.append(p)
    dump(folder/(label+'.audit.json'),{'allowed_data_files':files,'runtime_code_directories':dirs,
        'successful_opens':sorted(set(opened)),'violations':sorted(set(violations)),'returncode':r.returncode,
        'truth_payload_supplied':False,'key_logged':False,'denials':[l for l in r.stderr.splitlines() if 'OWB_DENIED' in l]})
    if r.returncode or violations:raise RuntimeError(f'isolation {label}: {r.stderr[-1500:]} {violations}')
    return json.loads(r.stdout)
