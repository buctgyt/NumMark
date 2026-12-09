import os,sys,subprocess,json,re
from pathlib import Path
from .common import PROJECT,ROOT,dump

def isolated_detect(name,candidate,key,config,audit_dir,label,probe=None):
    audit_dir=Path(audit_dir);audit_dir.mkdir(parents=True,exist_ok=True)
    files=[str(Path(candidate).resolve()),str(PROJECT)]
    for k in ('indices_path','basis_path'):
        if k in config:files.append(str(Path(config[k]).resolve()))
    dirs=[str(Path(sys.base_prefix)/'lib'),str(Path(sys.base_prefix)/'bin'),'/usr','/lib','/lib64','/etc','/sys','/proc','/dev',str(PROJECT/'owb'),str(ROOT/'src'),
          str(ROOT/'v2_srp_watermark/src'),str(ROOT/'downstream/sdeim_python/src'),
          str(ROOT/'downstream/sdeim_python/.venv'),str(ROOT/'.venv')]
    env=os.environ.copy();env.update({'LD_PRELOAD':str(PROJECT/'owb/read_guard.so'),
        'OWB_READ_FILES':':'.join(files),'OWB_READ_DIRS':':'.join(dirs),
        'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(PROJECT),
        'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8'})
    # No truth payload, evaluator state, Original array, or embedding cache serialized.
    request={'method':name,'candidate':str(candidate),'key_hex':key.hex(),'config':config}
    if probe:request.update(probe)
    trace=audit_dir/(label+'.strace')
    command=['strace','-f','-qq','-s','4096','-e','trace=open,openat','-o',str(trace),
             sys.executable,'-m','owb.detect_worker']
    # Inject guard into the child Python only, not strace's own log writer.
    command=command[:-3]+['env','LD_PRELOAD='+env.pop('LD_PRELOAD')]+command[-3:]
    run=subprocess.run(command,input=json.dumps(request),capture_output=True,text=True,cwd=PROJECT,env=env)
    violations=[];opened=[]
    for line in trace.read_text().splitlines():
        if re.search(r'= -1',line):continue
        match=re.search(r'open(?:at)?\([^\"]*"([^\"]+)"',line)
        if not match:continue
        path=match.group(1)
        if not path.startswith('/'):path=str(PROJECT/path)
        p=str(Path(path).resolve());opened.append(p)
        if p not in files and not any(p==d or p.startswith(d+'/') for d in dirs):violations.append(p)
    record={'candidate':str(candidate),'detection_class':'semi-blind' if name=='POD-REF' else 'blind',
            'allowed_data_files':files,'runtime_code_directories':dirs,'successful_opens':sorted(set(opened)),
            'violations':sorted(set(violations)),'native_read_denials':[s for s in run.stderr.splitlines() if 'OWB_DENIED' in s],
            'returncode':run.returncode,'truth_payload_supplied':False,'key_in_audit_log':False}
    dump(audit_dir/(label+'.audit.json'),record)
    if run.returncode or violations:raise RuntimeError(f'detection isolation failure {label}: {run.stderr[-2000:]} violations={violations}')
    return json.loads(run.stdout)
