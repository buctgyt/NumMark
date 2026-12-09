"""Default validation; explicit authorization + frozen inputs required for GPU run."""
from pathlib import Path
import argparse,json,hashlib,os,subprocess,zipfile,time,datetime
ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/rp1/tourism_baseline_v1.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['validate','freeze','run'],nargs='?',default='validate')
    mode=parser.parse_args().mode
    c=json.loads(CONFIG.read_text());out=ROOT/c['output']
    if mode=='run' and not c['execution_authorized']:raise SystemExit('NOT_AUTHORIZED: 本轮仅准备入口，不运行真实训练。')
    out.mkdir(exist_ok=True);data=out/'tsf_data';data.mkdir(exist_ok=True)
    archive=ROOT/c['archive'];assert sha(archive)==c['archive_sha256']
    content=zipfile.ZipFile(archive).read('tourism_monthly_dataset.tsf')
    target=data/'tourism_monthly_dataset.tsf'
    if target.exists():assert target.read_bytes()==content
    else:target.write_bytes(content)
    src=ROOT/c['source_root']
    for name in ['utils','models','experiments']:
        p=out/name
        if not p.exists():p.symlink_to(src/name,target_is_directory=True)
    worker=ROOT/'scripts/rp1/tourism_baseline_worker_v1.py'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8',MXNET_CPU_WORKER_NTHREADS='8',PYTHONHASHSEED=str(c['seed']),TZ='UTC',PYTHONUNBUFFERED='1')
    env['LD_LIBRARY_PATH']=str(ROOT/c['environment']/'lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    env['CUDA_VISIBLE_DEVICES']=c['gpu_uuid']
    env['PATH']=str(ROOT/'.env-rp1-k2-author/bin')+os.pathsep+env['PATH']
    py=ROOT/c['environment']/'bin/python'
    sources=[CONFIG,Path(__file__),worker,archive,target,ROOT/'scripts/rp1/k2_dual_stream_v1.py']
    sources += [p for p in src.rglob('*') if p.is_file() and p.suffix in ('.py','.R')]
    sources += list((ROOT/c['environment']/'lib/python3.7/site-packages/gluonts').rglob('*.py'))
    files={str(p.relative_to(ROOT)):sha(p) for p in sources}
    manifest=out/'run_manifest.json'
    if mode=='freeze':
        assert c['execution_authorized'],'Execution authorization must be recorded before freezing'
        assert json.loads((out/'observed/input_checks_validate.json').read_text())['status']=='PASS'
        validated=json.loads((out/'validation_manifest.json').read_text())
        assert validated['files']=={p:h for p,h in files.items() if p!=str(CONFIG.relative_to(ROOT))},'Revalidate changed sources'
        assert validated['protocol']=={k:v for k,v in c.items() if k not in ('execution_authorized','status')},'Revalidate changed protocol'
        if manifest.exists():assert json.loads(manifest.read_text())['files']==files
        else:dump(manifest,{'files':files,'automatic_retry':False})
        print('FROZEN');return
    if mode=='run':
        assert json.loads(manifest.read_text())['files']==files,'Frozen inputs changed'
        with (out/'started.json').open('x') as f:json.dump({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'automatic_retry':False},f)
    elif (out/'started.json').exists():raise SystemExit('Already started; preserve run and validation artifacts')
    cmd=[str(py),str(worker),mode]
    start=time.monotonic()
    with (out/(mode+'.log')).open('w') as log:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            elapsed=time.monotonic()-start
            dump(out/(mode+'_heartbeat.json'),{'pid':proc.pid,'elapsed_seconds':elapsed,'alive':True})
            if elapsed>(600 if mode=='validate' else c['timeout_seconds']):
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                break
            time.sleep(2)
    dump(out/(mode+'_exit.json'),{'code':proc.returncode,'elapsed_seconds':time.monotonic()-start})
    dump(out/(mode+'_heartbeat.json'),{'pid':proc.pid,'alive':False,'exit_code':proc.returncode})
    if proc.returncode:raise SystemExit('Worker failed; inspect '+str(out/(mode+'.log')))
    if mode=='validate':
        dump(out/'validation_manifest.json',{'files':{p:h for p,h in files.items() if p!=str(CONFIG.relative_to(ROOT))},'protocol':{k:v for k,v in c.items() if k not in ('execution_authorized','status')}})
    print('PASS '+mode)
if __name__=='__main__':main()
