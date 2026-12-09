"""Read-only provenance/decision audit and representative detector/task replay."""
from pathlib import Path
import argparse, collections, hashlib, hmac, json, sys
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import legacy_uniform_v4 as run
from watermark.benchmark.runner import detect_case
OUT=run.OUT/'review'

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(run.clean(x),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):return set(a)==set(b) and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return bool(np.isclose(a,b,rtol=1e-12,atol=1e-12))
    return a==b

class Audit:
    def __init__(self):self.errors=[];self.n=0;self.hashes={}
    def check(self,x,label):
        self.n+=1
        if not bool(x):self.errors.append(label)
        return bool(x)
    def file(self,p,expected,label):
        p=Path(p)
        if not self.check(p.is_file(),label+': missing'):return False
        if p not in self.hashes:self.hashes[p]=sha(p)
        return self.check(self.hashes[p]==expected,label+': digest')

def accepted(r,t):return bool(r['claim_valid'] and np.isfinite(r['score']) and r['score']>=t)
def decision(rec,cal,cfg):
    scores=[r['unmarked_control']['score'] for r in cal]
    scores.extend(t['score'] for r in cal for t in r['null_trials'])
    threshold=float(np.nextafter(max(scores),np.inf))
    families=collections.defaultdict(list)
    for t in rec['null_trials']:families[t['family']].append(t)
    n=len(families);false=sum(any(accepted(t,threshold) for t in rows) for rows in families.values())
    upper=1. if false==n else float(beta.ppf(.95,false+1,n-false))
    pos,unmarked=accepted(rec['positive'],threshold),accepted(rec['unmarked_control'],threshold)
    return dict(threshold=threshold,positive_accepted=pos,unmarked_correct_key_accepted=unmarked,
        false_families=false,families=n,conditional_false_rate=false/n,conditional_rate_upper=upper,
        conditional_rate_supported=upper<=cfg['false_rate_target'],detection_checks_pass=pos and not unmarked and upper<=cfg['false_rate_target'])

def structural_resolution(path,record,cfg,audit):
    if record['status']!='execution_error':return False
    expected=run.OUT/'execution'/'D04'/'SDHSW'/'development'/'r0'/'record.json'
    resolution=run.OUT/'resolutions'/'D04_SDHSW.json'
    if Path(path)!=expected or not resolution.is_file():return False
    r=read(resolution);conditions=[]
    conditions.append(r.get('dataset')=='D04' and r.get('method')=='SDHSW' and r.get('resolved_status')=='incompatible')
    conditions.append(r.get('original_record')==str(expected.relative_to(ROOT)))
    conditions.append(audit.file(expected,r.get('original_record_sha256'),': structural resolution original record'))
    conditions.append(audit.file(run.CONFIG/'D04.json',r.get('configuration_sha256'),': structural resolution configuration'))
    source=r.get('source_evidence',{})
    conditions.append(source.get('file')=='src/watermark/literature_v9.py' and source.get('function')=='sdhsw_embed')
    conditions.append(audit.file(ROOT/'src/watermark/literature_v9.py',source.get('sha256'),': structural resolution source'))
    shape=cfg['phases']['development']['shape'];actual=[int(np.prod(shape[:-1])),shape[-1]]
    conditions.append(r.get('actual_flattened_input_shape')==actual and actual[1]==1 and r.get('effective_columns')==0)
    conditions.append(record.get('error_type')=='TypeError' and record.get('reason')=='cannot unpack non-iterable NoneType object')
    from watermark.literature_v9 import sdhsw_embed
    try:sdhsw_embed(np.zeros((32,1),np.int64),b'independent-review',np.zeros(64,np.uint8),4,2)
    except Exception as exc:conditions.append(type(exc).__name__=='TypeError' and str(exc)==record['reason'])
    else:conditions.append(False)
    okay=all(conditions);audit.check(okay,': exact evidenced SDHSW single-field structural resolution')
    if okay:audit.file(resolution,sha(resolution),': structural resolution artifact')
    return okay

def record_audit(p,cfg,audit):
    r=read(p);label=str(p.relative_to(ROOT));did=r['dataset'];phase=r['phase'];name=r['method']
    audit.file(run.CONFIG/f'{did}.json',r['configuration_sha256'],label+': configuration')
    for rel,h in {**r.get('artifacts',{}),**r.get('calibration_records',{})}.items():audit.file(ROOT/rel,h,label+': '+rel)
    resolved=structural_resolution(p,r,cfg,audit);audit.check(r['status']!='execution_error' or resolved,label+': unresolved execution error');audit.check(did==cfg['dataset'] and name in cfg['methods'] and phase in cfg['repeats'],label+': registry')
    row={k:r[k] for k in ('dataset','method','phase','repeat','status')};row['resolved_execution_error']=resolved;row['resolved_status']='incompatible' if resolved else r['status']
    audit.check(p==run.OUT/'execution'/did/name/phase/f'r{r["repeat"]}'/'record.json',label+': path identity')
    if r['status'] in ('completed','validation_complete_including_failures'):
        expected_artifacts={str((p.parent/n).relative_to(ROOT)) for n in ('candidate.npz','side.json','prediction.npz')}
        audit.check(expected_artifacts.issubset(r.get('artifacts',{})),label+': required saved artifacts')
        a,_=run.load(did)
        with np.load(p.parent/'candidate.npz',allow_pickle=False) as f:indices=f['indices']
        expected_indices=run.support_indices(did,a,phase)
        audit.check(np.array_equal(indices,expected_indices),label+': exact common support')
        audit.check(r['support_samples']==len(expected_indices),label+': support count')

    if 'null_trials' in r:
        root=hashlib.sha256(cfg['seed'].encode()).digest();families=collections.defaultdict(list)
        for t in r['null_trials']:
            families[t['family']].append(t)
            key=hmac.new(root,f'{did}/{phase}/r{r["repeat"]}/{name}/null/{t["family"]}'.encode(),hashlib.sha256).digest()
            audit.check(hashlib.sha256(key).hexdigest()==t['key_sha256'],label+': null key derivation')
            audit.check(np.isfinite(t['score']),label+': finite null score')
        audit.check(sorted(families)==list(range(cfg['negative_families'][phase])),label+': null family count')
        for rows in families.values():audit.check(len(rows)==2 and {x['input'] for x in rows}=={'marked','unmarked'},label+': paired null family')
    if r['status']=='validation_complete_including_failures':
        paths=[run.OUT/'execution'/did/name/'calibration'/f'r{i}'/'record.json' for i in range(cfg['repeats']['calibration'])]
        audit.check(set(r['calibration_records'])=={str(p.relative_to(ROOT)) for p in paths},label+': exact calibration paths')
        cal=[read(p) for p in paths]
        audit.check(all(c['phase']=='calibration' and c['configuration_sha256']==r['configuration_sha256'] and c['status']=='completed' and c['repeat']==i for i,c in enumerate(cal)),label+': calibration protocol')
        d=decision(r,cal,cfg)
        for k,v in d.items():audit.check(equal(v,r['detection_validation'][k]),label+': decision '+k)
        row.update(d)
    return row

def replay(p,cfg,audit,task=False):
    r=read(p);did,name,phase=r['dataset'],r['method'],r['phase']
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context(did,phase)
    with np.load(p.parent/'candidate.npz',allow_pickle=False) as f:candidate=f['values'];indices=f['indices']
    audit.check(np.array_equal(indices,idx),f'{did}/{name}: support')
    audit.check(candidate.shape==raw.shape and candidate.dtype==raw.dtype,f'{did}/{name}: shape/dtype')
    decoded=np.rint(candidate.astype(float)/rep.quantum).reshape(matrix.shape)
    bound=np.minimum(cfg['budget_ticks'],np.floor(.01*rep.std/rep.quantum+1e-10));delta=abs(decoded-matrix)
    audit.check(bool((delta<=bound).all())==r['budget_pass'],f'{did}/{name}: budget')
    flat=candidate.reshape(-1,candidate.shape[-1]);field_ok=bool(np.isfinite(flat).all() and (flat>=lo).all() and (flat<=hi).all() and (not ints or np.array_equal(flat[:,ints],np.rint(flat[:,ints]))))
    audit.check(field_ok==r['field_constraints_pass'],f'{did}/{name}: field constraints')
    audit.check(int(np.count_nonzero(candidate!=represented))==r['changed_scalar_cells'],f'{did}/{name}: changed scalar count')
    excess=np.maximum(abs(candidate.astype(float)-represented.astype(float))-.01*rep.std,0).reshape(-1,candidate.shape[-1]).max(0)
    method=run.make_method(name,matrix,ids,a['field_names'],did+'/v4/'+phase,fit,m,budget_ticks=cfg['budget_ticks'],sequence_length=seq,sample_index=times)
    side=read(p.parent/'side.json');root=hashlib.sha256(cfg['seed'].encode()).digest();label=f'{did}/{phase}/r{r["repeat"]}'
    key=hashlib.sha256(root+label.encode()+b'/key').digest();payload=hashlib.sha256(root+label.encode()+b'/payload').digest()[:8]
    checks={}
    for kind,values in [('positive',decoded),('unmarked_control',matrix)]:
        observed=detect_case(method,matrix,values,side,key,payload)
        checks[kind]=audit.check(equal(observed,r[kind]),f'{did}/{name}: {kind} detector replay')
    wrong=hmac.new(root,f'{label}/{name}/null/0'.encode(),hashlib.sha256).digest()
    for source,values in [('unmarked',matrix),('marked',decoded)]:
        observed=detect_case(method,matrix,values,side,wrong,payload)
        saved=next(t for t in r['null_trials'] if t['family']==0 and t['input']==source)
        checks['wrong_key_'+source]=audit.check(equal(observed,{k:v for k,v in saved.items() if k not in ('family','input','key_sha256')}),f'{did}/{name}: wrong key {source}')
    if task:
        x=a['values'].copy();x[idx]=candidate;result=run.evaluate(did,x,phase)
        with np.load(p.parent/'prediction.npz',allow_pickle=False) as f:pred=f['prediction']
        checks['task_prediction_exact']=bool(np.array_equal(pred,result['prediction']))
        checks['task_prediction_close']=audit.check(np.allclose(pred,result['prediction'],rtol=1e-12,atol=1e-12),f'{did}: task prediction')
        checks['task_metrics']=audit.check(equal(result['metrics'],r['task_metrics']),f'{did}: task metrics')
        constraints=result.get('task_constraints',result.get('constraints',result.get('domain_diagnostics',{})))
        checks['task_constraints']=audit.check(equal(constraints,r['task_constraints']),f'{did}: task constraints')
    return dict(dataset=did,method=name,source_record=str(p.relative_to(ROOT)),checks=checks,max_physical_rounding_excess_per_field=excess.tolist())


def source_audit(did,audit):
    _,m=run.load(did);sources={}
    for key in ('source_files','legacy_dependencies'):
        if isinstance(m.get(key),dict):sources.update(m[key])
    source=m.get('source',{})
    if isinstance(source,dict) and isinstance(source.get('files'),dict):sources.update(source['files'])
    for manifest in ('source_manifest','source_manifest_path'):
        rel=m.get(manifest)
        if isinstance(rel,str) and (ROOT/rel).is_file():
            sources[rel]=sha(ROOT/rel)
            mm=read(ROOT/rel)
            if isinstance(mm,dict):
                for k in ('source_files','files','legacy_dependencies'):
                    if isinstance(mm.get(k),dict):
                        for rel,v in mm[k].items():
                            if isinstance(v,str) and (ROOT/rel).is_file():sources[rel]=v
                            elif isinstance(v,dict) and 'sha256' in v and (ROOT/rel).is_file():sources[rel]=v['sha256']
    for rel,h in sources.items():
        if isinstance(h,str):audit.file(ROOT/rel,h,did+': raw/legacy '+rel)
        elif isinstance(h,dict) and 'sha256' in h:audit.file(ROOT/rel,h['sha256'],did+': raw/legacy '+rel)
    return len(sources)

def protocol_audit(did,cfg,audit):
    a,m=run.load(did);x=a['values'];names=a['field_names'].astype(str).tolist();ints,lo,hi=run.constraints(m,names)
    train=x[(a['split']==0)&a.get('eligible',np.ones(len(x),bool))].reshape(-1,len(names)).astype(float);sd=train.std(0)
    quantum=np.where(sd>0,sd/1000,1.);quantum[ints]=1.
    native=m.get('native_quantum')
    if native is not None:
        if isinstance(native,dict):native=[native[n] for n in names]
        quantum=np.broadcast_to(native,(len(names),)).astype(float)
    ticklo=np.ceil(lo/quantum);tickhi=np.floor(hi/quantum)
    ticklo=np.where(ticklo*quantum<lo,ticklo+1,ticklo);tickhi=np.where(tickhi*quantum>hi,tickhi-1,tickhi)
    phases={}
    for phase in ('development','calibration','validation'):
        rec=cfg['phases'][phase];p=run.OUT/'baselines'/did/phase/'controls.npz'
        with np.load(p,allow_pickle=False) as f:c=dict(f)
        idx=run.support_indices(did,a,phase);raw=x[idx];expected=np.clip(np.rint(raw/quantum),ticklo,tickhi)
        audit.check(np.array_equal(c['indices'],idx),did+'/'+phase+': common support indices')
        audit.check(np.array_equal(c['ticks'],expected),did+'/'+phase+': independent bounded ticks')
        audit.check(np.array_equal(c['represented'],(expected*quantum).astype(x.dtype)),did+'/'+phase+': represented control')
        audit.check(np.allclose(rec['representation']['quantum'],quantum,rtol=1e-12,atol=0),did+'/'+phase+': training-only quantum')
        audit.check(np.allclose(rec['representation']['training_std'],sd,rtol=1e-12,atol=0),did+'/'+phase+': training-only std')
        rb=int(np.count_nonzero((raw<lo)|(raw>hi)));pb=int(np.count_nonzero((c['represented']<lo)|(c['represented']>hi)))
        audit.check(rb==rec['raw_field_violations'] and pb==rec['represented_field_violations'],did+'/'+phase+': bound counts')
        audit.check(pb==0,did+'/'+phase+': bounded control infeasible')
        raw_task=run.evaluate(did,x,phase);represented_full=x.copy();represented_full[idx]=c['represented'];repr_task=run.evaluate(did,represented_full,phase)
        audit.check(np.array_equal(raw_task['prediction'],c['clean_prediction']),did+'/'+phase+': raw task control replay')
        audit.check(np.array_equal(repr_task['prediction'],c['represented_prediction']),did+'/'+phase+': represented task control replay')
        audit.check(equal(raw_task['metrics'],rec['clean_task']) and equal(repr_task['metrics'],rec['represented_task']),did+'/'+phase+': control metrics replay')
        phases[phase]={'support_rows':len(idx),'raw_field_violations':rb,'represented_field_violations':pb}
    return {'dataset':did,'training_records':len(train),'phases':phases}

def mapping_audit(did,audit):
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context(did,'development')
    result=[];p=matrix.shape[1]
    for name in ('NSHGW','WGTD','Farfoura-PEE','GAHSW','SCPW','PKF','RCV','Dataset-DWT'):
        try:
            method=run.make_method(name,matrix,ids,a['field_names'],did+'/v4/development',fit,m,budget_ticks=10,sequence_length=seq,sample_index=times)
        except run.Incompatible as e:
            result.append({'method':name,'status':'incompatible','reason':str(e)})
            if name=='RCV' and p==1:audit.check(True,did+': single-field RCV rejected')
            continue
        if name=='RCV' and p==1:audit.check(False,did+': single-field RCV accepted')
        if not hasattr(method.method,'blocks'):continue
        meta=method.ds.metadata
        for label,block in method.method.blocks:
            v=np.asarray(block);audit.check(np.all((v>=0)&(v<matrix.size)),did+'/'+name+': in-range coordinates')
            rows=v//p
            if name in ('RCV','Dataset-DWT'):
                # RCV [window,ref/target,time]; DWT [window,time].
                if name=='RCV':
                    audit.check(np.array_equal(rows[:,0],rows[:,1]),did+'/RCV: same physical reference/target times')
                    cols=v%p;expected_ref=list(a['field_names']).index(m['rcv_reference_field']);expected_target=list(a['field_names']).index(m['rcv_target_field'])
                    audit.check(np.all(cols[:,0]==expected_ref) and np.all(cols[:,1]==expected_target),did+'/RCV: declared physical fields');rows=rows[:,0]
                audit.check(np.all(meta['entity'][rows]==meta['entity'][rows[:,:1]]),did+'/'+name+': same-entity windows')
                audit.check(np.all(np.diff(meta['sample_index'][rows],axis=-1)==1),did+'/'+name+': actual contiguous time')
            elif 'sample_index' in meta:
                rows=rows.reshape(-1,2)
                audit.check(np.all(meta['entity'][rows[:,0]]==meta['entity'][rows[:,1]]),did+'/'+name+': same entity pairs')
                audit.check(np.all(meta['sample_index'][rows[:,1]]-meta['sample_index'][rows[:,0]]==1),did+'/'+name+': actual adjacent pairs')
        result.append({'method':name,'status':'checked','blocks':len(method.method.blocks)})
    return {'dataset':did,'methods':result}

def b2mark_domains(configs,audit):
    out=[]
    for did,cfg in configs.items():
        a,m=run.load(did);names=a['field_names'].astype(str).tolist();_,lo,hi=run.constraints(m,names)
        train=a['values'][(a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool))].reshape(-1,len(names))
        quantum=np.asarray(cfg['phases']['validation']['representation']['quantum'])
        lower=np.ceil(lo/quantum);upper=np.floor(hi/quantum)
        lower=np.where(lower*quantum<lo,lower+1,lower);upper=np.where(upper*quantum>hi,upper-1,upper)
        extrema=np.clip(np.rint(np.stack([train.min(0),train.max(0)])/quantum),lower,upper)
        low,high=extrema.min(0),extrema.max(0);pad=np.maximum((high-low)*.05,32.);expected=np.stack([low-pad,high+pad],axis=1)
        checked=0;labels=set()
        for path in (run.OUT/'execution'/did/'B2Mark').glob('*/r*/record.json'):
            r=read(path)
            if 'method_parameters' not in r:continue
            audit.check(np.array_equal(expected,np.asarray(r['method_parameters']['domains_ticks'])),str(path)+': train-only B2 domains')
            checked+=1;labels.add(r.get('diagnostics',{}).get('domains_source',''))
        out.append({'dataset':did,'records':checked,'actual_domain_source':'eligible original training inputs only, encoded on bounded lattice','legacy_diagnostic_text':sorted(labels)})
    return out

def temporal_sdhsw_replacement(audit,allow_incomplete=False,skip_replay=False):
    """Audit one separately frozen true-cell/time adaptation, retaining raw error."""
    global run
    primary=run
    from scripts.rp1.run_sdhsw_temporal_v4b import engine
    alternate=engine();path=alternate.CONFIG/'D04.json';rows=[];replays=[]
    info={'dataset':'D04','method':'SDHSW','replacement_complete':False,'record_count':0,'accounted_for':False}
    if not path.is_file():
        if not allow_incomplete:audit.check(False,'D04 SDHSW temporal replacement configuration missing')
        return info,rows,replays
    run=alternate
    try:
        cfg=read(path)
        audit.check(cfg['version']=='legacy-uniform-v4b-sdhsw-temporal' and cfg['methods']==['SDHSW'],'D04 SDHSW: separate time-adaptation protocol')
        audit.check(cfg['seed']!='rp1-legacy-uniform-v4','D04 SDHSW: independent adaptation key namespace')
        for rel,h in {**cfg['code'],**cfg['files']}.items():audit.file(ROOT/rel,h,'D04 temporal SDHSW: frozen '+rel)
        old=cfg['superseded_generic_adapter_record'];audit.file(ROOT/old['path'],old['sha256'],'D04 SDHSW: retained generic error')
        for phase,r in cfg['phases'].items():audit.file(run.OUT/'baselines/D04'/phase/'controls.npz',r['controls_sha256'],'D04 temporal SDHSW: controls')
        protocol=protocol_audit('D04',cfg,audit)
        a,_=run.load('D04');dates=a['dates']
        audit.check(a['values'].shape[1:]==(464,1),'D04 SDHSW: one genuine measured SST variable')
        audit.check(np.all(np.diff(dates.astype('datetime64[D]').astype(int),axis=1)==1),'D04 SDHSW: genuine daily column order')
        pp=sorted((run.OUT/'execution/D04/SDHSW').glob('*/r*/record.json'))
        for p in pp:rows.append(record_audit(p,cfg,audit))
        observed={(r['phase'],r['repeat']) for r in rows};expected={(ph,i) for ph,n in cfg['repeats'].items() for i in range(n)}
        complete=observed==expected and len(rows)==7 and all(r['status'] in ('completed','validation_complete_including_failures') for r in rows)
        audit.check(observed.issubset(expected) and len(observed)==len(rows),'D04 SDHSW temporal: unique registered phase/repeats')
        if not allow_incomplete:audit.check(complete,'D04 SDHSW temporal: incomplete independent repetition set')
        statement=read(run.OUT/'replacement.json');audit.file(path,statement['configuration_sha256'],'D04 SDHSW: replacement declaration')
        info.update(replacement_complete=complete,accounted_for=complete,record_count=len(rows),configuration_path=str(path.relative_to(ROOT)),configuration_sha256=sha(path),replacement_declaration=statement,protocol=protocol)
        if not skip_replay:
            candidates=[p for p in pp if read(p)['status']=='validation_complete_including_failures']
            if candidates:
                p=candidates[0];a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context('D04','validation')
                method=run.make_method('SDHSW',matrix,ids,a['field_names'],'D04/v4/validation',fit,m,budget_ticks=10,sequence_length=seq,sample_index=times)
                table=method.table(matrix)
                audit.check(np.array_equal(table,ticks[...,0]) and table.shape==(932,464),'D04 SDHSW: exact cell-by-daily-time mapping')
                audit.check(np.array_equal(method.flatten(table),matrix),'D04 SDHSW: layout roundtrip preserves all scalar coordinates')
                side=read(p.parent/'side.json');audit.check(side['shape']==[932,464] and side['cols']==464,'D04 SDHSW: saved original core cell/time side information')
                result=replay(p,cfg,audit,task=True);result['adaptation']='true-cell-time-v4b';replays.append(result)
        print('AUDITED_TEMPORAL_SDHSW','records',len(rows),'complete',complete,'errors',len(audit.errors),flush=True)
    except Exception as e:audit.errors.append('D04 SDHSW temporal replacement audit exception '+repr(e))
    finally:run=primary
    return info,rows,replays

def rescheduling_audit(audit):
    folder=run.OUT/'provenance/parallel_repeat_reschedule';ledger=folder/'interruption.json'
    if not ledger.is_file():return {'present':False}
    data=read(ledger);verified=0;reruns=[]
    for rel,h in data['completed_record_sha256'].items():
        audit.file(ROOT/rel,h,'rescheduling: preserved complete record');verified+=1
    resume=folder/'resume.json'
    if resume.is_file():audit.check(read(resume)['completed_records_unchanged']==verified,'rescheduling: preserved count')
    for old in (folder/'incomplete_artifacts').glob('*/*/*/r*'):
        if not old.is_dir():continue
        current=run.OUT/'execution'/old.relative_to(folder/'incomplete_artifacts')
        result={'path':str(current.relative_to(ROOT)),'checks':{}}
        for filename in ('candidate.npz','prediction.npz'):
            if not (old/filename).is_file():continue
            if not audit.check((current/filename).is_file(),'rescheduling: reproduced '+filename):continue
            with np.load(old/filename,allow_pickle=False) as f:left=dict(f)
            with np.load(current/filename,allow_pickle=False) as f:right=dict(f)
            exact=set(left)==set(right) and all(np.array_equal(left[k],right[k]) for k in left)
            result['checks'][filename]=exact;audit.check(exact,'rescheduling: deterministic archived '+filename)
        if (old/'side.json').is_file() and (current/'side.json').is_file():
            same=equal(read(old/'side.json'),read(current/'side.json'));result['checks']['side.json']=same;audit.check(same,'rescheduling: deterministic archived side')
        reruns.append(result)
    return {'present':True,'preserved_complete_record_hashes_verified':verified,'archived_partial_stage_reproductions':reruns}

def parallel_execution_audit(configs,audit,allow_incomplete=False,skip_replay=False):
    folder=run.OUT/'provenance/parallel_validation_execution';switch=folder/'switch.json'
    info={'present':False,'provenance_records':0,'parallel_AK_records':0,'serial_fallback_records':0};replays=[]
    if not switch.is_file():
        if not allow_incomplete:audit.check(False,'Parallel validation execution switch not recorded')
        return info,replays
    info['present']=True;data=read(switch)
    audit.file(run.OUT/'run_validation_parallel.py',data['orchestration_sha256'],'parallel execution: scheduler source')
    audit.check(data['outer_workers']==8 and data['maximum_parallel_AK_family_processes']==96,'parallel execution: registered process upper bound')
    qa=read(run.OUT/'provenance/parallel_key_trials_ak_only_equivalence.summary.json')
    for path_key,hash_key in [('source','source_sha256'),('tests','tests_sha256'),('case_file','case_file_sha256')]:audit.file(ROOT/qa[path_key],qa[hash_key],'parallel execution: exact-equivalence '+path_key)
    cases=[json.loads(v) for v in (ROOT/qa['case_file']).read_text().splitlines()]
    audit.check(qa['tests_passed']==11 and qa['all_fields_and_order_exactly_equal'] and len(cases)==10 and all(r['exact_dict_and_order_equality'] for r in cases),'parallel execution: verified exact full-dictionary QA')
    for r in cases:
        audit.check(r['implementation']['source_sha256']==qa['source_sha256'],'parallel execution: QA uses actual wrapper')
        audit.check(r['implementation']['worker_processes']==(r['workers'] if r['method']=='AK' else 0),'parallel execution: QA method-specific fallback')
    reference=data['AK_execution']
    audit.file(ROOT/reference['source_path'],reference['source_sha256'],'parallel execution: actual wrapper source')
    audit.file(ROOT/reference['serial_reference_path'],reference['serial_reference_sha256'],'parallel execution: unchanged serial reference')
    audit.file(ROOT/'src/watermark/benchmark/runner.py',reference['detector_and_derivation_source_sha256'],'parallel execution: unchanged detector and derive')
    for rel,h in data['calibration_checkpoints_sha256'].items():
        audit.file(ROOT/rel,h,'parallel execution: immutable calibration checkpoint')
        r=read(ROOT/rel);audit.check(r['phase']=='calibration' and r['status']=='completed' and len(r['null_trials'])==198,'parallel execution: complete calibration before switch')
    log=folder/'calls.jsonl';calls=[json.loads(v) for v in log.read_text().splitlines()] if log.is_file() else []
    proofs=list(folder.glob('D*/*/r*.json'));actual_labels=set();selected={}
    for path in proofs:
        proof=read(path);recpath=ROOT/proof['record_path'];record=read(recpath);execution=proof['execution'];did,name,i=record['dataset'],record['method'],record['repeat']
        audit.file(recpath,proof['record_sha256'],'parallel execution: provenance record')
        audit.file(ROOT/proof['config_path'],proof['configuration_sha256'],'parallel execution: configuration')
        audit.check(record['phase']=='validation' and record['status']=='validation_complete_including_failures','parallel execution: completed validation-only record')
        audit.check(execution['label']==f'{did}/validation/r{i}/{name}/null','parallel execution: actual trial label')
        audit.check(execution['family_count']==199 and execution['returned_rows']==398,'parallel execution: full unchanged trial count')
        audit.check(execution['source_sha256']==qa['source_sha256'],'parallel execution: actual source equals equivalence evidence')
        if name=='AK':
            audit.check(execution['implementation']=='parallel-AK-key-family-v4' and execution['start_method']=='fork' and 1<=execution['worker_processes']<=12,'parallel execution: AK process execution');info['parallel_AK_records']+=1
            selected[(did,i)]=recpath
        else:
            audit.check(execution['implementation']=='original-serial-fallback-v4' and execution['worker_processes']==0,'parallel execution: other methods use original function');info['serial_fallback_records']+=1
        audit.check(any(equal(execution,c) for c in calls),'parallel execution: call log matches per-record provenance');actual_labels.add(execution['label'])
    audit.check(len(calls)==len(proofs) and {c['label'] for c in calls}==actual_labels,'parallel execution: complete one-to-one execution log')
    info.update(provenance_records=len(proofs),call_log_records=len(calls),calibration_checkpoints_verified=len(data['calibration_checkpoints_sha256']),equivalence_summary=qa,
      statement='AK uses a separately recorded process-based execution implementation; other methods use the original serial function. Exact returned dictionaries/order are empirically checked in QA; final recorded decisions are independently recomputed. No claim that the function implementation itself stayed unchanged.')
    if not skip_replay:
        for (did,repeat),p in selected.items():
            result=replay(p,configs[did],audit,task=False);result['execution_implementation']='parallel-AK-key-family-v4; audited with original serial detector';replays.append(result)
    return info,replays

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--datasets',nargs='+');parser.add_argument('--skip-replay',action='store_true');parser.add_argument('--allow-incomplete',action='store_true');args=parser.parse_args()
    configs={p.stem:read(p) for p in sorted(run.CONFIG.glob('D*.json')) if not args.datasets or p.stem in args.datasets}
    audit=Audit();rows=[];paths=[];coverage=[];replays=[];protocols=[];mappings=[];sources={}
    if not configs:raise RuntimeError('No frozen configurations')
    for did,cfg in configs.items():
        audit.check(cfg['dataset']==did and cfg['version']=='legacy-uniform-v4',did+': configuration identity')
        audit.check(cfg['methods']==list(run.NAMES),did+': exact registered methods')
        audit.check(cfg['repeats']=={'development':1,'calibration':3,'validation':3},did+': phase repetition protocol')
        audit.check(cfg['negative_families']=={'calibration':99,'validation':199} and cfg['false_rate_target']==.05,did+': negative-family protocol')
        for rel,h in {**cfg['code'],**cfg['files']}.items():audit.file(ROOT/rel,h,did+': frozen '+rel)
        for phase,r in cfg['phases'].items():audit.file(run.OUT/'baselines'/did/phase/'controls.npz',r['controls_sha256'],did+'/'+phase+': controls hash')
        try:
            sources[did]=source_audit(did,audit);protocols.append(protocol_audit(did,cfg,audit));mappings.append(mapping_audit(did,audit))
        except Exception as e:audit.errors.append(did+': input protocol audit exception '+repr(e))
        for name in cfg['methods']:
            pp=sorted((run.OUT/'execution'/did/name).glob('*/r*/record.json'));rr=[read(p) for p in pp]
            expected=[(ph,i) for ph,n in cfg['repeats'].items() for i in range(n)]
            observed={(r['phase'],r['repeat']) for r in rr};terminal=[r for r in rr if r['status'] in ('incompatible','execution_error')]
            complete=len(rr)==len(expected) and all(r['status'] in ('completed','validation_complete_including_failures') for r in rr)
            accounted=complete or bool(terminal)
            audit.check(len(observed)==len(rr) and observed.issubset(set(expected)),did+'/'+name+': expected unique phases/repeats')
            if not args.allow_incomplete:audit.check(accounted,did+'/'+name+': incomplete execution')
            coverage.append(dict(dataset=did,method=name,record_count=len(rr),terminal_status=[r['status'] for r in terminal],accounted_for=accounted,complete=complete))
            for path in pp:
                try:rows.append(record_audit(path,cfg,audit));paths.append(path)
                except Exception as e:audit.errors.append(str(path.relative_to(ROOT))+': record audit exception '+repr(e))
        print('AUDITED',did,'records',len(rows),'errors',len(audit.errors),flush=True)
    if not args.skip_replay:
        valid=[p for p in paths if read(p)['status']=='validation_complete_including_failures'];selected={}
        for name in run.NAMES:
            options=sorted((p for p in valid if read(p)['method']==name),key=lambda p:(read(p)['dataset']!='D09',str(p)))
            if options:selected[options[0]]=False
        for did in configs:
            options=sorted((p for p in valid if read(p)['dataset']==did),key=lambda p:(read(p)['method']!='QIM',str(p)))
            if options:selected[options[0]]=True
        for path,task in selected.items():
            rec=read(path)
            try:replays.append(replay(path,configs[rec['dataset']],audit,task))
            except Exception as e:audit.errors.append(str(path.relative_to(ROOT))+': replay exception '+repr(e))
            print('REPLAYED',rec['dataset'],rec['method'],'task',task,'errors',len(audit.errors),flush=True)
    replacement,replacement_rows,replacement_replays=temporal_sdhsw_replacement(audit,args.allow_incomplete,args.skip_replay)
    rows.extend(replacement_rows);replays.extend(replacement_replays)
    for combo in coverage:
        if combo['dataset']=='D04' and combo['method']=='SDHSW':
            combo.update(generic_record_count=combo['record_count'],record_count=replacement['record_count'],complete=replacement['replacement_complete'],accounted_for=replacement['accounted_for'],replacement='true-cell-time-v4b')
    domains=b2mark_domains(configs,audit)
    rescheduling=rescheduling_audit(audit)
    parallel_execution,parallel_replays=parallel_execution_audit(configs,audit,args.allow_incomplete,args.skip_replay)
    replays.extend(parallel_replays)
    full_registry=set(configs)==set(run.IDS) and len(coverage)==126
    complete=all(r['accounted_for'] for r in coverage)
    summary={'datasets':list(configs),'record_count':len(rows),'replacement_records':len(replacement_rows),'superseded_generic_records':int(replacement['replacement_complete']),'current_record_count':len(rows)-int(replacement['replacement_complete']),'status_counts':dict(collections.Counter(r['status'] for r in rows)),
      'checks':audit.n,'unique_files_hashed':len(audit.hashes),'errors':audit.errors,'audit_pass':bool(not audit.errors and complete and full_registry and not args.skip_replay),
      'registered_combos':len(coverage),'accounted_combos':sum(r['accounted_for'] for r in coverage),'complete_combos':sum(r['complete'] for r in coverage),
      'full_126_registry':full_registry,'pending_combos':sum(not r['accounted_for'] for r in coverage),
      'validation_decisions':sum('threshold' in r for r in rows),'detection_pass':sum(r.get('detection_checks_pass',False) for r in rows),
      'effective_structural_incompatible_combos':sum(bool(c['terminal_status']) and c.get('replacement')!='true-cell-time-v4b' for c in coverage),'sdhsw_temporal_replacement_complete':replacement['replacement_complete'],'raw_execution_errors':sum(r['status']=='execution_error' for r in rows),'resolved_execution_errors':sum(r.get('resolved_execution_error',False) for r in rows),'unresolved_execution_errors':sum(r['status']=='execution_error' and not r.get('resolved_execution_error',False) for r in rows),'representative_detection_replays':len(replays),'task_dataset_replays':len({r['dataset'] for r in replays if 'task_metrics' in r['checks']}),'task_replays':sum('task_metrics' in r['checks'] for r in replays),
      'raw_legacy_sources_hashed':sources,'parallel_AK_execution_records':parallel_execution['parallel_AK_records'],'serial_execution_fallback_records':parallel_execution['serial_fallback_records'],'preserved_records_verified_after_rescheduling':rescheduling.get('preserved_complete_record_hashes_verified',0),'replay_skipped':args.skip_replay,'allow_incomplete':args.allow_incomplete}
    for name,value in [('summary',summary),('record_checks',rows),('coverage',coverage),('representative_replays',replays),('input_protocols',protocols),('method_mapping',mappings),('B2Mark_domain_source_audit',domains),('SDHSW_temporal_replacement',replacement),('rescheduling',rescheduling),('parallel_execution',parallel_execution)]:write(OUT/(name+'.json'),value)
    lines=['# 历史数据统一评测 v4 独立复核','',f"登记组合 {len(coverage)}，已核算 {summary['accounted_combos']}，待完成 {summary['pending_combos']}；正式验证记录 {summary['validation_decisions']}。",f"已执行 {audit.n} 项检查，核对 {len(audit.hashes)} 个独立文件，发现 {len(audit.errors)} 项不一致。",f"代表检测重放 {len(replays)} 项；任务重放 {summary['task_dataset_replays']} 个数据集；最终复核通过：{summary['audit_pass']}。",'',
      '核查覆盖冻结源码/配置/成品/校准记录哈希、阴性键派生及成对统计、独立阈值与置信上界、训练集网格拟合、共同支持、有界表示、真实实体时间关系及单字段RCV边界。',
      '检测失败和任务变化作为有效实验结果保留。原始执行异常单独计数；仅D04/SDHSW有独立最小重放、源码/配置/原始记录哈希证据的单字段结构限制可登记为已解决不兼容，原异常记录保留。未解决异常、记录不一致和未完成组合不能标记最终通过。',
      'D04/SDHSW原generic布局异常仅表示该布局实现限制；独立v4b适配恢复932个真实格点×464个真实连续日的矩阵，不添加物理字段，当前组合采用独立完整重复集，旧异常及原结构诊断仍保留；新旧重复不合并。',
      '尾部AK验证使用单独登记的按负例键族分进程执行实现；其完整dict及顺序与原串行函数通过多组小样本对照，其他方法直接调用原函数。记录实际wrapper/调度/QA源码哈希与进程数，并用原串行检测器重放代表正式成品。执行实现确有调整，不声称函数实现未变。',
      'B2Mark遗留domains_source字符串可能写development-only；实际参数逐记录按本批训练集极值核查，见B2Mark_domain_source_audit.json。',
      '固定成品的错误密钥条件统计不等同总体误报率；未注册科学用途容差时不据此给出通用可用/不可用标签。','']
    lines+=['- '+e for e in audit.errors] if audit.errors else ['当前已检查内容一致；是否全部完成以audit_pass和pending_combos为准。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2,ensure_ascii=False),flush=True)
    if audit.errors or (not args.allow_incomplete and not summary['audit_pass']):raise SystemExit(1)
if __name__=='__main__':main()
