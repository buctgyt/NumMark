"""Read-only provenance/decision audit and representative detector/task replay."""
from pathlib import Path
import argparse, collections, hashlib, hmac, json, sys
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import scientific_expansion_v3 as run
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

def record_audit(p,cfg,audit):
    r=read(p);label=str(p.relative_to(ROOT));did=r['dataset'];phase=r['phase'];name=r['method']
    audit.file(run.CONFIG/f'{did}.json',r['configuration_sha256'],label+': configuration')
    for rel,h in {**r.get('artifacts',{}),**r.get('calibration_records',{})}.items():audit.file(ROOT/rel,h,label+': '+rel)
    audit.check(did==cfg['dataset'] and name in cfg['methods'] and phase in cfg['repeats'],label+': registry')
    row={k:r[k] for k in ('dataset','method','phase','repeat','status')}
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
        audit.check(all(c['phase']=='calibration' and c['configuration_sha256']==r['configuration_sha256'] for c in cal),label+': calibration protocol')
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
    method=run.make_method(name,matrix,ids,a['field_names'],did+'/v3/'+phase,fit,m,budget_ticks=cfg['budget_ticks'],sequence_length=seq,sample_index=times)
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

def d16_constraint_attribution():
    a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=run.context('D16','validation')
    names=a['field_names'].tolist()
    def invalid(x):return (~np.isfinite(x))|(x<lo)|(x>hi)
    rb,pb=invalid(raw),invalid(represented);rows=[]
    for path in sorted((run.OUT/'execution'/'D16').glob('*/validation/r*/record.json')):
        r=read(path)
        if r['status']!='validation_complete_including_failures':continue
        with np.load(path.parent/'candidate.npz',allow_pickle=False) as f:c=f['values']
        cb=invalid(c)
        rows.append(dict(method=r['method'],repeat=r['repeat'],field_constraints_pass=r['field_constraints_pass'],
            raw_violations=int(rb.sum()),represented_violations=int(pb.sum()),watermarked_violations=int(cb.sum()),
            representation_added=int((pb&~rb).sum()),watermark_added_vs_represented=int((cb&~pb).sum()),watermark_repaired=int((pb&~cb).sum()),
            per_field={names[j]:int(cb[:,j].sum()) for j in range(len(names)) if cb[:,j].any()}))
    result=dict(rows=rows,fields=names,
        raw_invalid_examples=[dict(row=int(idx[i]),field=names[j],value=float(raw[i,j])) for i,j in np.argwhere(rb)],
        representation_invalid_examples=[dict(row=int(idx[i]),field=names[j],raw=float(raw[i,j]),represented=float(represented[i,j]),upper=float(hi[j])) for i,j in np.argwhere(pb)],
        configs_with_watermark_added_violation=sum(x['watermark_added_vs_represented']>0 for x in rows),
        configs_without_watermark_added_violation=sum(x['watermark_added_vs_represented']==0 for x in rows))
    write(OUT/'D16_constraint_attribution.json',result)
    return {k:result[k] for k in ('configs_with_watermark_added_violation','configs_without_watermark_added_violation')}

def source_audit(did,audit):
    base=ROOT/'data/raw/scientific_expansion_v3'
    before=len(audit.hashes)
    if did=='D18':
        raw=base/'era5';m=read(raw/'source_manifest.json')
        for rel,v in m['files'].items():audit.file(raw/rel,v['sha256'],'D18 raw '+rel)
        audit.file(raw/'LICENSE',m['license']['sha256'],'D18 raw license')
        audit.file(raw/'regional_grid.npz',m['subset_sha256'],'D18 selected raw grid')
    elif did=='D19':
        raw=base/'camels';m=read(raw/'source_manifest.json')
        for v in m['members']:audit.file(raw/'members'/v['member'],v['sha256'],'D19 raw '+v['member'])
    elif did=='D20':
        raw=base/'ptbxl'
        for v in read(raw/'consumed_file_manifest.json'):audit.file(raw/'official_files'/v['path'],v['sha256'],'D20 raw '+v['path'])
    return len(audit.hashes)-before

def b2mark_domain_audit(configs,audit):
    results=[]
    for did,cfg in configs.items():
        a,m=run.load(did);mask=(a['split']==0)&a.get('eligible',np.ones(len(a['split']),bool))
        train=a['values'][mask].reshape(-1,len(a['field_names']))
        quantum=np.asarray(cfg['phases']['validation']['representation']['quantum'])
        low=np.rint(train.min(0).astype(float)/quantum);high=np.rint(train.max(0).astype(float)/quantum)
        pad=np.maximum((high-low)*.05,32.);expected=np.stack([low-pad,high+pad],axis=1)
        checked=0;legacy=[]
        for p in sorted((run.OUT/'execution'/did/'B2Mark').glob('*/r*/record.json')):
            r=read(p)
            if 'method_parameters' not in r:continue
            observed=np.asarray(r['method_parameters']['domains_ticks'])
            audit.check(np.array_equal(observed,expected),f'{did}/B2Mark/{r["phase"]}/{r["repeat"]}: training-only domain extrema')
            checked+=1;legacy.append(r.get('diagnostics',{}).get('domains_source'))
        results.append(dict(dataset=did,checked_records=checked,actual_domain_source='eligible training split == 0 only',
            expected_domains_ticks=expected.tolist(),legacy_diagnostic_text=sorted(set(legacy)),
            explanation='Inherited development-only diagnostic/identity wording is stale in v3; actual registered parameters are verified against train-only extrema. No development/calibration/validation values are used for domain fitting.'))
    write(OUT/'B2Mark_domain_source_audit.json',results)
    return sum(r['checked_records'] for r in results)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--datasets',nargs='+');parser.add_argument('--skip-replay',action='store_true');parser.add_argument('--allow-incomplete',action='store_true');args=parser.parse_args()
    configs={p.stem:read(p) for p in sorted(run.CONFIG.glob('D*.json')) if not args.datasets or p.stem in args.datasets}
    if not configs:raise RuntimeError('No frozen configurations')
    audit=Audit();rows=[];paths=[];coverage=[];replays=[];source_counts={}
    for did,cfg in configs.items():
        for rel,h in {**cfg['code'],**cfg['files']}.items():audit.file(ROOT/rel,h,f'{did}: frozen {rel}')
        source_counts[did]=source_audit(did,audit)
        for phase,r in cfg['phases'].items():
            audit.file(run.OUT/'baselines'/did/phase/'controls.npz',r['controls_sha256'],f'{did}/{phase}: controls')
        for name in cfg['methods']:
            pp=sorted((run.OUT/'execution'/did/name).glob('*/r*/record.json'));rr=[read(p) for p in pp]
            terminal=any(r['status'] in ('incompatible','execution_error') for r in rr)
            complete=len(rr)==sum(cfg['repeats'].values()) or terminal
            coverage.append(dict(dataset=did,method=name,record_count=len(rr),terminal=terminal,accounted_for=complete))
            if not args.allow_incomplete:audit.check(complete,f'{did}/{name}: incomplete execution')
            for p in pp:
                try:rows.append(record_audit(p,cfg,audit));paths.append(p)
                except Exception as e:audit.errors.append(f'{p.relative_to(ROOT)}: verifier exception {e!r}')
        print('AUDITED',did,'records',len(rows),'errors',len(audit.errors),flush=True)
    if not args.skip_replay:
        valid=[p for p in paths if read(p)['status']=='validation_complete_including_failures'];selected={}
        for name in run.NAMES:
            options=[p for p in valid if read(p)['method']==name]
            if options:options.sort(key=lambda p:(read(p)['dataset']!='D18',str(p)));selected[options[0]]=False
        for did in configs:
            options=[p for p in valid if read(p)['dataset']==did]
            if options:options.sort(key=lambda p:(read(p)['method']!='QIM',str(p)));selected[options[0]]=True
        for p,task in selected.items():
            r=read(p)
            try:replays.append(replay(p,configs[r['dataset']],audit,task))
            except Exception as e:audit.errors.append(f'{p.relative_to(ROOT)}: replay exception {e!r}')
            print('REPLAYED',r['dataset'],r['method'],'task',task,'errors',len(audit.errors),flush=True)
    domain_records=b2mark_domain_audit(configs,audit)
    summary=dict(datasets=list(configs),record_count=len(rows),status_counts=dict(collections.Counter(r['status'] for r in rows)),checks=audit.n,unique_files_hashed=len(audit.hashes),errors=audit.errors,audit_pass=not audit.errors,b2mark_training_domain_records_checked=domain_records,
        accounted_combos=sum(r['accounted_for'] for r in coverage),registered_combos=len(coverage),validation_decisions=sum('threshold' in r for r in rows),representative_detection_replays=len(replays),task_dataset_replays=sum('task_metrics' in r['checks'] for r in replays),raw_source_files_hashed=source_counts,replay_skipped=args.skip_replay,allow_incomplete=args.allow_incomplete)
    if 'D16' in configs:summary['D16_constraint_attribution']=d16_constraint_attribution()
    write(OUT/'summary.json',summary);write(OUT/'record_checks.json',rows);write(OUT/'coverage.json',coverage);write(OUT/'representative_replays.json',replays)
    lines=['# 科学数据扩展 v3 独立复核','',f"数据集 {', '.join(configs)}；记录 {len(rows)}；已核算组合 {summary['accounted_combos']}/{len(coverage)}。",f"完成 {audit.n} 项检查与 {len(audit.hashes)} 个独立文件哈希核查，发现 {len(audit.errors)} 项不一致。",f"独立复算 {summary['validation_decisions']} 项校准阈值、负例成对计数和置信上界判定；代表检测重放 {len(replays)} 项，任务重放 {summary['task_dataset_replays']} 个数据集。",'',
        '全部记录核查配置/成品/校准引用哈希、阴性键派生与阈值判定。代表重放另检查共同支持、原始dtype、预算、字段约束和实际变化数量。检测或约束失败本身是有效结果，不自动记作复核错误。',
        '检测与任务重放使用登记实现；阈值判断算术独立实现。只支持固定成品条件下的错误密钥证据，不是总体误报率或科学用途容差证明。float32存储可带来极小物理单位舍入余量，见representative_replays.json。',
        'B2Mark遗留诊断/身份字符串仍写development domains；本批实际domains_ticks由train split=0的极值生成，已逐记录独立核对。此文字差异不代表使用了开发/校准/验证集拟合，详见B2Mark_domain_source_audit.json。','']
    lines+=['- '+e for e in audit.errors] if audit.errors else ['所有已检查结果一致。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if audit.errors:raise SystemExit(1)
if __name__=='__main__':main()
