"""Only the authorized MVP: no attacks, no Protocol B, no LSTM imports."""
import csv,gc,json,os,platform,secrets,time,unittest,io,sys
from pathlib import Path
import numpy as np
import scipy
from .common import ROOT,PROJECT,dump,sha,clean
from .data import OISSTDatasetAdapter,save_legacy_nc
from .methods import method
from .keys import derived_key
from .payload import evaluate
from .metrics import distortion,level1,pod_fit,representation,diagnostics,area_weights
from .isolation import isolated_detect

METHODS=['NW','SS','QIM','POD-REF','V1','SRP-WM']

def choose(records,target=.001,lo=.00095,hi=.00105,cap=.01):
    feasible=[r for r in records if r.get('max_abs',float('inf'))<=cap and np.isfinite(r.get('RMSE',float('inf')))]
    if not feasible:return None,'infeasible'
    best=min(feasible,key=lambda r:(abs(r['RMSE']-target),r['strength']))
    return best, 'matched' if lo<=best['RMSE']<=hi else 'unmatched'

def save_fit(folder,fit,state):
    folder.mkdir(parents=True,exist_ok=True)
    for key,value in {**fit,**state}.items():np.save(folder/(key+'.npy'),value)

def csv_write(path,rows,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(clean(v)) if isinstance(v,(dict,list)) else clean(v) for k,v in r.items()})

def metric_rows(method_name,node,prefix=''):
    rows=[]
    if isinstance(node,dict):
        for k,v in node.items():rows+=metric_rows(method_name,v,prefix+'.'+k if prefix else k)
    else:
        unit='dimensionless'
        if any(t in prefix for t in ['temporal_mean','std_difference','monthly_climatology']):unit='degC'
        if 'variance_difference' in prefix or 'PSD' in prefix or 'power' in prefix:unit='degC^2'
        if 'angle' in prefix:unit='degrees'
        if 'singular_values' in prefix:unit='degC (unscaled matrix singular value)'
        if 'frequency' in prefix:unit='cycles/week'
        rows.append({'Method':method_name,'Metric':prefix,'Value':node,'Unit':unit})
    return rows

def write_outputs(result_dir,report_dir,conditions,all_l1,all_l2,all_det,all_task,provenance):
    dump(result_dir/'mvp_conditions.json',{'provenance':provenance,'conditions':conditions,
        'constraints':{'only_protocol_A':True,'identity_only':True,'development_keys':1,'wrong_key_checks_per_method':1,
                       'lstm_training_count':0,'no_reliability_or_equivalence_claim':True}})
    csv_write(result_dir/'level1_metrics.csv',all_l1)
    csv_write(result_dir/'level2_metrics.csv',all_l2,['Method','Metric','Value','Unit'])
    csv_write(result_dir/'detection_metrics.csv',all_det)
    csv_write(result_dir/'sdeim_deterministic.csv',all_task)
    report=['# OceanWaterBench MVP Report v0.2.1','',
      '本报告为一次 development-key vertical slice，不能用于正式方法排名、可靠性、科学无影响或等效性结论。',
      '预算 0.001°C，区间 [0.00095,0.00105]°C，max≤0.01°C；12个冻结强度候选，只按失真选点。',
      '仅 identity / Equal Distortion；LSTM=0，robustness attacks=0，Protocol B=0；Test全部57周。',
      '一个正确development key与一个wrong-key smoke check；不运行20-key面板。', '',
      '| Method | Status | Detection class | RMSE °C | max Δ °C | Detection CRC / recovery | POD300 distance | CPQR overlap /100 | Q-DEIM ΔRE |',
      '|---|---|---|---:|---:|---|---:|---:|---:|']
    baseline=next((r for r in all_task if r['Method']=='NW'),None)
    for c in conditions:
        name=c['Method'];l1=next((r for r in all_l1 if r['Method']==name),{})
        task=next((r for r in all_task if r['Method']==name),{})
        det=next((r for r in all_det if r['Method']==name and r['Case']=='watermarked_correct'),{})
        pod=c.get('POD300_distance');qdelta=task.get('Q-DEIM_delta_RE')
        fmt=lambda x:'N/A' if x is None else f'{x:.9g}'
        report.append(f"| {name} | {c['status']} | {c['detection_class']} | {fmt(l1.get('RMSE'))} | {fmt(l1.get('max_abs'))} | {det.get('CRC','N/A')} / {det.get('payload_recovered','N/A')} | {fmt(pod)} | {task.get('CPQR_overlap','N/A')} | {fmt(qdelta)} |")
    report += ['', '## Level 1 完整表','', '| Method | RMSE | MAE | max | p95 | p99 | bias | area-weighted mean Δ |',
               '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in all_l1:report.append('| '+r['Method']+' | '+' | '.join(f"{r[k]:.10g}" for k in ['RMSE','MAE','max_abs','p95','p99','signed_bias','area_weighted_global_mean_difference'])+' |')
    report += ['', '全部单位°C；逐周面积加权差保存在JSON/CSV字段。','', '## 确定性S-DEIM','',
               '| Method | Best-fit mean RE | Optimal mean RE | Q-DEIM mean RE | Jaccard | Test weeks |',
               '|---|---:|---:|---:|---:|---:|']
    for r in all_task:report.append(f"| {r['Method']} | {r['Best-fit_mean_RE']:.10g} | {r['Optimal_mean_RE']:.10g} | {r['Q-DEIM_mean_RE']:.10g} | {r['CPQR_Jaccard']:.9g} | {r['test_weeks']} |")
    report += ['', 'Best-fit与Optimal使用完整truth，是oracle诊断。每分支重新拟合mean/POD/CPQR/B/Z；共同计分分母使用Original Train mean，仅由evaluator访问。',
               '', '## 信息隔离与限制','',
               'Detector在全新解释器运行；LD_PRELOAD读取白名单拦截Python/原生文件读取，Python audit hook与strace逐进程记录核验。真实payload只在检测返回后进入evaluator。',
               'POD-REF是semi-blind，允许明确登记的Original U16 sidecar；其余为blind，不接收Original fitted产物。Original null仅以candidate角色提供。',
               'V1/V2保持原载波与投影数学；其legacy expected-payload z/80-bit BER被丢弃，统一评分为64-bit payload BER。z无校准故N/A。',
               '盲性审计针对本次已实现代码路径，不是对恶意任意原生程序的通用安全认证。',
               'unmatched/infeasible保留；unmatched选点仅为最接近预算且满足max的诊断点，不进入严格等失真比较。',
               '强度网格较粗可能错过可行点；本次不修改网格追求匹配。单任务及固定数据结果不外推跨领域。',
               '', '## Level 2 完整表','', '| Method | Metric | Value | Unit |','|---|---|---|---|']
    for r in all_l2:report.append('| '+r['Method']+' | '+r['Metric']+' | '+json.dumps(clean(r['Value']),ensure_ascii=False)+' | '+r['Unit']+' |')
    report_dir.mkdir(parents=True,exist_ok=True)
    (report_dir/'OceanWaterBench_MVP_Report_v0.2.1.md').write_text('\n'.join(report)+'\n')

def main():
    config=json.loads((PROJECT/'configs/mvp_v0.2.1.json').read_text())
    assert config['methods']==METHODS and config['target_rmse_C']==.001 and config['max_abs_C']==.01
    assert not config['lstm_training'] and not config['attacks_enabled'] and not config['protocol_B_enabled']
    artifacts=PROJECT/'artifacts/mvp_v0.2.1';results=PROJECT/'results/mvp_v0.2.1';reports=PROJECT/'reports/mvp_v0.2.1'
    for d in [artifacts,results,reports]:d.mkdir(parents=True,exist_ok=True)
    # Tests are always re-run as a hard gate before the full-data runner.
    suite=unittest.defaultTestLoader.discover(str(PROJECT/'tests'))
    stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (results/'tests.log').write_text(stream.getvalue())
    dump(results/'tests.json',{'tests_run':tests.testsRun,'failures':len(tests.failures),'errors':len(tests.errors),'passed':tests.wasSuccessful()})
    if not tests.wasSuccessful():raise RuntimeError('Tests failed; full MVP not started. '+stream.getvalue())
    print(f'TESTS PASSED {tests.testsRun}; loading local OISST',flush=True)
    private=artifacts/'private';private.mkdir(exist_ok=True,mode=0o700);os.chmod(private,0o700)
    kp=private/'development.key'
    if not kp.exists():
        fd=os.open(kp,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'wb') as f:f.write(secrets.token_bytes(32))
    key=kp.read_bytes();assert len(key)==32
    wrong=derived_key(key,'OWB-MVP-wrong-key-smoke-only')
    payload=bytes.fromhex(config['payload_hex'])
    protected=[ROOT/'src/watermark/embed.py',ROOT/'src/watermark/detect.py',ROOT/'src/watermark/payload.py',ROOT/'v2_srp_watermark/src/srpwm/core.py']
    before={str(p):sha(p) for p in protected}
    adapter=OISSTDatasetAdapter();train=adapter.load_train();test=adapter.load_test();x=train.values
    w=area_weights(train.lat,train.indices,len(train.lon))
    dump(artifacts/'dataset_manifest.json',adapter.describe())
    np.save(artifacts/'ocean_indices.npy',train.indices);np.save(artifacts/'timestamps.npy',train.dates)
    original=artifacts/'NW';original.mkdir(exist_ok=True);np.save(original/'candidate.npy',x)
    print('NW: fresh mean/POD300/CPQR/B/Z',flush=True)
    ref=pod_fit(x);ref_task,ref_state=diagnostics(ref,test.values,ref['mean'])
    save_fit(original/'fit',ref,ref_state)
    # No historical fitted artifacts are read. These are this run's fresh embedding references.
    u16=ref['u'][:,:16].copy()
    for j in range(16):
        if u16[np.argmax(np.abs(u16[:,j])),j]<0:u16[:,j]*=-1
    podside=artifacts/'POD-REF_sidecar_U16.npy';np.save(podside,u16)
    original_nc=original/'candidate.nc';save_legacy_nc(original_nc,x,train.indices,len(train.lat),len(train.lon))
    provenance={'config':config,'config_sha256':sha(PROJECT/'configs/mvp_v0.2.1.json'),'dataset':adapter.describe(),
        'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
        'threads':os.environ.get('OPENBLAS_NUM_THREADS'),'key_id':'owb-mvp-development-001',
        'payload_hex':payload.hex(),'historical_results_used_as_results':False,'git_commit':None,
        'git_reason':'workspace not a git repository; source manifest recorded',
        'code_sha256':{str(p.relative_to(PROJECT)):sha(p) for p in sorted((PROJECT/'owb').glob('*')) if p.is_file()},
        'legacy_source_before':before,'tests_passed':tests.testsRun}
    conditions=[];l1rows=[];l2rows=[];detrows=[];taskrows=[]
    for name in METHODS:
        started=time.perf_counter();folder=artifacts/name;folder.mkdir(exist_ok=True)
        obj=None;search=[];selected=None;dclass='control' if name=='NW' else ('semi-blind' if name=='POD-REF' else 'blind')
        if name=='NW':y=x;status='control';fit=ref;task=ref_task;state=ref_state
        else:
            print(f'{name}: preparing carrier (no detection/scientific feedback)',flush=True)
            obj=method(name)
            embedcfg={'cap':.01,'basis':u16 if name=='POD-REF' else ref['u'],
                      'singular':ref['s'],'indices':train.indices,'lat':train.lat,'nlon':len(train.lon)}
            base={'SS':.001,'QIM':np.sqrt(3)*.001,'POD-REF':.001*np.sqrt(3*x.size/240),
                  'V1':.001/np.sqrt(np.mean(np.var(x,axis=1))),'SRP-WM':.001}[name]
            best_y=None;best_rec=None
            for exponent in config['search_exponents']:
                strength=float(base*2.**exponent)
                y_try=obj.embed(x,payload,key,{**embedcfg,'strength':strength})
                dist=distortion(x,y_try);record={'strength':strength,'exponent':exponent,**dist};search.append(record)
                print(f'{name} e={exponent}: RMSE={dist["RMSE"]:.9g} max={dist["max_abs"]:.9g}',flush=True)
                if dist['max_abs']<=.01 and (best_rec is None or (abs(dist['RMSE']-.001),strength)<(abs(best_rec['RMSE']-.001),best_rec['strength'])):
                    best_y=y_try;best_rec=record
                del y_try
            selected,status=choose(search)
            dump(folder/'strength_search.json',{'criterion':'distortion only; no detector/task feedback','records':search,'status':status,'selected':selected})
            if selected is None:
                conditions.append({'Method':name,'status':status,'detection_class':dclass,'reason':'no strength under max cap'})
                del obj;gc.collect();continue
            y=best_y;np.save(folder/'candidate.npy',y)
            # Mandatory serialized round-trip measurement is the scorecard value.
            del best_y;y=np.load(folder/'candidate.npy')
            finaldist=distortion(x,y);assert finaldist=={k:selected[k] for k in finaldist}
            print(f'{name}: {status}; fresh independent diagnostics',flush=True)
            fit=pod_fit(y);task,state=diagnostics(fit,test.values,ref['mean'],ref_task['sensors'])
            save_fit(folder/'fit',fit,state)
        l1=level1(x,y,w);dump(folder/'level1.json',l1);l1rows.append({'Method':name,**l1})
        print(f'{name}: representation metrics',flush=True)
        l2=representation(x,y,train.dates,ref,fit);dump(folder/'level2.json',l2);l2rows+=metric_rows(name,l2)
        dump(folder/'sdeim_deterministic.json',task)
        taskrow={'Method':name,'CPQR_overlap':task['CPQR_overlap'],'CPQR_Jaccard':task['CPQR_Jaccard'],'test_weeks':task['test_weeks'],'B_rank':task['B_rank']}
        for k in ['Best-fit','Optimal','Q-DEIM']:
            taskrow[k+'_mean_RE']=task[k]['mean_RE'];taskrow[k+'_delta_RE']=task[k]['mean_RE']-ref_task[k]['mean_RE']
        taskrows.append(taskrow)
        if name!='NW':
            # Release embed-side arrays before starting a new detection interpreter.
            del obj;gc.collect()
            dcfg={'strength':selected['strength']}
            cp=folder/'candidate.npy';null=original/'candidate.npy'
            if name=='POD-REF':dcfg['basis_path']=str(podside)
            if name in ('V1','SRP-WM'):
                cp=folder/'candidate.nc';save_legacy_nc(cp,y,train.indices,len(train.lat),len(train.lon))
                null=original_nc;dcfg['indices_path']=str(artifacts/'ocean_indices.npy')
            for case,path,k in [('watermarked_correct',cp,key),('original_correct',null,key),('watermarked_wrong',cp,wrong)]:
                print(f'{name}: isolated detection {case}',flush=True)
                d=isolated_detect(name,path,k,dcfg,folder/'access_audit',case)
                truth_metrics=evaluate(d,payload);dump(folder/(case+'.json'),{**d,**truth_metrics})
                detrows.append({'Method':name,'Case':case,'CRC':d['crc_pass'],'accept':d['accept'],**truth_metrics,
                                'score':d['score'],'z_score':None,'detection_class':dclass})
        conditions.append({'Method':name,'status':status,'detection_class':dclass,'selected_strength':None if selected is None else selected['strength'],
           'POD300_distance':l2['POD']['300']['projection_distance'],'runtime_seconds':time.perf_counter()-started,
           'candidate_sha256':sha(folder/'candidate.npy'),'auxiliary_basis_bytes':podside.stat().st_size if name=='POD-REF' else 0})
        write_outputs(results,reports,conditions,l1rows,l2rows,detrows,taskrows,provenance)
        if name!='NW':del y,fit,state,l2;gc.collect()
    after={str(p):sha(p) for p in protected};assert before==after
    provenance['legacy_sources_unchanged']=True
    provenance['scope_completed']='MVP_ONLY_STOPPED'
    write_outputs(results,reports,conditions,l1rows,l2rows,detrows,taskrows,provenance)
    print('MVP COMPLETE. No next stage started.',flush=True)

if __name__=='__main__':main()
