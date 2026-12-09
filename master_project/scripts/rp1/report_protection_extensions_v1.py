"""Publish completion coverage and separate metrics; never promote partial runs."""
from pathlib import Path
import sys,csv,json,statistics,hashlib,argparse,time
from collections import defaultdict
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'reports/rp1_extension_status_v1'
def read(p):return json.loads(p.read_text())
def csvread(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def upper(k,n):return float(beta.ppf(.95,k+1,n-k)) if 0<=k<n else 1. if n else None
def heterogeneous_upper(k,n):
    # Independent wrong keys across fixed, potentially different attack masks:
    # Chernoff-KL inversion bounds the average Bernoulli probability, without IID.
    if not n:return None
    if k==n:return 1.
    q=k/n;lo=q;hi=1.;target=np.log(20)/n
    for _ in range(70):
        p=(lo+hi)/2
        kl=(q*np.log(q/p) if q else 0)+(1-q)*np.log((1-q)/(1-p))
        if kl>target:hi=p
        else:lo=p
    return hi
def auc(pos,neg):
    if not pos or not neg:return None
    a=np.array(pos)[:,None];b=np.array(neg)[None,:]
    return float(np.mean((a>b)+.5*(a==b)))
def report():
    OUT.mkdir(parents=True,exist_ok=True)
    master={r['config_id']:r for r in csvread(ROOT/'reports/rp1_protection_utility_master_v2/results_master.csv')}
    progress=[];msg=[];pres=[];zero=[];details=[];sources={}
    def source(p):sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ['protection_extension_v1','presence_attack_extension_v1','zero_attack_extension_v1']:
        cfgpath=ROOT/'configs/rp1'/name/'protocol.json'
        if not cfgpath.exists():progress.append(dict(experiment=name,status='preparing',completed_jobs=0));continue
        cfg=read(cfgpath);source(cfgpath);complete=0;observations=0
        for j in cfg['jobs']:
            if name=='zero_attack_extension_v1':path=ROOT/'results/rp1_zero_attack_extension_v1/execution'/j['config_id']/hashlib.sha256(j['record'].encode()).hexdigest()[:10]/'complete.json'
            else:path=ROOT/('results/rp1_'+name)/j['config_id']/'complete.json'
            state=dict(experiment=name,config_id=j['config_id'],dataset=j['dataset'],method=j['method'],repeat=j.get('repeat',''),source=j.get('record',''),status='running_or_pending',result=str(path.relative_to(ROOT)))
            if not path.exists():details.append(state);continue
            r=read(path);assert r['protocol_sha256']==hashlib.sha256(cfgpath.read_bytes()).hexdigest()
            source(path);state['status']='complete';details.append(state);complete+=1
            cost=master[j['config_id']]
            if name=='protection_extension_v1':
                assert len(r['attacks'])==180;observations+=len(r['attacks'])
                for cond in cfg['conditions']:
                    rr=[a for a in r['attacks'] if all(a[k]==v for k,v in cond.items())];assert len(rr)==30
                    vals=[a['ber'] for a in rr if a['ber'] is not None]
                    assert all(0<=v<=1 for v in vals)
                    msg.append(dict(config_id=j['config_id'],dataset=j['dataset'],dataset_name=cost['dataset_name'],method=j['method'],parameters=cost['parameter_summary'],
                        input_sha256=j['input_sha256'],indices_sha256=j['indices_sha256'],shape=json.dumps(j['shape']),message_bits=cost['message_bits'],original_required=cost['original_required'],
                        fraction=cond['fraction'],amplitude_sd=cond['amplitude_sd'],observations=30,ber_defined=len(vals),mean_BER=statistics.mean(vals) if vals else '',max_BER=max(vals) if vals else '',
                        decoder_errors=sum(a['status']!='evaluated' for a in rr),actual_fraction_mean=statistics.mean(a['actual_fraction'] for a in rr),total_NRMSE=cost['total_NRMSE_input'],
                        ML_metric=cost['ML_metric'],ML_change=cost['ML_change_mean'],science_summary=cost['science_summary'],
                        supplementary_science=json.dumps([u.get('science_total',{}) for u in r['utilities']],ensure_ascii=False),source=str(path.relative_to(ROOT))))
            elif name=='presence_attack_extension_v1':
                for rec in r['records']:
                    assert len(rec['attacks'])==30 and len(rec['nulls'])==177
                    observations+=len(rec['attacks'])
                    for level in cfg['levels']:
                        pp=[a for a in rec['attacks'] if a['level_percent']==level];nn=[a for a in rec['nulls'] if a['level_percent']==level]
                        valid=[a for a in nn if a['status']=='evaluated'];fp=sum(a['accepted'] is True for a in valid);tp=sum(a['accepted'] is True for a in pp)
                        pres.append(dict(config_id=j['config_id'],dataset=j['dataset'],dataset_name=cost['dataset_name'],method=j['method'],repeat=rec['repeat'],input_sha256=rec['input_sha256'],indices_sha256=rec['indices_sha256'],shape=json.dumps(rec['shape']),original_required=rec['original_required'],threshold=rec['threshold'],
                            level_percent=level,positive_trials=len(pp),TP=tp,TPR=tp/len(pp),wrong_key_trials=len(nn),wrong_key_valid=len(valid),FP=fp,FPR=fp/len(valid) if valid else '',FPR_upper95=heterogeneous_upper(fp,len(valid)) if len(valid)==len(nn) else '',FPR_bound='one-sided Chernoff-KL for independent wrong keys across fixed masks; undefined if decoder errors',
                            ROC_AUC=auc([a['score'] for a in pp if a['status']=='evaluated'],[a['score'] for a in valid]),detector_errors=sum(a['status']!='evaluated' for a in pp+nn),
                            clean_detected=rec['clean']['accepted'],unmarked_accepted=rec['unmarked']['accepted'],total_NRMSE=cost['total_NRMSE_input'],ML_metric=cost['ML_metric'],ML_change=cost['ML_change_mean'],science_summary=cost['science_summary'],
                            scope='Per existing product; correct-key vs wrong-key under stated attack; AUC conditional on defined scores. No population FPR or simultaneous confidence claim.',source=str(path.relative_to(ROOT))))
            else:
                assert len(r['attacks'])==60;observations+=len(r['attacks']);nulls=r['clean_wrong_keys'];nv=[n for n in nulls if n['status']=='evaluated'];nf=sum(n['accepted'] is True for n in nv)
                for attack in cfg['attacks']:
                    for level in cfg['levels']:
                        rr=[a for a in r['attacks'] if a['attack']==attack and a['level_percent']==level];assert len(rr)==10
                        effective=[a for a in rr if a['effective_records']>0];pa=sum(a['positive']['accepted'] is True for a in effective);reject=sum(a['positive']['accepted'] is False for a in effective)
                        neg=[a['wrong_key'] for a in effective if a['wrong_key']['status']=='evaluated'];fp=sum(a['accepted'] is True for a in neg)
                        zero.append(dict(config_id=j['config_id'],dataset=j['dataset'],dataset_name=cost['dataset_name'],method=j['method'],purpose=j['purpose'],repeat=j['repeat'],input_sha256=j['input_sha256'],ids_sha256=j['ids_sha256'],shape=json.dumps(j['shape']),
                            attack=attack,level_percent=level,trials=10,effective_trials=len(effective),accepted=pa,rejected=reject,source_acceptance=pa/len(effective) if effective else '',tamper_detection=reject/len(effective) if effective else '',
                            verification_errors=sum(a['positive']['status']!='evaluated' for a in effective),wrong_key_trials=len(neg),wrong_key_accepted=fp,wrong_key_FPR=fp/len(neg) if neg else '',wrong_key_upper95=heterogeneous_upper(fp,len(neg)) if len(neg)==len(effective) else '',
                            clean_accepted=r['same']['accepted'],different_content_accepted=r['different']['accepted'],clean_wrong_key_trials=len(nv),clean_wrong_key_accepted=nf,clean_wrong_key_upper95=upper(nf,len(nv)),
                            total_NRMSE=0,utility='Registration did not modify released data; no security claim follows from zero distortion.',source=str(path.relative_to(ROOT))))
        expected=cfg.get('expected_observations',cfg.get('expected_positive_attacks',cfg.get('expected_attack_verifications')))
        progress.append(dict(experiment=name,status='complete' if complete==len(cfg['jobs']) else 'running_or_pending',completed_jobs=complete,planned_jobs=len(cfg['jobs']),completed_positive_attacks=observations,planned_positive_attacks=expected))
    write('消息型保护与用途.csv',msg);write('存在性检测结果.csv',pres);write('零水印攻击结果.csv',zero);write('逐任务状态.csv',details)
    allcomplete=all(x['status']=='complete' for x in progress)
    state=dict(status='complete' if allcomplete else 'running',experiments=progress,summary_rows=dict(message=len(msg),presence=len(pres),zero=len(zero)),partial_results_not_used_for_selection=not allcomplete,
        counts_scope='Only completed jobs included. Fixed products and attack masks are not independent datasets.',updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/'status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
    labels={'protection_extension_v1':'消息恢复：跨数据类型与参数压力测试','presence_attack_extension_v1':'存在性检测：检出、误报与AUC','zero_attack_extension_v1':'零水印：弱攻击与错误凭据'}
    md='# 补强实验执行状态\n\n更新时间（UTC）：'+state['updated_utc']+'。每30秒读取一次已完成任务。\n\n'
    md+='| 实验 | 已完成任务/计划任务 | 已完成攻击/计划攻击 | 状态 |\n|---|---|---|---|\n'
    for p in progress:
        md+=f"| {labels[p['experiment']]} | {p['completed_jobs']}/{p.get('planned_jobs','待定')} | {p.get('completed_positive_attacks',0)}/{p.get('planned_positive_attacks','待定')} | {'完成' if p['status']=='complete' else '运行中或排队'} |\n"
    md+='\n消息型和存在性检测的任务单位是配置，零水印的任务单位是既有注册证书。攻击计数不包含错误密钥对照，也不等于独立数据集数量。未完成的配置不会被当作失败或从计划清单中删除。\n\n'
    md+='目前仅汇总已完成任务，实验全部完成前不据此选择代表案例或概括跨数据集规律。完成状态表示预定计算结束，论文结论还需检查实际攻击强度、比较条件与反例。\n\n'
    md+='- [消息型保护与用途](消息型保护与用途.csv)\n- [存在性检测结果](存在性检测结果.csv)\n- [零水印攻击结果](零水印攻击结果.csv)\n- [逐任务状态](逐任务状态.csv)\n- [实验设计与研究目标](../../docs/RP1_Research_Goal_and_Extension.md)\n'
    (OUT/'执行状态.md').write_text(md)
    if allcomplete:
        from scripts.rp1 import analyze_results_systematically_v1 as s
        s.OUT=OUT;s.make_workbook([('消息型保护与用途',msg),('存在性检测结果',pres),('零水印攻击结果',zero),('逐任务状态',details)])
        (OUT/'三张系统分析表.xlsx').replace(OUT/'跨数据类型补强结果.xlsx')
    print(json.dumps(state,ensure_ascii=False),flush=True)
    return allcomplete
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    while True:
        done=report()
        if done or not args.watch:break
        failures=[]
        for p in [Path('/tmp/rp1_protection_extension_run.log'),Path('/tmp/rp1_presence_attack_run.log'),Path('/tmp/rp1_zero_attack_run.log')]:
            if p.exists() and 'Traceback (most recent call last)' in p.read_text():failures.append(str(p))
        if failures:
            (OUT/'monitor_error.json').write_text(json.dumps(dict(status='execution_error_requires_review',logs=failures),indent=2)+'\n')
            break
        time.sleep(30)
