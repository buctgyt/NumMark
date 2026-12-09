"""Read-only aggregation of legacy v4 and prior current numerical panels.

No embedding, model fitting, threshold selection, or pooling across protocols.
Supports partial progress explicitly; completed reports use the same code.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
OUT=ROOT/'results/rp1_legacy_uniform_v4'
CONFIG=ROOT/'configs/rp1/legacy_uniform_v4'
IDS=('D01','D03','D04','D07','D08','D09','D10')
METHODS=('AK','QIM','TabularMark','TAB-DRW','Sion','WATERMILL','Shehab','NSHGW','SDHSW','B2Mark','WGTD','Farfoura-PEE','GAHSW','SCPW','PKF','RCV','Dataset-DWT','Ontology-guided')
NAMES={'D01':'UCI Credit Default','D03':'Bike Sharing derived lag table','D04':'OISST daily','D07':'PDEBench','D08':'Wine Quality','D09':'Household Power','D10':'Beijing Air'}
OLD=ROOT/'results/rp1_scientific_expansion_v3/reports/current_main_table.json'

def safe(obj):
    if isinstance(obj,dict):return {str(k):safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [safe(v) for v in obj]
    if isinstance(obj,np.ndarray):return safe(obj.tolist())
    if isinstance(obj,np.generic):return safe(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj):return None
    return obj

def read(path):return json.loads(Path(path).read_text())
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def rel(path):return str(Path(path).relative_to(ROOT))
def write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True);temp=Path(str(path)+'.report-tmp')
    temp.write_text(json.dumps(safe(obj),ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row));temp=Path(str(path)+'.report-tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(safe(v),ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list,tuple)) else safe(v) for k,v in row.items()})
    temp.replace(path)
def numeric(metrics,prefix=''):
    out={}
    for key,value in (metrics or {}).items():
        name=prefix+'.'+key if prefix else key
        if isinstance(value,dict):out.update(numeric(value,name))
        elif isinstance(value,(int,float)) and not isinstance(value,bool) and np.isfinite(value):out[name]=value
    return out

def verified_resolution(did,method,records,paths,cfg,cfg_path):
    """The sole independently audited structural boundary; fail closed on drift."""
    path=OUT/'resolutions'/f'{did}_{method}.json'
    if not path.exists():return None
    if (did,method)!=('D04','SDHSW'):raise ValueError('Unapproved resolution identity: '+str(path))
    r=read(path)
    if (r.get('dataset'),r.get('method'),r.get('original_status'),r.get('resolved_status'))!=('D04','SDHSW','execution_error','incompatible'):
        raise ValueError('Invalid resolution status/identity')
    original=ROOT/r['original_record'];source=ROOT/r['source_evidence']['file']
    if original not in paths or sha(original)!=r['original_record_sha256']:raise ValueError('Resolution original record hash mismatch')
    raw=records[paths.index(original)]
    if raw.get('status')!='execution_error' or raw.get('error_type')!='TypeError' or 'cannot unpack non-iterable NoneType object' not in raw.get('reason',''):
        raise ValueError('Resolution exception mismatch')
    if not cfg_path.exists() or sha(cfg_path)!=r['configuration_sha256'] or raw.get('configuration_sha256')!=r['configuration_sha256']:
        raise ValueError('Resolution configuration hash mismatch')
    if r['source_evidence']['file']!='src/watermark/literature_v9.py' or r['source_evidence']['function']!='sdhsw_embed' or sha(source)!=r['source_evidence']['sha256']:
        raise ValueError('Resolution source hash/function mismatch')
    if cfg.get('code',{}).get(r['source_evidence']['file'])!=r['source_evidence']['sha256']:raise ValueError('Resolution source is not frozen configuration source')
    shape=cfg['phases']['development']['shape'];actual=[int(np.prod(shape[:-1])),shape[-1]]
    if actual!=r['actual_flattened_input_shape'] or actual[-1]!=1 or r['effective_columns']!=0:
        raise ValueError('Resolution input structure mismatch')
    if not r.get('original_exception_preserved') or not r.get('no_original_record_or_frozen_code_modified') or r.get('detection_threshold_or_validation_outcome_used') is not False:
        raise ValueError('Resolution provenance flags mismatch')
    return dict(path=rel(path),sha256=sha(path),original_record=r['original_record'],original_record_sha256=r['original_record_sha256'],
        raw_status='execution_error',resolved_status='incompatible',scope=r['scope'])

def read_records(folder,did,method,issues):
    records=[];paths=[]
    for path in sorted(folder.glob('*/r*/record.json')):
        try:r=read(path)
        except (json.JSONDecodeError,OSError):issues.append(dict(path=rel(path),reason='record not readable during report snapshot'));continue
        if r.get('dataset')!=did or r.get('method')!=method:raise AssertionError('Record identity mismatch: '+str(path))
        records.append(r);paths.append(path)
    return records,paths

def table():
    result=[];comparisons=[];issues=[]
    for did in IDS:
        generic_cfg_path=CONFIG/f'{did}.json';generic_cfg=read(generic_cfg_path) if generic_cfg_path.exists() else {}
        meta_path=ROOT/'data/derived/legacy_uniform_v4'/did/'metadata.json';meta=read(meta_path) if meta_path.exists() else {}
        for method in METHODS:
            cfg_path=generic_cfg_path;cfg=generic_cfg;protocol='legacy-uniform-v4'
            execution=OUT/'execution'/did/method;rr,good_paths=read_records(execution,did,method,issues)
            resolution=verified_resolution(did,method,rr,good_paths,cfg,cfg_path)
            superseded_records=[];superseded_paths=[];superseded_errors=0;replacement=None
            if (did,method)==('D04','SDHSW'):
                # Explicit replacement selected by user-authorized follow-up.
                # Generic layout failure stays preserved, never treated as a pass.
                superseded_records=rr;superseded_paths=good_paths
                superseded_errors=sum(r.get('status')=='execution_error' for r in rr)
                execution=OUT/'adaptations/sdhsw_temporal/execution/D04/SDHSW'
                cfg_path=ROOT/'configs/rp1/legacy_uniform_v4_sdhsw_temporal/D04.json'
                cfg=read(cfg_path) if cfg_path.exists() else {};protocol='legacy-uniform-v4b-sdhsw-temporal'
                rr,good_paths=read_records(execution,did,method,issues)
                statement_path=OUT/'adaptations/sdhsw_temporal/replacement.json'
                if rr:
                    if not cfg_path.exists() or not statement_path.exists():raise ValueError('Replacement execution lacks frozen configuration or priority statement')
                    statement=read(statement_path);digest=sha(cfg_path)
                    if cfg.get('version')!=protocol or cfg.get('methods')!=['SDHSW'] or statement.get('configuration_sha256')!=digest:
                        raise ValueError('Replacement protocol/configuration mismatch')
                    if statement.get('configuration_path')!=rel(cfg_path) or statement.get('replacement_execution')!=rel(execution):raise ValueError('Replacement path mismatch')
                    old=cfg.get('superseded_generic_adapter_record',{});expected=resolution['original_record_sha256'] if resolution else None
                    if old.get('sha256')!=expected or statement.get('original_record')!=old:raise ValueError('Replacement superseded record mismatch')
                    if any(r.get('configuration_sha256')!=digest for r in rr):raise ValueError('Replacement record configuration mismatch')
                replacement=dict(status='adaptation_superseded',old_protocol='legacy-uniform-v4',old_records_paths=[rel(p) for p in superseded_paths],
                    old_records_sha256={rel(p):sha(p) for p in superseded_paths},new_protocol=protocol,new_configuration=rel(cfg_path),
                    policy='one explicit temporal matrix replacement; only its three validation repetitions enter current comparison; generic error is preserved')
            baseline=cfg.get('phases',{}).get('validation',{})
            vv=sorted([r for r in rr if r.get('phase')=='validation' and r.get('status')=='validation_complete_including_failures' and 'detection_validation' in r],key=lambda r:r['repeat'])
            ee=[r for r in rr if r.get('status') in ('execution_error','incompatible')]
            dev=[r for r in rr if r.get('phase')=='development' and r.get('status')=='completed']
            cal=[r for r in rr if r.get('phase')=='calibration' and r.get('status')=='completed' and 'null_trials' in r]
            raw_errors=[r for r in [*rr,*superseded_records] if r.get('status')=='execution_error']
            resolved_errors=1 if resolution is not None else 0
            unresolved_errors=len(raw_errors)-resolved_errors
            if ee:status='execution_error' if unresolved_errors else 'incompatible'
            else:status='complete' if len(vv)==3 and {r['repeat'] for r in vv}=={0,1,2} and len(cal)==3 and {r['repeat'] for r in cal}=={0,1,2} and len(dev)==1 and dev[0]['repeat']==0 else 'pending'
            representative=vv[0] if vv else next((r for r in rr if 'method_parameters' in r),{})
            row=dict(dataset=did,dataset_name=meta.get('name',NAMES[did]),method=method,protocol=protocol,status=status,
                records=len(rr),retained_superseded_records=len(superseded_records),superseded_execution_errors=superseded_errors,adaptation_replacement=replacement,raw_execution_errors=len(raw_errors),resolved_execution_errors=resolved_errors,unresolved_execution_errors=unresolved_errors,resolution=resolution,development_records=len(dev),calibration_records=len(cal),validation_records=len(vv),
                detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in vv),
                field_constraints_pass=sum(r.get('field_constraints_pass',False) for r in vv),budget_pass=sum(r.get('budget_pass',False) for r in vv),
                reason='; '.join(sorted({r.get('reason','') for r in ee})),method_parameters=representative.get('method_parameters'),
                capability=representative.get('method_capability'),information_bits=representative.get('information_bits'),original_required=representative.get('original_required'),
                task_kind=meta.get('task_kind',meta.get('task')),task_scope=meta.get('task_scenario',cfg.get('scope')),
                task_judgment='not_assigned_without_registered_use_requirements',
                protocol_path=rel(cfg_path) if cfg_path.exists() else None,configuration_sha256=sha(cfg_path) if cfg_path.exists() else None,
                metadata_path=rel(meta_path) if meta_path.exists() else None,metadata_sha256=sha(meta_path) if meta_path.exists() else None,
                records_paths=[rel(p) for p in good_paths],original_task=baseline.get('clean_task'),represented_task=baseline.get('represented_task'),
                original_task_constraints=baseline.get('clean_task_constraints'),represented_task_constraints=baseline.get('represented_task_constraints'),
                raw_field_violations=baseline.get('raw_field_violations'),represented_field_violations=baseline.get('represented_field_violations'),
                support_samples=baseline.get('support_samples'),phase_eligible_samples=baseline.get('phase_eligible_samples'),support_cells=baseline.get('support_cells'),
                representation_normalized_rmse=baseline.get('representation_normalized_rmse'),
                time_semantics='full pipeline includes detection, null trials, task and I/O; tail AK uses separately logged family-process parallel implementation; resource differences prevent method efficiency ranking')
            for key in ('task_metrics','task_constraints','side_bytes','watermark_normalized_rmse','total_normalized_rmse','changed_input_samples','changed_scalar_cells','support_samples','support_cells','phase_cells','representation_roundtrip_max_ticks'):
                if key not in ('support_samples','support_cells'):row[key]=[r.get(key) for r in vv]
            row['pipeline_seconds']=[r.get('seconds') for r in vv];row['validation_detection']=[r['detection_validation'] for r in vv]
            row['validation_repeats']=[r['repeat'] for r in vv]
            raw=numeric(baseline.get('clean_task'));represented=numeric(baseline.get('represented_task'))
            for r in vv:
                watermarked=numeric(r.get('task_metrics'));keys=list(dict.fromkeys([*raw,*represented,*watermarked]))
                for key in keys:
                    rv,pv,wv=raw.get(key),represented.get(key),watermarked.get(key)
                    comparisons.append(dict(dataset=did,method=method,protocol=protocol,repeat=r['repeat'],metric=key,
                        raw=rv,represented=pv,watermarked=wv,representation_delta=pv-rv if pv is not None and rv is not None else None,
                        watermark_delta=wv-pv if wv is not None and pv is not None else None,total_delta=wv-rv if wv is not None and rv is not None else None,
                        detection_pass=r['detection_validation']['detection_checks_pass'],field_constraints_pass=r.get('field_constraints_pass'),budget_pass=r.get('budget_pass'),
                        information_bits=r.get('information_bits'),original_required=r.get('original_required'),side_bytes=r.get('side_bytes'),
                        metric_semantics='native saved task metric; no regression surrogate for scientific events',
                        record=rel(execution/'validation'/f"r{r['repeat']}"/'record.json')))
            row['task_delta_vs_represented']=[{k:v-represented[k] for k,v in numeric(r.get('task_metrics')).items() if k in represented} for r in vv]
            result.append(row)
    return result,comparisons,issues

def plot_detection(rows):
    import os
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'artifacts/benchmark_stage3_tmp/matplotlib'))
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap,BoundaryNorm
    from matplotlib.patches import Patch
    datasets=[*IDS,*[f'D{i}' for i in range(11,21)]];lookup={(r['dataset'],r['method']):r for r in rows}
    values=np.full((len(METHODS),len(datasets)),np.nan)
    for i,method in enumerate(METHODS):
        for j,did in enumerate(datasets):
            row=lookup[did,method]
            if row['status']=='complete':values[i,j]=row['detection_pass']
    cmap=ListedColormap(['#f7fbff','#c6dbef','#6baed6','#2171b5']);cmap.set_bad('#dddddd')
    fig,ax=plt.subplots(figsize=(15.8,9));im=ax.imshow(values,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4),aspect='auto')
    version=lambda d:'v4*' if d=='D04' else 'v4' if d in IDS else 'v3' if d in ('D14','D15','D16','D18','D19','D20') else 'v2'
    ax.set_yticks(np.arange(len(METHODS)),METHODS);ax.set_xticks(np.arange(len(datasets)),[d+'\n'+version(d) for d in datasets])
    for i,method in enumerate(METHODS):
        for j,did in enumerate(datasets):
            row=lookup[did,method];text=str(row['detection_pass']) if row['status']=='complete' else 'NA' if row['status']=='incompatible' else 'ERR' if row['status']=='execution_error' else '...'
            ax.text(j,i,text,ha='center',va='center',fontsize=8,color='white' if row['status']=='complete' and row['detection_pass']==3 else 'black')
    ax.set_xticks(np.arange(-.5,len(datasets),1),minor=True);ax.set_yticks(np.arange(-.5,len(METHODS),1),minor=True);ax.grid(which='minor',color='white',linewidth=.6);ax.tick_params(which='minor',bottom=False,left=False)
    ax.set_title('Detection checks passed out of 3 validation repeats: 18 methods / 17 sources\nFixed ordering; separately frozen v2/v3/v4 protocols; NOT a scientific-usability score',pad=14)
    fig.colorbar(im,ax=ax,ticks=[0,1,2,3],fraction=.025,pad=.025,label='Passed repeats / 3')
    ax.legend(handles=[Patch(facecolor='#dddddd',label='NA: incompatible; ...: pending; ERR: unresolved execution error')],loc='upper left',bbox_to_anchor=(0,-.065),frameon=False)
    fig.text(.5,.015,'* D04 / SDHSW uses the explicit v4b temporal adaptation. Preserve versions; do not pool repeats or compute an overall ranking.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.14,right=.94,top=.90,bottom=.12)
    for suffix in ('png','pdf'):fig.savefig(OUT/f'detection_pass_heatmap.{suffix}',dpi=200,bbox_inches='tight')
    plt.close(fig)

def report():
    OUT.mkdir(parents=True,exist_ok=True);new,tasks,issues=table();old=read(OLD)
    if len(new)!=126 or len(old)!=180:raise AssertionError('Registered matrix row count mismatch')
    current=[*old,*new]
    if len(current)!=306 or len({(r['dataset'],r['method']) for r in current})!=306:raise AssertionError('Current dataset/method pairs not unique')
    if len({r['dataset'] for r in current})!=17:raise AssertionError('Expected 17 independent sources')
    for name,data in [('main_table',new),('current_main_table',current),('task_comparison',tasks)]:
        write(OUT/(name+'.json'),data);csvwrite(OUT/(name+'.csv'),data)
    plot_detection(current)
    statuses=dict(Counter(r['status'] for r in new));validation=sum(r['validation_records'] for r in new);complete=[r for r in new if r['status']=='complete']
    all_validation=[v for r in new for v in r['validation_detection']]
    summary=dict(protocol='legacy-uniform-v4',date_Asia_Shanghai='2026-10-23',registered_combinations=126,current_registered_combinations=306,
        current_independent_sources=17,current_methods=18,prior_registered_combinations=180,prior_table=rel(OLD),prior_table_sha256=sha(OLD),
        status_counts=statuses,current_status_counts=dict(Counter(r['status'] for r in current)),records=sum(r['records'] for r in new),validation_records=validation,
        detection_pass=sum(r['detection_pass'] for r in new),complete_combinations_detection_3_of_3=sum(r['detection_pass']==3 for r in complete),
        field_constraints_pass=sum(r['field_constraints_pass'] for r in new),budget_pass=sum(r['budget_pass'] for r in new),
        raw_field_violations_by_dataset={d:next(r['raw_field_violations'] for r in new if r['dataset']==d) for d in IDS},
        represented_field_violations_by_dataset={d:next(r['represented_field_violations'] for r in new if r['dataset']==d) for d in IDS},
        retained_superseded_records=sum(r['retained_superseded_records'] for r in new),superseded_execution_errors=sum(r['superseded_execution_errors'] for r in new),
        raw_execution_errors=sum(r['raw_execution_errors'] for r in new),resolved_execution_errors=sum(r['resolved_execution_errors'] for r in new),unresolved_execution_errors=sum(r['unresolved_execution_errors'] for r in new),
        snapshot_unreadable_records=issues,execution_complete=not statuses.get('pending',0) and not statuses.get('execution_error',0) and not issues,
        validation_false_families=sum(v['false_families'] for v in all_validation),validation_wrong_key_families=sum(v['families'] for v in all_validation),
        detection_scope='fixed saved artifact, frozen calibration threshold, conditional pseudorandom wrong-key false rate; no population or simultaneous FPR claim',
        comparison_scope='306 registered pairs; incompatible and failed outcomes retained; prior v2/v3 and current bounded-lattice v4 remain separately versioned; not all compatible and not pooled repeats',
        task_scope='native fixed task metrics; numeric metric deltas are descriptive and do not by themselves establish scientific usability')
    summary['per_dataset']={did:dict(status_counts=dict(Counter(r['status'] for r in new if r['dataset']==did)),
        validation_records=sum(r['validation_records'] for r in new if r['dataset']==did),detection_pass=sum(r['detection_pass'] for r in new if r['dataset']==did),
        field_constraints_pass=sum(r['field_constraints_pass'] for r in new if r['dataset']==did),budget_pass=sum(r['budget_pass'] for r in new if r['dataset']==did)) for did in IDS}
    parallel_qa=OUT/'provenance/parallel_key_trials_ak_only_equivalence.summary.json'
    if parallel_qa.exists():
        qa=read(parallel_qa)
        for field in ('source','tests','case_file'):
            if sha(ROOT/qa[field])!=qa[field+'_sha256']:raise ValueError('Parallel execution QA dependency changed: '+qa[field])
        provenance_dir=OUT/'provenance/parallel_validation_execution'
        files=[p for p in provenance_dir.rglob('*') if p.is_file()] if provenance_dir.exists() else []
        summary['execution_implementation']=dict(AK_tail='separately hashed fork parallelization over unchanged wrong-key families; not unchanged serial function implementation',
            other_methods='original serial key_trials fallback',QA=rel(parallel_qa),QA_sha256=sha(parallel_qa),tests_passed=qa['tests_passed'],dict_rows_compared=qa['dict_rows_compared'],
            all_fields_and_order_exactly_equal=qa['all_fields_and_order_exactly_equal'],source=qa['source'],source_sha256=qa['source_sha256'],
            actual_execution_provenance=rel(provenance_dir),actual_execution_files={rel(p):sha(p) for p in files},
            timing_caveat='pipeline_seconds mixes resource configurations and is not suitable for method efficiency ranking')
    summary['all_preserved_records']=summary['records']+summary['retained_superseded_records']
    summary['dataset_scope']={}
    for did in IDS:
        mp=ROOT/'data/derived/legacy_uniform_v4'/did/'metadata.json'
        meta=read(mp) if mp.exists() else {};source=meta.get('source',{})
        summary['dataset_scope'][did]=dict(shape=meta.get('shape',meta.get('values_shape')),task_kind=meta.get('task_kind'),
            phase_counts=meta.get('phase_counts',meta.get('split_blocks')),selection=meta.get('selection',source.get('selection') if isinstance(source,dict) else None),
            boundaries=meta.get('boundaries',[meta['scope_limit']] if meta.get('scope_limit') else []))
    summary['task_effect_ranges']={} 
    for did in IDS:
        selected=[t for t in tasks if t['dataset']==did and t['watermark_delta'] is not None]
        ranges={}
        for metric in sorted({t['metric'] for t in selected}):
            sample=[t for t in selected if t['metric']==metric];delta=[t['watermark_delta'] for t in sample]
            def interval(selected):
                values=[t['watermark_delta'] for t in selected]
                return dict(watermark_delta_min=min(values) if values else None,watermark_delta_max=max(values) if values else None,
                    validation_record_count=len(values),configuration_count=len({t['method'] for t in selected}),
                    configuration_count_semantics='number of distinct dataset/method configurations with at least one qualifying validation record; not number of independent datasets',
                    methods=[method for method in METHODS if any(t['method']==method for t in selected)])
            passed=[t for t in sample if t['detection_pass'] and t['field_constraints_pass'] and t['budget_pass']]
            ranges[metric]=dict(raw=sample[0]['raw'],represented=sample[0]['represented'],watermark_delta_min=min(delta),watermark_delta_max=max(delta),n=len(delta),
                all_validated=interval(sample),detection_and_field_and_budget_pass=interval(passed),
                interpretation='descriptive ranges of saved native metrics; complete failure results retained; passing these checks does not establish scientific usability')
        summary['task_effect_ranges'][did]=ranges
    write(OUT/'summary.json',summary)
    lines=['# 历史七数据集统一接口评测 v4','',
      f"本批登记 18 种方法 × 7 个数据集，共 **126 个组合**；状态为 {json.dumps(statuses,ensure_ascii=False)}。正式验证 {validation} 份，其中 {summary['detection_pass']} 份通过检测检查。",
      f"与之前 180 个组合按数据集与方法合并，得到 **17 个独立数据源、306 个登记组合**。登记数包含不兼容与失败；状态为 {json.dumps(summary['current_status_counts'],ensure_ascii=False)}。",
      f"原始执行异常共 {summary['raw_execution_errors']} 条，未解决 {summary['unresolved_execution_errors']} 条。这同一条 D04 / SDHSW 原通用布局异常经独立核查确认了该布局的结构限制，随后由 v4b 时间矩阵适配补齐。原通用布局不计为完成；当前 SDHSW 组合仅计入新适配的 1 次开发、3 次校准和 3 次验证，原始异常记录始终完整保留。",
      'NA／不兼容仅指当前登记的适配方式和参数条件，不表示原方法的其他合法映射均不可用。',
      '', '## 本批进展','', '| 数据集 | complete | incompatible | execution_error | pending | 验证记录 | 检测通过 | 字段约束通过 | 预算通过 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for did,p in summary['per_dataset'].items():
        c=p['status_counts'];lines.append(f"| {did} {NAMES[did]} | {c.get('complete',0)} | {c.get('incompatible',0)} | {c.get('execution_error',0)} | {c.get('pending',0)} | {p['validation_records']} | {p['detection_pass']} | {p['field_constraints_pass']} | {p['budget_pass']} |")
    lines+=['','## 任务对照与解释','',
      '每个正式验证结果保留原始数据任务指标、相同表示的未嵌入对照、水印数据任务指标。task_comparison 表逐项给出表示变化、水印额外变化及总变化。科学事件指标直接采用任务定义，不转换为回归 RMSE。',
      '检测功能、消息量、Original 依赖、辅助信息大小、字段约束、预算和三次重复结果均保存在主表中；未登记具体用途容差时，不赋予通用的科学可用／不可用标签。',
      'B2Mark 的旧 capability／diagnostics 标签仍含 development-domains 字样；本批实际域参数由 runner.training() 中原始训练集的逐字段极值计算，属于 train-only。冻结标签保留，读者应以实际拟合来源和独立核查证据解释，不能把旧标签当作开发集参与拟合的证据。',
      'D01、D03、D08 复用历史划分，任务采用原始训练数据拟合的固定模型，评价各阶段输入变化，与旧训练数据嵌入后重新训练的任务协议不同。D03 是六字段派生滞后特征表；同一原始小时在不同记录中的副本可能独立修改，不能据此推断原始时间序列发布的一致性。',
      'v4 对表示控制和嵌入输出均按声明边界裁剪到合法定点格点，原始／表示后的字段违规数分别登记。既有 v2/v3 结果保留原协议；版本之间的差异包含表示规则、密钥、支持范围和任务设计，不能全部归因为单一因素。',
      '', '## 检测协议与结论范围','',
      '开发、检测校准与验证分离；每个兼容组合预登记 1 次开发、3 次校准和 3 次验证。阈值来自校准记录中的错误密钥与未嵌入对照，验证结果不参与阈值选择。',
      '尾部 AK 验证使用另行保存哈希的新执行实现 parallel_key_trials_v4.py，按错误密钥 family 进行 fork 多进程并行；其他方法直接调用原串行函数。算法、derive、数据、次数、返回顺序及判定契约保持一致；执行函数实现发生改变，不能表述为函数实现完全未变。11 项测试通过，1276 个返回字典逐字段及顺序精确一致，证据见 provenance/parallel_key_trials_ak_only_equivalence.summary.json，实际执行记录见 provenance/parallel_validation_execution。',
      '调度调整前未完成的中间产物单独归档，已有完成记录保持原值；pipeline_seconds 包含检测、负例、任务与 I/O，且并行资源不同，不用于方法效率排名。',
      '每份校准结果使用 99 组错误密钥，每份验证使用 199 组；每组在已嵌入与未嵌入输入上使用同一错误密钥。检测通过要求正确密钥接受、未嵌入正确密钥拒绝，以及条件误报率单侧 95% 上界不超过 5%。该结论针对固定保存数据与校准阈值，不等同于总体误报率或所有方法共同的统计保证。',
      'D04 / SDHSW 使用独立 v4b 时间矩阵适配：每个真实 SST 网格点作为行，连续日时间作为列，恢复后仍评价相同科学任务。旧单字段通用布局失败记录保留为 adaptation_superseded；仅新协议的三次验证进入当前主表，不与旧错误或其他协议合并重复。',
      '三次重复反映已登记配置的密钥与消息重复，不能视作三个独立数据集。当前结果未包含攻击鲁棒性实验。检测失败和任务影响均保留，不能以检测通过替代用途适用结论。',
      '', '## 结果入口','',
      '- [本批126组合主表](main_table.csv)', '- [当前306组合主表](current_main_table.csv)',
      '- [原始／表示／嵌入任务对照](task_comparison.csv)', '- [机器可读汇总](summary.json)',
      '- [三表原始数据与固定模型预检](table_precheck.json)',
      '- [D04 / SDHSW 时间矩阵适配及原始异常来源](adaptations/sdhsw_temporal/report.md)',
      '- [检测通过次数图 PNG](detection_pass_heatmap.png) · [PDF](detection_pass_heatmap.pdf)',
      '', '![18种方法与17个数值数据源的检测结果](detection_pass_heatmap.png)']
    lines+=['','## 数据与任务范围','',
        '| 数据集 | 实际数组形状 | 任务类型 |','|---|---|---|']
    for did,scope in summary['dataset_scope'].items():
        lines.append(f"| {did} | {scope['shape']} | {scope['task_kind']} |")
    for did,scope in summary['dataset_scope'].items():
        detail='；'.join(([scope['selection']] if scope['selection'] else [])+scope['boundaries'])
        if detail:lines.append(f"\n{did}：{detail}\n")
    lines+=['','## 原生任务变化范围','',
        '下表为水印结果相对相同表示未嵌入对照的变化，同时列出全部验证记录，以及检测、字段约束和预算三项均通过的记录。配置数指至少一份记录符合条件的方法配置数；三次密钥重复不计为三个配置。通过这些检查仍不等于科学用途适用。各指标方向按其原生定义解释。','',
        '| 数据集 | 指标 | 原始 | 表示对照 | 全部变化范围 | 验证/配置数 | 三项通过变化范围 | 验证/配置数 |','|---|---|---:|---:|---|---:|---|---:|']
    primary={'D01':('roc_auc','macro_f1'),'D03':('rmse',),'D04':('mhw_membership_changed_fraction','mhw_category_changed_fraction','dhw_change_rmse_C_weeks','heat_stress_level_changed_fraction'),
        'D07':('rmse',),'D08':('rmse',),'D09':('rmse',),'D10':('rmse',)}
    for did,metrics in summary['task_effect_ranges'].items():
        chosen=[k for k in primary[did] if k in metrics]
        if not chosen:chosen=list(metrics)[:4]
        for key in chosen:
            d=metrics[key];fmt=lambda x:format(x,'.8g') if x is not None else '—'
            passed=d['detection_and_field_and_budget_pass'];allrows=d['all_validated']
            allrange=fmt(allrows['watermark_delta_min'])+' ~ '+fmt(allrows['watermark_delta_max'])
            passrange=fmt(passed['watermark_delta_min'])+' ~ '+fmt(passed['watermark_delta_max']) if passed['validation_record_count'] else '—'
            lines.append(f"| {did} | {key} | {fmt(d['raw'])} | {fmt(d['represented'])} | {allrange} | {allrows['validation_record_count']}/{allrows['configuration_count']} | {passrange} | {passed['validation_record_count']}/{passed['configuration_count']} |")
    failures=[r for r in new if r['status'] in ('incompatible','execution_error')]
    if failures:
        lines+=['','## 未完成执行的原因','']
        for r in failures:
            note='；独立核查的结构不兼容，原始 TypeError 保留；证据：'+r['resolution']['path'] if r.get('resolution') else ''
            lines.append(f"- {r['dataset']} / {r['method']} / {r['status']}：{r['reason']}{note}")
    if not summary['execution_complete']:lines+=['','本报告为执行期间快照；pending 与 execution_error 未计入完成，正式完成后使用同一生成器重建。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(safe(summary),ensure_ascii=False,indent=2))
    return summary
if __name__=='__main__':report()
