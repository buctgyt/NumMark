"""One indexed evaluation view, preserving distinct inputs/tasks and source values."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import dem_transfer_v1 as w,dem_benchmark_v1 as d,evaluation_revision_v1 as u
OUT,REPORT=w.OUT,w.REPORT
OLD=d.REPORT
def parsed(row):
    return {k:(True if v=='True' else False if v=='False' else u.parse(v)) if isinstance(v,str) else v for k,v in row.items() if v!='' and v is not None}
def bounds(v):
    a=[float(x) for x in v if x is not None];return [min(a),max(a)] if a else None
def table(rows,keys):
    return '\n'.join(['|'+'|'.join(keys)+'|','|'+'|'.join(['---']*len(keys))+'|']+['|'+'|'.join(str(r.get(k,'')) for k in keys)+'|' for r in rows])
def readrows(path):return u.rows(ROOT/path) if isinstance(path,str) else u.rows(path)

def dem_tables():
    detail=[];summary=[]
    for tile in ['N40W106',*w.TILES]:
        for method in w.METHODS:
            paths=[d.OUT/'execution'/method/'validation'/f'r{r}'/'record.json' if tile=='N40W106' else OUT/'dem_transfer'/tile/method/f'r{r}'/'record.json' for r in range(3)]
            rr=[u.read(p) for p in paths]
            for r,p in zip(rr,paths):
                t=r['task'];s=t['all_interior'];det=r['detection_validation']
                if tile=='N40W106':emb=u.read(p.parent/'embedding.json')
                else:emb=r['embedding']
                detail.append(dict(dataset='D25',tile=tile,method=method,repeat=r['repeat'],reused=tile=='N40W106',information_bits=r['information_bits'],
                    original_required=r['original_required'],side_bytes=r['side_bytes'],original_reference_bytes=r['original_reference_bytes'],
                    detection_pass=det['detection_checks_pass'],threshold=det['threshold'],score=r['positive']['score'],full_message=r['positive'].get('payload_match'),
                    message_ber=r['positive'].get('message_ber'),erased_bits=r['positive'].get('erased_bits'),false_families=det['false_families'],
                    clean_accepted=det['unmarked_correct_key_accepted'],other_accepted=det['other_content_accepted'],field_pass=r['field_pass'],budget_pass=r['budget_pass'],
                    modified_cells=t['modified_cells'],modified_fraction=t['modified_fraction'],elevation_rmse_m=t['elevation_m']['rmse'],
                    slope_rmse_degrees=s['slope_degrees']['rmse'],aspect_mae_degrees=s['aspect_degrees']['mae'],aspect_defined_pairs=s['aspect_degrees']['n'],
                    original_flat=s['original_flat'],candidate_flat=s['candidate_flat'],aspect_became_defined=s['aspect_became_defined'],aspect_became_undefined=s['aspect_became_undefined'],
                    nonflat_aspect_mae_degrees=s['aspect_original_slope_ge1_degrees']['mae'],nearflat_aspect_mae_degrees=s['aspect_original_slope_lt1_degrees']['mae'],
                    affected_positions=t['changed_input_stencil']['positions'],eligible_groups=emb.get('diagnostics',{}).get('eligible_groups'),
                    rejected_groups=emb.get('diagnostics',{}).get('rejected_groups'),record=u.rel(p)))
            dd=[r for r in detail if r['tile']==tile and r['method']==method]
            c=d.context('validation') if tile=='N40W106' else w.context(tile);terrain=d.terrain(c['grid'],c['lat'])
            summary.append(dict(dataset='D25',tile=tile,method=method,repeats=3,detection_passes=sum(r['detection_pass'] for r in dd),
                full_messages=sum(bool(r['full_message']) for r in dd),field_passes=sum(r['field_pass'] for r in dd),budget_passes=sum(r['budget_pass'] for r in dd),
                information_bits=rr[0]['information_bits'],original_required=rr[0]['original_required'],side_bytes=bounds([r['side_bytes'] for r in dd]),
                original_reference_bytes=rr[0]['original_reference_bytes'],input_cells=4096,score_positions=3844,original_elevation_std_m=float(c['grid'].std()),
                original_slope_median_degrees=float(np.median(terrain['slope'])),original_flat=dd[0]['original_flat'],
                **{k:bounds([r[k] for r in dd]) for k in ['modified_fraction','elevation_rmse_m','slope_rmse_degrees','aspect_mae_degrees','aspect_defined_pairs','aspect_became_defined','aspect_became_undefined','nearflat_aspect_mae_degrees','nonflat_aspect_mae_degrees','eligible_groups','rejected_groups']},
                records=[u.rel(p) for p in paths],scope='one fixed64x64 spatial region;3paired credentials; same product; not population rate'))
    u.csvwrite(REPORT/'dem_region_details.csv',detail);u.csvwrite(REPORT/'dem_region_comparison.csv',summary)
    return summary,detail

def zero_tables():
    summaries=[];details=[]
    targets={'Camara2014-adapted':'单字段数值特征及ID集合核验；此输入退化为逐值特征',w.zb.KH:'数字频率/长度/范围统计核验；不绑定数值与位置',w.zb.CX:'分组统计恢复32位消息；不保证逐单元完整性',w.zc.BC:'符号位特征核验；正值整数高程上特征退化',w.zc.DCT:'DCT符号特征；单字段块为1×1，正值导致内容区分失败',w.zr.NAME:'字符特征恢复32位消息；外部证书含大量原值信息'}
    for name in w.ZERO:
        paths=[OUT/'zero'/name/'validation'/f'r{r}'/'record.json' for r in range(3)];rr=[u.read(p) for p in paths]
        for r,p in zip(rr,paths):details.append(dict(method=name,repeat=r['repeat'],status=r['status'],numeric_rows=r['numeric_rows'],information_bits=r['information_bits'],
            certificate_bytes=r['certificate_bytes'],full_message=r['same'].get('full_message',r['same'].get('payload_match')),**r['validation'],record=u.rel(p)))
        v=[r['validation'] for r in rr]
        summaries.append(dict(dataset='D25',method=name,status=rr[0]['status'],repeats=3,numeric_rows=rr[0]['numeric_rows'],source_cells=4096,
            information_bits=rr[0]['information_bits'],certificate_bytes=bounds([r['certificate_bytes'] for r in rr]),
            self_acceptances=sum(a['self_accepted'] for a in v),other_acceptances=sum(a['other_accepted'] for a in v),
            length_matched_acceptances=sum(sum(a['length_matched_accepted']) for a in v),length_matched_tests=9,
            wrong_key_message_accepted=sum(a['wrong_families_accepted'] for a in v),wrong_key_message_tests=sum(a['families'] for a in v),
            basic_passes=sum(a['basic_checks_pass'] for a in v),one_cell_accepted=sum(a['one_cell_accepted'] for a in v),permuted_values_accepted=sum(a['permuted_values_accepted'] for a in v),
            full_messages=sum(bool(r['same'].get('full_message',r['same'].get('payload_match'))) for r in rr) if rr[0]['information_bits'] else None,
            certificate_tamper_rejected=3,modified_cells=0,terrain_change=0,zero_robustness=False,verification_target=targets[name],
            limitations='partial input registration; exact and calibrated scoring checks not pooled as equal-FPR methods; unchanged terrain does not prove content authentication',
            records=[u.rel(p) for p in paths]))
    u.csvwrite(REPORT/'dem_zero_comparison.csv',summaries);u.csvwrite(REPORT/'dem_zero_details.csv',details)
    return summaries

def unified(dem,zero):
    registry={r['dataset']:parsed(r) for r in readrows(OLD/'dataset_task_metric_registry.csv')}
    index=readrows(OLD/'use_impact_main_table.csv');primary={(r['dataset'],r['method']):parsed(r) for r in index};rows=[]
    def add(source,lineno,r,module,label,mode,did=None,variant='',baseline=None,results=None,limits='',scopes=None):
        r=parsed(r) if any(isinstance(v,str) for v in r.values()) else r
        did=did or r['dataset'];method=r['method'];p=primary.get((did,method),{});reg=registry[did]
        assert p.get('group')!='zero_watermark','Zero verification is a separate evidence table'
        def field(*names,default=None):
            for n in names:
                if r.get(n) is not None:return r[n]
            return default
        source_path=ROOT/source;source_key=dict(dataset=did,method=method,variant=variant,source=u.rel(source_path),line=lineno)
        evidence_id=hashlib.sha256(u.js(source_key).encode()).hexdigest()[:16]
        inherited=module in ('primary','scientific_diagnostics','fixed_cluster','recluster','sql','anomaly_existing','supplemental_model')
        condition=field('current_condition_key','condition_key','comparison_group','comparison_group_id',default=p.get('current_condition_key') if inherited else None)
        info=field('information_bits',default=p.get('information_bits') if inherited else None)
        support=field('support_samples','support_cycles','support_rows','support','training_rows','input_cells','days',default=p.get('support_samples') if inherited else None)
        data=dict(evidence_id=evidence_id,dataset=did,dataset_name=reg['name'],domain=reg['domain'],method=method,module=module,use=label,
            evaluation_mode=mode,input_variant=variant or 'primary_saved_input',repeats=field('repeats','watermark_repeats',default=3),
            detection_passes=field('detection_passes','detection_pass',default=p.get('detection_pass') if inherited else None),
            information_bits=info,coded_bits=p.get('coded_bits') if inherited else None,
            full_message_recovered=field('full_message_recovered','full_messages',default=None),
            original_required=field('original_required',default=p.get('original_required') if inherited else None),
            auxiliary_bytes=field('side_bytes','side_bytes_range',default=p.get('side_bytes') if inherited else None),
            embedding_support=support,scoring_scope=scopes or field('full_scored_samples','full_samples','full_rows','clean_test_rows','score_positions',default=p.get('full_scored_samples') if inherited else None),
            field_checks=field('field_check_pass','fields_pass','field_passes','field_pass','constraints_passes',default=p.get('field_check_pass') if inherited else None),
            budget_checks=field('budget_check_pass','budget_passes','budget_pass',default=p.get('budget_check_pass') if inherited else None),
            comparison_conditions=dict(source_condition=condition,
                source_condition_role='current primary task condition' if module=='primary' else 'embedding/source condition only; do not reuse its task-model identity for this evaluation',
                evaluation=dict(module=module,mode=mode,variant=variant,source=u.rel(source_path),model=r.get('model',r.get('selected_model')))),
            original_baseline=baseline if baseline is not None else reg.get('original_baseline_metrics'),
            measured_results=results if results is not None else r,
            actual_modification=field('modified_fraction','changed_training_fraction_range',default='see source; embedding support is not actual modified count'),
            limits=[limits,reg.get('limitations'),r.get('scope_limit'),r.get('limitation'),r.get('boundary')],
            application_verdict='descriptive_or_explicit_output_scenario; no universal usability standard',
            source_table=u.rel(source_path),source_sha256=u.sha(source_path),source_csv_line=lineno,source_row=r)
        rows.append(data)
    for line,raw in enumerate(index,2):
        r=parsed(raw)
        if r['group']=='zero_watermark' or not r.get('records'):continue
        did=r['dataset'];reg=registry[did]
        metrics={k:r[k] for k in r if k.startswith(('full_','affected_','native_task','dem_task'))}
        add(u.rel(OLD/'use_impact_main_table.csv'),line,r,'primary',reg['use'],reg['evaluation_mode'],
            baseline=dict(raw_primary=r.get('full_raw_primary'),represented_primary=r.get('full_represented_primary'),task_baseline=reg.get('original_baseline_metrics')),
            results=metrics,limits='Primary dataset task; other input variants/models are separate rows')
    specs=[
      ('reports/rp1_scientific_coverage_v1/scientific_method_coverage.csv','scientific_diagnostics','领域量与信号诊断','fixed_numeric_algorithm',None),
      ('reports/rp1_parameter_anomaly_v1/anomaly_main_table.csv','anomaly_existing','冷却器异常检测','fixed_normal_only_model','D15'),
      ('reports/rp1_zero_cluster_v1/cluster_method_results.csv','fixed_cluster','固定聚类中心分组','fixed_clean_training_centers','D21'),
      ('reports/rp1_use_depth_v1/recluster_main_table.csv','recluster','水印数据重新聚类','transductive_refit_paired_initializations','D21'),
      ('reports/rp1_use_depth_v1/camels_event_main_table.csv','continuous_event','连续高流量事件计算','fixed_training_Q95_event_definition','D19'),
      ('reports/rp1_use_depth_v1/hydraulic_anomaly_main_table.csv','anomaly_normal_coverage','正常与异常输入覆盖验证','fixed_normal_only_model','D15'),
      ('reports/rp1_relational_query_v1/query_method_summary.csv','sql','关系型查询与字段约束','fixed_SQL_workload','D01'),
      ('reports/rp1_training_use_v1/method_comparison.csv','training_use','水印训练数据→训练→干净测试','retrained_on_watermarked_training_data',None),
      ('reports/rp1_independent_science_v1/block_comparison.csv','independent_input','已有独立输入验证','fixed_model_new_input',None),
      ('reports/rp1_task_model_validation_v1/method_task_comparison.csv','supplemental_model','补充任务模型评价','fixed_supplemental_model',None)]
    for source,module,label,mode,fixed in specs:
        for line,raw in enumerate(readrows(source),2):
            r=parsed(raw);did=fixed or r['dataset'];baseline=None;results=None;limits='';variant=r.get('station',r.get('block',module));scopes=None
            if module=='scientific_diagnostics':
                if did=='D04' or r.get('group')=='zero_watermark' or not r.get('scientific_results'):continue
                results=r['scientific_results'];baseline={'reference':'reference statistics retained in scientific_results; original→representation and representation→watermark must be distinguished'}
                label=r['scientific_metrics'];limits=r['scope_limit']
            elif module=='anomaly_existing':baseline=[parsed(a) for a in readrows('reports/rp1_parameter_anomaly_v1/anomaly_clean_baseline.csv') if a['phase']=='validation'];limits='normal coverage='+str(r['modified_normal_fpr_evaluable'])
            elif module=='fixed_cluster':baseline=[parsed(a) for a in readrows('reports/rp1_zero_cluster_v1/cluster_clean_baseline.csv') if a['phase']=='validation']
            elif module=='recluster':
                b=u.read(ROOT/'results/rp1_use_depth_v1/recluster/clean.json');baseline=dict(selected=b['metrics'][b['best']],all_initializations=b['metrics']);limits='120input records,5paired starts; not held-out prediction; select minimum SSE per view'
            elif module=='continuous_event':
                dd=[parsed(a) for a in readrows('reports/rp1_use_depth_v1/camels_event_details.csv') if a['station']==r['station'] and a['method']==r['method']]
                baseline=[{k:a[k] for k in ('repeat','contrast','before_events','after_events')} for a in dd];results=dict(summary=r,all_contrasts=dd)
                results['field_changes']=[parsed(a) for a in readrows('reports/rp1_use_depth_v1/field_changes.csv') if a['kind']=='camels' and a['station']==r['station'] and a['method']==r['method'] and a['phase']=='validation']
                limits='Q95 continuous-event scenario, not flood truth; unchanged unmodified flow field is not modification stability';scopes='1826days per basin; all6fields registration, flow event field separately'
            elif module=='anomaly_normal_coverage':
                dd=[parsed(a) for a in readrows('reports/rp1_use_depth_v1/hydraulic_anomaly_details.csv') if a['method']==r['method']]
                baseline=[dict(repeat=a['repeat'],scope=a['scope'],contrast=a['contrast'],metrics_before=a['metrics_before']) for a in dd];results=dict(summary=r,all_contrasts=dd);scopes='full169; affected64=32normal+32anomalous';limits='fixed threshold; other9methods with no normal coverage remain limited'
            elif module=='training_use':baseline={k:r[k] for k in r if k.startswith(('raw_primary','represented_primary'))};limits=r['boundary']
            elif module=='independent_input':
                baseline=[parsed(a) for a in readrows('reports/rp1_independent_science_v1/baseline_validation.csv') if a['dataset']==did and a['block']==r['block']]
            elif module=='supplemental_model':baseline={k:r[k] for k in r if k.startswith(('full_raw','affected_raw','full_represented','affected_represented'))};limits='Preserve weak original model result and new model result separately; no overwrite'
            elif module=='sql':baseline=dict(reference='original SQL outputs in per-record source',source_records=r['records']);limits=r['judgment_scope']
            add(source,line,r,module,label,mode,did,variant,baseline,results,limits,scopes)
    # Later implemented image-payload methods also have saved supplemental-model results.
    for source in ['reports/rp1_image_payload_v3/supplemental_task_comparison.csv','reports/rp1_image_payload_v4/supplemental_task_comparison.csv']:
        grouped=defaultdict(list)
        for line,raw in enumerate(readrows(source),2):grouped[(raw['dataset'],raw['method'])].append((line,parsed(raw)))
        for (did,method),rr in grouped.items():
            r=dict(dataset=did,method=method,repeats=len(rr),model=rr[0][1]['model'],paired_results=[v for _,v in rr])
            add(source,[n for n,_ in rr],r,'supplemental_model','补充任务模型评价','fixed_supplemental_model',did,'supplemental_model',
                baseline=[a['full']['represented'] for _,a in rr],limits='Baseline shown is represented input; raw baseline and model limits retained in dataset registry')
    for line,r in enumerate(dem,2):
        if r['tile']=='N40W106':continue # primary DEM view already includes all28 methods
        add(u.rel(REPORT/'dem_region_comparison.csv'),line,r,'dem_transfer','独立区域坡度与坡向计算','fixed_numeric_algorithm','D25',r['tile'],
            baseline={k:r[k] for k in ('original_elevation_std_m','original_slope_median_degrees','original_flat')},
            limits='same-product3regions including original; threshold/parameters frozen, no population generalization')
    assert len({r['evidence_id'] for r in rows})==len(rows)
    u.csvwrite(REPORT/'unified_evaluation_main_table.csv',rows)
    # Readable one-row-per-dataset overview. Evaluation rows are not extra combinations.
    coverage=[]
    for did,reg in registry.items():
        rr=[r for r in rows if r['dataset']==did];pp=[r for r in rr if r['module']=='primary'];groups=defaultdict(set)
        for r in rr:groups[(r['module'],r['use'])].add(r['method'])
        coverage.append(dict(dataset=did,name=reg['name'],domain=reg['domain'],primary_use=reg['use'],primary_metric=reg['primary_metric'],
            direct_methods=len(pp),primary_detection_all3=sum(int(r['detection_passes'])==3 for r in pp),
            task_modules=[dict(module=k[0],use=k[1],methods=len(v)) for k,v in groups.items()],
            baseline=reg.get('original_baseline_metrics'),original_primary=reg.get('original_primary'),simple_reference=reg.get('simple_references'),
            baseline_limits=reg.get('limitations'),supplemental_model=reg.get('supplemental_model'),evidence_rows=len(rr),
            method_scope='direct methods with records only; zeroverification separate; no addition of repeated uses to method-dataset count'))
    u.csvwrite(REPORT/'dataset_evaluation_overview.csv',coverage)
    updated_registry=[]
    for did,reg in registry.items():
        r=dict(reg);r['unified_overview']=u.rel(REPORT/'dataset_evaluation_overview.csv')
        r['completed_modules']=next(c['task_modules'] for c in coverage if c['dataset']==did)
        if did=='D25':
            r['name']='DEM Terrain Tiles';r['limitations']='28methods original region;3methods in2additional regions; no flow routing;6zero methods verified with failures retained'
            r['independent_evidence']=u.rel(REPORT/'dem_region_comparison.csv');r['zero_evidence']=u.rel(REPORT/'dem_zero_comparison.csv')
        updated_registry.append(r)
    u.csvwrite(REPORT/'dataset_task_metric_registry.csv',updated_registry)
    compatibility=readrows(OLD/'compatibility_final.csv')
    for r in compatibility:
        if r['group']=='zero_watermark':
            z=next(z for z in zero if z['method']==r['method']);r.update(status=z['status'],reason=z['verification_target'],validation_records=3,zero_result=u.rel(REPORT/'dem_zero_comparison.csv'))
    u.csvwrite(REPORT/'dem_compatibility_final.csv',compatibility)
    modules=[]
    for module in dict.fromkeys(r['module'] for r in rows):
        rr=[r for r in rows if r['module']==module];modules.append(dict(module=module,evidence_rows=len(rr),datasets=sorted({r['dataset'] for r in rr}),methods=len({r['method'] for r in rr}),
            scope='rows group method,input,task; nonindependent across modules; do not sum as independent experiments'))
    u.csvwrite(REPORT/'evaluation_module_coverage.csv',modules)
    # Refresh the880combination matrix. Only6 pending statuses are replaced.
    evidence=defaultdict(list)
    for r in rows:evidence[(r['dataset'],r['method'])].append(r['evidence_id'])
    zs={r['method']:r for r in zero}
    for filename in ['use_impact_main_table.csv','applicability_main_table.csv']:
        old=readrows(OLD/filename);new=[]
        for a in old:
            b=dict(a);key=(a['dataset'],a['method'])
            if a['dataset']=='D25' and a['group']=='zero_watermark':
                z=zs[a['method']];b.update(status=z['status'],reason=z['verification_target'],source_protocol='use-unified-v1',source_table=u.rel(REPORT/'dem_zero_comparison.csv'),
                    repeats=3,detection_pass=z['basic_passes'],information_bits=z['information_bits'],side_bytes=z['certificate_bytes'],support_samples=z['numeric_rows'],
                    records=z['records'],zero_verification=z,zero_task_evidence='unchanged input; deterministic terrain output unchanged; not new inference',
                    primary_metric='zero_content_verification',application_verdict='no universal integrity or usability judgment')
            b['unified_evidence_ids']=evidence.get(key,[]);b['unified_evaluation_table']=u.rel(REPORT/'unified_evaluation_main_table.csv')
            new.append(b)
        u.csvwrite(REPORT/filename,new)
        back=readrows(REPORT/filename);assert len(back)==880
        assert all(all(a[k]==b[k] for k in a) for a,b in zip(old,back) if not(a['dataset']=='D25' and a['group']=='zero_watermark'))
    return rows,coverage,modules

def main():
    w.lock();REPORT.mkdir(parents=True,exist_ok=True)
    dem,detail=dem_tables();zero=zero_tables();rows,coverage,modules=unified(dem,zero)
    display=[]
    for r in coverage:
        uses='；'.join(f"{a['use']}（{a['methods']}方法）" for a in r['task_modules'] if a['module'] not in ('primary','independent_input','supplemental_model','training_use'))
        modes='；'.join(a['use'] for a in r['task_modules'] if a['module'] in ('independent_input','supplemental_model','training_use'))
        display.append(dict(数据集=r['name'],主要用途=r['primary_use'],方法数=r['direct_methods'],补充评价=uses or '—',其他验证=modes or '—'))
    demdisplay=[dict(区域=r['tile'],方法=r['method'],检测=f"{r['detection_passes']}/3",坡度RMSE度=[round(v,4) for v in r['slope_rmse_degrees']],
        坡向MAE度=[round(v,4) for v in r['aspect_mae_degrees']],原始平坦位置=r['original_flat']) for r in dem]
    zerodisplay=[dict(方法=r['method'],注册行数=r['numeric_rows'],自身接受=f"{r['self_acceptances']}/3",不同内容误接受=f"{r['other_acceptances']}/3",
        长度匹配误接受=f"{r['length_matched_acceptances']}/9",错误凭据误接受=f"{r['wrong_key_message_accepted']}/{r['wrong_key_message_tests']}",基础条件通过=f"{r['basic_passes']}/3") for r in zero]
    report=f'''# 科学用途与机器学习统一评价及DEM独立区域验证

## Material Passport
模式：run与结果复核；用户授权本批执行。所有来源、参数、原始记录与成品可定位。新嵌入18份，复用原DEM代表成品9份；零水印24次注册（6校准、18验证）。无新增训练、机器学习推理或攻击实验。

当前40方法、22数据集、880登记组合。直接水印618已评价、130不兼容；零水印124已评价（包含检测失败）、8编码退化，DEM6项待核验已全部关闭。两个新地理瓦片属于D25同一数据产品的新输入，不计新增数据集。统一评价表{len(rows)}行按“数据集—方法—用途—输入/模型条件”组织，不能与880方法×数据集组合相加，也不当作独立样本数。

## 22数据集评价总览

{table(display,['数据集','主要用途','方法数','补充评价','其他验证'])}

[统一方法用途结果表](unified_evaluation_main_table.csv)包含原始基线、检测、消息量、辅助信息、字段与预算、输入范围、任务变化、条件和来源行号。[22数据集概览](dataset_evaluation_overview.csv)与[模块覆盖](evaluation_module_coverage.csv)提供精简入口。各条原始来源行完整保留，数值不重新估计。不同模型、不同评分范围和不同消息/访问条件分开；实际修改数缺少统一历史字段时明确跳转来源，不用输入覆盖数代替。零水印核验在独立表中，任务输出不变不作为核验有效的证据。

科学与机器学习是不同描述维度，可重叠。PDEBench既有固定POD重建也有流场量计算，CAMELS既有预测也有连续事件。监督分类、回归/预测、多标签、固定重建、异常检测、固定聚类、重新聚类、训练用途均保留；重新聚类不是独立测试预测。

## DEM独立区域：检测保持与任务变化分别判断

新增N39W106与N40W105，位置在下载和结果计算前固定。每区64×64、原生1米整数、单元最多改动1米；复用N40W106训练范围、参数、相同三组凭据及冻结检测阈值，无新校准嵌入。输入唯一ID随真实区域变化。完整消息、错误凭据、正确凭据无水印和另一固定区域负例均检查。

{table(demdisplay,['区域','方法','检测','坡度RMSE度','坡向MAE度','原始平坦位置'])}

新增18份中15份通过检测。DEM-DCT、QIM两个新区域各6/6通过；NSHGW在N39W106通过3/3，在N40W105通过0/3。后者有效分组24、拒绝40，不能完整承载当前64位配置；无预算投影改动，故当前失败不能归因于投影。此为已有配置的适用边界，不是原方法普遍失效。

N39W106原坡度中位数约32.74度；N40W105中位数0度，3844评分位置中2359个原本平坦。相同1米预算不能保证相同地形输出变化。坡向MAE仅在前后均有定义的位置计算，原平坦位置不混入角差；变为有定义/未定义的位置数与原坡度≥1度、<1度的分组单列，避免只凭40—55度的条件角差断言整体不可用。参见[27份成品明细](dem_region_details.csv)。不据3区域声称广泛地域泛化，也不合并为27个独立地理样本。

## DEM零水印：内容区分与输入保持分开

{table(zerodisplay,['方法','注册行数','自身接受','不同内容误接受','长度匹配误接受','错误凭据误接受','基础条件通过'])}

精确核验方法使用其accepted结果，不能用相似度1替代结构、ID与形状检查。Cui/Zhao仅用校准负例冻结阈值；验证中错误凭据接受超出预定条件时保留失败。9次精确方法错误密钥检查只作诊断，不与59组校准评分方法声称相同FPR保证。

- Camara在单字段DEM上退化为逐值特征组合，本次基础检查3/3通过；不能把多字段行列式方法的所有性质外推到此单列配置。
- Khan统计特征基础检查3/3通过，但固定ID、倒序排列数值仍被接受：保持数值统计不等于保持位置对应。
- BC的正整数符号位为常量，登记编码退化。DCT当前单字段分块为1×1，正高程的DCT符号也为常量。两者均接受不同内容，不隐去失败。
- Cui正确输入均可恢复消息，但错误凭据条件3份均未通过；Zhao完整消息均恢复，基础条件仅1/3通过，外部证书保留大量原值信息。
- Cui、Zhao本次单单元+1米诊断均接受，不能宣称逐单元完整性。所有证书篡改检查均拒绝。以上为内容核验诊断，没有删除/更新强度曲线或零水印鲁棒性实验。

[零水印分组主表](dem_zero_comparison.csv)明确64/512/4096行注册范围、辅助信息及核验目标；[逐注册结果](dem_zero_details.csv)保留阈值和负例。地形输出保持来自原始数据字节不变，不重复运行地形计算，也不将未注册位置称为受保护。

## 已有结果的统一解释

1. 检测通过与任务结果保持必须同时查看。原DEM28方法中仅12项三份均通过检测，全部满足1米存储约束仍有地形变化。
2. 标签或分组保持不能代表数值输出完全保持：PTB-XL信号量、异常分数、RNA-Seq到中心距离均有既有变化证据。
3. RNA-Seq固定中心分组保持，与重新聚类中QIM/MomentCorr各一份分组变化不矛盾；优化初始化与学习方式不同。五组配对初始化及原始基线保留。
4. CAMELS连续事件使用训练Q95场景。QIM5份各改变1个事件成员日；NSHGW两个流域未修改流量字段，不能据事件保持推断修改流量仍稳定。
5. Hydraulic三项正常记录补缺已完成；其余9项仅修改异常记录的配置仍不能回答修改正常记录后的误报影响。SQL结果保留字段合法但筛选集合改变的案例。
6. Shuttle补充模型与原始较弱模型分别登记；Gas Sensor Drift仍保留类别零召回限制。各数据集原始基线和简单参考不删减。

没有新增通用“可用/不可用”标签；精确输出、容差场景与真实用途要求仍分开。来源表中历史结论的条件不因合并而扩大。

## 复核与文件

独立复算包括新区域原始裁剪/坐标、18份成品整数预算、检测阈值继承、坡度/圆周坡向与平坦位置、24份零水印证书和负例；统一表来源行与主矩阵874行历史字段保持另行核对。结果见[verification.json](../../results/rp1_use_unified_v1/verification.json)。

首份检测汇总曾缺少key_sha256元数据，已留存错误和代码修订，复用已保存成品；未调参或重复嵌入。[协议](../../configs/rp1/use_unified_v1/protocol.json)、[最新880行用途表](use_impact_main_table.csv)、[适用条件表](applicability_main_table.csv)。原始DEM来源与授权说明沿用[上一批报告](../rp1_dem_benchmark_v1/report.md)，新瓦片下载URL和SHA256单独留档。
'''
    (REPORT/'report.md').write_text(report)
    u.write(OUT/'integration_sources.json',dict(sources=u.SOURCES,rows=len(rows),datasets=22,combinations=880,modules=modules))
    print('UNIFIED',len(rows),'rows;',Counter(r['module'] for r in rows),flush=True)

if __name__=='__main__':main()
