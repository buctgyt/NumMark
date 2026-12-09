"""Integrate evidence without pooling incompatible protocols or recounting embeddings."""
import csv,json,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import precision_completion_v10 as p
from scripts.rp1 import ecg_credentials_v10 as e
OUT=ROOT/'reports/rp1_evidence_completion_v10'
SOURCES=[]
def rows(path):
    path=ROOT/path;SOURCES.append(path)
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(name,data):
    if not data:return
    keys=list(dict.fromkeys(k for r in data for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:json.dumps(p.old.clean(v),ensure_ascii=False,separators=(',',':')) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in data)
def parse(s,default=None):
    if not s:return default
    try:return json.loads(s)
    except (ValueError,TypeError):return s
def yes(v):return v is True or v=='True'
def range_(xs):
    xs=[float(x) for x in xs if x is not None and x!=''];return [min(xs),max(xs)] if xs else []
def fmt(xs):
    v=range_(xs);return '—' if not v else f'{v[0]:.4g}–{v[1]:.4g}'
def verdict(n,d,fields=None,budget=None,payload=None,local=None,unsupported=False):
    if unsupported:return '接口不支持；不计检测失败'
    parts=[]
    if fields is not None and fields<n:parts.append('存在字段约束失败')
    if budget is not None and budget<n:parts.append('存在嵌入预算失败')
    parts.append('检测重复均通过' if d==n else ('检测全部失败' if d==0 else '检测仅部分重复通过'))
    if payload is not None and payload<n:parts.append('消息完整恢复未全部通过')
    parts.append(f'满足已登记局部用途要求{local}/{n}' if local is not None else '任务变化已报告；未指定用途容差')
    return '；'.join(parts)

def run():
    OUT.mkdir(parents=True,exist_ok=True);p.lock();e.check()
    main=rows('reports/rp1_literature_comparison_v9/formal_main_table.csv')
    budget=rows('reports/rp1_budget_processing_v6/budget_records.csv');processing=rows('reports/rp1_budget_processing_v6/processing_records.csv')
    joint=rows('reports/rp1_low_budget_precision_v7/validation_table.csv');zero=rows('results/rp1_zero_evaluation_v1/cases.csv')
    assert len(main)==500 and Counter(r['status'] for r in main)=={'complete':383,'incompatible':117}
    names={r['dataset']:r['dataset_name'] for r in main};conditions=[];registry=[];source_records=set()
    def evidence(group,did,method,condition,record,repeat,equivalent=None,**extra):
        canonical=p.rel(ROOT/(equivalent or record));physical=p.rel(ROOT/record);source_records.add(physical)
        registry.append(dict(group=group,dataset=did,method=method,condition=condition,repeat=repeat,source_record=physical,
          source_sha256=p.sha(ROOT/physical),effective_source=canonical,evidence_id=p.fingerprint([canonical,condition if group in ('ecg_credential','zero_integrity') else 'record']),**extra))
    def add(group,did,method,condition,n,d=None,field=None,bud=None,payload=None,**extra):
        row=dict(condition_id=f'{group}:{did}:{method}:{condition}',group=group,dataset=did,dataset_name=names.get(did,did),method=method,condition=condition,
          repeats=n,detection_pass=d,field_pass=field,embedding_budget_pass=bud,payload_recovered=payload,**extra)
        conditions.append(row);return row
    for r in main:
        complete=r['status']=='complete';n=3 if complete else 0
        paths=[x for x in parse(r['records_paths'],[]) if '/validation/' in x]
        if complete:assert len(paths)==3,(r['dataset'],r['method'],paths)
        recs=[p.read(ROOT/x) for x in paths]
        for path,rec in zip(paths,recs):evidence('basic',r['dataset'],r['method'],'published',path,rec.get('repeat'),new_this_batch=False)
        capability=parse(r['capability'],{});d=int(r['detection_pass'] or 0);field=int(r['field_constraints_pass'] or 0);bud=int(r['budget_pass'] or 0)
        payload=int(r['payload_recovered']) if r['payload_recovered'] else (sum(rec.get('positive',{}).get('payload_match') is True for rec in recs) if recs and all(rec.get('positive',{}).get('payload_match') is not None for rec in recs) else None)
        validations=[rec.get('validation',rec.get('detection_validation',{})) for rec in recs]
        add('basic',r['dataset'],r['method'],'published',n,d if complete else None,field if complete else None,bud if complete else None,payload,
          protocol=r['protocol'],detection_function=r['comparison_group'] or (capability.get('function') if isinstance(capability,dict) else ''),
          information_bits=r['information_bits'],original_required=r['original_required'],auxiliary_bytes=r['side_bytes'],
          support_samples=r['support_samples'],support_cells=r['support_cells'],parameters=r['method_parameters'],
          null_families=[v.get('families',v.get('null_families')) for v in validations],
          detection_thresholds=[v.get('threshold') for v in validations],conditional_upper95=[v.get('conditional_upper95',v.get('conditional_rate_upper')) for v in validations],
          payload_ber=[rec.get('positive',{}).get('message_ber') for rec in recs],comparison_warning=r['comparison_warning'],
          distortion=r['watermark_normalized_rmse'],task_metrics=r['task_metrics'],reference_task=r['represented_task'],
          cost_seconds=r['pipeline_seconds'],timing_excluded_repeats=r['timing_excluded_repeats'],
          applicability=verdict(n,d,field,bud,payload) if complete else '当前适配不兼容：'+r['reason'],
          limit='固定数据/模型/支持范围；协议分组；未处理条件不代表处理后适用',source_records=paths,
          supplemental_condition_ids=[])
    assert len(registry)==len({r['effective_source'] for r in registry})==1149
    cap10={(r['dataset'],r['method'],r['repeat']):r['record_path'] for r in budget if r['budget_cap']=='10'}
    for r in budget:
        equivalent=cap10[r['dataset'],r['method'],r['repeat']] if yes(r['executed_duplicate']) else None
        evidence('budget',r['dataset'],r['method'],'cap'+r['budget_cap'],r['record_path'],r['repeat'],equivalent,
          requested_cap=r['budget_cap'],effective_cap=r['effective_cap'],historically_executed_duplicate=r['executed_duplicate'],new_this_batch=False)
    grouped=defaultdict(list)
    for r in budget:grouped[r['dataset'],r['method'],r['budget_cap']].append(r)
    for (did,name,cap),rs in sorted(grouped.items()):
        d=sum(yes(r['detection_pass']) for r in rs);f=sum(yes(r['field_constraints_pass']) for r in rs);b=sum(yes(r['budget_pass']) for r in rs)
        add('budget',did,name,'cap'+cap,3,d,f,b,sum(yes(r['payload_match']) for r in rs),protocol='budget-processing-v6',
          information_bits=rs[0]['information_bits'],auxiliary_bytes=[r['side_bytes'] for r in rs],original_required=rs[0]['original_required'],
          parameters=rs[0]['parameters'],effective_cap=rs[0]['effective_cap'],equivalent_condition='cap10' if cap!=rs[0]['effective_cap'] else '',
          distortion=[r['nrmse'] for r in rs],task_metrics=[parse(r['task_metrics']) for r in rs],paired_task=[parse(r['paired_outputs']) for r in rs],
          cost_seconds=[r['pipeline_seconds'] for r in rs],null_families=199,source_records=[r['record_path'] for r in rs],
          applicability=verdict(3,d,f,b),limit='历史cap10复用；HGW/WATERMILL低cap未改变实际配置，不能计独立预算点')
    grouped=defaultdict(list)
    for r in processing:
        grouped[r['dataset'],r['method'],r['operation']].append(r)
        evidence('processing_v6',r['dataset'],r['method'],r['operation'],r['record_path'],r['repeat'],new_this_batch=False)
    for (did,name,op),rs in sorted(grouped.items()):
        evaluable=sum(r['detection_status']=='evaluated_native_receiver' for r in rs);d=sum(yes(r['detection_pass']) for r in rs);f=sum(yes(r['field_constraints_pass']) for r in rs)
        add('processing_v6',did,name,op,3,d if evaluable else None,f,None,sum(yes(r['payload_match']) for r in rs) if evaluable else None,
          protocol='budget-processing-v6',information_bits=rs[0]['information_bits'],auxiliary_bytes=[r['side_bytes'] for r in rs],original_required=rs[0]['original_required'],
          parameters=rs[0]['parameters'],null_families=199,distortion=[r['added_nrmse'] for r in rs],
          task_metrics=[parse(r['task_metrics']) for r in rs],paired_task=[parse(r['added_outputs']) for r in rs],
          processing_only_task=[parse(r['processing_outputs']) for r in rs],total_task=[parse(r['total_outputs']) for r in rs],
          cost_seconds=[r['pipeline_seconds'] for r in rs],source_records=[r['record_path'] for r in rs],
          applicability=verdict(3,d,f,unsupported=not evaluable),limit='固定原校准阈值；原生接收接口；抽样为一个固定子集；不重复嵌入')
    for op in ('none','q2','q4'):
        rs=[r for r in joint if r['operation']==op];d=sum(yes(r['detection_pass']) for r in rs);j=sum(yes(r['joint_requirement_pass']) for r in rs)
        for r in rs:evidence('joint_v7','D15','QIM',op,r['record_path'],r['repeat'],new_this_batch=False)
        add('joint_v7','D15','QIM','cap2_'+op,5,d,5,5,sum(yes(r['payload_match']) for r in rs),protocol='low-budget-precision-v7',
          information_bits=64,auxiliary_bytes=[r['side_bytes'] for r in rs],original_required=False,support_samples=169,
          null_families=199,task_metrics=[{k:r[k] for k in ('accuracy','macro_f1','changed_labels','changed_labels_vs_processed_control')} for r in rs],
          distortion=[r['added_nrmse'] for r in rs],cost_seconds=[r['pipeline_seconds'] for r in rs],
          local_requirement='检测/消息/字段/嵌入预算通过且固定分类标签与准确率不变',local_requirement_pass=j,
          applicability=verdict(5,d,5,5,local=j),source_records=[r['record_path'] for r in rs],limit='仅此固定169窗口和分类器；5新密钥不等于5个数据集')
    precision=[];grouped=defaultdict(list)
    for path in sorted((p.OUT/'precision').glob('*/*/*/*/record.json')):
        r=p.verify_record(path);grouped[r['dataset'],r['method'],r['operation']].append(r)
        detail={k:r[k] for k in ['dataset','method','repeat','operation','evaluation_id','information_bits','side_bytes','validation','original_validation','positive','embedding_budget_pass','field_constraints_pass','paired','task_metrics','processed_control_task_metrics','affected_score_samples','total_score_samples','processing_normalized_rmse','watermark_increment_normalized_rmse','seconds','values_sha256']}
        detail.update(source_record=r['source_record'],record_path=p.rel(path));precision.append(detail)
        evidence('precision_v10',r['dataset'],r['method'],r['operation'],p.rel(path),r['repeat'],new_this_batch=True,new_embedding=False)
    assert len(precision)==24
    precision_groups=[]
    for (did,name,op),rs in sorted(grouped.items()):
        n=3;d=sum(r['validation']['detection_checks_pass'] for r in rs);pay=sum(r['positive']['payload_match'] is True for r in rs)
        metric='mhw_membership_changed_cell_days' if did=='D04' else 'output_rmse';unit='格点日' if did=='D04' else 'mm/day'
        g=dict(dataset=did,method=name,operation=op,original_detection=sum(r['original_validation']['detection_checks_pass'] for r in rs),detection_pass=d,payload_recovered=pay,
          affected_primary_increment=range_([r['paired']['affected']['watermark_increment'][metric] for r in rs]),unit=unit,
          dhw_increment_rmse_C_weeks=range_([r['paired']['affected']['watermark_increment'].get('dhw_change_rmse_C_weeks') for r in rs]))
        precision_groups.append(g)
        add('precision_v10',did,name,op,n,d,3,sum(r['embedding_budget_pass'] for r in rs),pay,protocol='precision-completion-v10',
          information_bits=rs[0]['information_bits'],auxiliary_bytes=[r['side_bytes'] for r in rs],original_required=False,
          support_samples=64,null_families=59,distortion=[r['watermark_increment_normalized_rmse'] for r in rs],
          task_metrics=[r['task_metrics'] for r in rs],paired_task=[r['paired'] for r in rs],cost_seconds=[r['seconds'] for r in rs],
          applicability=verdict(n,d,3,3,pay),source_records=[x['record_path'] for x in precision if (x['dataset'],x['method'],x['operation'])==(did,name,op)],
          limit='只处理指定64窗口；原阈值不变；处理未裁剪；公开标识匹配/秘密密钥检测分组；无用途容差')
    dump('precision_results.csv',precision);dump('precision_conditions.csv',precision_groups)
    ecg=[p.verify_record(e.OUT/'validation'/f'r{r}/record.json') for r in range(3)];ecgdetails=[]
    for profile in (*e.PROFILES,'joint'):
        d=sum(r['validation'][profile]['detection_checks_pass'] for r in ecg)
        for r in ecg:
            path=p.rel(e.OUT/'validation'/f"r{r['repeat']}/record.json")
            evidence('ecg_credential','D20','ECGMetadata',profile,path,r['repeat'],new_this_batch=True,new_embedding_profile_duplicate=profile!='joint')
            ecgdetails.append(dict(profile=profile,repeat=r['repeat'],**r['validation'][profile],positive_score=r['positive']['score'],payload_match=r['positive']['payload_match'],
              information_bits=32,side_bytes=r['side_bytes'],field_pass=r['field_constraints_pass'],budget_pass=r['budget_pass'],
              affected_prediction_change_rmse=r['affected_prediction_change_rmse'],task_metrics=r['task_metrics'],record_path=path))
        add('ecg_credential','D20','ECGMetadata',profile,3,d,3,3,3,protocol='ecg-credentials-v10',
          information_bits=32,auxiliary_bytes=[r['side_bytes'] for r in ecg],original_required='original-derived beta required; original array only at registration',support_samples=32,
          null_families=59,distortion=[r['watermark_normalized_rmse'] for r in ecg],task_metrics=[r['task_metrics'] for r in ecg],
          cost_seconds=[r['seconds'] for r in ecg],source_records=[p.rel(e.OUT/'validation'/f'r{r}/record.json') for r in range(3)],
          applicability=verdict(3,d,3,3,3),limit='三组负例与联合判定共用3份新验证嵌入，不计12次独立重复；原论文robust层适配，非完整临床复现')
    dump('ecg_credential_results.csv',ecgdetails)
    grouped=defaultdict(list)
    for r in zero:
        if r['phase']=='validation':
            grouped[r['dataset'],r['method'],r['case']].append(r)
            evidence('zero_integrity',r['dataset'],r['method'],r['case'],r['source'],r['repeat'],new_this_batch=False,zero_registration_reused=True)
    for (did,name,case),rs in sorted(grouped.items()):
        passed=sum(yes(r['passed']) for r in rs)
        add('zero_integrity',did,name,case,3,None,None,None,None,protocol='zero-evaluation-v1',
          integrity_requirement_pass=passed,expected_accept=rs[0]['expected_accept'],accepted=sum(yes(r['accepted']) for r in rs),
          task_metrics='原值不变；复用原始任务，无重复计算',distortion=0,cost_seconds=[r['seconds'] for r in rs],
          source_records=[r['source'] for r in rs],applicability=f'登记的完整性规则满足{passed}/3',
          limit='Camara脆弱完整性；CanonicalHash仅精确内容参照；本地登记模拟；非稳健来源检测')
    for r in conditions:
        if r['group']=='basic':r['supplemental_condition_ids']=[c['condition_id'] for c in conditions if c['group'] not in ('basic','zero_integrity') and (c['dataset'],c['method'])==(r['dataset'],r['method'])]
    assert len({r['condition_id'] for r in conditions})==len(conditions)
    dump('applicability_conditions.csv',conditions);dump('evidence_registry.csv',registry)
    for r,c in zip(main,conditions[:500]):
        r['current_applicability']=c['applicability'];r['supplemental_condition_ids']=c['supplemental_condition_ids'];r['applicability_condition_id']=c['condition_id']
    dump('main_table.csv',main)
    gaps=[
      dict(item='已有基本/预算/处理/联合/零水印结果整合',status='完成',new_embeddings=0,new_evaluations=0,reason='保留协议差异，关联历史来源与等效预算'),
      dict(item='SelfID/SensorStream × OISST/CAMELS ×2q/4q ×3重复',status='完成',new_embeddings=0,new_evaluations=24,reason='新增缺失处理条件；复用12份成品和4份共享处理对照'),
      dict(item='ECG完整凭据机制与检测验证',status='完成（失败结果保留）',new_embeddings=6,new_evaluations=3,reason='3校准+3验证；3负例分组+联合判定共用成品，非12次新验证'),
      dict(item='历史HGW/WATERMILL低预算、QIM已确认精度边界',status='复用；不重跑',new_embeddings=0,new_evaluations=0,reason='v6等效配置和v7明确边界已有证据'),
      dict(item='零水印已完成完整性挑战',status='复用；不重跑',new_embeddings=0,new_evaluations=0,reason='原值不变；任务输出不变；转置碰撞失败保留'),
      dict(item='稳定恢复消息与处理鲁棒性',status='后续按用途选择',new_embeddings=0,new_evaluations=0,reason='CAMELS/SensorStream2q恢复3/3但检测2/3；仅当需要该用途时补预登记稳定性，不全矩阵扫参'),
      dict(item='ECG跨数据阴性与谱统计差异',status='边界已确认；不盲目加重复',new_embeddings=0,new_evaluations=0,reason='先明确同数据注册核验还是跨数据检索；修改检测分数属于新适配版本，须重新校准'),
      dict(item='稳健零水印/PhiMark',status='机制材料未齐；保持待办',new_embeddings=0,new_evaluations=0,reason='没有完整可执行方法，不虚填性能；本轮不扩范围')]
    dump('experiment_gap_manifest.csv',gaps)
    manifest={p.rel(f):p.sha(f) for f in SOURCES}
    manifest.update({path:p.sha(ROOT/path) for path in sorted(source_records)})
    p.write(OUT/'source_manifest.json',manifest)
    summary=dict(direct_methods=25,datasets=20,registered_basic_combinations=500,evaluated_basic_combinations=383,incompatible=117,
      basic_validation_records=1149,conditions=len(conditions),condition_groups=dict(Counter(c['group'] for c in conditions)),
      precision_new_evaluations=24,precision_reused_embeddings=12,precision_shared_controls=4,precision_new_embeddings=0,
      precision_detection_pass=sum(r['validation']['detection_checks_pass'] for r in precision),
      precision_payload_recovered=sum(r['positive']['payload_match'] is True for r in precision),
      precision_detect_and_recover=sum(r['validation']['detection_checks_pass'] and r['positive']['payload_match'] is True for r in precision),
      ecg_new_embeddings=6,ecg_new_calibration=3,ecg_new_validation=3,ecg_joint_detection_pass=0,ecg_payload_recovered=3,
      new_training_runs=0,budget_display_conditions=36,budget_effective_conditions=20,budget_new_effective_validation_from_v6=24,
      historical_reused_validation=1149,new_processing_and_ecg_validation=27,ecg_profile_rows_not_independent=12,
      precision_groups=precision_groups,verification=p.read(p.OUT/'verification.json'))
    assert summary['ecg_joint_detection_pass']==sum(r['validation']['joint']['detection_checks_pass'] for r in ecg)
    p.write(OUT/'summary.json',summary)
    lines=['# 现有结果整合、关键缺口补实验与适用条件（v10）','',
      '本轮完成整合与定向补实验。基本覆盖仍是 **25项直接嵌入方法 ×20个数据源：383个已评价组合、117个不兼容组合**。新增条件评价不增加方法或数据集数量。零水印继续单独分组。','',
      '## 从哪里看结果','',
      '- [500组合主表](main_table.csv)：检测、扰动、字段/预算、任务、辅助信息、成本及补充条件索引。',
      '- [适用条件总表](applicability_conditions.csv)：655条条件登记，包含500基本组合、36预算登记（20种有效条件）、20历史处理条件、3联合条件、8新精度条件、4 ECG凭据判定、84零水印挑战条件；不是655个独立实验。',
      '- [证据来源索引](evidence_registry.csv)与[来源哈希](source_manifest.json)：复用和等效配置明确标识，ECG四种判定共享3份验证成品。',
      '- [本轮精度明细](precision_results.csv)、[精度分组表](precision_conditions.csv)、[ECG明细](ecg_credential_results.csv)、[补实验清单](experiment_gap_manifest.csv)。','',
      '## 本轮实际工作量','',
      '| 工作 | 实际新增 | 复用 |','|---|---|---|',
      '| 精度处理 | 24份处理后检测与任务评价；4份处理对照 | 12份现有嵌入成品，0次新嵌入 |',
      '| ECG凭据 | 3次校准嵌入＋3次验证嵌入；各含3类负例与联合判定 | 既有数据划分、模型和适配参数 |',
      '| 整合 | 统一主表、条件表与来源索引 | v6/v7/v9及零水印结果；0次新训练 |','',
      '未重跑全部500组合。v8已纳入v9，不再叠加；v6的HGW无效低预算设置、WATERMILL已确认等效设置不当新增预算证据；历史重复产物仅登记，不为整理删除冻结来源。','',
      '## 精度处理的新结果','',
      'q是各字段的原表示精度；2q/4q为四舍六入五成双的精度处理。阈值沿用原校准，处理后不重新投影或裁剪。每组3次已有密钥/消息重复；仅处理登记的64个完整窗口。其他数据负例也作相同处理。','',
      '| 数据集 | 方法 | 处理 | 原检测通过 | 处理后检测通过 | 完整消息恢复 | 水印相对处理对照的任务增量（受影响位置） |',
      '|---|---|---|---:|---:|---:|---|']
    for g in precision_groups:
        metric=f"MHW改变{g['affected_primary_increment'][0]:g}–{g['affected_primary_increment'][1]:g}格点日；DHW RMSE {fmt(g['dhw_increment_rmse_C_weeks'])} ℃·周" if g['dataset']=='D04' else f"预测输出差RMSE {fmt(g['affected_primary_increment'])} mm/day"
        lines.append(f"| {names[g['dataset']]} | {g['method']} | {g['operation']} | {g['original_detection']}/3 | {g['detection_pass']}/3 | {g['payload_recovered']}/3 | {metric} |")
    lines += ['',f"24份处理评价中，检测检查通过{summary['precision_detection_pass']}份，完整消息恢复{summary['precision_payload_recovered']}份，同时满足两项{summary['precision_detect_and_recover']}份；这是工作量摘要，不能作为跨功能方法排名。全部24份字段约束通过。SelfID属于公开标识匹配；SensorStream属于密钥检测，消息量也不同。",'',
      'SelfID在OISST的2q条件检测3/3，但消息恢复0/3，说明候选标识相关性通过不等于完整恢复；CAMELS的SensorStream在2q恢复3/3、检测2/3，不能称稳定通过。处理有时提高匹配分数，因此不能仅用平均分数或一次通过判定稳定性。','',
      '任务比较同时给出“原表示→仅处理”“仅处理→水印后处理”“原表示→水印后处理”，并列完整评分范围与受影响位置。MHW直接比较事件成员日和类别，DHW保留℃·周，CAMELS保留mm/day；不能用两个相对原始数据的误差之差替代直接配对差。上表是变化量，不是科学损害阈值。','',
      '## ECG完整凭据核查与验证','',
      '原论文将κ与原始傅里叶幅值统计量β共同作为凭据θ；β在嵌入前从原始ECG得到。接收端使用登记β，不能从待检测数据重算β。[原论文PDF](https://www.ee.bilkent.edu.tr/~kozat/papers/5_1.pdf)；[本地原文](../rp1_baseline_six_audit_v3/sources/C06.txt)。本次使用已保存的原文，在线重新打开超时，不声称新下载成功。','',
      '固定适配实现、强度、预算与32个1000采样点/12导联记录，冻结协议后生成3校准＋3验证新密钥/消息。分别测试：①正确κβ下替代消息；②同一原始数据注册的替代κ及配套β；③其他原始数据注册的替代κβ。各组均保留正确凭据下未嵌入和其他数据负例，另给出覆盖全部组的联合阈值。','',
      '| 判定条件 | 冻结阈值 | 正例分数范围 | 检测通过 | 消息恢复 |','|---|---:|---|---:|---:|']
    thresholds=p.read(e.OUT/'thresholds.json')
    labels={'candidate_message':'替代消息＋共同负例','paired_same_original':'同原始数据配对凭据＋共同负例','foreign_credential':'其他原始数据凭据＋共同负例','joint':'全部组联合'}
    for profile in (*e.PROFILES,'joint'):
        lines.append(f"| {labels[profile]} | {thresholds[profile]:.6g} | {fmt([r['positive']['score'] for r in ecg])} | {sum(r['validation'][profile]['detection_checks_pass'] for r in ecg)}/3 | 3/3 |")
    lines += ['',
      '失败直接发生在正例分数低于冻结阈值：前两组的阈值受校准阶段其他数据负例影响，其他数据凭据组进一步提高了阈值。当前频谱统计差异可大于嵌入信号，正确恢复消息不足以支持可靠的跨数据判别。这里依据保存分数解释此配置的失败，不断言原论文方法在所有数据上失效。旧“改κ、固定β”的0/3结果仍作为部分凭据扰动诊断保留，新协议也没有通过。','',
      '本适配仅实现robust层；记录/导联联合统计、Hamming编码与消息掩码均已登记，不等于原论文完整临床实现。替代凭据在离线实验注册时使用原始数据；不假设接收端拥有原始数组。新密钥重复仍使用既有数据划分，不是新数据集盲测。','',
      '## 已有证据现在如何使用','',
      '| 条件 | 当前能支持的结论 | 不能推出 |','|---|---|---|',
      '| Hydraulic/QIM，cap2、无处理或2q | v7各5/5同时满足检测、消息、字段、嵌入预算与固定分类标签/准确率保持 | 其他模型/数据或所有科学用途可用 |',
      '| Hydraulic/QIM，cap2、4q | 0/5检测通过而标签保持，已有明确失败边界 | 需要重复整轮参数扫描 |',
      '| v6的精度与抽样 | 检测可调用48/60、通过24；12原生抽样接口不支持单列 | 把接口不支持当检测失败；推广到任意丢行方式 |',
      '| SelfID/SensorStream新精度条件 | 检测、完整恢复、处理本身和水印任务增量分别报告 | 用检测通过替代消息恢复或用途判定 |',
      '| ECG完整凭据 | 新3验证均能恢复消息，但均未通过登记检测条件 | 通过删掉其他数据负例宣布可靠检测 |',
      '| Camara脆弱零水印 | 复用504场景核验与1062错误密钥核验；转置碰撞失败保留 | 稳健来源认证或法律权属证明 |','',
      '## 公平性、复用和剩余边界','',
      '基本矩阵保留各历史协议的消息量、辅助信息、支持范围与负例数，不能按383组合统一排名。v6/v7常用199负例族，本轮及v8/v9为59；95%条件上界仅针对每份成品的伪随机族，不是总体误报率或多重比较保证。ECG联合判定对同一族取各组及两种输入的OR，只计59族，不把它们计成177独立重复。','',
      '除v7明确登记的局部标签保持用途外，适用条件表不凭空填写行业容差；可以直接筛选检测/消息/约束，再按表内实际任务变化匹配将来的用途要求。无容差不阻止继续完成benchmark，也不意味着必须逐数据集寻找专家签字。','',
      '后续不立即扩大所有预算和处理的笛卡尔积。优先从总表选一个需要支持的具体用途：例如要求CAMELS在2q仍能恢复消息并可靠检测，才补其检测稳定性；ECG若要修改检测分数，必须先明确注册核验或跨数据检索的目标，再作为新版本重新校准。稳健零水印机制未齐仍列待办，不填虚构成绩。','',
      '## 复核与复算','',
      '[本地复核回执](../../results/rp1_evidence_completion_v10/verification.json)：24份处理成品、4份对照、6次ECG嵌入/任务重放；三输入检测重算；每份成品/凭据组的最强负例族两输入重算；全部已保存负例用于重算判定。历史验证回执复用，不重跑历史任务。','',
      '脚本：`scripts/rp1/precision_completion_v10.py`、`ecg_credentials_v10.py`、`verify_evidence_completion_v10.py`、`report_evidence_completion_v10.py`。协议：`configs/rp1/evidence_completion_v10/`。任务模型不重新训练。数值成品和辅助信息均保存SHA256；缓存仅在来源、方法、参数、凭据、阈值、处理和评分配置一致时复用。','',
      '本轮4项单元检查通过，另有上述端到端重放。核验共享本地实现，不声称外部独立审查。费用是实验环境并行墙钟时间，保留v9暂停导致不可比的时间标记；ECG各负例分组共享计算，不能累计为4倍成本。','',
      '## Material Passport','',
      '- 类型：基于本地冻结结果的整合与新增实验；新增协议在结果产生前保存，未按验证结果调参。',
      '- 来源：v6/v7/v9及零水印CSV/JSON、ECG原文PDF/TXT、固定数据与模型；哈希见来源清单及两个新协议。',
      '- 分离：历史已曝光数据、校准数据、新随机密钥验证明确区分；没有新的独立数据源或外部领域容差。',
      '- 范围：通用与科学数值数据；无新增图像/音频/视频/模型/生成水印；未改旧冻结结果。',
      '- 完成度：本轮计划的整合、24项处理、ECG协议核查/验证及条件表均完成；稳健零水印机制缺口保留。','']
    assert len(conditions)==655
    (OUT/'report.md').write_text('\n'.join(lines))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('precision_groups','verification')},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
