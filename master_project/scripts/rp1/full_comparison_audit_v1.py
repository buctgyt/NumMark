"""Read-only audit of all registered RP1 combinations and key adaptations.

No embedding, detector execution, threshold selection, training or attacks.
Historical results stay immutable. Recovered conditions retain their provenance;
shared input panels are NOT assertions of equal coding or optimal tuning.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from functools import lru_cache
import csv, hashlib, json, math
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_full_comparison_audit_v1'
SOURCES = {}
CHECKS = Counter()

def rel(p): return str(Path(p).resolve().relative_to(ROOT))
def track(p):
    p = ROOT / p
    if rel(p) not in SOURCES:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
        SOURCES[rel(p)] = h.hexdigest()
    return p
def read(p): return json.loads(track(p).read_text())
def rows(p):
    with track(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))
def parse(x):
    if x in ('', None): return None
    if x=='True':return True
    if x=='False':return False
    try: return json.loads(x)
    except (ValueError,TypeError): return x
def js(x): return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False)
def digest(x): return hashlib.sha256(js(x).encode()).hexdigest()
def ahash(x):
    x=np.ascontiguousarray(x)
    return hashlib.sha256(str((x.shape,x.dtype.str)).encode()+x.tobytes()).hexdigest()
def emit(name, rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rs:w.writerow({k:js(v) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()})
def nums(x):
    x=parse(x) if isinstance(x,str) else x
    return [float(v) for v in (x if isinstance(x,list) else [x]) if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)]
def stat(x, k):
    a=nums(x)
    return {k+'_min':min(a) if a else None,k+'_max':max(a) if a else None,k+'_mean':float(np.mean(a)) if a else None}
def md(headers,rs):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(v).replace('|','/') for v in r)+' |' for r in rs])+'\n'
def fmt(v): return '—' if v is None or v=='' else f'{float(v):.5g}'

@lru_cache(maxsize=2)
def prepared(path):
    with np.load(track(path),allow_pickle=False) as a:return dict(a)

REP_KEYS=['columns','quantum','training_std','integer_fields','nonnegative_fields','lower_ticks','upper_ticks','physical_budget','budget_ticks']
CORE=['dataset','task_model','score_indices','embedding_support','representation','represented_values','budget','function','information_bits','access','informed_group','credential','metric']

def recover_interface(m, recs, paths):
    did,name=m['dataset'],m['method']
    cfgpath=f'configs/rp1/interface_expansion_v1/{did}/{name}.json';cfg=read(cfgpath)
    assert all(r['configuration_sha256']==SOURCES[cfgpath] for r in recs)
    for f,h in cfg['code_sha256'].items():
        track(f);assert SOURCES[f]==h,f
    source=cfg['source_prepared'];a=prepared(source)
    assert SOURCES[source]==cfg['source_prepared_sha256']
    cp=f'results/rp1_interface_expansion_v1/controls/{did}/record.json';control=read(cp)
    ca=track(Path(cp).parent/'arrays.npz');assert SOURCES[rel(ca)]==control['arrays_sha256']
    ix=np.array(control['indices'],dtype=np.int64)
    rep=cfg['representation'];q=np.asarray(rep['quantum'])
    original=a['values'][ix];represented=(np.rint(original/q)*q).astype(original.dtype)
    for p,r in zip(paths,recs):
        with np.load(track(Path(p).parent/'candidate.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['indices'],ix)
            y=z['values'];assert y.shape==represented.shape
            assert np.count_nonzero(y!=represented)==r['changed_cells']
        assert r['original_task']==control['original_metrics'] and r['represented_task']==control['represented_metrics']
        CHECKS['interface_candidate_rechecked']+=1
    with np.load(ca,allow_pickle=False) as z: score_shape=list(z['prediction'].shape)
    # Keep this evaluator namespace separate from historical hashes: equality of
    # scores alone does not prove equality of scoring positions/model versions.
    c=dict(dataset=did, task_model=digest(dict(evaluator=cfg['code_sha256'],model_sources=cfg['model_sources'])),
           score_indices=digest(dict(prepared=cfg['source_prepared_sha256'],task_scope=cfg['task_scope'],phase='validation',prediction_shape=score_shape)),
           embedding_support=ahash(ix),representation=digest({k:rep.get(k) for k in REP_KEYS}),represented_values=ahash(represented),
           budget=rep['budget_ticks'],function='message',information_bits=cfg['information_bits'],
           access='original_derived_magnitude_statistics' if name=='ECGMetadata' else 'original_reference' if recs[0]['original_required'] else 'no_original_reference',
           informed_group='interface-v1; original evaluation and time-layout protocol retained',credential='secret_key')
    return c,dict(origin='recovered_interface_records_and_config',source_configuration=cfgpath,source_control=cp,
                  input_shape=list(original.shape),scored_prediction_shape=score_shape,
                  message_space_log2=math.log2(2**cfg['information_bits']-2) if name=='Shehab' else cfg['information_bits'],
                  message_distribution=cfg.get('payload_distribution','method-specific deterministic pseudorandom payload'),
                  note='Same-batch panels only; no historical/new-profile merge inferred from equal metric values')

def recover_dem(m,recs,paths):
    cfgpath='configs/rp1/dem_benchmark_v1/protocol.json';cfg=read(cfgpath)
    assert all(r['protocol_sha256']==SOURCES[cfgpath] for r in recs)
    ap='data/derived/dem_v1/D25/prepared.npz';a=prepared(ap)
    assert SOURCES[ap]==cfg['sources'][ap]
    grid=a['validation'];x=grid.reshape(-1,1).astype(float)
    coord=np.stack(np.meshgrid(a['validation_rows'],a['validation_cols'],indexing='ij'),axis=-1)
    for p,r in zip(paths,recs):
        for file,h in r['artifacts'].items():
            f=track(Path(p).parent/file);assert SOURCES[rel(f)]==h
        CHECKS['dem_artifact_sets_verified']+=1
    c=dict(dataset='D25',task_model=cfg['sources']['scripts/rp1/dem_benchmark_v1.py'],
           score_indices=digest(dict(coordinates=ahash(coord),interior='62x62; common central differences; flat aspect undefined')),
           embedding_support=ahash(coord),representation=digest(dict(quantum_m=1,bounds=[-32767,32767])),represented_values=ahash(x),
           budget=[1.0],function='message' if recs[0]['information_bits'] else 'presence',information_bits=recs[0]['information_bits'],
           access='original_reference' if recs[0]['original_required'] else 'no_original_reference',informed_group='DEM registered numerical coordinates',
           credential='public_message_or_reference' if m['method'] in ['SelfID','ST-Mark'] else 'secret_key')
    return c,dict(origin='recovered_dem_protocol_and_artifacts',source_configuration=cfgpath,input_shape=list(grid.shape),
                  scoring_positions=3844,score_unit='interior_grid_points; not input rows',message_distribution=cfg['credentials'])

KEY_ADAPTATIONS=[
 ('HGW','直方图移位；最多16384个位置','A/B是碰撞处理版本，不是已确认论文强度参数；当前接口没有逐字段预算输入',
  '预算在嵌入后施加；Forest已确认原生BER=0而预算后非零；保持可逆性未验证',
  'src/watermark/benchmark/domain_methods_v5.py','只评价适配配置；不能据此排除原HGW算法族'),
 ('NSHGW','按当前位置和长度分组，寻找相邻空桶','当前接口无连续扰动强度参数；有效分组由输入决定',
  'Forest的有效组完整，不能套用DEM分组不足解释；外部预算另行破坏嵌入',
  'src/watermark/benchmark/coverage2_methods.py','分组容量与预算处理分别诊断'),
 ('SCPW','同字段观测配对与相关扰动','residual_fraction可调；已进行三档开发比较，不是完整最优搜索',
  '原生参数可降低扰动，但舍入／预算仍可能改变编码关系',
  'src/watermark/benchmark/coverage3_methods.py','当前失败不能写成所有参数均无法满足预算'),
 ('QIM','抖动量化；64信息位、CRC16、三次编码重复','strength可调；解码映射依赖接收长度与位置',
  '240编码位与64信息位分开；删除后同步失效已有机制证据',
  'src/watermark/benchmark/methods.py','只针对当前位置映射实现，不推广所有QIM'),
 ('ATBaM-adapted','ID映射、Arnold置乱和低位修改','gamma控制位置选择间隔；当前只修改一个字段',
  '间隔影响冗余，不等于修改每个值的幅度；稳定ID是额外使用前提',
  'src/watermark/benchmark/parameter_tradeoff_v1.py','消息量、冗余、修改比例分别登记'),
 ('Shehab','单属性分区与有限模式搜索','部分扩展配置仅2位，且消息必须同时含0和1；此时消息空间仅2种',
  'max_sweeps=2是计算预算限制；不能把未收敛直接写成算法无解；2位长度不等于2位消息熵',
  'src/watermark/benchmark/interface_expansion_v1.py','2位配置单列，不与任意64位消息排名；低误差不能单独证明核验有效'),
 ('ECGMetadata','FFT幅值变化与Hamming编码','当前适配只取原方法的指定层；按连续窗口改变信息位数',
  '检测使用side中的原始频谱统计量beta；不等于无需原始信息，也不等于传输完整原数组',
  'src/watermark/benchmark/interface_expansion_v1.py','按原始派生统计量访问组比较，并保留证书大小'),
 ('DEM-DCT','数值网格DCT残差','有8位／16位等不同配置；部分适配替换了地形权重',
  '检测需要原始数值；8位不是64位同等容量；不同网格大小不合并',
  'src/watermark/benchmark/domain_methods_v5.py','适配身份、原始数据与信息量都必须列出'),
 ('Medical-CP','训练标签引导的特征选择与约束优化','训练标签和拟合信息属于方法资源，不是所有方法共同可用条件',
  '实现登记有Original等价辅助信息；不能仅根据original_required=False判为无原始信息',
  'src/watermark/benchmark/coverage4_methods.py','监督嵌入／原始等价信息单列，不将任务保持归因于纯盲嵌入'),
 ('Ontology-guided','数值正负／零等状态约束','当前适配保留工程数值状态，不是完整领域本体',
  '保持正负状态不保证科学事件、分类或预测输出保持',
  'src/watermark/benchmark/numerical_adapters_v2.py','不能把实现名称当作科学语义保持证据'),
 ('TabularMark','相对原始数值的存在性检测','处理位置数量受nw限制；无任意消息恢复接口',
  '原始数组访问与处理上限解释成本；原生分数不能与其他检测器数值直接排名',
  'src/watermark/benchmark/methods.py','成本须同时展示实际处理范围，不混入消息BER比较'),
 ('Huang2009-cluster-adapted','四组聚类与数值位修改','检测用到从原始输入选出的四个初始中心向量',
  'original_required=False只表示不传完整原数组；side中的initial_centers仍是部分原始信息',
  'src/watermark/benchmark/image_payload_v4.py','包括DEM在内统一登记部分原始中心信息，不与完全不依赖原始数值的配置混组'),
]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    master=rows('reports/rp1_interface_uses_v1/three_experiments_master.csv')
    em={(r['dataset'],r['method']):r for r in rows('reports/rp1_metrics_presentation_v2/embedding_main.csv')}
    detail={r['source_record']:r for r in rows('reports/rp1_experiment2_systematic_v1/primary_credential_details.csv')}
    oldcov={(r['dataset'],r['method']):r for r in rows('reports/rp1_coverage_reaudit_v1/coverage_audit.csv')}
    quality={r['dataset']:r for r in rows('reports/rp1_experiment2_systematic_v1/original_task_quality.csv')}
    use=rows('reports/rp1_interface_uses_v1/experiment2_main.csv')
    zm=rows('reports/rp1_metrics_presentation_v2/zero_watermark_metrics.csv')
    zby=defaultdict(list)
    for z in zm:zby[z['dataset'],z['method']].append(z)
    allrows=[];conditions=[];recordrows=[];zero=[];by_method=defaultdict(list);grouped=defaultdict(list)
    findings=[]; recovered=[]
    for m in master:
        key=m['dataset'],m['method'];did,name=key;paths=parse(m['source_records']) or []
        recs=[read(p) for p in paths]
        out={k:m.get(k) for k in ['dataset','dataset_name','method','status','group','availability_reason','scope_note']}
        out.update(source_records=paths,field_check=m['field_checks'],budget_check=m['budget_checks'],
                   information_bits=m['information_bits'],auxiliary_bytes=m['auxiliary_bytes'],
                   cost_scope='separate experiment; not joined to this configuration',
                   original_task_quality=quality.get(did,{}).get('limitations','DEM deterministic calculation'),
                   coverage_reason=oldcov[key]['audit_reason'],coverage_category=oldcov[key]['audit_category'])
        if m['group']=='zero_watermark':
            hashes=[];actual_bits=[];changed=[]
            for p,r in zip(paths,recs):
                hashes.append(r.get('data_hash',r.get('input_sha256')))
                actual_bits.append(len(r['payload_bits']) if isinstance(r.get('payload_bits'),list) else r.get('information_bits',r.get('external_message_bits')))
                if 'modified_cells' in r:changed.append(r['modified_cells']);assert r['modified_cells']==0
            zz=zby[key]
            z=dict(out,function='zero',registered_records=len(recs),input_hashes=hashes,
                   information_bits_from_records=actual_bits,unchanged_input_checks=len(changed),
                   native_scores=[z['score'] for z in zz],feature_scores=[z['feature_score'] for z in zz],
                   certificates_bytes=[r.get('certificate_bytes') for r in recs],
                   independent_comparison='within same zero method/input contract; no pooled scores',
                   old_checks={k:m[k] for k in ['negative_false_count','other_accepts','other_tests','experiment1_detected','experiment1_evaluated']})
            zero.append(z);allrows.append(z);by_method[name].append(z);continue
        e=em[key]
        if not recs:
            out.update(function='not_evaluated',comparison_status='not_evaluated; reason retained, not a recovery failure')
            allrows.append(out);by_method[name].append(out);continue
        assert len(recs)==3
        rr=[];params=[];coded=[];sidekeys=set();side_original=False
        for p,r in zip(paths,recs):
            d=detail[p];assert SOURCES[p]==d['source_sha256'],p
            aliases={'Shehab':{'Shehab','Shehab-capacity2048'}}
            assert r['dataset']==did and r['method'] in aliases.get(name,{name}),(p,did,name,r.get('dataset'),r.get('method'))
            metric=e['task_metric'];task=r.get('task',{})
            metrics=r.get('task_metrics',task.get('metrics',{}))
            observed=metrics.get(metric,metrics.get(metric.replace('_change_fraction','_changed_fraction')))
            if observed is None and did=='D16' and metric=='rmse':observed=metrics.get('rmse_Wh')
            if did=='D25':observed=task['all_interior']['slope_degrees']['rmse']
            if observed is None:observed=(parse(d['task_scopes']) or {}).get('full',{}).get('metrics',{}).get('watermarked',{}).get(metric)
            assert observed is not None and math.isclose(observed,float(d['watermarked_primary']),rel_tol=1e-12,abs_tol=1e-14),p
            assert d['source_metric_verified']=='True'
            CHECKS['primary_task_values_rechecked']+=1
            positive=r['positive'];ber=positive.get('message_ber');bits=positive.get('bits',positive.get('decoded_bits'))
            if ber is not None:
                assert math.isclose(float(d['message_ber']),ber,abs_tol=1e-12)
                if bits is not None:
                    bits=np.array([-1 if x is None else x for x in bits]);assert len(bits)==r['information_bits']
                    assert np.isin(bits,[-1,0,1]).all();assert (bits<0).mean()<=ber+1e-12
                    if r.get('payload_hex'):
                        payload=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))[:len(bits)]
                        assert np.isclose((bits!=payload).mean(),ber);CHECKS['payload_ber_recomputed']+=1
            CHECKS['primary_source_records_verified']+=1
            diag=r.get('diagnostics',{});pdict=r.get('method_parameters',r.get('parameters',{}));params.append(pdict)
            cb=len(positive['coded_bits']) if isinstance(positive.get('coded_bits'),list) else diag.get('coded_bits',pdict.get('coded_bits'))
            if cb is None:cb=parse(e['coded_bits'])
            coded.append(cb)
            sidepath=Path(p).parent/'side.json'
            if (ROOT/sidepath).exists():
                side=read(sidepath);sidekeys.update(side)
                side_original |= 'original_equivalent' in side
                artifacts=r.get('artifacts',{});expected=artifacts.get('side.json',artifacts.get(str(sidepath)))
                if expected:assert SOURCES[str(sidepath)]==expected;CHECKS['side_hash_checked']+=1
            numeric={k:parse(d[k]) for k in ['actual_modified_cells','allowed_support_cells','support_samples','full_scored_samples','field_pass','budget_pass','detection_checks_pass']}
            rr.append(dict(dataset=did,method=name,record_method=r['method'],repeat=r.get('repeat'),source_record=p,source_sha256=SOURCES[p],
                 information_bits=r['information_bits'],coded_bits=cb,parameters=pdict,ber=ber,native_score=positive.get('score'),
                 **numeric,task_metric=e['task_metric'],watermark_delta=parse(d['watermark_delta']),
                 reference_access=r.get('original_required'),auxiliary_bytes=r.get('side_bytes'),
                 projection_changed_cells=r.get('projection_changed_cells'),proposal_budget_exceed_cells=r.get('proposal_budget_exceed_cells')))
        recordrows.extend(rr)
        old=parse(e['comparison_group'])
        if isinstance(old,dict) and old:
            c={k:old.get(k) for k in CORE};origin=dict(origin='existing_structured_condition_checked_against_record_identity',
                note='Reuse registered input/model hashes; this audit does not rerun historical models or reload every original array')
        elif did=='D25':c,origin=recover_dem(m,recs,paths)
        else:c,origin=recover_interface(m,recs,paths)
        if not isinstance(old,dict):recovered.append(dict(dataset=did,method=name,previous=e['comparison_group'],**origin,conditions=c))
        c['function']='recipient_fingerprint' if name=='Li2005-adapted' else 'message' if e['function']=='message' else 'presence'
        c['metric']=e['task_metric']
        if name=='ECGMetadata':c['access']='original_derived_magnitude_statistics'
        if 'initial_centers' in sidekeys:c['access']='four_private_original_center_vectors'
        if side_original or name=='Medical-CP':c['access']='original_equivalent_side_information'
        if name=='Medical-CP':c['informed_group']='training_labels_and_original_equivalent_side'
        if not c.get('informed_group'):c['informed_group']='not_declared_in_historical_contract'
        if not c.get('credential'):c['credential']='public_message_or_reference' if name in ['SelfID','ST-Mark'] else 'secret_key'
        assert all(c.get(k) is not None for k in CORE),(key,c)
        gid=did+'-'+digest(c)[:12]
        # A second level exposes coding/credential restrictions rather than assuming
        # missing historical coding metadata implies equality.
        known_coding=all(isinstance(v,(int,float)) for v in coded)
        distribution=origin.get('message_distribution','historical_method_specific; not proven identical')
        access=c['access'];scope_alert=[]
        if not known_coding and e['function']=='message':scope_alert.append('coded_length_not_fully_registered')
        if e['function']=='presence':scope_alert.append('native_scores_not_comparable_across_detectors')
        if side_original:scope_alert.append('original_equivalent_information_in_side')
        support=nums([x['support_samples'] for x in rr]);scored=nums([x['full_scored_samples'] for x in rr])
        if support and scored and max(support)<min(scored):scope_alert.append('support_smaller_than_score_scope; affected output view required')
        if e['field_status']!='all_saved_checks_pass':scope_alert.append('saved_field_check_not_all_pass; distinguish preexisting raw violations')
        if name=='Shehab' and int(e['information_bits'])==2:scope_alert.append('two_serialized_bits_but_only_two_allowed_messages')
        before=nums(e['represented_task']);after=nums(e['watermarked_task']);assert len(before)==len(after)==3
        delta=[b-a for a,b in zip(before,after)]
        if e['task_metric']=='macro_f1':loss=[-100*x for x in delta];unit='F1 percentage points'
        elif e['task_metric'].startswith('rmse') and min(before)>0:loss=[100*x/b for x,b in zip(delta,before)];unit='relative RMSE percent'
        else:loss=delta;unit='native scientific output difference; not usability loss'
        out.update(function=c['function'],comparison_status='shared_input_panel_only',condition_group=gid,reference_access=access,
             historical_coverage_category=out['coverage_category'],coverage_category='evaluated_current_including_failures',
             condition_origin=origin['origin'],conditions=c,information_bits=int(e['information_bits']),coded_bits=coded,
             parameters=list({js(p):p for p in params}.values()),side_keys=sorted(sidekeys),message_distribution=distribution,
             coding_fully_registered=known_coding,**{k:e[k] for k in ['ber_mean','ber_min','ber_max','nrmse_mean','nrmse_min','nrmse_max','score_mean','score_min','score_max']},
             raw_task=nums(e['raw_task']),represented_task=before,watermarked_task=after,task_metric=e['task_metric'],
             delta_values=delta,loss_values=loss,loss_unit=unit,**stat(loss,'loss'),
             modified_fraction=e['modified_fraction'],support_samples=support,full_scored_samples=scored,
             comparison_limits=scope_alert,correctness_note=e['correctness_note'],
             saved_correctness_all=all(x['detection_checks_pass'] is True for x in rr),
             exact_message_all=all(x['ber']==0 for x in rr) if e['function']=='message' else None)
        allrows.append(out);by_method[name].append(out);grouped[gid].append(out)
        condition=dict(origin);condition.update(dataset=did,method=name,condition_group=gid,conditions=c,coded_bits=coded,
                               message_distribution=distribution,comparison_limits=scope_alert)
        conditions.append(condition)
    assert len(allrows)==880 and len(recordrows)==1917 and len(zero)==132 and len(conditions)==639
    assert len(recovered)==49
    emit('all_combinations.csv',allrows);emit('primary_records.csv',recordrows);emit('conditions.csv',conditions)
    emit('recovered_conditions.csv',recovered);emit('zero_comparison.csv',zero)
    groups=[];pairs=[]
    for gid,rs in sorted(grouped.items()):
        groups.append(dict(condition_group=gid,dataset=rs[0]['dataset'],function=rs[0]['function'],information_bits=rs[0]['information_bits'],
            reference_access=rs[0]['reference_access'],task_metric=rs[0]['task_metric'],combinations=len(rs),methods=[r['method'] for r in rs],
            conditions=rs[0]['conditions'],scope='input/payload-length/access panel; native redundancy, messages, support fractions and parameter search may differ'))
        for a,b in combinations(rs,2):
            pairs.append(dict(condition_group=gid,dataset=a['dataset'],method_a=a['method'],method_b=b['method'],function=a['function'],
                information_bits=a['information_bits'],ber_mean_a=a['ber_mean'],ber_mean_b=b['ber_mean'],
                nrmse_mean_a=a['nrmse_mean'],nrmse_mean_b=b['nrmse_mean'],loss_mean_a=a['loss_mean'],loss_mean_b=b['loss_mean'],
                loss_unit=a['loss_unit'],coded_bits_a=a['coded_bits'],coded_bits_b=b['coded_bits'],
                correctness_all_a=a['saved_correctness_all'],correctness_all_b=b['saved_correctness_all'],
                interpretation='descriptive paired configuration comparison, not algorithm ranking; native presence scores not compared'))
    emit('comparison_groups.csv',groups);emit('within_group_comparisons.csv',pairs)
    # All supplemental evidence retained, but no joining primary BER to new inputs.
    evidence=[]
    for u in use:
        refs=parse(u.get('source_records')) or []
        if not isinstance(refs,list):refs=[refs]
        evidence.append(dict(evidence_id=u['evidence_id'],dataset=u['dataset'],method=u['method'],module=u['module'],use=u['use'],
            input_variant=u['input_variant'],metric=u['metric'],raw=u['raw'],represented=u['represented'],watermarked=u['watermarked'],delta=u['delta'],
            embedding_support=u['embedding_support'],scoring_scope=u['scoring_scope'],limits=u['limits'],
            primary_watermark_join='same_primary_record' if u['module']=='primary' else 'forbidden_without_matching_artifact',
            source_table=u['source_table'],source_records=refs,
            source_table_present=(ROOT/u['source_table']).is_file(),
            current_primary_record_links=parse(next(m['source_records'] for m in master if (m['dataset'],m['method'])==(u['dataset'],u['method']))) if u['module']=='primary' else [],
            audit_level='primary_values_rechecked' if u['module']=='primary' else 'supplement_saved_summary; no new numerical re-evaluation',
            source_record_files_present=[bool(isinstance(p,str) and (ROOT/p).is_file()) for p in refs]))
    assert len(evidence)==1183;emit('use_evidence.csv',evidence)
    methods=[]
    for name,rs in sorted(by_method.items()):
        evaluated=[r for r in rs if r.get('condition_group')]
        z=[r for r in rs if r.get('function')=='zero']
        methods.append(dict(method=name,function=sorted({r['function'] for r in evaluated+z}),registered=len(rs),
            evaluated=len(evaluated) if not z else sum('degener' not in r['status'] for r in z),
            not_evaluated=sum(r.get('function')=='not_evaluated' for r in rs),encoding_degenerate=sum('degener' in r['status'] for r in z),
            information_bits=sorted({r['information_bits'] for r in evaluated}),
            reference_access=sorted({r['reference_access'] for r in evaluated}),
            exact_message_combinations=sum(r.get('exact_message_all') is True for r in evaluated),
            complete_saved_checks_combinations=sum(r.get('saved_correctness_all') is True for r in evaluated),
            shared_panel_combinations=sum(len(grouped[r['condition_group']])>=2 for r in evaluated),
            parameters=list({js(p):p for r in evaluated for p in r['parameters']}.values()),
            scope='coverage counts, not success probabilities; message error and correctness are separate'))
    emit('method_summary.csv',methods)
    datasets=[]
    for did in sorted({r['dataset'] for r in master}):
        rs=[r for r in allrows if r['dataset']==did];er=[r for r in rs if r.get('condition_group')]
        datasets.append(dict(dataset=did,dataset_name=rs[0]['dataset_name'],evaluated_direct=len(er),
            input_panels=len({r['condition_group'] for r in er}),multi_method_panel_combinations=sum(len(grouped[r['condition_group']])>=2 for r in er),
            message_exact_combinations=sum(r.get('exact_message_all') is True for r in er),
            saved_checks_all_combinations=sum(r.get('saved_correctness_all') is True for r in er),
            primary_metrics=sorted({r['task_metric'] for r in er}),information_bits=sorted({r['information_bits'] for r in er}),
            field_check_alerts=sum('saved_field_check_not_all_pass; distinguish preexisting raw violations' in r['comparison_limits'] for r in er)))
    emit('dataset_summary.csv',datasets)
    adaptations=[]
    for name,mechanism,parameter,issue,code,interpretation in KEY_ADAPTATIONS:
        track(code)
        adaptations.append(dict(method=name,mechanism=mechanism,parameter_and_native_control=parameter,
            key_adaptation_issue=issue,interpretation=interpretation,code=code,
            reviewed_profiles='current registered implementation; not a complete original-paper reproduction audit'))
    emit('key_adaptations.csv',adaptations)
    stages=rows('reports/rp1_scenario_comparison_v1/budget_stage_effects.csv')
    emit('budget_stage_reused.csv',stages)
    statistics_sources=rows('reports/rp1_experiment2_systematic_v1/statistics_source_availability.csv')
    for r in statistics_sources:r['file_present_now']=(ROOT/r['statistics_file']).is_file()
    emit('statistics_source_availability.csv',statistics_sources)
    cost=rows('reports/rp1_three_experiments_report_v1/cost_summary.csv')
    robustness=rows('reports/rp1_three_experiments_report_v1/robustness_method_coverage.csv')
    cb={r['method']:r for r in cost};rb={r['method']:r for r in robustness}
    separate=[];cost_details=[]
    for method in methods:
        name=method['method'];cc=cb.get(name);attack=rb.get(name)
        if cc:
            rec=read(cc['source_record'])
            stage1='registration' if cc['kind']=='zero' else 'embedding'
            stage2='verification' if cc['kind']=='zero' else 'detection'
            for stage,col in [(stage1,'core_first_65536_ms'),(stage2,'core_second_65536_ms')]:
                vals=[t['wall_seconds']*1000 for t in rec['timings'] if t['stage']==stage]
                assert len(vals)==3 and np.isclose(np.median(vals),float(cc[col]),rtol=1e-12)
                CHECKS['cost_medians_recomputed']+=1
            for n in [1024,2048,4096,8192,16384,32768,65536]:
                path=f'results/rp1_cost_scale_v1/execution/{name}/{n}/record.json'
                if (ROOT/path).exists():
                    cr=read(path)
                    cost_details.append(dict(method=name,rows=n,status=cr['status'],source_record=path,
                        information_bits=cr.get('information_bits'),parameters=cr.get('parameters'),
                        modified_cells=cr.get('modified_cells'),input_numeric_bytes=cr.get('input_numeric_bytes'),
                        threshold_scope=cr.get('threshold_scope'),core_timings=cr.get('timings'),
                        original_reference_bytes=cr.get('original_reference_bytes'),training_fit_bytes=cr.get('training_fit_bytes')))
                else:cost_details.append(dict(method=name,rows=n,status='record_unavailable; see existing cost capacity failure',source_record=path))
        separate.append(dict(method=name,cost_dataset='D24' if cc else None,cost_group=cc['kind'] if cc else None,
            existing_cost_sizes=[1024,2048,4096,8192,16384,32768,65536] if cc else [],
            core_first_65536_ms=cc['core_first_65536_ms'] if cc else None,
            core_second_65536_ms=cc['core_second_65536_ms'] if cc else None,
            cost_source_record=cc['source_record'] if cc else None,
            cost_join_to_primary_or_selected='not established; different input sizes/configurations',
            formal_robustness_dataset='D24' if attack else None,
            formal_robustness_status=attack['ber_status'] if attack else 'not_in_formal_attack_group',
            formal_qualified_credentials=attack['qualified_credentials'] if attack else None,
            attack_scope='existing Forest protocol; preattack exclusion retained; no new attacks'))
    emit('separate_cost_robustness.csv',separate);emit('cost_record_audit.csv',cost_details)
    summary=dict(registered_combinations=len(allrows),datasets=len(datasets),methods=len(methods),
        evaluated_direct=639,zero_evaluated=124,zero_degenerate=8,not_evaluated_direct=109,
        recovered_condition_combinations=len(recovered),input_panels=len(groups),
        multi_method_panels=sum(g['combinations']>=2 for g in groups),
        combinations_in_multi_method_panels=sum(g['combinations'] for g in groups if g['combinations']>=2),
        descriptive_pairs=len(pairs),key_adaptations=len(adaptations),
        shorter_than_64_message_combinations=sum(0<r.get('information_bits',0)<64 for r in allrows if r.get('condition_group')),
        exact_message_combinations=sum(r.get('exact_message_all') is True for r in allrows),
        exact_message_but_saved_checks_not_all=sum(r.get('exact_message_all') is True and not r['saved_correctness_all'] for r in allrows),
        coded_length_known_combinations=sum(r.get('coding_fully_registered') is True for r in allrows if r.get('function') in ['message','recipient_fingerprint']),
        use_evidence_rows=len(evidence),supplement_summary_only=sum(r['module']!='primary' for r in evidence),
        missing_historical_use_table_links=sum(not r['source_table_present'] for r in evidence),
        unavailable_old_statistics_files=sum(not r['file_present_now'] for r in statistics_sources),
        cost_methods=len(cost),cost_registered_configurations=len(cost_details),
        cost_complete_configurations=sum(r['status']=='complete' for r in cost_details),
        formal_robustness_registered_methods=len(robustness),formal_robustness_qualified_methods=sum(int(r['qualified_credentials'])>0 for r in robustness),
        source_checks=dict(CHECKS),new_embeddings=0,new_training=0,new_attacks=0,new_detector_calls=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (OUT/'source_manifest.json').write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
    (OUT/'comparison_tables.md').write_text('# 全范围分组比较索引\n\n已评价包括失败。下表计数仅用于覆盖核查，不是成功概率或跨数据集排名。\n\n## 数据集\n\n'+md(
      ['数据集','已评价有失真组合','输入条件组','有同组方法的组合','消息全恢复组合','信息位数'],
      [[r['dataset_name'],r['evaluated_direct'],r['input_panels'],r['multi_method_panel_combinations'],r['message_exact_combinations'],r['information_bits']] for r in datasets])+
      '\n## 方法\n\n'+md(['方法','已评价','未评价','编码退化','信息位数','原始信息访问'],
      [[r['method'],r['evaluated'],r['not_evaluated'],r['encoding_degenerate'],r['information_bits'],r['reference_access']] for r in methods])+
      '\n## 各输入条件组\n\n表内BER、任务变化仍保留每配置结果；不同消息内容、编码冗余和有限选参范围须同时查看。\n\n'+''.join(
      '\n### '+g['condition_group']+'\n\n'+str(g['function'])+'；信息位='+str(g['information_bits'])+'；'+g['reference_access']+'；任务='+g['task_metric']+'。\n\n'+
      md(['方法','BER均值','BER最小—最大','NRMSE均值','任务变化均值','单位','编码位数'],
      [[r['method'],fmt(r['ber_mean']),fmt(r['ber_min'])+'—'+fmt(r['ber_max']),fmt(r['nrmse_mean']),fmt(r['loss_mean']),r['loss_unit'],r['coded_bits']] for r in grouped[g['condition_group']]]) for g in groups))
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
