"""Verify low-strength evidence and join existing coverage without pooled ranks."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import hydraulic_joint_v3 as run
from scripts.rp1.review_covertype_expansion_v1 import csvread,csvwrite
from watermark.benchmark.detection_protocol import upper_binomial
h,v2=run.h,run.v2
read,write,sha=run.read,run.write,run.sha
OUT=run.OUT; REPORT=ROOT/'reports/rp1_hydraulic_joint_v3'
BASE=ROOT/'reports/rp1_zero_robust_completion_v1'

def rel(p):return str(p.relative_to(ROOT))
def paths():return sorted((OUT/'execution').rglob('record.json'))
def decode(value):
    if not isinstance(value,str):return value
    if not value:return None
    try:return json.loads(value)
    except (ValueError,TypeError):return value

def verify_reference():
    from scripts.rp1 import hydraulic_matched_reference_v3 as matched
    matched.lock();pp=sorted(matched.OUT.rglob('record.json'));assert len(pp)==69
    counts=Counter();sources={rel(matched.CFG):sha(matched.CFG)}
    for p in pp:
        r=read(p);n,k=r['method'],r['repeat'];assert r['protocol_sha256']==sha(matched.CFG)
        assert sha(ROOT/r['source_record'])==r['source_sha256'];sources[rel(p)]=sha(p)
        c,old,sp,pos,y,mv,cv,ov,mask,donors=v2.attacked(n,'update',0,k)
        cc=np.rint(cv/c['rep'].quantum).reshape(-1,4);mc=np.rint(mv/c['rep'].quantum).reshape(-1,4);oc=np.rint(ov/c['rep'].quantum).reshape(-1,4)
        meth,_=v2.fix.receiver(n,pos);key,payload=h.credentials(n,k,old);side=read(sp.parent/'side.json')
        for field,x in [('positive',mc),('unmarked_control',cc),('other_data',oc)]:
            assert h.detect(n,meth,cc,x,side,key,payload)['score']==r[field]['score'];counts['reference_detector_replays']+=1
        for j in (0,58):
            bad=h.seed(n,k,'wrong-key',j);bp=h.seed(n,k,'wrong-message',j)[:len(payload)] if n=='SelfID' else payload
            for field,x in [('unmarked_score',cc),('marked_score',mc)]:
                assert h.detect(n,meth,cc,x,side,bad,bp)['score']==r['null_trials'][j][field];counts['reference_negative_spotchecks']+=1
        for t in r['null_trials']:
            accepted=(t['unmarked_score']>=r['threshold'] or t['marked_score']>=r['threshold'])
            if n=='Li2005-adapted':accepted=accepted or t['wrong_recipient_score']>=r['threshold']
            # Existing adapters use score threshold; receiver-specific acceptance
            # may also require CRC, so only cross-check the recorded family result
            # directly for numeric-score receivers, and rely on sampled replays otherwise.
            if n in h.LIT3 or n=='Li2005-adapted':assert bool(accepted)==t['accepted']
        v=r['validation'];false=sum(t['accepted'] for t in r['null_trials'])
        assert v['wrong_family_false_count']==false and v['conditional_upper95']==upper_binomial(false,59)
        assert r['detection_pass']==(v['positive_accepted'] and not v['unmarked_accepted'] and not v['other_accepted'] and v['conditional_upper95']<=.05)
        counts['matched_reference_records']+=1
    write(OUT/'reference_verification.json',dict(passed=True,counts=dict(counts),sources=sources,code_sha256=sha(Path(__file__))))
    print('REFERENCE_VERIFIED',dict(counts),flush=True)

def verify():
    cfg=run.lock(); pp=paths(); expected=len(cfg['methods'])*len(cfg['attacks'])*len(cfg['levels'])*3
    assert len(pp)==expected;counts=Counter();receipts={}
    model=h.readnp(h.prior.v3.entry('D15')/'model.npz')
    for p in pp:
        rec=read(p); receipts[rel(p)]=sha(p)
        assert rec['protocol_sha256']==sha(run.CFG) and rec['dataset']=='D15'
        for f,d in rec['artifacts'].items():assert sha(ROOT/f)==d
        assert sha(ROOT/rec['source_record'])==rec['source_sha256']
        name,attack,level,r=rec['method'],rec['attack'],rec['level'],rec['repeat']
        c,old,sp,pos,y,mv,cv,ov,mask,donors=v2.attacked(name,attack,level,r)
        arr=h.readnp(p.parent/'arrays.npz');pred=h.readnp(p.parent/'prediction.npz')
        for k,value in [('marked',mv),('unmarked',cv),('other',ov),('positions',pos),('indices',c['idx']),('target',y),('mask',mask),('donors',donors)]:np.testing.assert_array_equal(arr[k],value)
        np.testing.assert_array_equal(pred['target'],y)
        for label,values,task in [('marked',mv,'task_marked'),('unmarked',cv,'task_control')]:
            f=run.independent_features(values)
            logits=np.column_stack((np.ones(len(f)),(f-model['mean'])/model['scale']))@model['weights']
            actual=model['classes'][logits.argmax(1)]
            np.testing.assert_array_equal(actual,pred[label])
            assert run.class_metrics(y,actual,model['classes'])==rec[task]
            counts['independent_feature_and_model_replays']+=1
        assert rec['class_flips']==np.count_nonzero(pred['marked']!=pred['unmarked'])
        assert rec['actually_changed_control_cells']==np.count_nonzero(cv!=c['represented'])
        assert rec['threshold']==old.get('detection_validation',old.get('validation'))['threshold']
        cc=np.rint(cv/c['rep'].quantum).reshape(-1,4);mc=np.rint(mv/c['rep'].quantum).reshape(-1,4);oc=np.rint(ov/c['rep'].quantum).reshape(-1,4)
        meth,_=v2.fix.receiver(name,pos);key,payload=h.credentials(name,r,old);side=read(sp.parent/'side.json')
        for field,x in [('positive',mc),('unmarked_control',cc),('other_data',oc)]:
            actual=h.detect(name,meth,cc,x,side,key,payload)
            assert actual['score']==rec[field]['score']
            for keyfield in ('bits','payload_match','message_ber'):
                if keyfield in actual:assert actual[keyfield]==rec[field][keyfield]
            counts['detector_replays']+=1
        for k in (0,58):
            bad=h.seed(name,r,'wrong-key',k)
            for field,x in [('unmarked_score',cc),('marked_score',mc)]:
                assert h.detect(name,meth,cc,x,side,bad,payload)['score']==rec['null_trials'][k][field]
                counts['wrong_credential_spotchecks']+=1
        v=rec['validation'];false=sum(t['accepted'] for t in rec['null_trials'])
        assert v['wrong_family_false_count']==false and v['wrong_family_count']==59
        assert v['conditional_upper95']==upper_binomial(false,59)
        assert v['detection_checks_pass']==(v['positive_accepted'] and not v['unmarked_accepted'] and not v['other_accepted'] and v['conditional_upper95']<=.05)
        counts['new_records_verified']+=1
    # Existing detector replays are retained in their original verification receipt.
    # Recheck hashes and all task metrics before joining, without rerunning detectors.
    old_verify=v2.OUT/'verification.json';assert read(old_verify)['passed']
    for p in sorted((v2.OUT/'execution').rglob('record.json')):
        rec=read(p);receipts[rel(p)]=sha(p)
        for f,d in rec['artifacts'].items():assert sha(ROOT/f)==d
        pp=h.readnp(p.parent/'prediction.npz')
        for label,field in [('marked','task_marked'),('unmarked','task_control')]:
            assert run.class_metrics(pp['target'],pp[label],model['classes'])==rec[field]
        counts['historical_records_hash_and_task_checked']+=1
    for f in ('current_main_table.csv','zero_current_main_table.csv'):
        receipts[rel(BASE/f)]=sha(BASE/f)
    for p in (v2.OUT/'unprocessed_reference.json',old_verify,OUT/'control_audit.json',run.CFG):receipts[rel(p)]=sha(p)
    assert counts['historical_records_hash_and_task_checked']==1380
    write(OUT/'verification.json',dict(passed=True,counts=dict(counts),sources=receipts,code_sha256=sha(Path(__file__)),
        prior_detector_verification=rel(old_verify),scope='New detections replayed; old detector verification reused, all old task metrics rechecked. No population inference.'))
    print('VERIFIED',dict(counts),flush=True)

def make_detail(p, baseline):
    r=read(p);b=baseline[(r['method'],r['repeat'])];v=r.get('validation');pos=r.get('positive',{})
    detected=bool(v and v['detection_checks_pass']);full=pos.get('payload_match') if r['information_bits'] else None
    orig=r['original_control_task']['accuracy'];ctrl=r['task_control']['accuracy'];mark=r['task_marked']['accuracy']
    # Replacement targets differ from original targets; report the contrast but
    # do not interpret it as paired loss on identical examples.
    paired=r['attack']!='replace'
    field_count=lambda x:x['below_lower']+x['above_upper']+x['nonfinite']
    state=('receiver_unsupported' if not v else 'unprocessed_reference_failed' if not b['detection_pass'] else
           'processed_detection_failed' if not detected else 'detected_message_incomplete' if full is False else 'detection_checks_passed')
    out=dict(dataset='D15',method=r['method'],attack=r['attack'],level=r['level'],repeat=r['repeat'],
        condition_id=f"D15:{r['method']}:{r['attack']}:{r['level']}:r{r['repeat']}",
        evidence_batch='v3_low_strength' if p.is_relative_to(OUT) else 'v2_conventional',
        baseline_detection_pass=b['detection_pass'],historical_reference_pass=b['historical_reference_pass'],receiver_status=r['detection_status'],detection_pass=detected if v else None,
        negative_cohort_matched=not bool(r['reused_record']),
        causal_attribution='descriptive_only_old_negative_protocol' if r['reused_record'] else 'same_negative_credentials_as_reference',
        detection_state=state,full_message_recovered=full,information_bits=r['information_bits'],
        message_ber=pos.get('message_ber'),side_bytes=r['side_bytes'],original_required=r['original_required'],
        receiver_policy=r['receiver_policy'],threshold=r['threshold'],wrong_false=v['wrong_family_false_count'] if v else None,
        wrong_count=v['wrong_family_count'] if v else None,conditional_upper95=v['conditional_upper95'] if v else None,
        source_samples=r['source_samples'],scored_samples=r['scored_samples'],selected_units=r['selected_units'],
        rate_denominator=r['rate_denominator'],actual_rate=r['selected_units']/r['rate_denominator'],
        changed_control_cells=r['actually_changed_control_cells'],
        original_accuracy=orig,processed_control_accuracy=ctrl,marked_accuracy=mark,
        control_loss_pp=100*(orig-ctrl) if paired else None,total_loss_pp=100*(orig-mark) if paired else None,
        additional_watermark_loss_pp=100*(ctrl-mark),prediction_changes=r['class_flips'],
        prediction_change_fraction=r['class_flips']/r['scored_samples'],
        processed_control_macro_f1=r['task_control']['macro_f1'],marked_macro_f1=r['task_marked']['macro_f1'],
        original_field_violations=field_count(r['stats_original']),processed_field_violations=field_count(r['stats_control']),
        marked_field_violations=field_count(r['stats_marked']),watermark_nrmse=r['watermark_nrmse'],processing_nrmse=r['processing_nrmse'],
        pipeline_seconds=r['seconds'],same_targets_as_original=paired,task_judgment='observed changes; application tolerance unspecified',
        record=rel(p),source_record=r['source_record'],source_sha256=r['source_sha256'])
    for tol in (0,1,5):
        # Descriptive sensitivity scenarios; absolute changes so improvements
        # are also visible, never silently classed as unchanged.
        out[f'detection_and_total_abs_accuracy_change_le_{tol}pp']=(bool(detected and abs(orig-mark)*100<=tol+1e-12) if paired else None)
        out[f'detection_and_added_abs_accuracy_change_le_{tol}pp']=bool(detected and abs(ctrl-mark)*100<=tol+1e-12)
    out['detection_and_identical_processed_predictions']=bool(detected and r['class_flips']==0)
    return out

def baseline_rows(refs):
    rows=[]
    for ref in refs:
        n,r=ref['method'],ref['repeat'];sp=ROOT/ref['source_record'];old=read(sp);c=h.context(n)
        assert sha(sp)==ref['source_sha256']
        loc=np.searchsorted(c['fullidx'],c['idx'])
        pred=h.readnp(sp.parent/'prediction.npz')['prediction'][loc]
        cp=c['control_prediction'][loc];target=c['a']['target'][c['idx']]
        rows.append(dict(dataset='D15',method=n,repeat=r,source_samples=len(target),baseline_detection_pass=ref['detection_pass'],
            historical_reference_pass=ref['historical_reference_pass'],matched_wrong_false=ref['validation']['wrong_family_false_count'],
            matched_wrong_count=ref['validation']['wrong_family_count'],
            original_history_detection_pass=ref['source_validation']['detection_checks_pass'],
            full_message_recovered=old['positive'].get('payload_match') if old['information_bits'] else None,
            information_bits=old['information_bits'],side_bytes=old['side_bytes'],
            represented_control_accuracy=float(np.mean(cp==target)),marked_accuracy=float(np.mean(pred==target)),
            prediction_changes=int(np.count_nonzero(pred!=cp)),target_histogram=run.histogram(target),
            source_record=ref['source_record'],other_accepted=ref['other_accepted']))
    return rows

def publish():
    ver=read(OUT/'verification.json');assert ver['passed']
    for p,d in ver['sources'].items():assert sha(ROOT/p)==d,p
    rv=read(OUT/'reference_verification.json');assert rv['passed']
    for p,d in rv['sources'].items():assert sha(ROOT/p)==d,p
    refs=[read(p) for p in sorted((OUT/'matched_reference').rglob('record.json'))];base={(r['method'],r['repeat']):r for r in refs}
    baselines=baseline_rows(refs);csvwrite(REPORT/'unprocessed_reference.csv',baselines)
    detail=[make_detail(p,base) for p in sorted((v2.OUT/'execution').rglob('record.json'))+paths()]
    groups=defaultdict(list)
    for r in detail:groups[(r['method'],r['attack'],r['level'])].append(r)
    profiles=[]
    for (n,a,l),rr in sorted(groups.items()):
        assert len(rr)==3;rr.sort(key=lambda r:r['repeat']);ev=[r for r in rr if r['detection_pass'] is not None]
        profiles.append(dict(dataset='D15',method=n,attack=a,level=l,repeats=3,source_samples=rr[0]['source_samples'],scored_samples=rr[0]['scored_samples'],
            baseline_pass=sum(r['baseline_detection_pass'] for r in rr),evaluable=len(ev),unsupported=3-len(ev),
            negative_cohort_matched=all(r['negative_cohort_matched'] for r in rr),
            detection_pass=sum(r['detection_pass'] for r in ev),
            full_message_recovered=sum(r['full_message_recovered'] is True for r in ev) if rr[0]['information_bits'] else None,
            message_evaluable=sum(r['full_message_recovered'] is not None for r in ev),information_bits=rr[0]['information_bits'],
            side_bytes=[r['side_bytes'] for r in rr],original_required=rr[0]['original_required'],
            marked_accuracy=[r['marked_accuracy'] for r in rr],processed_control_accuracy=[r['processed_control_accuracy'] for r in rr],
            original_accuracy=[r['original_accuracy'] for r in rr],control_loss_pp=[r['control_loss_pp'] for r in rr],
            total_loss_pp=[r['total_loss_pp'] for r in rr],additional_watermark_loss_pp=[r['additional_watermark_loss_pp'] for r in rr],
            prediction_changes=[r['prediction_changes'] for r in rr],prediction_change_fraction=[r['prediction_change_fraction'] for r in rr],
            marked_field_violations=[r['marked_field_violations'] for r in rr],processed_field_violations=[r['processed_field_violations'] for r in rr],
            watermark_nrmse=[r['watermark_nrmse'] for r in rr],processing_nrmse=[r['processing_nrmse'] for r in rr],
            states=[r['detection_state'] for r in rr],actual_rate=rr[0]['actual_rate'],
            wrong_false=[r['wrong_false'] for r in ev],wrong_count=[r['wrong_count'] for r in ev],
            pipeline_seconds=[r['pipeline_seconds'] for r in rr],records=[r['record'] for r in rr],
            sensitivity={str(t):dict(total=sum(r[f'detection_and_total_abs_accuracy_change_le_{t}pp'] is True for r in rr) if a!='replace' else None,
                added=sum(r[f'detection_and_added_abs_accuracy_change_le_{t}pp'] for r in rr)) for t in (0,1,5)}))
    csvwrite(REPORT/'attack_joint_details.csv',detail);csvwrite(REPORT/'attack_joint_main_table.csv',profiles)
    write(OUT/'attack_joint_main_table.json',profiles)
    # Join by method/dataset; retain all existing comparison conditions verbatim.
    direct=csvread(BASE/'current_main_table.csv');zero=csvread(BASE/'zero_current_main_table.csv');index=[]
    for row in direct:
        if 'current_robustness_profiles' in row:row['supplemental_precision_subset_profiles']=row.pop('current_robustness_profiles')
        if 'robustness_report' in row:row['supplemental_precision_subset_report']=row.pop('robustness_report')
        rr=[p for p in profiles if p['method']==row['method']] if row['dataset']=='D15' else []
        row.update(current_conventional_attack_profiles=len(rr),conventional_attack_table=rel(REPORT/'attack_joint_main_table.csv') if rr else '',
            conventional_join_key=f"D15:{row['method']}" if rr else '',
            current_joint_report=rel(REPORT/'report.md'))
        index.append(dict(dataset=row['dataset'],method=row['method'],group='direct_embedding',status=row['status'],
            detection_result=row.get('detection_pass') or row.get('validation_detection'),
            task_metrics=row.get('task_metrics') or row.get('support_task_metrics'),
            task_reference=row.get('represented_task') or row.get('represented_task_metrics'),
            task_judgment=row.get('task_judgment') or row.get('current_applicability'),
            information_bits=row.get('information_bits'),auxiliary_bytes=row.get('side_bytes'),original_required=row.get('original_required'),
            comparison_group=row.get('comparison_group'),support_samples=row.get('support_samples') or row.get('support_shape'),
            field_constraints=row.get('field_constraints_pass'),budget_result=row.get('budget_pass'),
            conventional_attack_profiles=len(rr),conventional_reference=rel(REPORT/'attack_joint_main_table.csv') if rr else '',
            full_evidence=rel(REPORT/'direct_current_main_table.csv'),source_table=row.get('source_table'),
            condition='source protocol retained; no global suitability score'))
    for row in zero:
        index.append(dict(dataset=row['dataset'],method=row['method'],group='zero_watermark',status=row['status'],
            detection_result=row.get('new_summary') or row.get('evidence_profiles'),
            task_judgment='no data embedding; integrity/content verification separate',conventional_attack_profiles=0,
            full_evidence=rel(REPORT/'zero_current_main_table.csv'),condition='zero robustness excluded; original support and feature-collision limits retained'))
    assert len(direct)==546 and Counter(r['status'] for r in direct)=={'complete':422,'incompatible':124}
    assert len(zero)==105 and Counter(r['status'] for r in zero)=={'evaluated_including_failures':98,'known_encoding_degeneracy':7}
    csvwrite(REPORT/'direct_current_main_table.csv',direct);csvwrite(REPORT/'zero_current_main_table.csv',zero)
    csvwrite(REPORT/'applicability_index.csv',index)
    summary=dict(data_sources=21,direct_methods=26,zero_methods=5,direct_pairs=len(direct),zero_pairs=len(zero),
        applicability_rows=len(index),processed_profiles=len(profiles),processed_records=len(detail),historical_records=1380,
        new_records=len(paths()),new_methods=list(run.METHODS),new_levels=read(run.CFG)['levels'],
        control_precheck_evaluations=len(read(OUT/'control_audit.json')['rows']),new_embeddings=0,new_training=0,zero_robustness=False,
        baseline_methods_pass3=[n for n in h.METHODS if sum(x['baseline_detection_pass'] for x in baselines if x['method']==n)==3],
        baseline_methods_pass0=[n for n in h.METHODS if sum(x['baseline_detection_pass'] for x in baselines if x['method']==n)==0],
        baseline_pass_counts={n:sum(x['baseline_detection_pass'] for x in baselines if x['method']==n) for n in h.METHODS},
        historical_baseline_pass_counts={n:sum(x['historical_reference_pass'] for x in baselines if x['method']==n) for n in h.METHODS},
        new_matched_reference_records=69,
        unsupported_records=sum(r['detection_pass'] is None for r in detail),
        new_detection_pass=sum(r['detection_pass'] is True for r in detail if r['evidence_batch']=='v3_low_strength'),
        new_state_counts=dict(Counter(r['detection_state'] for r in detail if r['evidence_batch']=='v3_low_strength')))
    write(OUT/'summary.json',summary)
    report(summary,profiles,baselines)
    plot(profiles)
    print('PUBLISHED',summary,flush=True)

def report(summary,profiles,baselines):
    audit=read(OUT/'control_audit.json')
    lines=['# Hydraulic检测—消息恢复—任务影响联合评价', '',
        '## 本轮完成情况','',
        '完成任务异常核查、未水印对照选点、5种代表方法低强度验证，以及全项目评价索引整合。原有结果不改写。', '',
        '| 内容 | 完成规模 |','|---|---|',
        '| 对照预检 | 2种输入规模 × 2类攻击 × 9档强度 × 3重复＝108次；包括0和已有10%端点复核 |',
        '| 新增正式补充 | AK、QIM、Dataset-DWT、Energy-frequency-NN、Li2005-adapted；更新/置零；0.01%、0.05%、0.1%、0.5%；共120条 |',
        '| 检测参考补齐 | 23方法×3重复＝69条未处理参考，错误凭据与攻击实验一致；修正历史负例集合不同导致的归因问题 |',
        '| 攻击联合主表 | 原1380条＋新120条＝1500条，500个方法—攻击—强度配置 |',
        '| 全项目索引 | 21数据源，26直接嵌入＋5零水印；546直接组合＋105零水印组合＝651行；覆盖数量未增加 |',
        '| 复用 | 不新增嵌入或训练；不做零水印鲁棒性；不扩展攻击数据集 |','',
        '## 任务准确率骤降的核查结论','',
        '在本次检查范围内未发现标签错位、攻击比例计算错误、固定模型调用错误或非有限特征。108次独立特征计算与预测核查通过，12个历史10%端点与完整任务入口逐项一致。', '',
        '| 输入组 | 真实标签计数 | 10%更新/置零的预测 | 准确率 |','|---|---|---|---|',
        '| 169周期 | 类别3：59；20：56；100：54 | 全部预测为100 | 54/169＝31.95% |',
        '| 64周期 | 类别3：59；20：5；100：0 | 全部预测为100 | 0/64＝0% |','',
        '因此31.95%不是普遍的随机猜测水平；两组下降幅度也不能用于直接比较水印方法。64周期原有验证范围缺少类别100，此限制在本轮显式登记，保留其原始成品和配置。', '',
        '当前模型是训练集拟合标准化的固定L2 softmax，输入为周期统计、差分、自相关、频带能量和协方差。逐单元替换跨周期抽取同字段数值；置零引入突变。原始周期频带能量变化很小，训练标准差最小约4.01×10⁻⁵，攻击后相关标准化特征可放大至10⁵—10⁶量级。频带项对分类logit的贡献范围明显大于其余项，预测趋于单一类别。', '',
        '机制诊断把受攻击记录的频带特征替换回该记录的干净频带特征：169周期组准确率仅恢复到约34.91%，64周期组恢复到约92.19%（10%、重复0）。说明频域变化是重要因素，但不能说它是唯一原因。该诊断使用干净参考，只用于解释，不能作为部署模型、任务修复结果或水印性能。', '',
        '## 为什么只补这四档强度','',
        '先对未水印输入扫描0、0.01、0.05、0.1、0.5、1、3、5、10%。取两种输入规模、两类攻击在三重复平均准确率损失首次达到5和20个百分点的网格点之并集，再加入0.01%，得到四档。选点未查看新水印检测结果；5/20个百分点仅是定位变化区间的诊断规则，不是科学可用性标准。扫描来自既有验证数据，本轮是探索性补充，不能称为新数据独立验证。','',
        '## 低强度联合结果','',
        '下表每个配置3次重复；恢复列只针对带消息的方法，存在性检测记“—”。准确率区间为三次实际值，额外预测变化是水印与同攻击未水印输入的差异。','',
        '| 方法 | 攻击 | 强度% | 检测通过 | 完整恢复 | 对照准确率% | 水印准确率% | 额外预测变化数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    fmt=lambda arr:f'{100*min(arr):.2f}–{100*max(arr):.2f}'
    for p in profiles:
        if p['level']>=10:continue
        msg='—' if p['full_message_recovered'] is None else f"{p['full_message_recovered']}/3"
        flips=p['prediction_changes']
        lines.append(f"| {p['method']} | {p['attack']} | {p['level']} | {p['detection_pass']}/3 | {msg} | {fmt(p['processed_control_accuracy'])} | {fmt(p['marked_accuracy'])} | {min(flips)}–{max(flips)} |")
    lines += ['', '所有新配置沿用原嵌入预算、消息、辅助信息、原检测阈值和每条59组错误凭据检查。AK仅检测存在性；其余四项单列消息恢复。模型共享条件与原数据依赖条件仍按各方法来源保留，不能合成统一排行榜。', '',
        '## 联合判断的读取方式','',
        f"1. 首先看同凭据未处理参考：{len(summary['baseline_methods_pass3'])}种方法3/3通过，{len(summary['baseline_methods_pass0'])}种0/3；逐方法次数见参考表。0/3方法为"+ '、'.join(summary['baseline_methods_pass0'])+'。原历史参考为14种3/3、9种0/3，保留历史列；不能把负例集合差异归因于攻击。',
        '2. 189条删除记录的当前接收器不支持紧凑输入，单独记为不支持；不能按检出失败计算。',
        '3. 将检测和完整消息分开。例如Li2005在已有90%更新/替换/置零中检测3/3，但完整恢复0/3；部分匹配不等于消息完整。',
        '4. 将处理损失和额外水印影响分开。处理后水印与对照预测相同，不代表相对未处理输入任务保持。',
        '5. 联合表提供绝对准确率变化≤0/1/5个百分点的敏感性计数，并报告逐样本预测变化。这些是可查询的条件场景，不是用户批准的用途容差；准确率相同也可能有不同样本预测。',
        '6. 完整记录替换使用替换数据的真实标签；它改变评价样本集合，不计算“相同样本相对原始任务损失”，只报告处理后成对差异。', '',
        '7. 69条复用的50%删除记录仍保留原负例协议，联合表明确标记negative_cohort_matched=false；它们可描述既有结果，但不据此作同负例条件下的因果归因。其余新执行攻击记录与本轮未处理参考使用相同错误凭据。', '',
        'AK低强度补充24条正例均检出，但其中7条错误密钥族出现1/59误接受，单侧条件上界约7.79%，因此完整检测检查未通过。同凭据未处理参考证实该重复在攻击前就有1/59误接受；AK与SelfID的同凭据参考均为2/3，而历史不同凭据参考为3/3。不能把“检查失败”直接写成“水印消失”。完整检测检查的条件上界只针对固定成品的伪随机凭据模型，不是跨数据集总体误接受率。', '',
        '新增代表配置的区别：QIM、Dataset-DWT、Li2005各24条均通过检测并完整恢复；QIM相对同攻击对照仍改变2—11条预测，Dataset-DWT为0—1条，Li2005为0条（64周期组单独解释）。Energy更新0.01%—0.1%通过，0.5%失败；置零仅0.01%通过，0.05%起失败。上述范围是本次已测试离散点，不能宣称连续阈值或跨数据集保证。额外预测差异变小也可能是两侧共同退化，须同时读绝对准确率。', '',
        '## 表格入口与复算','',
        '- [651行全项目适用条件索引](applicability_index.csv)：直接/零水印分组、已有检测/任务/约束证据及攻击表关联。',
        '- [546组合直接嵌入总表](direct_current_main_table.csv) · [105组合零水印总表](zero_current_main_table.csv)：完整保留原比较条件；已评价不等于成功。',
        '- [500配置攻击联合主表](attack_joint_main_table.csv) · [1500条逐次证据](attack_joint_details.csv) · [69条未处理参考](unprocessed_reference.csv)。',
        '- [联合曲线](joint_curves.png) · [108次对照诊断](../../results/rp1_hydraulic_joint_v3/control_audit.json)。',
        '- [冻结补充协议](../../configs/rp1/hydraulic_joint_v3/protocol.json) · [同凭据参考协议](../../configs/rp1/hydraulic_joint_v3/matched_reference.json) · [复核收据](../../results/rp1_hydraulic_joint_v3/verification.json) · [参考复核](../../results/rp1_hydraulic_joint_v3/reference_verification.json) · [统计](../../results/rp1_hydraulic_joint_v3/summary.json)。', '',
        '复算：`scripts/rp1/hydraulic_joint_v3.py audit/prepare/run`依次执行；`scripts/rp1/hydraulic_matched_reference_v3.py prepare/run`补同凭据参考；`scripts/rp1/review_hydraulic_joint_v3.py verify/verify_reference/publish`依次复核与汇总。使用项目`.venv`，临时目录使用`artifacts/domain_expansion_v5_tmp`。运行阶段已存在且哈希一致的记录自动复用。', '',
        '边界：单一固定分类器、同一Hydraulic验证数据、两种不平衡的输入范围、三次配对密钥/攻击重复。不能外推为所有模型、所有数值数据或实际用途的统一可靠率。零水印沿用专用核验协议，已知特征碰撞和编码退化保留。','']
    (REPORT/'report.md').write_text('\n'.join(lines))

def plot(profiles):
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(5,3,figsize=(15,17))
    for row,n in enumerate(run.METHODS):
        for attack,color in [('update','tab:blue'),('zero','tab:orange')]:
            pp=sorted([p for p in profiles if p['method']==n and p['attack']==attack],key=lambda p:p['level'])
            x=[p['level'] for p in pp]
            axes[row,0].plot(x,[p['detection_pass']/3 for p in pp],'-o',color=color,label=attack+' detection')
            if pp[0]['information_bits']:
                axes[row,0].plot(x,[p['full_message_recovered']/3 for p in pp],'--',color=color,label=attack+' full message')
            for key,style,label in [('marked_accuracy','-o',' marked'),('processed_control_accuracy','--',' control')]:
                yy=np.array([p[key] for p in pp]);axes[row,1].plot(x,yy.mean(1),style,color=color,label=attack+label)
                axes[row,1].fill_between(x,yy.min(1),yy.max(1),color=color,alpha=.10)
            axes[row,2].plot(x,[np.mean(p['prediction_change_fraction']) for p in pp],'-o',color=color,label=attack)
        for col,ax in enumerate(axes[row]):
            ax.set_xscale('log');ax.grid(alpha=.25);ax.set_xlabel('Selected cells (%)');ax.legend(fontsize=7)
            ax.set_title(n+': '+('detection / recovery','absolute task accuracy','extra prediction changes')[col])
            if col<2:ax.set_ylim(-.03,1.03)
    fig.suptitle('Hydraulic: frozen candidates and classifier; 3 paired repeats\n169 cycles for AK/QIM/DWT/Energy; 64 cycles for Li (no class100); bands = repeat range')
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(REPORT/'joint_curves.png',dpi=140);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','verify_reference','publish']);a=p.parse_args();globals()[a.action]()
