"""Report and independent reconstruction checks for CoverType attacks."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import covertype_robustness_v1 as run
from scripts.rp1 import evaluation_revision_v1 as u


def records():
    data=[]
    for name in run.panel():
        for a,l in run.CASES:
            for j in range(3):
                p=run.OUT/'execution'/name/a/str(l)/f'r{j}'/'record.json'
                r=u.read(p); r['record_path']=u.rel(p); data.append(r)
    assert len(data)==2106
    return data


def verify(data):
    protocol=run.lock(); nc=0; replayed=0; tasks=0; negative_replays=0
    for n in (512,2048):
        c=run.context(n)
        for a,l in run.CASES:
            for j in range(3):
                p=run.control_path(n,a,l,j); z=dict(np.load(p/'arrays.npz',allow_pickle=False))
                r=u.read(p/'record.json'); assert u.sha(p/'arrays.npz')==r['arrays_sha256']
                assert not set(z['deleted']) & set(z['replaced'])
                assert len(z['positions'])==n-len(z['deleted'])
                assert np.all(c['a']['split'][z['donors']]==1)
                assert not set(c['a']['group_ids'][c['idx']]) & set(c['a']['group_ids'][z['donors']])
                assert len(np.unique(z['ids']))==len(z['ids'])
                d,up,ins=(run.MIX[l] if a=='multifaceted' else
                          (l,0,0) if a=='delete' else (0,l,0) if a=='update' else
                          (0,0,l) if a=='replace' else (0,0,0))
                assert len(z['deleted'])==int(n*d/100)
                assert len(z['replaced'])==int(n*ins/100)
                assert len(z['cells'])==int(n*10*(l if a=='zero' else up)/100)
                assert np.all(z['target']==c['a']['target'][z['indices']])
                np.testing.assert_array_equal(z['protected'],c['a']['protected'][z['indices']])
                # An independently expressed transformation checks all selected cells.
                v=c['represented'].copy()
                if a in ('update','multifaceted','zero'):
                    rr,cc=np.unravel_index(z['cells'],v.shape)
                    v[rr,cc]=0 if a=='zero' else z['updates'][rr,cc]
                for row in z['replaced']: v[row]=c['a']['values'][z['donors'][row]]
                mask=np.ones(n,bool); mask[z['deleted']]=False
                np.testing.assert_array_equal(v[mask],z['unmarked'])
                nc+=1
    unsupported=Counter()
    for r in data:
        path=ROOT/r['record_path']; sp=ROOT/r['source_record']; sr=u.read(sp)
        assert u.sha(sp)==r['source_sha256']; assert not r['new_embedding']
        for f,h in r['artifacts'].items(): assert u.sha(path.parent/f)==h
        z=dict(np.load((ROOT/r['control_record']).parent/'arrays.npz',allow_pickle=False))
        marked=np.load(sp.parent/'candidate.npz',allow_pickle=False)['values']; c=run.context(len(marked))
        values=run.transform(marked,r['attack'],z)
        assert hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()==r['candidate_sha256']
        pred=run.cover.predict(values,z['protected'],run.base.model())
        saved=np.load(path.parent/'prediction.npz',allow_pickle=False)
        np.testing.assert_array_equal(saved['indices'],z['indices'])
        np.testing.assert_allclose(pred,saved['probability'],rtol=0,atol=1e-14)
        truth=z['target']; labels=pred.argmax(1)
        assert np.isclose(np.mean(labels==truth),r['task_marked']['accuracy'],rtol=0,atol=1e-14)
        # Independent sklearn-free macro F1 calculation.
        f=[]
        for k in range(7):
            tp=np.count_nonzero((labels==k)&(truth==k)); den=np.count_nonzero(labels==k)+np.count_nonzero(truth==k)
            f.append(2*tp/den if den else 0.)
        assert np.isclose(np.mean(f),r['task_marked']['macro_f1'],rtol=0,atol=1e-14)
        tasks+=1
        if r['status']!='evaluated': unsupported[r['reason']]+=1; continue
        m=run.instance(r['method'],c,ids=z['ids'])
        d=run.decode(m,c['x'],np.rint(values/c['rep'].quantum),u.read(sp.parent/'side.json'),
                     bytes.fromhex(sr['key_hex']),bytes.fromhex(sr['payload_hex']))
        assert np.isclose(d['score'],r['positive']['score'],rtol=0,atol=1e-12)
        if 'bits' in d: np.testing.assert_array_equal(d['bits'],r['positive']['bits'])
        # One predetermined wrong-key family per supported record, never selected
        # by outcome. All59 saved family maxima are checked separately below.
        payload=bytes.fromhex(sr['payload_hex']); badkey=run.seed(r['method'],r['repeat'],'wrong-key',0)
        badpayload=run.seed(r['method'],r['repeat'],'wrong-message',0)[:len(payload)]
        nullpayload=badpayload if r['method']=='SelfID' else payload
        for field,v in [('wrong_key_clean',z['unmarked']),('wrong_key_marked',values)]:
            wrong=run.decode(m,c['x'],np.rint(v/c['rep'].quantum),u.read(sp.parent/'side.json'),badkey,nullpayload)
            assert np.isclose(wrong['score'],r['null_trials'][0][field],rtol=0,atol=1e-12)
            negative_replays+=1
        for item in r['null_trials']:
            assert item['score']==max(item[f] for f in ('wrong_key_clean','wrong_key_marked','wrong_message') if f in item)
        assert run.decision(r['positive'],r['unmarked'],r['other_data'],r['null_trials'],sr['validation']['threshold'])==r['validation']
        replayed+=1
    proposal=u.read(run.OUT/'cleanup_proposal.json')
    # Schema of the authorized deletion manifest is kept separate from experiments.
    manifest=u.read(run.OUT/'cleanup_authorized_manifest.json')
    receipt=u.read(run.OUT/'cleanup_receipt.json')
    assert receipt['deleted_files']==7273 and not receipt['historical_csv_columns_modified']
    assert len(manifest['files'])==7273
    assert all(not (ROOT/f['path']).exists() for f in manifest['files'])
    assert u.read(run.OUT/'correction_receipt.json')['completed']
    runtime={}
    for module in list(sys.modules.values()):
        f=getattr(module,'__file__',None)
        if not f:continue
        p=Path(f).resolve()
        if ROOT in p.parents and '.venv' not in p.parts and p.suffix=='.py':runtime[u.rel(p)]=u.sha(p)
    rp=run.OUT/'verified_runtime_sources.json'
    if rp.exists(): assert u.read(rp)['files']==runtime
    else:u.write(rp,dict(stage='captured at full replay; supplements initial protocol with dynamically imported legacy modules',files=runtime,
                         python=sys.version,numpy=np.__version__))
    result=dict(passed=True,frozen_dependencies=len(protocol['frozen_files']),
                attack_controls_checked=nc,records=len(data),task_recomputations=tasks,
                positive_detection_replays=replayed,unsupported_receiver_records=len(data)-replayed,
                wrong_key_detection_replays=negative_replays,reporter_sha256=u.sha(__file__),
                verified_runtime_source_files=len(runtime),
                unsupported_reasons=dict(unsupported),new_embeddings=0,cleanup=receipt,
                scope='all recipes, masks, donor splits, artifact hashes, tasks and supported positive decoders; wrong-key family0 replayed for each record; all59-family maxima and decisions recalculated')
    u.write(run.OUT/'verification.json',result)
    print('VERIFIED',json.dumps({k:v for k,v in result.items() if k not in ('unsupported_reasons','cleanup')},ensure_ascii=False),flush=True)


def flatten(r,baseline):
    v=r.get('validation',{}); p=r.get('positive',{}); b=baseline[(r['method'],r['repeat'])]
    bv=b.get('validation',{})
    return dict(dataset='D24',method=r['method'],support_rows=r['support_rows'],attack=r['attack'],level=r['level'],repeat=r['repeat'],
        status=r['status'],reason=r['reason'],information_bits=r['information_bits'],coded_bits=r['coded_bits'],
        side_bytes=r['side_bytes'],capability=r['capability'],method_parameters=r['method_parameters'],
        threshold=v.get('threshold'),positive_score=p.get('score'),positive_accepted=v.get('positive_accepted'),
        detection_checks_pass=v.get('detection_checks_pass'),full_message=p.get('payload_match'),exact_claim_valid=p.get('claim_valid'),
        message_ber=p.get('message_ber'),erased_bits=p.get('erased_bits'),
        paper_score=p.get('paper_score'),paper_full_message=p.get('paper_payload_match'),paper_validation=r.get('paper_validation'),
        wrong_family_false=v.get('wrong_family_false_count'),wrong_family_count=v.get('wrong_family_count'),
        conditional_upper95=v.get('conditional_upper95'),unmarked_accepted=v.get('unmarked_accepted'),other_accepted=v.get('other_data_accepted'),
        base_current_pass=bv.get('detection_checks_pass'),base_historical_pass=r['source_validation']['detection_checks_pass'],
        attacked_clean_accuracy=r['task_control']['accuracy'],marked_accuracy=r['task_marked']['accuracy'],
        attacked_clean_macro_f1=r['task_control']['macro_f1'],marked_macro_f1=r['task_marked']['macro_f1'],
        accuracy_delta=r['accuracy_delta'],macro_f1_delta=r['macro_f1_delta'],class_flips=r['class_flips'],
        prediction_rmse=r['prediction_rmse'],watermark_nrmse=r['watermark_nrmse'],watermark_max_abs=r['watermark_max_abs'],
        watermark_changed_cells=r['watermark_changed_cells'],attack_changed_cells_retained=r['attack_changed_cells_retained'],
        selected_numeric_cells=r['selected_numeric_cells'],deleted_rows=r['deleted_rows'],replaced_rows=r['replaced_rows'],
        scored_rows=r['scored_rows'],bounds_violations=r['bounds_violations'],integer_violations=r['integer_violations'],
        seconds=r['seconds'],correction_seconds=r.get('correction_seconds',0),
        stats_marked=r['stats_marked'],stats_control=r['stats_control'],record=r['record_path'])


def report(data):
    baseline={(r['method'],r['repeat']):r for r in data if r['attack']=='none'}
    details=[flatten(r,baseline) for r in data]; u.csvwrite(run.REPORT/'attack_details.csv',details)
    main=[]
    for name in run.panel():
        for a,l in run.CASES:
            rows=[r for r in details if r['method']==name and r['attack']==a and r['level']==l]
            supported=[r for r in rows if r['status']=='evaluated']; eligible=[r for r in supported if r['base_current_pass']]
            messages=[r['message_ber'] for r in supported if r['message_ber'] is not None]
            main.append(dict(method=name,support_rows=rows[0]['support_rows'],attack=a,level=l,
                information_bits=rows[0]['information_bits'],coded_bits=rows[0]['coded_bits'],
                side_bytes_min=min(r['side_bytes'] for r in rows),side_bytes_max=max(r['side_bytes'] for r in rows),
                capability=rows[0]['capability'],method_parameters=rows[0]['method_parameters'],
                planned_repeats=3,evaluated_repeats=len(supported),unsupported_repeats=3-len(supported),
                base_current_pass=sum(bool(r['base_current_pass']) for r in rows),
                base_historical_pass=sum(bool(r['base_historical_pass']) for r in rows),
                positive_accepted=sum(bool(r['positive_accepted']) for r in supported),
                detection_checks_pass=sum(bool(r['detection_checks_pass']) for r in supported),
                full_messages=sum(bool(r['full_message']) for r in supported),
                message_ber_mean=np.mean(messages) if messages else None,
                conditional_base_pass_supported=len(eligible),
                conditional_survived=sum(bool(r['detection_checks_pass']) for r in eligible),
                conditional_survival_fraction=np.mean([r['detection_checks_pass'] for r in eligible]) if eligible else None,
                wrong_family_false_total=sum(r['wrong_family_false'] for r in supported),
                marked_accuracy_mean=np.mean([r['marked_accuracy'] for r in rows]),
                attacked_clean_accuracy_mean=np.mean([r['attacked_clean_accuracy'] for r in rows]),
                accuracy_delta_min=min(r['accuracy_delta'] for r in rows),accuracy_delta_max=max(r['accuracy_delta'] for r in rows),
                macro_f1_delta_min=min(r['macro_f1_delta'] for r in rows),macro_f1_delta_max=max(r['macro_f1_delta'] for r in rows),
                class_flips_total=sum(r['class_flips'] for r in rows),
                watermark_nrmse_mean=np.mean([r['watermark_nrmse'] for r in rows]),
                bounds_violations_total=sum(r['bounds_violations'] for r in rows),
                elapsed_seconds_total=sum(r['seconds'] for r in rows),
                interpretation='interface_unsupported' if not supported else
                    'base_detection_failed' if not any(r['base_current_pass'] for r in rows) else 'conditional_attack_evidence'))
    u.csvwrite(run.REPORT/'robustness_main_table.csv',main)
    u.csvwrite(run.REPORT/'baseline_checks.csv',[r for r in details if r['attack']=='none'])
    u.csvwrite(run.REPORT/'receiver_limits.csv',[r for r in main if r['unsupported_repeats']])
    u.csvwrite(run.REPORT/'incompatible_methods.csv',[dict(method=n,reason=s) for n,s in run.base.INCOMPATIBLE.items()])
    attackrows=[r for r in details if r['attack']!='none']; evaluated=[r for r in attackrows if r['status']=='evaluated']
    summary=dict(dataset='D24 Forest CoverType',methods=27,reused_embeddings=81,new_embeddings=0,
        attacks=5,strengths=5,attack_records=len(attackrows),baseline_records=81,
        supported_attack_evaluations=len(evaluated),unsupported_attack_records=len(attackrows)-len(evaluated),
        base_detection_pass=sum(bool(r['base_current_pass']) for r in details if r['attack']=='none'),
        attack_positive_accepted=sum(bool(r['positive_accepted']) for r in evaluated),
        attack_detection_checks_pass=sum(bool(r['detection_checks_pass']) for r in evaluated),
        attack_full_messages=sum(bool(r['full_message']) for r in evaluated),
        zero_watermark_attacks=0,task_records=len(details),new_control_recipes=156,
        cleanup_deleted_files=7273,uncertainty='3 fixed credentials with paired attacks on one data support per size; counts are not population rates')
    u.write(run.OUT/'summary.json',summary)
    lines=['# Forest CoverType 鲁棒性实验重做','',
        '本轮是新的正式鲁棒性入口。旧Hydraulic及相关扩展的专用攻击产物已按确认清单永久删除；历史CSV保持，里面的旧鲁棒性字段不再作为当前证据。其他数据集的基础水印成品、任务结果和原始数据保留。','',
        '## 范围与协议','',
        '复用27种兼容直接方法的81份成品，五类攻击×五档强度×三组已保存凭据＝2025条攻击记录，另有81条无攻击对照。26种方法输入512条记录，Shehab为2048条，分组展示；这是581012条源数据上的固定验证子集，不是全数据嵌入，也不是综述的大表规模复现。7种结构不兼容的方法单列；零水印不做攻击。','',
        '成品沿用整数精度1、字段预算min(10刻度, floor(训练标准差×1%/精度))及各方法原参数。本轮没有重新选择预算、增加水印强度或更改消息长度。攻击可以超过嵌入预算，攻击后的数值不再按该预算裁剪。','',
        '依据本地综述PDF第12—13页（印刷页27981—27982）III.C和Table11：删除、更新、插入、置零、组合攻击，单类强度10/30/50/70/90%。综述的插入实际包含等量删除，本轮表中命名replace。其未明确的实现细节在本协议补充，不称逐项完全复现。','',
        '|攻击|计数单位|本轮实现|','|---|---|---|',
        '|delete|原输入记录数|按固定随机顺序删行，剩余记录保留原ID；不填充缺失行|',
        '|update|10个可修改数值字段的单元数|从开发集同字段取值，保护类别字段、标签及ID|',
        '|replace|原输入记录数|等量删除并换入开发集真实记录，连同其ID、44个类别字段和标签；非复制验证集标签|',
        '|zero|可修改数值单元数|置零，不裁剪或修复；保留约束诊断|',
        '|multifaceted|删除/替换按记录，更新按数值单元|依次更新、删除、替换；删除与替换记录集合不重叠|','',
        '|组合强度标签|删除%|更新%|替换%|','|---:|---:|---:|---:|']
    lines += [f'|{l}|{d}|{up}|{ins}|' for l,(d,up,ins) in run.MIX.items()]
    lines += ['', '组合标签沿用Table11；不同操作分母不同，标签不解释为相同百分比的唯一记录被修改。所有比例向下取整，实际选择量、实际数值变化量另报。同一输入规模、凭据序号下，各方法共享攻击掩码、供体和强度嵌套顺序；替换供体来自开发集，与原验证特征分组不重叠。','',
        '## 检测与任务评价','',
        '沿用各方法原校准阈值、消息与辅助信息，不按攻击结果调参。每组凭据生成59个预定错误凭据家族，跨强度复用；计分为错误密钥作用于干净/水印数据、错误消息匹配的最大值。无攻击和攻击对照使用同一批家族，历史无攻击结论单列。59次家族测试只支持给定数据与凭据生成规则下的条件误接受上界，不是总体误报率。','',
        '分别报告：正确凭据接受；完整负例检查通过；BER、擦除位和完整消息恢复；原方法额外解码视图；消息位数、编码位数、辅助信息大小、是否需要原始数据。三次通过次数是三组凭据结果，不能直接等同于综述“检测率”。','',
        '不同内容负例从不重叠的验证记录取数值，保持待核验对象的公开ID以检查内容区分能力；与干净对照、水印成品使用相同攻击配方。替换部分三者接收同一批新记录，因此强攻击会降低内容差异；仍逐项报告负例是否被接受。','',
        '固定原始分类器，只在攻击后真实剩余/替换记录上评分。水印＋攻击与原始＋相同攻击进行配对：accuracy、macro-F1、类别变化、预测概率RMSE、字段均值/方差、扰动及约束。分类变化不自动判定数据不可用。删除改变评分样本集合，因此跨强度准确率还包含样本组成差异；配对差值用于隔离水印的额外影响。','',
        '删除后的检测直接接收压缩行表。需要原始绝对位置且不能接受此形状的实现登记unsupported_receiver，任务仍评价；不把接口异常当作已完成检测或算法理论失败。TabularMark需要原始参考，其当前位置接口未提供结构变更对应关系，删除/替换/组合攻击不强行填补参考。','',
        '## 结果','',
        f"2025条攻击记录中，{summary['supported_attack_evaluations']}条完成检测，{summary['unsupported_attack_records']}条登记检测接口限制；全部2025条均完成配对任务评价。无攻击完整检测检查通过{summary['base_detection_pass']}/81。攻击后正确凭据接受{summary['attack_positive_accepted']}条，完整检测检查通过{summary['attack_detection_checks_pass']}条，完整消息恢复{summary['attack_full_messages']}条。这些跨方法汇总仅用于执行核对，不能当成公平总排名。",'',
        '|方法|输入记录|无攻击完整检查|90%删除|90%更新|90%替换|90%置零|90%组合|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in run.panel():
        bb=next(r for r in main if r['method']==name and r['attack']=='none')
        cells=[]
        for a in run.ATTACKS:
            r=next(r for r in main if r['method']==name and r['attack']==a and r['level']==90)
            cells.append('接口不支持' if not r['evaluated_repeats'] else f"{r['detection_checks_pass']}/{r['evaluated_repeats']}")
        lines.append(f"|{name}|{bb['support_rows']}|{bb['detection_checks_pass']}/3|"+'|'.join(cells)+'|')
    lines += ['', '表中“完整检查”同时要求正例通过、干净/不同内容负例拒绝及错误凭据家族上界满足原条件。未受攻击就失败的配置不能据其攻击失败归因于鲁棒性；主表另有仅限无攻击通过且接口可评估配置的条件保持计数。每个分母和接口限制均保留。','',
        '## 文件与复算','',
        '- `robustness_main_table.csv`：27方法×26条件＝702行，含各强度、比较条件和条件保持计数。',
        '- `attack_details.csv`：2106条逐凭据记录，含完整检测、恢复、任务、字段统计和来源。',
        '- `baseline_checks.csv`：81条无攻击新旧负例检查对应。',
        '- `receiver_limits.csv`：原生检测接口限制；`incompatible_methods.csv`：7项结构不兼容登记。',
        '- `robustness_curves.png` / `.pdf`：按方法分面的完整检测检查曲线；`message_ber_curves.png` / `.pdf`：消息误码曲线。',
        '- `../../configs/rp1/covertype_robustness_v1/protocol.json`：冻结协议、输入及实现哈希。',
        '- `../../results/rp1_covertype_robustness_v1/verification.json`：复核结果。',
        '- `../../results/rp1_covertype_robustness_v1/cleanup_receipt.json`：7273文件删除记录。','',
        '实施复核曾发现连续检测分数被完整消息标志错误过滤；已只补算被过滤的错误密钥分数及检测判定，攻击、任务预测与正例解码保持。修正前协议/记录哈希及修正回执保存在`correction_audit.json`、`correction_receipt.json`。编码位数优先使用实际解码输出；没有明确登记的项保留“未标准化”，不把信息位数充作编码长度。耗时是本轮控制/负例/任务执行总耗时，另列修正开销，不能当单次嵌入或检测延迟。','',
        '攻击数组由保存的基础成品＋共享攻击配方确定性重建，并保存数组哈希；不另存2025份重复数值表。预测结果及逐次检测输出保留。复算命令：','',
        '```bash','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/covertype_robustness_v1.py run --workers 4',
        'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/covertype_robustness_report_v1.py --verify','```','']
    (run.REPORT/'report.md').write_text('\n'.join(lines))
    print('REPORT',json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    data=records()
    if args.verify:verify(data)
    report(data)
