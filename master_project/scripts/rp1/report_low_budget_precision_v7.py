"""Artifact replay, mechanism audit and report for frozen cap2 precision confirmation."""
from pathlib import Path
import csv,json,sys,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import low_budget_precision_v7 as run
from scripts.rp1 import budget_processing_v6 as old
from scripts.rp1.numerical_methods_v2 import read,write,sha,clean
from scripts.rp1.report_budget_processing_v6 import equal
from watermark.benchmark.runner import detect_case,derive
from watermark.benchmark.detection_protocol import freeze_threshold,summarize_validation
from watermark.benchmark.common import legacy
REPORT=run.REPORT
def check(r):
    cfg=read(run.CONFIG);a,m,rep,fit,idx,raw,ticks,represented,matrix,seq,ids,times,ints,lo,hi=old.context('D15','validation')
    ep=run.OUT/'embedding'/f'r{r}'/'record.json';e=read(ep);run.verify_files(e['artifacts'])
    root,label,key,msg=run.keys(r);meth=old.method('D15','QIM','validation',2)
    proposed,side,diag=meth.embed(matrix,key,msg)
    rebuilt=rep.decode(rep.project(proposed.reshape(ticks.shape),ticks,2)).astype(a['values'].dtype)
    embedded=old.readnp(ep.parent/'candidate.npz')
    assert np.array_equal(rebuilt,embedded['values']) and np.array_equal(idx,embedded['indices'])
    assert clean(side)==read(ep.parent/'side.json')
    delta=abs(rep.encode(rebuilt).reshape(matrix.shape)-matrix)
    bound=np.minimum(2,np.floor(.01*rep.std/rep.quantum+1e-10))
    equal(e['budget_pass'],bool((delta<=bound).all()))
    assert e['configuration_sha256']==sha(run.CONFIG)
    assert run.CONFIG.stat().st_mtime_ns<=ep.stat().st_mtime_ns
    basepred=run.control('none')['prediction'];records=[];mechanism=[]
    for op in run.OPS:
        folder=run.OUT/'validation'/f'r{r}'/op;path=folder/'record.json';rec=read(path);run.verify_files(rec['artifacts'])
        assert rec['configuration_sha256']==sha(run.CONFIG) and rec['embedding_record_sha256']==sha(ep)
        saved=old.readnp(folder/'candidate.npz')
        expect=rebuilt.copy() if op=='none' else (np.rint(rebuilt/rep.quantum/int(op[1:]))*int(op[1:])*rep.quantum).astype(a['values'].dtype)
        assert np.array_equal(saved['indices'],idx) and np.array_equal(saved['values'],expect)
        control=run.control(op);cv=control['values'];cp=control['prediction']
        ec=represented.copy() if op=='none' else (np.rint(represented/rep.quantum/int(op[1:]))*int(op[1:])*rep.quantum).astype(a['values'].dtype)
        assert np.array_equal(cv,ec)
        cc=np.rint(cv/rep.quantum).reshape(matrix.shape);mc=np.rint(expect/rep.quantum).reshape(matrix.shape)
        equal(rec['positive'],detect_case(meth,cc,mc,side,key,msg))
        equal(rec['unmarked_control'],detect_case(meth,cc,cc,side,key,msg))
        assert rec['key_sha256']==hashlib.sha256(key).hexdigest() and rec['message_sha256']==hashlib.sha256(msg).hexdigest()
        registry=cfg['key_registry'][r]
        assert rec['key_sha256']==registry['key_sha256'] and rec['message_sha256']==registry['message_sha256']
        assert len(rec['null_trials'])==398
        for trial in rec['null_trials']:
            expectedkey=derive(root,label+'/QIM/null/'+str(trial['family']))
            assert trial['key_sha256']==hashlib.sha256(expectedkey).hexdigest()==registry['null_key_sha256'][trial['family']]
        threshold=freeze_threshold([read(ROOT/p) for p in cfg['calibration_records']])
        assert rec['detection_validation']['threshold']==threshold==cfg['threshold']
        equal(rec['detection_validation'],summarize_validation(rec['positive'],rec['unmarked_control'],rec['null_trials'],threshold))
        full=a['values'].copy();full[idx]=expect;task=old.evaluate('D15',full,'validation')
        pp=old.readnp(folder/'prediction.npz')
        assert np.array_equal(pp['prediction'],task['prediction']) and np.array_equal(pp['truth'],a['target'][idx])
        equal(task['metrics'],rec['task_metrics'])
        fm=a['values'].copy();fm[idx]=cv;ct=old.evaluate('D15',fm,'validation')
        assert np.array_equal(cp,ct['prediction'])
        assert np.array_equal(pp['indices'],idx)
        n1=int(np.count_nonzero(pp['prediction']!=basepred));n2=int(np.count_nonzero(pp['prediction']!=cp))
        assert rec['labels_changed_vs_represented']==n1 and rec['labels_changed_vs_processed']==n2
        field=run.fields(expect,ints,lo,hi);cfield=run.fields(cv,ints,lo,hi)
        joint=bool(rec['detection_validation']['detection_checks_pass'] and e['budget_pass'] and field and cfield and
            rec['task_metrics']['accuracy']==rec['represented_control_task_metrics']['accuracy'] and n1==0 and n2==0)
        assert rec['joint_requirement_pass']==joint
        sd=np.where(rep.std==0,1,rep.std)
        equal(rec['watermark_vs_processed_control_normalized_rmse'],float(np.sqrt(np.mean(((expect-cv)/sd)**2))))
        records.append(dict(path=run.rel(path),sha256=sha(path),status='pass'))
        if op=='q4':
            # Code-level period check: strength2 QIM repeats every4 ticks.
            core=legacy('owb.methods');mapping=core.ScalarMethod('QIM').prepare(mc.size,key)
            _,aux=mapping._maps;ms=core.lattice_scores(mc.ravel(),2,4*aux);cs=core.lattice_scores(cc.ravel(),2,4*aux)
            zs=core.lattice_scores(np.zeros(mc.size),2,4*aux)
            assert np.all(np.remainder(mc,4)==0) and np.all(np.remainder(cc,4)==0)
            maxdiff=float(max(abs(ms-cs).max(),abs(ms-zs).max()))
            assert maxdiff<1e-8
            assert rec['positive']==rec['unmarked_control']
            equal_families=0
            for family in range(199):
                pair=[x for x in rec['null_trials'] if x['family']==family]
                assert len(pair)==2
                assert {k:v for k,v in pair[0].items() if k!='input'}=={k:v for k,v in pair[1].items() if k!='input'}
                equal_families+=1
            mechanism.append(dict(repeat=r,all_marked_and_unmarked_ticks_mod4_zero=True,
                candidate_control_cells_different=int(np.count_nonzero(mc!=cc)),
                max_scalar_score_difference_vs_control_and_zero=maxdiff,positive_decoding_identical_to_unmarked=True,
                identical_marked_unmarked_wrong_key_families=equal_families,
                inference='same numeric residue class removes message-dependent lattice discrimination in this exact receiver'))
    return dict(repeat=r,embedding_replay_exact=True,records=records,mechanism=mechanism)
def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in clean(r).items()})
def main():
    cfg=run.lock();REPORT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:checks=list(pool.map(check,range(5)))
    verification=dict(status='pass',new_embedding_replays=5,validation_record_replays=15,
        source_files_rehashed=len(cfg['source_files']),calibration_threshold_recomputed=cfg['threshold'],
        checks=['source and result hashes','fresh positive/message/null key identities','protocol predates embeddings',
        'exact reembedding','exact processing arrays and index preservation','positive/control detector replay',
        'stored199-family summaries','fixed task and clean-control inference replay','joint rule independently recomputed'],
        scope='same researcher-authored separate checker; no external reviewer; full negative draws not rerun',records=checks)
    write(REPORT/'verification.json',verification)
    mech=[x for c in checks for x in c['mechanism']];write(REPORT/'mechanism_audit.json',dict(status='pass',records=mech,
       source='SciWaterBench/owb/methods.py:quantize and lattice_scores; ScalarMethod.detect',period_ticks=4,strength=2,
       limitation='exact registered zero-origin4q processing, fixed aligned support and receiver; not a claim about every QIM implementation'))
    rows=[]
    for r in range(5):
        for op in run.OPS:
            p=run.OUT/'validation'/f'r{r}'/op/'record.json';rec=read(p);v=rec['detection_validation'];e=read(ROOT/rec['embedding_record'])
            row=dict(repeat=r,operation=op,record_path=run.rel(p),detection_pass=v['detection_checks_pass'],
                joint_requirement_pass=rec['joint_requirement_pass'],score=rec['positive']['score'],threshold=v['threshold'],
                ber=rec['positive']['message_ber'],crc=rec['positive']['crc'],payload_match=rec['positive']['payload_match'],
                unmarked_score=rec['unmarked_control']['score'],false_families=v['false_families'],conditional_rate_upper=v['conditional_rate_upper'],
                accuracy=rec['task_metrics']['accuracy'],macro_f1=rec['task_metrics']['macro_f1'],balanced_accuracy=rec['task_metrics']['balanced_accuracy'],
                accuracy_change_pp=rec['accuracy_change_vs_represented_pp'],changed_labels=rec['labels_changed_vs_represented'],
                changed_labels_vs_processed_control=rec['labels_changed_vs_processed'],processing_label_changes=rec['labels_changed_processing_alone'],
                field_constraints_pass=rec['field_constraints_pass'],control_fields_pass=rec['processed_control_field_constraints_pass'],
                embedding_budget_pass=rec['embedding_budget_pass'],embedding_max_tick_change=e['max_tick_change'],
                embedding_nrmse=e['normalized_rmse'],added_nrmse=rec['watermark_vs_processed_control_normalized_rmse'],
                processing_nrmse=rec['processing_alone_normalized_rmse'],total_nrmse=rec['total_vs_represented_normalized_rmse'],
                final_max_ticks=rec['final_max_ticks_vs_represented'],information_bits=64,original_required=False,
                side_bytes=rec['side_bytes'],scored_windows=rec['scored_windows'],pipeline_seconds=rec['seconds'])
            rows.append(row)
    write(REPORT/'validation_table.json',rows);csvwrite(REPORT/'validation_table.csv',rows)
    groups=[]
    for op in run.OPS:
        rs=[r for r in rows if r['operation']==op]
        g=dict(operation=op,repeats=5,detection_pass=sum(r['detection_pass'] for r in rs),joint_pass=sum(r['joint_requirement_pass'] for r in rs),
            task_labels_preserved=sum(r['changed_labels']==0 and r['changed_labels_vs_processed_control']==0 for r in rs),
            field_pass=sum(r['field_constraints_pass'] for r in rs),budget_pass=sum(r['embedding_budget_pass'] for r in rs),
            false_families_max=max(r['false_families'] for r in rs))
        for k in ('accuracy','ber','score','added_nrmse','total_nrmse','final_max_ticks'):
            vals=[r[k] for r in rs];g.update({k+'_min':min(vals),k+'_max':max(vals),k+'_median':float(np.median(vals))})
        groups.append(g)
    write(REPORT/'main_table.json',groups);csvwrite(REPORT/'main_table.csv',groups)
    summary=dict(status='completed',dataset='D15 Hydraulic',method='QIM',budget_cap=2,new_embeddings=5,new_key_message_pairs=5,
        task_model_retrained=0,validation_records=15,processing_operations_per_embedding=2,unprocessed_checks=5,processed_checks=10,
        calibration_records_reused=3,threshold=cfg['threshold'],scored_windows_per_record=169,raw_window_shape=[60,4],
        unique_wrong_key_families=995,paired_key_families_across_three_operations=2985,marked_unmarked_null_checks=5970,
        joint_pass_by_operation={r['operation']:r['joint_pass'] for r in groups},
        comparison_scope='fresh keys/messages on same frozen data and fixed classifier; no new-data independence',groups=groups)
    write(REPORT/'summary.json',summary)
    # Historical context only; different keys and repeat count, never a paired budget effect test.
    hist=[]
    b6=read(ROOT/'reports/rp1_budget_processing_v6/budget_records.json')
    p6=read(ROOT/'reports/rp1_budget_processing_v6/processing_records.json')
    for cap in (2,10):
        rs=[r for r in b6 if r['dataset']=='D15' and r['method']=='QIM' and r['budget_cap']==cap]
        hist.append(dict(batch='v6',budget=cap,operation='none',repeats=len(rs),detection_pass=sum(r['detection_pass'] for r in rs),
            accuracy_min=min(r['task_metrics']['accuracy'] for r in rs),accuracy_max=max(r['task_metrics']['accuracy'] for r in rs)))
    for op in ('q2','q4'):
        rs=[r for r in p6 if r['dataset']=='D15' and r['method']=='QIM' and r['operation']==op]
        hist.append(dict(batch='v6',budget=10,operation=op,repeats=len(rs),detection_pass=sum(r['detection_pass'] for r in rs),
            accuracy_min=min(r['task_metrics']['accuracy'] for r in rs),accuracy_max=max(r['task_metrics']['accuracy'] for r in rs)))
    for g in groups:hist.append(dict(batch='v7',budget=2,operation=g['operation'],repeats=5,detection_pass=g['detection_pass'],accuracy_min=g['accuracy_min'],accuracy_max=g['accuracy_max']))
    write(REPORT/'historical_context.json',hist);csvwrite(REPORT/'historical_context.csv',hist)
    lines=['# Hydraulic／QIM：低预算与精度处理联合验证 v7','',
      '**结论：在本次固定数据与模型上，2刻度嵌入＋2q精度处理同时保持检测与分类结果；2刻度＋4q未满足联合条件，失败在检测，分类结果仍保持。**','',
      '## 预登记与执行','',
      '- 按v6报告已登记的后续方案，只确认Hydraulic／QIM的2刻度候选。固定5组新密钥和64位新消息，每份成品同时检查未额外处理、2q、4q，共15条验证记录。只有5次新嵌入，10份处理输入没有重新嵌入。',
      f'- 沿用v6该2刻度配置的3份校准记录，阈值固定为{cfg["threshold"]!r}；准备阶段先写入协议，随后才生成5份新水印成品。每个状态199组条件错误密钥，同一重复的三个状态共用错误密钥以作配对比较。',
      '- 5组正确密钥、消息及995组错误密钥与旧批对应集合无重合。独立性仅指这些随机化因素；验证数据、评分位置和固定分类模型保持。',
      '- 原验证集169个符合条件的完整窗口，每窗60步×4个温度通道。字段量化单位q沿用训练SD/1000，是工程表示精度，不是仪器精度或科学容差。',
      '- 未处理及2q/4q无水印对照复用v6，并在准备阶段重新推理核对。实际舍入采用零原点最近偶数规则，保存为原类型后回读，不作预算或字段修复。',
      '- 联合要求：原检测检查通过、嵌入预算及处理后字段合规、对未处理和相同处理的未水印对照均保持分类标签，且准确率保持。标签完全保持是本次已冻结任务要求，不是对baseline论文复现的额外要求。','',
      '## 联合结果主表','',
      '| 状态 | 检测通过 | 分类准确率 | 标签保持 | 消息BER范围 | 联合通过 |',
      '|---|---:|---:|---:|---|---:|']
    labels={'none':'未额外处理','q2':'2q精度处理','q4':'4q精度处理'}
    for g in groups:
        lines.append(f'| {labels[g["operation"]]} | {g["detection_pass"]}/5 | {g["accuracy_min"]*100:.2f}%—{g["accuracy_max"]*100:.2f}% | {g["task_labels_preserved"]}/5 | {g["ber_min"]:.6f}—{g["ber_max"]:.6f} | {g["joint_pass"]}/5 |')
    lines+=['','所有状态的字段检查通过，嵌入阶段修改不超过2刻度。精度处理后总变化可能超过2刻度，单独记录为处理影响，不把嵌入预算偷换成整个处理链的上限。固定任务的宏F1、平衡准确率、逐条标签及混淆矩阵均已保存。','',
       '15份验证的条件错误密钥误接受组均为0/199，单成品单侧95%上界约1.494%；不能当作总体误报率、跨数据保证或15项同时置信保证。5/5也不是总体成功率为100%的统计结论。','',
       '## 4q为何失败','',
       '本实现QIM强度为2刻度，其两类编码量化格的共同周期为4刻度。4q处理把每个字段的整数表示都送到4的倍数；在原位置和相同密钥抖动下，有水印与无水印数据落入相同的模4余数类，解码器失去用于区分消息的量化格信息。',
       '这不是仅凭BER推测：对5份成品逐标量重算量化格分数，并与处理后未水印数据及全零模4参考比较；差异在浮点核验容差内。5次正确密钥检测结果与未水印对照完全相同，995组错误密钥的有／无水印检测也逐组完全一致。候选数值仍可能不同，但此接收端的输出已不能区分它们。',
       '4q状态的5次CRC检查全部失败，消息BER为43.75%—54.6875%。降低检测阈值不能恢复已经丢失的区分信息；本批保持原阈值，没有事后重校准。',
       '实现依据：[QIM量化与格点评分](../../SciWaterBench/owb/methods.py)；实测证据：[机制复核](mechanism_audit.json)。结论限定于当前强度、零原点4q处理及接收端，不推广到所有QIM适配。','',
       '## 与上一批结果如何结合','',
       'v6中，10刻度QIM在2q和4q后均检测3/3通过，但Hydraulic准确率下降；本批2刻度QIM在2q后检测和分类均保持，在4q后丢失检测。因此“降低预算减少任务影响”与“处理鲁棒性”需要共同评价，不能分别挑选两张表中的优点后合并成一个配置结论。',
       'v6与v7使用不同密钥、消息和重复数量，历史对照只作配置现象说明，不视为同密钥配对预算效应估计。主结论来自本批同一5份成品的三状态配对。',
       '本批支持一个有限的适用条件：当前Hydraulic输入、固定冷却器状态分类器、64位消息、2刻度预算、所登记的2q处理。不构成对所有工业数据、处理工具、数据划分或模型的科学可用保证。','',
       '## 下一步','',
       '优先将该案例并入论文的参数权衡与处理边界结果：保留2q联合成功和4q检测失效两侧。若实际需求必须支持4q，再事先登记预算与处理精度的联合配置选择；否则不为追求通过而继续扫参。本轮未运行新的参数搜索。',
       '下一项实质证据扩展应按待支持主张选择新的数据划分或任务模型，或者修正已登记的D16表示边界问题；不把5次新密钥重复写成跨数据验证。','',
       '## 文件与复算','',
       '- [逐次完整表](validation_table.csv) · [主表](main_table.csv) · [规模](summary.json)',
       '- [历史配置对照](historical_context.csv) · [独立复核](verification.json) · [机制复核](mechanism_audit.json)',
       '- [联合条件图](joint_validation.png) · [PDF](joint_validation.pdf)',
       '- [冻结协议](../../configs/rp1/low_budget_precision_v7/protocol.json) · [运行脚本](../../scripts/rp1/low_budget_precision_v7.py)',
       '- [复核与报告脚本](../../scripts/rp1/report_low_budget_precision_v7.py)',
       '',
       '运行：.venv/bin/python scripts/rp1/low_budget_precision_v7.py prepare；随后run --workers 5。复核：.venv/bin/python scripts/rp1/report_low_budget_precision_v7.py。重复运行校验哈希并复用已完成成品，不计新增独立试验。']
    (REPORT/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
