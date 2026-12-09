"""Read-only reanalysis of saved metrics; no embed/detect/train/attack calls.

BER includes erasures. Native presence scores and zero-watermark feature scores
remain separate. Historical calibration, eligibility and decisions are immutable.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, json, re, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import selection_study_common_v1 as u
OUT=ROOT/'reports/rp1_metrics_presentation_v2'
SOURCES={};CHECKS=Counter()
METHOD_DISPLAY_NAMES = json.loads((ROOT / 'configs/rp1/method_display_names.json').read_text())
def display_name(value):
    return METHOD_DISPLAY_NAMES.get(str(value), {}).get('display_name', str(value))


def track(p):
    p=ROOT/p;SOURCES[u.rel(p)]=u.sha(p);return p
def read(p):return u.read(track(p))
def rows(p):return u.rows(track(p))
def emit(name,rr):u.csvwrite(OUT/name,rr)
def parse(v):return u.parse(v)
def fmt(x):return '—' if x is None else f'{x:.6g}'
def interval(v,scale=1):
    a=[float(x)*scale for x in v if x is not None]
    return '—' if not a else fmt(min(a)) if min(a)==max(a) else f'{fmt(min(a))}–{fmt(max(a))}'
def md(h,rr):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(display_name(x).replace('|','/') for x in r)+' |' for r in rr])+'\n'
def stats(a,prefix):
    a=[x for x in a if x is not None and np.isfinite(x)]
    if not a:return {prefix+'_mean':None,prefix+'_sd':None,prefix+'_min':None,prefix+'_max':None,prefix+'_n':0}
    return {prefix+'_mean':float(np.mean(a)),prefix+'_sd':float(np.std(a,ddof=1)) if len(a)>1 else None,
            prefix+'_min':float(min(a)),prefix+'_max':float(max(a)),prefix+'_n':len(a)}

def bit_metrics(pos,r):
    bits=pos.get('bits',pos.get('decoded_bits'));n=len(bits) if bits is not None else 0
    saved=pos.get('message_ber');payload=None;basis='saved_message_ber'
    if isinstance(r.get('payload_bits'),list):payload=np.asarray(r['payload_bits'])
    elif r.get('payload_hex'):payload=np.unpackbits(np.frombuffer(bytes.fromhex(r['payload_hex']),np.uint8))[:n]
    if bits is not None:
        bits=np.asarray([-1 if x is None else x for x in bits]);assert np.isin(bits,[-1,0,1]).all()
        erased=int((bits<0).sum());er=erased/n
        if payload is not None and len(payload)==n:
            ber=float(np.mean(bits!=payload));basis='recomputed_saved_bits_and_payload';CHECKS['bitwise_recomputed']+=1
            if saved is not None:assert np.isclose(ber,saved,atol=1e-12)
        else:
            assert saved is not None,'No reference message or saved BER'
            ber=float(saved);CHECKS['saved_ber_with_erasure_check']+=1
        assert 0<=er<=ber+1e-12 and ber<=1
        assert np.isclose(ber*n,round(ber*n),atol=1e-8)
        if pos.get('erased_bits') is not None:assert int(pos['erased_bits'])==erased
        return dict(ber=ber,erasure_rate=er,wrong_bit_fraction=ber-er,message_bits=n,metric_basis=basis)
    assert saved is None
    return dict(ber=None,erasure_rate=None,wrong_bit_fraction=None,message_bits=0,metric_basis='not_applicable')

def main_data():
    master=rows('reports/rp1_interface_uses_v1/three_experiments_master.csv')
    details=[];main=[];negative=[];zero=[]
    for m in master:
        ps=parse(m['source_records']) or [];rr=[]
        flag=[]
        if int(m.get('negative_false_count') or 0)>0 or int(m.get('unmarked_accepts') or 0)>0 or int(m.get('other_accepts') or 0)>0:
            flag.append('存在误接受记录，见附录')
        if m.get('legacy_joint_check_passes') and int(m['legacy_joint_check_passes'])<int(m.get('experiment1_evaluated') or 0):flag.append('历史联合检查未全部满足')
        warning='；'.join(flag) or ('见附录中的检查范围' if ps else '未评价或编码退化')
        negative.append({k:m.get(k) for k in ['dataset','method','group','status','negative_false_count','negative_family_count','unmarked_accepts','unmarked_tests','other_accepts','other_tests','thresholds','legacy_joint_check_passes','source_records']})
        for p in ps:
            r=read(p)
            if m['group']=='zero_watermark':
                same=r.get('same_data',r.get('same'))
                if same is None:same=next((a for a in r.get('outcomes',[]) if a.get('case')=='same_data'),{})
                bm=bit_metrics(same,r) if 'bits' in same or 'decoded_bits' in same else dict(ber=None,erasure_rate=None,wrong_bit_fraction=None,message_bits=None,metric_basis='native_feature_score_not_message_BER')
                zero.append(dict(dataset=m['dataset'],method=m['method'],status=r.get('status'),
                    score=same.get('score'),feature_score=same.get('feature_score',same.get('match_fraction')),
                    feature_match_fraction=same.get('match_fraction'),feature_bits=same.get('feature_bits'),
                    accepted=same.get('accepted',same.get('full_message')),certificate_valid=same.get('certificate_valid'),
                    certificate_bytes=r.get('certificate_bytes'),**bm,source_record=p,correctness_note=warning))
                continue
            pos=r['positive'];bm=bit_metrics(pos,r)
            rr.append(dict(dataset=m['dataset'],method=m['method'],repeat=r.get('repeat'),**bm,
                native_score=pos.get('score'),function='message' if bm['ber'] is not None else 'presence',
                nrmse=r.get('watermark_normalized_rmse',r.get('normalized_rmse')),field_pass=r.get('field_pass',r.get('field_constraints_pass')),
                budget_pass=r.get('budget_pass'),coded_bits=m['coded_bits'],information_bits=m['information_bits'],
                source_record=p,source_sha256=SOURCES[p],correctness_note=warning))
        details.extend(rr)
        if m['group']=='zero_watermark':continue
        main.append(dict(dataset=m['dataset'],dataset_name=m['dataset_name'],method=m['method'],status=m['status'],
            function=(rr[0]['function'] if rr else 'not_evaluated'),
            **stats([r['ber'] for r in rr],'ber'),**stats([r['erasure_rate'] for r in rr],'erasure'),
            **stats([r['native_score'] for r in rr],'score'),**stats([r['nrmse'] for r in rr],'nrmse'),
            repeats=len(rr),information_bits=m['information_bits'],coded_bits=m['coded_bits'],
            auxiliary_bytes=m['auxiliary_bytes'],original_required=m['original_required'],comparison_group=m['comparison_group'],
            support_samples=m['support_samples'],modified_fraction=m['actual_modified_fraction_range'],
            field_status='all_saved_checks_pass' if rr and all(r['field_pass'] for r in rr) else 'inspect_saved_checks' if rr else 'not_evaluated',
            budget_status='all_saved_checks_pass' if rr and all(r['budget_pass'] for r in rr) else 'inspect_saved_checks' if rr else 'not_evaluated',
            raw_task=m['raw_primary'],represented_task=m['represented_primary'],watermarked_task=m['watermarked_primary'],
            task_metric=m['experiment2_primary_metric'],correctness_note=warning,source_records=m['source_records']))
    assert len(main)==748 and len(details)==1917
    assert sum(r['ber'] is not None for r in details)==1587
    emit('embedding_main.csv',main);emit('embedding_details.csv',details);emit('zero_watermark_metrics.csv',zero);emit('appendix_correctness.csv',negative)
    emit('zero_watermark_coverage.csv', [{k:m.get(k) for k in ['dataset','dataset_name','method','status','information_bits','coded_bits','auxiliary_bytes','original_required','comparison_group','source_records']}
                                      for m in master if m['group']=='zero_watermark'])
    lookup={(r['dataset'],r['method']):r for r in main};use=[];oldconditions=[]
    for r in rows('reports/rp1_interface_uses_v1/experiment2_main.csv'):
        oldconditions.append({k:r.get(k) for k in ['evidence_id','dataset','method','input_variant','constraints','task_condition','positive_detection','detection_reference','source_records']})
        x={k:v for k,v in r.items() if k not in ('constraints','task_condition','positive_detection','detection_reference')}
        b=lookup.get((r['dataset'],r['method'])) if r['module']=='primary' else None
        x.update(watermark_metric_scope='same_primary_record' if b else 'supplement_requires_own_watermark_record',
            watermark_ber_mean=b['ber_mean'] if b else None,watermark_ber_min=b['ber_min'] if b else None,
            watermark_ber_max=b['ber_max'] if b else None,native_score_mean=b['score_mean'] if b and b['function']=='presence' else None,
            correctness_note=b['correctness_note'] if b else '补充输入不继承基础成品核验结论；见原记录')
        use.append(x)
    assert len(use)==1183;emit('experiment2_quantitative.csv',use);emit('appendix_legacy_use_conditions.csv',oldconditions)
    return master,main,details,zero

def attacks_and_fair():
    # These BER details were already recomputed bit by bit from frozen attack output.
    curves=rows('reports/rp1_three_experiments_report_v1/robustness_ber_curves.csv')
    raw=rows('reports/rp1_three_experiments_report_v1/robustness_ber_details.csv')
    grouped=defaultdict(list)
    for r in raw:
        n=int(r['bit_length']);assert np.isclose((int(r['wrong_bits'])+int(r['erased_bits']))/n,float(r['ber']))
        grouped[(r['method'],r['attack'],r['level'])].append(float(r['ber']))
    q=[]
    for r in curves:
        a={k:v for k,v in r.items() if k!='detected'}
        if r['status']=='evaluated':
            vals=grouped[(r['method'],r['attack'],r['level'])];s=stats(vals,'ber')
            assert np.isclose(s['ber_mean'],float(r['ber_mean']));a.update(s,ber_median=float(np.median(vals)))
        q.append(a)
    emit('robustness_main.csv',q)
    fair=[];fn=[]
    for path in sorted((ROOT/'results/rp1_fair_validation_v1/execution').glob('*/*/*/validation_*/r0/record.json')):
        r=read(u.rel(path));bm=bit_metrics(r['positive'],{})
        t=r['task'];fair.append(dict(dataset=r['dataset'],method=r['method'],parameter=r['value'],input=r['stage'][-1],**bm,
            nrmse=r['nrmse'],modified_fraction=r['changed_fraction'],side_bytes=r['side_bytes'],information_bits=64,coded_bits=r['coded_bits'],
            macro_f1_before=t.get('clean',{}).get('macro_f1'),macro_f1_after=t.get('marked',{}).get('macro_f1'),
            f1_loss_pp=t.get('task_loss_pp'),probability_mae=t.get('probability_mae'),mhw_changed_cell_days=t.get('mhw_changed_cell_days'),
            mhw_changed_fraction=t.get('mhw_changed_fraction'),dhw_rmse=t.get('dhw_rmse'),
            correctness_note='既有检查未满足，见附录' if not r['eligible'] else '既有检查范围见附录',source_record=u.rel(path)))
        fn.append(dict(dataset=r['dataset'],method=r['method'],parameter=r['value'],input=r['stage'][-1],
            threshold=r['threshold'],positive_detected=r['positive_detected'],negative_controls_rejected=r['negative_controls_rejected'],
            wrong_count=r['wrong_count'],wrong_n=r['wrong_n'],wrong_upper95=r['wrong_upper95'],legacy_eligible=r['eligible'],source_record=u.rel(path)))
    emit('representative_validation.csv',fair);emit('appendix_representative_checks.csv',fn)
    agg=defaultdict(list);attack_neg=[]
    for r in rows('reports/rp1_fair_validation_v1/attack_observations.csv'):
        agg[tuple(r[k] for k in ['method','parameter','stage','attack','level'])].append(r)
        attack_neg.append({k:r[k] for k in ['method','parameter','stage','attack','level','seed','detected','clean_accepted','wrong_accepted']})
    fa=[]
    for key,rr in agg.items():
        a=dict(zip(['method','parameter','stage','attack','level'],key))
        for field in ['ber','task_loss_pp','clean_f1','marked_f1']:
            a.update(stats([float(r[field]) for r in rr],field))
        a['observations']=len(rr);fa.append(a)
    emit('representative_attacks.csv',fa);emit('appendix_representative_attack_checks.csv',attack_neg)
    # Reuse all six prior parameter settings rather than rerun their attacks.
    prior=rows('reports/rp1_selection_study_v1/forest_attack_summary.csv')
    keep=[k for k in prior[0] if not any(s in k.lower() for s in ['detect','false','accept','qualified','ci95'])]
    emit('previous_parameter_attack_metrics.csv',[{k:r[k] for k in keep} for r in prior])
    CHECKS['existing_attack_bits_checked']=len(raw);CHECKS['representative_validation_records']=len(fair)
    CHECKS['representative_attack_observations']=len(attack_neg)
    return q,fair,fa

def tables(master,main,zero,curves,fair,fa):
    datasets=rows('reports/rp1_three_experiments_report_v1/datasets.csv')
    b=[]
    for i,name in enumerate(sorted({r['method'] for r in master}),1):
        rr=[r for r in master if r['method']==name];mm=[r for r in main if r['method']==name and r['repeats']]
        z=rr[0]['group']=='zero_watermark';kind='零水印' if z else '消息型' if mm[0]['function']=='message' else '存在性检测'
        b.append([i,name,kind,sum(r['status'] in ('complete','evaluated_including_failures') for r in rr),
            '签名差异／原生核验分数' if z else '含擦除BER、擦除率' if kind=='消息型' else '原生检测分数（不跨方法排名）'])
    ds=[]
    for d in datasets:
        rr=[r for r in main if r['dataset']==d['id'] and r['repeats']];msg=[r for r in rr if r['function']=='message']
        ds.append([d['id']+' '+d['name'],len(rr),len(msg),len(rr)-len(msg),interval([r['ber_mean'] for r in msg],100),34-len(rr)])
    result={
      'datasets':md(['序号','ID','数据集中文名称','类别','数据格式','来源','用途'],[[r['no'],r['id'],r['chinese'],r['category'],r['format'],r['source'],r['task']] for r in datasets]),
      'baselines':md(['序号','方法','评价类型','已评价数据集数','主要水印指标'],b),
      'compatibility':md(['数据集','已评价方法','消息型方法','仅检测分数的方法','各消息型配置平均BER范围（%）','未覆盖'],ds)}
    taskold=rows('reports/rp1_three_experiments_report_v1/downstream_task_summary.csv');tr=[]
    for r in taskold:
        a=next(x for x in main if x['dataset']==r['dataset'] and x['method']=='QIM')
        tr.append([r['dataset']+' '+r['dataset_name'],r['metric'],interval(parse(r['qim_baseline'])),
            interval(parse(r['qim_signed_change']))+' '+r['change_unit'],f"{100*a['ber_mean']:.3f}",
            r['qim_support']+'/'+r['qim_scoring_scope'],r['worst_method']+'：'+fmt(float(r['largest_primary_deterioration']))+' '+r['worst_unit']])
    result['tasks']=md(['数据集','任务指标','QIM表示对照','QIM任务增量','QIM平均BER（%）','嵌入／评分范围','最大任务退化案例'],tr)
    hyd=[]
    for m in ['Ontology-guided','QIM','Shehab','MomentCorr','AK','HGW']:
        r=next(x for x in main if x['dataset']=='D15' and x['method']==m)
        hyd.append([m,'BER '+interval([r['ber_min'],r['ber_max']],100)+'%' if r['function']=='message' else '原生分数 '+interval([r['score_min'],r['score_max']]),
            interval(parse(r['watermarked_task'])),interval([r['nrmse_min'],r['nrmse_max']]),r['correctness_note']])
    result['hydraulic']=md(['方法','水印误差／原生分数','水印后macro-F1','NRMSE','附录备注'],hyd)
    result['fair']=md(['数据集／输入','方法／参数','BER（%）','NRMSE','任务变化','附录备注'],[
        [r['dataset']+'/'+r['input'],r['method']+'/'+str(r['parameter']),f"{100*r['ber']:.3f}",fmt(r['nrmse']),
         'F1下降 '+fmt(r['f1_loss_pp'])+' 个百分点' if r['f1_loss_pp'] is not None else
         f"MHW变化 {r['mhw_changed_cell_days']} 单元日；DHW RMSE {r['dhw_rmse']:.6f}",r['correctness_note']] for r in fair])
    result['attack50']=md(['方法／参数','输入','攻击','平均BER（%）','BER标准差（百分点）','平均F1损失（百分点）'],[
        [r['method']+'/'+r['parameter'],r['stage'][-1],r['attack'],f"{100*r['ber_mean']:.3f}",f"{100*r['ber_sd']:.3f}",fmt(r['task_loss_pp_mean'])]
        for r in fa if r['level']=='50'])
    return result

def docs(t,main,zero):
    # Preserve the previous reader-facing document as an explicitly dated view.
    doc=ROOT/'docs/RP1_Three_Core_Experiments_Report.md'
    archive=OUT/'previous_report.md'
    if not archive.exists():archive.write_text(doc.read_text())
    old=archive.read_text()
    # Relative links in the archived view must continue pointing at their originals.
    # Archive is provenance only; its original base is recorded in README.
    for key in ['datasets','baselines','tasks']:
        old=re.sub(rf'<!-- BEGIN table:{key} -->.*?<!-- END table:{key} -->',
            lambda _:f'<!-- BEGIN table:{key} -->\n\n{t[key]}\n<!-- END table:{key} -->',old,flags=re.S)
    sec='''## 2. 水印兼容性与提取误差——实验一

当前以连续误差指标呈现水印效果，不再用“通过次数”作为消息型方法的主要性能指标。覆盖数保持：22个数据集、40项方法、880个登记组合；有失真639项已评价、109项未覆盖；零水印124项已评价、8项编码退化。

有失真结果中，29种消息型方法对应529个组合、1587份成品，均有BER；另外5种存在性检测方法对应110个组合、330份记录，只报告原生分数，不人为构造BER。各组合的均值、标准差、最小与最大值见[当前量化主表](../reports/rp1_metrics_presentation_v2/embedding_main.csv)。基础三组凭据不是三个独立数据集。

**含擦除BER＝（错误的已判定位＋未恢复位）／消息总位数。** 擦除率单列；分母不是成功提取的位数。消息长度、编码冗余、辅助信息、输入和评分范围仍作为比较条件。同方法原生分数可在相同协议下比较，不同检测器的分数不组成总排名。

'''+t['compatibility']+'''
本表的BER范围只是各配置观察值，不是方法排名；不同消息长度、辅助信息和修改范围不可忽略。所有失败配置仍保留。未覆盖、缺数据、接口不支持均为NA，不填成BER=0。

### 2.1 典型机制问题

| 方法与输入 | 量化结果或状态 | 已确认的解释 |
|---|---|---|
| NSHGW／DEM区域N40W105 | 擦除38—42位／64位，即59.375%—65.625% | 仅22—26个有效分组；当前直方图与空桶条件不能覆盖完整消息 |
| HGW／Forest新输入A、B | 预算前BER=0；预算后29.6875%、34.3750% | 应用统一字段预算后部分嵌入修改被撤回；不能误解释为有效分组不足 |
| SCPW／Forest新输入A、B | 预算后BER=26.5625%、17.1875% | 已知消息核验与完整恢复的要求不同；误差不能被一次“检出”掩盖 |
| SensorStream／PDEBench、ERA5当前窗口 | 未运行；BER不适用 | 现有8点窗口不满足当前实现所需的10个历史极值 |
| Medical-CP／部分回归或重建输入 | 尚未覆盖 | 分类标签与信息增益依赖尚未获得等价适配 |

### 2.2 零水印结果单列

6种方法均保留注册范围、证书大小及自身原生核验结果。能恢复二进制消息的CuiXu2020、Zhao2024另列消息差异；Camara、KhanHusain及BC2009、DCT2018按各自特征定义报告，不把任意`1−score`称为BER。自身差异为0不证明不同内容可区分。8项编码退化继续标注，未改判成功。

详见[零水印逐份结果](../reports/rp1_metrics_presentation_v2/zero_watermark_metrics.csv)和[132项覆盖与退化状态](../reports/rp1_metrics_presentation_v2/zero_watermark_coverage.csv)。必要的不同内容、错误凭据及其他负例检查已移至[附录](../reports/rp1_metrics_presentation_v2/appendix.md)，主表保留问题备注，不再展开大量接受次数。

'''
    old=old[:old.index('## 2. 水印兼容性实验')]+sec+old[old.index('## 3. 计算成本实验'):]
    start=old.index('| 方法 | 正例检测 | 水印后macro-F1')
    end=old.index('**原因已经核实到模型分数层面：**',start)
    old=old[:start]+t['hydraulic']+'\n'+old[end:]
    old=old.replace('这些QIM基础配置的正例检测均为3/3；补充独立输入或额外任务范围须使用各自检测记录，不能自动沿用。',
        '这些科学数据的QIM基础消息误差见当前量化主表；补充独立输入或额外任务范围须使用对应成品，不能自动沿用基础BER。')
    old=old.replace('“已评价”包括失败；“正例3/3”只表示当前输入的三组凭据均被接受，尚需结合负例。',
        '“已评价”包括失败；消息型方法主要报告BER及其变化范围，必要的正确性检查放附录。')
    if (ROOT/'reports/rp1_scenario_comparison_v1/report.md').exists():
        start=old.index('### 6.5 已有参数权衡与剩余缺口')
        end=old.index('### 6.6 来源与复核',start)
        old=old[:start]+'''### 6.5 参数权衡、独立验证与场景选择

Hydraulic已有12个参数配置；随后Forest完成QIM／ATBaM共4500个参数—攻击—任务配对条件，再在两组验证输入补960个删除／更新条件。**参数与攻击已有联合比较，不再列为未完成事项。** 两批输入、参数选择、阈值和资格保持各自定义，不能直接混成一个更大的独立样本。

最新[场景化方法比较](../reports/rp1_scenario_comparison_v1/report.md)复用五种代表方法在三个数据集上的44份成品，形成22个配置的双输入主表，并核对接收端对记录顺序和ID的依赖。新增12个重排／ID改写条件和16次映射诊断，未重新嵌入或训练。QIM的重排敏感性、ATBaM的ID依赖及预算投影冲突，均限定为当前适配实现的条件。

同一Forest删除输入上恢复原坐标映射后，QIM误差明显下降；该对照额外知道原坐标，属于机制诊断，不是新baseline或已完成的抗删除适配。具体结果、成本缺项及适用边界见上述主表。

'''+old[end:]
        old=old.replace('当前最明确的限制是：7项方法成本组尚未运行、部分失败机制尚未逐项解释、正式攻击只覆盖一个数据集和合格配置、参数与正式攻击尚未联合比较。已完成范围、失败和缺失在各节分别保留。',
            '当前限制是：7项方法成本组尚未运行，选中参数缺同配置受控计时；全范围覆盖不等于共同条件排名；正式攻击仍仅覆盖Forest及既定条件。参数联合比较和代表配置双输入验证已完成，接收端映射诊断不自动推广为新的部署方法。')
        old=old.replace('[生成脚本](../scripts/rp1/three_experiments_report_v1.py)、[复核记录与来源哈希](../reports/rp1_three_experiments_report_v1/verification.json)',
            '[当前生成脚本](../scripts/rp1/metrics_presentation_v2.py)、[当前复核](../reports/rp1_metrics_presentation_v2/verification.json)；原BER图来源见[历史复核](../reports/rp1_three_experiments_report_v1/verification.json)')
    notice='''> **当前指标口径：** 消息型水印以含擦除BER及离散程度为主，存在性检测保留原生分数，零水印按签名／特征定义分别评价。负例移至[附录](../reports/rp1_metrics_presentation_v2/appendix.md)；历史阈值与结果不改判。[本次调整报告](../reports/rp1_metrics_presentation_v2/report.md)。

'''
    old=old.replace('\n\n', '\n\n'+notice,1)
    doc.write_text(old)
    (OUT/'representative_validation.md').write_text('''# 代表方法验证：误差与任务变化

本页替代先前以通过次数为主的展示。参数、消息、预算、输入和已保存结果完全沿用；没有依据验证结果重新选参。所有44份成品均展示，错误接受及其他检查见[附录](appendix.md)。历史原报告作为实验记录保留。

'''+t['fair']+'\n## Forest攻击后的误差\n\n固定50%强度，各条件30组攻击位置。标准差描述这些位置下的离散程度，不是总体置信区间。\n\n'+t['attack50']+
        '\n![攻击强度与BER](../rp1_fair_validation_v1/forest_heldout_ber.png)\n\n图复用原始BER曲线；阴影为10%—90%分位数，不是置信区间。\n')
    (OUT/'appendix.md').write_text('''# 附录：必要正确性检查与历史判定

本次将负例从主要实验展示移至本附录；没有删除原始记录、改动阈值、重新筛选参数，或把历史失败改判为成功。没有新增负例调用。存在性检测仍依赖已有阈值；只报告BER时，不据此宣称所有权核验可靠。

| 记录 | 内容 |
|---|---|
| [880项登记检查](appendix_correctness.csv) | 原始／其他内容、错误凭据及历史联合条件；各批次规则保留，不混成一个总分 |
| [原用途条件](appendix_legacy_use_conditions.csv) | 从1183条用途主表移出的计数型条件，保留证据对应关系 |
| [44份代表验证](appendix_representative_checks.csv) | 既定阈值、正例、负例及条件上界 |
| [960条代表攻击诊断](appendix_representative_attack_checks.csv) | 原检测和误接受记录，不用于替代BER曲线 |

具体问题仍有效：Hydraulic代表输入B的HGW、NSHGW、ATBaM-4在既定阈值下接受了错误消息；Forest代表输入B的NSHGW接受原始数据。不同内容仍可通过BC2009/DCT2018部分退化配置的核验。这些现象不能因正文仅展示BER就解释成已解决。

历史Forest重复攻击只运行了当时符合筛选条件的14种方法；其中13种有消息BER，AK仅输出存在性分数。改展示方式不创造其余方法的攻击数据，也不改变已完成攻击的样本选择。未执行项仍为NA。

未来新增实现或改变解码、表示、阈值时，做必要的原始输入和错误凭据／不同内容检查；条件相同且已有检查可复用时不重复运行。不再把扩大负例次数作为独立研究目标。
''')

def plot(main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=sorted({r['method'] for r in main if r['function']=='message'});ds=sorted({r['dataset'] for r in main},key=lambda s:int(s[1:]))
    a=np.full((len(names),len(ds)),np.nan)
    for r in main:
        if r['function']=='message':a[names.index(r['method']),ds.index(r['dataset'])]=100*r['ber_mean']
    fig,ax=plt.subplots(figsize=(12,10),layout='constrained');cmap=plt.colormaps['viridis'].copy();cmap.set_bad('#dedede')
    im=ax.imshow(a,vmin=0,vmax=100,cmap=cmap,aspect='auto');ax.set_xticks(range(len(ds)),ds,rotation=60);ax.set_yticks(range(len(names)),names,fontsize=8)
    ax.set_title('Saved configurations: mean message BER including erasures (%)\nDifferent message lengths and conditions; not a global ranking',fontsize=11)
    fig.colorbar(im,ax=ax,label='BER (%)');fig.savefig(OUT/'message_ber_matrix.png',dpi=180);fig.savefig(OUT/'message_ber_matrix.pdf');plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    master,comp,detail,zero=main_data();curves,fair,fa=attacks_and_fair();t=tables(master,comp,zero,curves,fair,fa)
    u.write(OUT/'generated_tables.json',t);docs(t,comp,zero);plot(comp)
    msg=[r for r in comp if r['function']=='message'];present=[r for r in comp if r['function']=='presence']
    count=dict(datasets=22,methods=40,registered=880,message_combinations=len(msg),message_records=sum(r['ber_n'] for r in msg),
        presence_combinations=len(present),presence_records=sum(r['score_n'] for r in present),zero_records=len(zero),
        original_attack_message_records=21150,representative_records=44,new_embeddings=0,new_detection_calls=0,new_attacks=0,new_training=0)
    (OUT/'report.md').write_text('''# 水印评价指标与结果展示调整

已将消息型水印的主要结果改为**含擦除BER的均值、标准差和范围**；负例检查移至附录，原判定保留。没有重新嵌入、检测、训练或执行攻击。

## 1. 已完成的范围

| 内容 | 完成结果 |
|---|---|
| 全范围有失真方法 | 639个已评价组合：529个消息型组合、1587份成品；110个存在性检测组合、330份记录 |
| 消息型方法 | 29种；报告BER、擦除率与离散程度，保留消息长度及编码差异 |
| 存在性检测 | AK、B2Mark、MomentCorr、PKF、TabularMark；保留原生分数，不造BER |
| 零水印 | 6种；消息差异、特征分数与核验状态分别登记；编码退化不改判 |
| 用途结果 | 1183条现有证据重新整理；保持F1、RMSE、科学计算等原指标与单位 |
| 正式Forest鲁棒性 | 21150条已保存消息误差重新核对；13种方法的五类攻击BER曲线继续作为主图 |
| 最近代表验证 | 44份成品全部展示BER、扰动和任务变化；960个攻击条件汇总BER及标准差 |
| 计算成本 | 原有耗时、内存和辅助信息结果保留；不以检测通过次数替代成本 |

## 2. 调整后能直接看到的差异

Forest代表输入A更新50%记录时，QIM强度10与ATBaM间隔1原来均显示全部检出，现在分别显示**平均BER 5.47%与16.09%**。这能直接体现恢复误差差异，编码冗余仍需作为比较条件。

Forest代表验证中，HGW预算后的BER为29.6875%与34.3750%，SCPW为26.5625%与17.1875%。这些误差不会再被“检出”一词掩盖。相反，Hydraulic部分方法BER为0，但历史错误凭据检查存在问题，主表保留附录标注；BER为0不自动证明核验可靠。

## 3. 三个核心实验的当前指标

| 实验 | 主要展示 |
|---|---|
| 一：兼容性与计算成本 | 支持状态；消息BER或原生分数；时间、内存、辅助信息、输入规模 |
| 二：数据用途影响 | 逐字段RMSE/NRMSE与统计量；F1/AUROC/任务RMSE变化；科学派生量与事件变化 |
| 三：鲁棒性与参数权衡 | 攻击强度—平均BER及离散程度；参数—扰动—任务变化的配对结果 |

BER按信息位计算，分母包含擦除位；同时列擦除率。只输出检测分数的方法不参与BER平均。不同单位的字段不混算MSE，不把分类标签编码的数值距离解释成任务MSE。仅三份成品时报告均值、标准差、最小与最大值，不能伪称精确总体分布；30个攻击位置也不等于30份独立数据。

![各消息型配置的BER](message_ber_matrix.png)

灰色为未覆盖；图保留每个配置，不按BER排序，不构成跨消息量或不同输入范围的总排名。

## 4. 当前阅读入口

- [三个核心实验汇报](../../docs/RP1_Three_Core_Experiments_Report.md)：先数据集、方法，再兼容性、成本、任务、科学计算与鲁棒性。
- [529个消息型及110个存在性组合主表](embedding_main.csv)、[1917份逐成品指标](embedding_details.csv)。未覆盖的109项也在主表中保留NA。
- [1183条用途结果](experiment2_quantitative.csv)、[零水印结果](zero_watermark_metrics.csv)、[零水印覆盖状态](zero_watermark_coverage.csv)。补充任务不自动继承基础成品BER。
- [代表方法误差与任务变化](representative_validation.md)、[正式鲁棒性均值与离散程度](robustness_main.csv)。
- [必要检查附录](appendix.md)、[完整复核记录](verification.json)。

原阈值、选参、攻击筛选与历史成品均未修改。以前以次数为主的报告是历史展示；当前阅读以上述入口为准。未来不因换指标而新增重复实验。
''')
    (OUT/'README.md').write_text('''# 复算说明

运行：`MPLCONFIGDIR=/tmp/rp1_metrics_v2 OPENBLAS_NUM_THREADS=1 /home/gaoyutao/miniconda3/envs/faiss_env/bin/python scripts/rp1/metrics_presentation_v2.py`。

脚本只读取保存记录、CSV和原解码比特，重新计算指标与生成文档图表；没有调用任何嵌入器、检测器、模型或攻击生成器。历史统计、成本及科学结果原单位保留。

`previous_report.md`为修改前文档的原样副本，其相对路径原基准是`docs/`，仅供审计，不作为当前入口。`verification.json`记录原始来源哈希和核查数量。原消息已保存时逐位复算BER；未保存原消息但保存BER时复用并检查位数与擦除率，不冒充完整逐位复算。历史负例记录移入附录而不删除。
''')
    # Check every input after writing: source experiments must remain unchanged.
    for p,h in SOURCES.items():assert u.sha(ROOT/p)==h,p
    count.update(CHECKS);u.write(OUT/'verification.json',dict(passed=True,counts=count,source_sha256=SOURCES,
        script_sha256=u.sha(Path(__file__)),outputs={u.rel(p):u.sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'},
        current_report_sha256=u.sha(ROOT/'docs/RP1_Three_Core_Experiments_Report.md')))
    print(json.dumps(count,ensure_ascii=False))

if __name__=='__main__':main()
