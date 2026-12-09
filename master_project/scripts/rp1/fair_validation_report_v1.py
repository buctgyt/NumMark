"""Tables and figures from the frozen fair-selection experiment; no embedding."""
from pathlib import Path
import json, sys
from collections import defaultdict
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import fair_validation_v1 as f
u=f.u;OUT=f.REPORT
NAMES={'D15':'Hydraulic','D04':'OISST','D24':'Forest CoverType'}

def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def text(name,s): (OUT/name).write_text(s,encoding='utf-8')
def yes(b):return '通过' if b else '未通过'
def record(d,m,v,z):return u.read(f.record_path(d,m,v,z))
def failure(r):
    return '；'.join(x for b,x in [(r['positive_detected'],'正确凭据未检出'),
        (r['negative_controls_rejected'],'原始／其他数据被接受'),
        (r['wrong_upper95']<=.05,'错误凭据上界未满足5%规则'),
        (r['budget_pass'],'预算超限'),(r['field_pass'],'字段越界')] if not b) or '无'

def row(r):
    d=r['dataset'];t=r.get('task',{});base=dict(dataset=d,method=r['method'],parameter=r['value'],stage=r['stage'],
        eligible=r.get('eligible'),positive_detected=r.get('positive_detected'),threshold=r.get('threshold'),
        score=r['positive']['score'],ber=r['positive']['message_ber'],exact_message=r['positive']['payload_match'],
        native_crc=r['positive'].get('crc'),unmarked_score=r['unmarked']['score'],other_score=r['other']['score'],
        negative_controls_rejected=r.get('negative_controls_rejected'),wrong_count=r.get('wrong_count'),wrong_n=r.get('wrong_n'),
        wrong_upper95=r.get('wrong_upper95'),field_pass=r['field_pass'],budget_pass=r['budget_pass'],
        information_bits=r['information_bits'],coded_bits=r['coded_bits'],side_bytes=r['side_bytes'],public_id_bytes=r['public_id_bytes'],
        native_parameters=r['parameters'],auxiliary_role=r['auxiliary_role'],
        changed_fraction=r['changed_fraction'],nrmse=r['nrmse'],rmse=r['rmse'],max_abs=r['max_abs'],
        time_difference_nrmse=r['time_difference_nrmse'],embed_seconds=r['embed_seconds'],detect_seconds=r['detect_seconds'],
        input_sha256=r['input_sha256'],payload_sha256=r['payload_sha256'],candidate_sha256=r['candidate_sha256'],
        source=u.rel(f.record_path(d,r['method'],r['value'],r['stage'],r['credential'])))
    if 'eligible' in r:base['failure']=failure(r)
    if 'clean' in t:
        base.update(clean_f1=t['clean']['macro_f1'],marked_f1=t['marked']['macro_f1'],task_loss_pp=t['task_loss_pp'],
            clean_log_loss=t['clean']['log_loss'],marked_log_loss=t['marked']['log_loss'],label_changes=t['label_changes'],
            probability_mae=t['probability_mae'],class_counts=t['clean'].get('class_counts'),
            representation_label_changes=t['representation_label_changes'])
    else:base.update({k:v for k,v in t.items() if k!='catalog'});base.update({'event_'+k:v for k,v in t.get('catalog',{}).items()})
    return base

def audit():
    specs=[
      ('HGW','直方图移位','已有适配实现A/B；不是原论文超参数','A为既有默认；B保留零值碰撞符号信息；本批未验证预算处理后的原始数据可逆恢复','64位；最多16384数值单元','范围、预测器、分组峰值／空桶、碰撞信息；分组依赖稳定位置','src/watermark/benchmark/domain_methods_v5.py;src/watermark/hgw_adapter/core.py','baselines_paper/HGW2019 - numerical database watermarking.pdf'),
      ('NSHGW','不进行中间桶移动的直方图嵌入','本接口固定；不等于原论文没有参数','沿用64分组与相邻空桶规则','64位；完整共同输入','分组参数；当前分组依赖位置／数值输入条件','src/watermark/literature_v12.py','docs/RP1_Three_Core_Experiments_Hierarchy.md'),
      ('SCPW','同字段成对数值的相关扰动','现有residual_fraction：0.03/0.1/0.3','有限搜索；整数量化与字段预算会改变原提案','64位；完整共同输入中的真实配对','分组盐值与上下文；不访问原始数据；不能保证投影后统计量精确不变','src/watermark/benchmark/coverage3_methods.py;scripts/rp1/three_adapted_methods_v4.py','baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf'),
      ('QIM','量化索引调制','现有strength：2/5/10；与外部预算分离','已有64信息位＋16校验位＋3次重复编码适配','64信息位／240编码位；完整共同输入','本实现按输入长度和展平位置重建分组；不依赖稳定行ID；空辅助JSON不等于无需参数','SciWaterBench/owb/methods.py;src/watermark/benchmark/methods.py','baselines_paper/Quantization Index Modulation - A Class of Provably Good Methods for Digital Watermarking and Information Embedding.pdf'),
      ('ATBaM-adapted','Arnold置乱消息与数值字段低位嵌入','现有gamma：1/2/4；固定第一个可登记数值列','8×8二值消息；既有哈希映射；平票记擦除','64位；只改第0字段；间隔降低位置冗余','依赖公开稳定行ID与固定映射参数；不访问原始数据','src/watermark/benchmark/image_payload_v2.py;src/watermark/benchmark/parameter_tradeoff_v1.py','baselines_paper/ATBam An Arnold Transform Based Method on Watermarking Relational Data.pdf'),
      ('Shehab（失败审查）','分组约束优化嵌入','复用D13/D21的2位历史配置；不加入本轮64位排名','现实现只取第一字段、两轮搜索；不能代表论文完整优化器','2位且限定同时有0和1；消息空间只有01/10','核验分组统计与阈值；低误接受要求下可能不存在可用阈值','src/watermark/benchmark/interface_expansion_v1.py','baselines_paper/Watermarking Relational Databases Using Optimization Based Techniques.pdf')]
    rr=[dict(zip(['method','mechanism','parameter_identity','adaptation_boundary','message_and_support','auxiliary_and_dependency','implementation_source','local_reference'],a)) for a in specs]
    u.csvwrite(OUT/'method_audit.csv',rr)
    u.write(f.OUT/'interpretation_clarifications.json',dict(protocol_sha256=u.sha(f.CFG),
      purpose='Textual identity clarification only; frozen inputs/grid/rank/threshold rules unchanged',
      HGW='The execution metadata calls A/B native profiles. These are existing adaptation-defined collision policies, not verified original-paper hyperparameters. A/B produced identical saved development arrays on all3 inputs; no observed gain is attributed to profile selection.',
      NSHGW='No exposed parameter in this adapter; no claim about the original paper parameter space.',
      independent='OISST A/B each contain cells from all4 existing regions, not two entirely new geographic regions; Hydraulic validation was historically used; Forest excluded prior512positive and512other records, not all historical project records.',
      detection='Known-message calibrated match-score verification. This is not exact64-bit recovery, native CRC acceptance or the old claim_valid gate.',
      adaptation='All methods are the registered adaptations. No claim of perfect original-paper reproduction.'))
    legacy=[]
    for d in ('D13','D21'):
        for rep in range(3):
            q=ROOT/f'results/rp1_interface_expansion_v1/execution/{d}/Shehab/validation/r{rep}/record.json';a=u.read(q)
            legacy.append(dict(dataset=d,repeat=rep,information_bits=a['information_bits'],positive_score=a['positive']['score'],
                threshold=a['validation']['threshold'],check_pass=a['validation']['detection_checks_pass'],
                parameters=a['method_parameters'],source=u.rel(q),source_sha256=u.sha(q)))
    u.csvwrite(OUT/'shehab_historical_audit.csv',legacy)
    return rr

def old_cost():
    rows=[]
    for m in f.METHODS:
        for n in (1024,2048,4096,8192,16384,32768,65536):
            q=ROOT/f'results/rp1_cost_scale_v1/execution/{m}/{n}/record.json';r=u.read(q)
            times={z:float(np.median([a['wall_seconds'] for a in r['timings'] if a['stage']==z])) for z in ('embedding','detection')}
            rows.append(dict(method=m,rows=n,embedding_seconds=times['embedding'],detection_seconds=times['detection'],
                side_bytes=r['side_bytes'],parameters=r['parameters'],input_sha256=r['input_sha256'],
                cpu_affinity=r['cpu_affinity'],timing_repeats=r['timing_repeats'],input_numeric_bytes=r['input_numeric_bytes'],
                source=u.rel(q),source_sha256=u.sha(q),scope='historical default implementation; not timing of newly selected parameters'))
    u.csvwrite(OUT/'existing_cost_reference.csv',rows);return rows

def build():
    OUT.mkdir(parents=True,exist_ok=True);selection=u.read(f.OUT/'selection.json')['selected'];specs=audit();costs=old_cost()
    dev=[record(d,m,v,'development') for d in f.DATASETS for m in f.METHODS for v in f.GRID[m]]
    vals=[u.read(q) for q in sorted((f.OUT/'execution').glob('*/*/*/validation_*/r0/record.json'))]
    assert len(dev)==36 and len(vals)==44
    u.csvwrite(OUT/'development_candidates.csv',[row(r) for r in dev]);u.csvwrite(OUT/'validation_results.csv',[row(r) for r in vals])
    u.csvwrite(OUT/'frozen_selection.csv',selection)
    stages=[]
    for r in dev+vals:
        stages.append(dict(dataset=r['dataset'],method=r['method'],parameter=r['value'],stage=r['stage'],
          native_score=r['native_proposal_detection']['score'],rounded_unbounded_score=r['rounded_unbounded_detection']['score'],final_score=r['positive']['score'],
          noninteger_proposal_cells=r['proposal_noninteger_cells'],budget_projection_changed_cells=r['budget_projection_changed_cells'],
          proposal_violation_cells=r['proposal_violation_cells'],budget=r['max_budget_ticks'],diagnostics=r['diagnostics']))
    u.csvwrite(OUT/'proposal_rounding_budget_audit.csv',stages)
    negatives=[]
    for r in vals:
        for trial in r['null_trials']:
            if trial['score']>=r['threshold']:
                negatives.append(dict(dataset=r['dataset'],method=r['method'],parameter=r['value'],stage=r['stage'],threshold=r['threshold'],**trial))
    u.csvwrite(OUT/'accepted_negative_cases.csv',negatives)
    contrast=[];scenarios=[];sensitivity=[]
    for s in selection:
        d,m=s['dataset'],s['method']
        for z in ('validation_A','validation_B'):
            a,b=record(d,m,s['selected'],z),record(d,m,s['default'],z)
            contrast.append(dict(dataset=d,method=m,stage=z,selected=s['selected'],default=s['default'],development_eligible=s['development_eligible'],
                selected_eligible=a['eligible'],default_eligible=b['eligible'],selected_ber=a['positive']['message_ber'],default_ber=b['positive']['message_ber'],
                selected_nrmse=a['nrmse'],default_nrmse=b['nrmse'],
                **{prefix+'_'+k:r['task'].get(k) for prefix,r in [('selected',a),('default',b)] for k in ['task_loss_pp','probability_mae','mhw_changed_cell_days','dhw_rmse']}))
        for value in dict.fromkeys([s['selected'],s['default']]):
            rr=[record(d,m,value,z) for z in ('validation_A','validation_B')];dd=record(d,m,value,'development')
            eligible=dd['eligible'] and all(r['eligible'] for r in rr)
            sf=dict(dataset=d,method=m,parameter=value,role='selected+default' if s['selected']==s['default'] else ('selected' if value==s['selected'] else 'default'),
                development_eligible=dd['eligible'],validation_passes=sum(r['eligible'] for r in rr),validation_inputs=2,
                known_message_gate=eligible,exact64_message_gate=bool(eligible and all(r['positive']['payload_match'] and r['positive'].get('crc',True) for r in rr)),
                max_ber=max(r['positive']['message_ber'] for r in rr),max_nrmse=max(r['nrmse'] for r in rr),
                min_side_bytes=min(r['side_bytes'] for r in rr),max_side_bytes=max(r['side_bytes'] for r in rr),
                recommendation_scope='both tested inputs under frozen selection and calibration; not a deployment probability')
            if d=='D04':sf.update(mhw_membership_preserved=all(r['task']['mhw_changed_cell_days']==0 for r in rr),
                max_mhw_change_percent=max(r['task']['mhw_changed_fraction']*100 for r in rr),max_dhw_rmse=max(r['task']['dhw_rmse'] for r in rr))
            else:sf.update(f1_non_degraded=all(r['task']['task_loss_pp']<=1e-12 for r in rr),
                max_f1_loss_pp=max(r['task']['task_loss_pp'] for r in rr),max_probability_mae=max(r['task']['probability_mae'] for r in rr))
            scenarios.append(sf)
            for tol in ([0,.01,.1,.5,1,3] if d=='D04' else [0,.1,.5,1,2,5,10]):
                metric='mhw_membership_change_percent' if d=='D04' else 'macro_f1_loss_pp'
                actual=sf['max_mhw_change_percent'] if d=='D04' else sf['max_f1_loss_pp']
                sensitivity.append(dict(dataset=d,method=m,parameter=value,metric=metric,illustrative_tolerance=tol,
                    worst_test_value=actual,known_message_gate=eligible,meets_both_inputs=bool(eligible and actual<=tol+1e-12),
                    tolerance_role='illustrative computational constraint, not a domain usability standard'))
    u.csvwrite(OUT/'default_selected_pairs.csv',contrast);u.csvwrite(OUT/'scenario_conditions.csv',scenarios);u.csvwrite(OUT/'tolerance_sensitivity.csv',sensitivity)
    attacks=[]
    for path in sorted((f.OUT/'execution/D24').glob('*/*/validation_*/r0/attacks.json')):
        a=u.read(path)
        attacks.extend(dict(method=a['method'],parameter=a['value'],stage=a['stage'],baseline_eligible=a['baseline_eligible'],threshold=a['threshold'],**q) for q in a['observations'])
    assert len(attacks)==960;u.csvwrite(OUT/'attack_observations.csv',attacks)
    ag=[]
    for key in sorted(set((r['method'],r['parameter'],r['stage'],r['attack'],r['level']) for r in attacks)):
        rr=[r for r in attacks if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==key]
        ag.append(dict(zip(['method','parameter','stage','attack','level'],key),observations=len(rr),detected=sum(r['detected'] for r in rr),
            wrong_accepts=sum(r['wrong_accepted'] for r in rr),unmarked_accepts=sum(r['clean_accepted'] for r in rr),
            **{k+'_mean':float(np.mean([r[k] for r in rr])) for k in ['ber','clean_f1','marked_f1','task_loss_pp','clean_logloss','marked_logloss']},
            ber_q10=float(np.quantile([r['ber'] for r in rr],.1)),ber_q90=float(np.quantile([r['ber'] for r in rr],.9))))
    u.csvwrite(OUT/'attack_summary.csv',ag)
    u.write(f.OUT/'report_counts.json',dict(development=36,calibration=72,validation=44,total_new_embeddings=152,
        validation_gate_pass=sum(r['eligible'] for r in vals),attacks=960,reused_cost_records=len(costs),reused_shehab_records=6))
    tables={}
    tables['selection']=md(['数据集','方法','既有默认→选中','开发集核验','独立输入完整检查','选中配置BER（A／B）'],[
      [NAMES[s['dataset']],s['method'],f"{s['default']} → {s['selected']}",yes(s['development_eligible']),
       '／'.join(yes(record(s['dataset'],s['method'],s['selected'],z)['eligible']) for z in ('validation_A','validation_B')),
       '／'.join(f"{record(s['dataset'],s['method'],s['selected'],z)['positive']['message_ber']:.6f}" for z in ('validation_A','validation_B'))] for s in selection])
    tables['qim']=md(['数据集／输入','强度10→2的任务变化','NRMSE：10→2','两档核验'],[
      [NAMES[r['dataset']]+'/'+r['stage'][-1],
       (f"F1下降 {r['default_task_loss_pp']:.4f} → {r['selected_task_loss_pp']:.4f} 个百分点" if r['dataset']!='D04' else
        f"MHW变化 {r['default_mhw_changed_cell_days']} → {r['selected_mhw_changed_cell_days']} 单元日；DHW RMSE {r['default_dhw_rmse']:.4f} → {r['selected_dhw_rmse']:.4f}"),
       f"{r['default_nrmse']:.6f} → {r['selected_nrmse']:.6f}",yes(r['default_eligible'] and r['selected_eligible'])] for r in contrast if r['method']=='QIM'])
    tables['science']=md(['选中方法／参数','MHW成员日变化 A／B','MHW类别变化 A／B','DHW RMSE A／B（℃·周）','检查通过数'],[
      [s['method']+'/'+str(s['selected']),
       '／'.join(str(record('D04',s['method'],s['selected'],z)['task']['mhw_changed_cell_days']) for z in ('validation_A','validation_B')),
       '／'.join(str(record('D04',s['method'],s['selected'],z)['task']['mhw_category_changed']) for z in ('validation_A','validation_B')),
       '／'.join(f"{record('D04',s['method'],s['selected'],z)['task']['dhw_rmse']:.6f}" for z in ('validation_A','validation_B')),
       f"{sum(record('D04',s['method'],s['selected'],z)['eligible'] for z in ('validation_A','validation_B'))}/2"] for s in selection if s['dataset']=='D04'])
    tables['projection']=md(['Forest方法','输入','预算前恢复率','预算后恢复率','预算修改了提案中的多少个数值单元','最终BER'],[
      [r['method'],r['stage'][-1],f"{r['native_proposal_detection']['score']:.6f}",f"{r['positive']['score']:.6f}",r['budget_projection_changed_cells'],f"{r['positive']['message_ber']:.6f}"]
      for r in vals if r['dataset']=='D24' and r['method'] in ('HGW','NSHGW','SCPW')])
    tables['attack']=md(['方法／参数','攻击','强度','检出 A／B','平均BER A／B','错误凭据接受 A／B'],[
      [m+'/'+str(v),{'delete':'删除','update':'更新'}[mode],f'{lev}%',
       '／'.join(f"{next(r for r in ag if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,v,z,mode,lev))['detected']}/30" for z in ('validation_A','validation_B')),
       '／'.join(f"{next(r for r in ag if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,v,z,mode,lev))['ber_mean']:.4f}" for z in ('validation_A','validation_B')),
       '／'.join(str(next(r for r in ag if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,v,z,mode,lev))['wrong_accepts']) for z in ('validation_A','validation_B'))]
      for m,v in [('QIM',2),('QIM',10),('ATBaM-adapted',1),('ATBaM-adapted',4)] for mode in ('delete','update') for lev in (50,)])
    tables['fail']=md(['数据集','方法／参数','输入','没有通过的条件','错误凭据接受／99'],[
      [NAMES[r['dataset']],r['method']+'/'+str(r['value']),r['stage'][-1],failure(r),r['wrong_count']] for r in vals if not r['eligible']])
    tables['cost']=md(['方法（既有默认）','2048行嵌入／检测（秒）','65536行嵌入／检测（秒）','本轮辅助文件大小范围（B）'],[
      [m,*[f"{next(r for r in costs if r['method']==m and r['rows']==n)['embedding_seconds']:.4f} / {next(r for r in costs if r['method']==m and r['rows']==n)['detection_seconds']:.4f}" for n in (2048,65536)],
       f"{min(r['side_bytes'] for r in vals if r['method']==m)}–{max(r['side_bytes'] for r in vals if r['method']==m)}"] for m in f.METHODS])
    narrative(tables,scenarios)
    return vals,ag,contrast

def narrative(t,scenarios):
    text('report.md',f'''# 代表方法的公平选择与独立验证

日期：2026-11-01（Asia/Shanghai）。本批不新增数据集或方法，不覆盖历史结果。

**本轮支持三个条件性结论：参数选择会改变方法的用途表现；统一字段预算可能破坏已经嵌入的消息；无攻击条件下选出的低扰动参数，不一定适合记录删除场景。** 这些结论来自预先固定参数候选、校准规则和选参目标后，在另外两组输入上的验证。五种方法均为项目已有数值适配实现，不代表原论文所有配置。

## 1. 完成范围与公平比较条件

| 内容 | 完成情况 |
|---|---|
| 代表方法 | HGW、NSHGW、SCPW、QIM、ATBaM-adapted；另复核Shehab历史失败配置 |
| 数据与用途 | Hydraulic固定分类；OISST的MHW／DHW计算；Forest CoverType固定分类与攻击 |
| 参数选择 | 每数据集12档，共36个开发集候选；同一方法最多3档；不是全面超参数优化 |
| 校准 | 每档2组校准凭据，共72份；每份39组错误凭据条件 |
| 独立验证 | 15个选中方法—数据集配置×2组输入；保留默认配置，去重后44份成品；其中39份通过本轮全部检查 |
| 攻击验证 | 仅Forest；QIM两档＋ATBaM两档×2组输入×删除／更新×10%／50%×30组位置＝960个条件 |
| 复用 | 35条既有成本记录、6条Shehab失败记录；未重新训练模型 |
| 新增嵌入 | 152份＝72校准＋36开发＋44验证；任务、科学计算和攻击复用这些成品，不分别重复嵌入 |

每个数据集、阶段和凭据下，五种方法使用**完全相同的输入、64个信息位的内容、密钥、逐字段修改上限与评分范围**。上限固定为`min(10, floor(0.01×训练标准差/登记步长))`个步长；改变QIM强度、SCPW扰动参数或ATBaM间隔均不改变上限。分类标签、受保护字段不参与嵌入。

下列差异保留并登记，不能据此宣称“所有资源完全相同”：QIM包含240个编码位，其他方法无此相同编码；HGW最多处理16384个数值单元；ATBaM只修改固定第0数值字段；各方法辅助信息和ID依赖不同。报告同时给出完整共同输入上的修改比例和扰动，不能把稀疏修改的方法视为处理了同样多的数值单元。

**方法身份核查：** HGW的A/B是既有适配代码对零值碰撞的两种处理方式，不是已确认的原论文超参数。三份开发输入上A/B产生完全相同的水印数组，本轮没有取得“选profile带来提升”的证据。NSHGW只评价现有接口暴露的固定配置。完整机制、辅助信息及实现边界见[方法核查表](method_audit.csv)；[文字澄清](../../results/rp1_fair_validation_v1/interpretation_clarifications.json)不改变任何冻结实验选择。

## 2. 数据划分与预先固定的选参规则

| 数据集 | 开发／校准 | 两组验证输入 | 独立性边界 |
|---|---|---|---|
| Hydraulic | 原开发、校准划分各80个完整周期 | 各80周期，运行配置分组不重合 | 与本轮开发、校准、训练分组分离；验证记录曾用于历史评价；同一设备来源 |
| OISST | 2014年选参、2017年校准；各64个单元 | 2020年两组不重合的64单元，各完整评分366天 | 两组都含现有4区域的各16单元；不是两个全新区域；存在空间相关性 |
| Forest CoverType | 原开发、校准划分各512记录 | 各512条不重合记录，排除上轮512条正式输入及512条其他数据对照 | 同一数据来源和原划分；不是跨地区外部数据 |

OISST保留90天前置与9天后置计算上下文；阈值和气候态仍来自既有历史基准，未用2020结果更新。实际输入为465天，评分覆盖2020年全部366天；事件跨窗口的截断情况另列。不同方法始终在同一组单元日上评分。

先从独立校准输入的原始数据、其他数据、错误密钥及错误消息得分确定阈值，再在开发输入选择参数：

1. 先要求正确凭据检出、对照拒绝、开发集错误凭据零次接受、预算与字段检查通过。
2. 分类优先减小非负macro-F1损失，依次比较平均概率变化、NRMSE、BER；OISST优先减小MHW成员日变化，再比较DHW RMSE、NRMSE、BER。
3. 没有配置符合条件时，按相同排序保留失败诊断配置；不把它改名为合格方案。
4. 参数选定并保存后，才执行验证；验证失败不回头选另一个参数。

以上是**任务感知的有限网格选择**，不是各方法同等运行时间的最优调参。任务标签只用于开发集外部评分，不提供给嵌入器。默认值是当前实现的既有默认值，不称为论文推荐最优值。

### 2.1 水印核验与消息恢复怎样解释

本批所有方法使用同一个终点：**验证给定的64位水印消息是否存在**。得分为正确恢复位数／64，擦除也计为错误；阈值只来自校准数据。完整取回64位消息、QIM原生CRC另列，不能用核验通过替代完整消息恢复。此规则与历史部分脚本的“完全匹配且CRC通过”门槛不同，本批结论不覆盖历史判定。

每份验证成品检查99组错误凭据，每组取“错误密钥作用于原始／水印数据、错误消息”中是否有任一接受。采用单侧95%二项上界不超过5%的预设规则：0/99的上界约2.98%，1/99约4.70%，2/99约6.22%。这是每个配置分别计算的上界，没有全表同时覆盖保证；只是固定数据、固定已嵌消息下的条件性验证，不代表总体安全概率，也不是99份独立数据。不同方法复用负例，是配对对照；同一错误消息被多种方法接受，不是多份独立失败证据。

{t['selection']}

两组通过只表示这两组已测输入通过，不是“100%成功概率”。Forest的HGW和NSHGW在开发集未满足要求，因此即使部分验证输入通过，也仅保留为失败诊断，不能事后用测试结果恢复其候选资格。

## 3. 发现一：先前的用途差异包含可调整的参数因素

**QIM强度2在三个数据集都被开发集选中。** 在六组验证输入上，它与默认强度10都通过了核验，但强度2的NRMSE始终较小：

{t['qim']}

Hydraulic输入A的默认强度使F1从1.000降到0.905，低强度保持1.000；输入B两档都保持F1，但平均类别概率变化由0.031800降至0.000144。因此，当前证据支持“默认强度存在可避免的用途代价”，不支持“QIM天然不能保持该任务”。Hydraulic原模型在两组数据上F1均为1，标签评价存在明显上限效应，保留概率及时间差分指标是必要的。

Forest两组原模型F1为0.50283与0.43646，任务模型本身有明显误差。强度2在A出现微小分数改善，在B不变；这不是水印提高分类能力的证明。强度10在两组分别下降0.325与0.486个百分点。不同类别样本量和已有模型误差均限制推广。

SCPW在Hydraulic选中0.03，其他两数据集选中0.1：开发集目标不支持“一套参数用于所有用途”。Hydraulic从0.1降至0.03后，两组NRMSE与概率变化均减小、F1不变且核验通过。OISST开发集选择0.1，是因为预设排序先看MHW变化；0.03的DHW误差更小，不能据此宣称0.1对所有科学量最好。

![默认参数与选中参数](qim_default_selected.png)

## 4. 发现二：科学事件与连续累计量需要分别比较

各组均评分64×366＝23424个单元日；下表为选中配置：

{t['science']}

HGW与NSHGW在两组输入上保持MHW成员日，但DHW仍有非零变化，NSHGW的MHW类别还分别改变2个与1个单元日。因此“事件成员日保持”“事件类别保持”和“连续计算结果完全不变”是不同要求。QIM降低强度使MHW成员变化从两组合计1276个单元日降至307个，但仍不能称为MHW结果完全保持。

一个具体反例：QIM强度2在输入A的MHW总成员日数前后同为11546，**仍有170个单元日的事件身份发生变化**；事件数443→440，5个事件消失、2个新增，414对完整一对一事件中44对边界变化。仅比较总数量会掩盖位置与时间变化。事件合并规则会将阈值附近扰动传播到相邻日期，不能把所有成员日变化都归结为该日跨过单点阈值。

完整事件类别、边界、峰值、累计量、DHW与状态变化见[44份验证明细](validation_results.csv)。这些是按固定定义计算的变化，不自行设定科学数据“可用／不可用”的统一阈值。

## 5. 发现三：本轮Forest失真不能全部归因于数据分布

Forest的10个数值字段，在当前整数步长与1%标准差限制下有5列不能修改。为区分算法机制与外部约束，本轮记录了“原始嵌入提案→舍入→应用字段预算→保存后检测”各阶段：

{t['projection']}

HGW、NSHGW的两组提案均能完整取回64位，NSHGW有效分组也均为64；舍入没有改变其恢复结果。**主要消息损失发生在应用逐字段预算之后。** 这直接支持“本次参数与预算组合不适配”的解释，不能沿用早先其他DEM区域的“有效分组不足”解释本次失败。未经预算限制的提案不属于合格候选，不能把预算取消后成功作为本批性能。

SCPW也在预算前恢复率为1，预算后BER为0.266／0.172。当前仍可通过给定消息核验，但不满足完整64位恢复要求。ATBaM间隔4在预算前已存在未恢复位，预算限制后进一步受损；其低修改比例同时伴随信息恢复代价。

### 5.1 负例检查失败另有原因

{t['fail']}

Hydraulic输入B中HGW、NSHGW、ATBaM-4均接受同两条错误消息；这与共享负例及本次校准阈值有关，不能说成三种不同的输入结构缺陷。2/99使置信上界未满足预设要求，**并不证明真实错误接受率大于5%**。本轮保留失败，没有利用验证结果提高阈值。Forest NSHGW输入B则接受了无水印原始数据，是另一种失败。

### 5.2 Shehab的短消息案例为什么不进入64位排名

复核D13、D21各三组旧结果：这六份都只有2个信息位，且接口限定同时出现0和1，允许消息实际只有01与10。部分成品得分为1，校准阈值却已大于1，因此正确凭据也无法通过。它们证明短消息下分离正负例存在问题，不能与本轮64位配置直接排名。现有两轮优化与单字段适配也不能代表论文完整优化器。此处复用历史记录，没有再做无意义嵌入；见[逐份核查](shehab_historical_audit.csv)。

## 6. 发现四：无攻击选参不等于抗删除选参

只在Forest复用4档已保存成品。删除按完整记录移除，保留剩余ID及标签；更新在选中的记录内用同阶段另一批数据的数值字段替换，保留其公开ID、原标签和44个受保护字段。相同种子下，方法、参数共享攻击位置和替换数值；50%位置包含10%位置。替换整组数值可能破坏数值与标签／受保护字段关系，因此同时评价受攻击原始输入与受攻击水印输入的绝对分数及差值。

{t['attack']}

QIM两档在50%删除下两组均0/30检出，而50%更新下均30/30检出。当前实现用输入长度与位置重建分组，删除改变对应关系，更新不改变行数。降低强度改善用途后，仍未解决该实现的删除敏感性；提高强度也未解决。10%删除下低强度仅输入A有1/30检出，不能归纳为所有删除条件绝对零次通过。

ATBaM开发集选中的间隔4减少修改和概率变化，但50%删除下只检出24/30与21/30，平均BER约0.406／0.408；预先保留的默认间隔1均30/30检出、BER约0.051／0.046。**如果使用场景包含大量记录删除，间隔1比本次无攻击目标选出的间隔4更有依据。** 这是对两档预声明配置的比较结论，不是利用测试集重新调参后又宣称独立验证。

![Forest两个输入的攻击后BER](forest_heldout_ber.png)

图只连接0%、10%、50%的实测点；0%复用原成品，不增加嵌入。每个非零点是30组攻击位置的均值，阴影为其10%—90%分位数，**不是置信区间**；两组输入分开显示，未平滑或强制单调。错误接受仍另列；攻击后的30次单条错误凭据诊断不足以重新证明5%总体上界。

更新50%时，输入A受攻击的无水印模型平均F1约0.384，输入B约0.322，已经明显低于未攻击时的0.503／0.436。因此水印与无水印输入之间差值小，不能解释为受攻击数据的任务能力完好。[960条配对结果](attack_observations.csv)同时保存绝对分数与差值。

## 7. 使用场景对应的比较结论

| 使用要求 | 当前有支持的配置 | 必须保留的条件 |
|---|---|---|
| Hydraulic：给定水印可核验，固定分类F1不下降 | QIM强度2、SCPW 0.03及0.1、ATBaM间隔1 | 本轮开发与两组验证均满足；HGW/NSHGW/ATBaM-4部分负例检查未通过；只支持此固定模型和设备数据 |
| OISST：给定水印可核验，MHW成员日保持 | HGW-A、NSHGW固定配置 | 两组都保持成员日；DHW仍有非零变化；不等于全部科学计算保持 |
| Forest：给定水印可核验，F1不下降 | QIM强度2、SCPW0.1、ATBaM间隔1/4 | SCPW与ATBaM-4不能完整恢复64位；HGW/NSHGW开发集失败，不能靠验证结果重新入选 |
| Forest：还要求未攻击时完整取回64位 | QIM强度2、ATBaM间隔1 | 再要求记录删除鲁棒性时，当前QIM不满足本次验证；不能仅据无攻击结果选择 |
| Forest：预计删除50%记录，目标为已知水印核验 | 既有默认ATBaM间隔1相对更有支持 | 两组各30/30检出仍有非零BER；只测随机删除和保留ID，不推及ID重写或自适应攻击 |

以上逐项条件见[场景条件表](scenario_conditions.csv)；[容差敏感性表](tolerance_sensitivity.csv)仅把F1下降或MHW成员变化的示例容差映射为通过／不通过，容差不是领域标准，也没有用于选参。若要求完全恢复、不同任务容差或不同辅助信息限制，应按对应条件筛选，不能给所有用途一个总冠军。

## 8. 成本与辅助信息：复用已有证据

既有成本报告文件当前缺失，但原始35条记录仍在，本轮直接核对并汇总。下表是同一Forest输入规模、CPU设置及三次计时中位数，**只对应旧默认实现与参数**：

{t['cost']}

完整七档规模见[既有成本核对表](existing_cost_reference.csv)。HGW有16384数值单元上限；不能把其较平缓的时间曲线解释为对全部输入执行了同样的嵌入工作。输入数组包含10个数值字段；本表不把原始文件大小当作算法处理量。

本轮44份验证记录也保存了单次嵌入、预算处理与检测时间，仅作运行记录，不用并发执行中的单次时间重新宣布速度排名。辅助JSON中的3字节只是`{{}}`及换行，**不表示无需参数、密钥、消息、ID或表示信息**。公开ID字节数独立登记，三个数据集的ID格式长度不同；所有五种检测均未读取原始数据。

## 9. 能推广到哪里，尚不能推广到哪里

- 有支持：在本次固定表示、预算和有限参数集合中，QIM降低强度在三个数据集的两组验证输入上都降低NRMSE；Hydraulic/F​orest用途代价也减小，OISST事件与累计量变化减小。
- 有支持：本次Forest直方图方法的消息损失主要在字段预算应用后出现；本次ATBaM低密度配置的恢复与删除鲁棒性存在代价。
- 有限制：两组输入、每组一组嵌入凭据；不是大样本总体稳定性估计。30组攻击位置不能代替30份独立嵌入。三数据集只用于代表条件验证，22数据集原覆盖计数不变。
- 有限制：OISST仅2020年及现有四区域的两组单元；Hydraulic验证数据曾用于历史评价；Forest固定分类器质量有限。不能据此宣称跨所有年份、地区、模型的最优方法。
- 未完成且本批不伪装完成：全面参数优化、部署级低误接受率保证、所有方法的输入身份篡改测试、统一科学可用性标准。

## 10. 复算与证据

- [冻结协议](../../configs/rp1/fair_validation_v1/protocol.json)、[验证前固定的选择](../../results/rp1_fair_validation_v1/selection.json)。
- [36个开发候选](development_candidates.csv)、[44份独立验证](validation_results.csv)、[默认与选中参数配对](default_selected_pairs.csv)。
- [提案、舍入与预算各阶段](proposal_rounding_budget_audit.csv)、[被接受的错误凭据](accepted_negative_cases.csv)。
- [执行核验](../../results/rp1_fair_validation_v1/verification.json)：来源哈希、划分独立性、选参顺序、保存后检测、全部验证任务、代表攻击配对均重新检查。
- [执行说明](README.md)。任何分数改善、失败或非零BER均保留，没有删除不利结果。
'''.replace('F​orest','Forest'))
    text('README.md','''# 公平选择与独立验证：复算说明

入口：[研究报告](report.md)。历史代码、数据、成品保持原状；本轮新增数据只在`results/rp1_fair_validation_v1/`，协议在`configs/rp1/fair_validation_v1/`。

项目根目录依次运行；已有执行记录按协议哈希复用。首次运行必须先完成全部search，再select，之后validate；不要删除选择记录后对已有验证结果重选。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py search --dataset D15
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py search --dataset D04
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py search --dataset D24
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py select
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py validate --dataset D15
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py validate --dataset D04
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py validate --dataset D24
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_v1.py attack
MPLCONFIGDIR=/tmp/rp1_fair_mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/gaoyutao/miniconda3/envs/faiss_env/bin/python scripts/rp1/fair_validation_report_v1.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/fair_validation_verify_v1.py
```

运行中数值实现为项目`.venv`；图使用已有Matplotlib环境，不安装新依赖。默认参数与选中参数重复时只嵌入一次；后续指标复用同一保存数组。CSV布尔值为True/False文本，应显式解析。原始运行元数据称HGW A/B为native profile的措辞不准确，`interpretation_clarifications.json`已明确其属于现有适配策略；没有改动原始协议或结果。
''')

def figures(vals,ag,contrast):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,d in zip(axes,f.DATASETS):
        rr=[r for r in contrast if r['method']=='QIM' and r['dataset']==d];x=np.arange(2)
        metric='mhw_changed_cell_days' if d=='D04' else 'task_loss_pp'
        ax.bar(x-.18,[r['default_'+metric] for r in rr],.36,label='Default: strength10',color='#d98b63')
        ax.bar(x+.18,[r['selected_'+metric] for r in rr],.36,label='Selected: strength2',color='#407da3')
        ax.set_xticks(x,['Input A','Input B']);ax.set_title(NAMES[d]);ax.set_ylabel('Changed MHW cell-days' if d=='D04' else 'Macro-F1 loss (percentage points)');ax.axhline(0,color='.4',lw=.7)
    axes[0].legend(fontsize=8);fig.savefig(OUT/'qim_default_selected.png',dpi=180);fig.savefig(OUT/'qim_default_selected.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained');colors=['#2378a9','#65b6d4','#cd6140','#9160a0']
    for i,z in enumerate(('validation_A','validation_B')):
        for j,mode in enumerate(('delete','update')):
            ax=axes[i,j]
            for color,(m,v) in zip(colors,[('QIM',2),('QIM',10),('ATBaM-adapted',1),('ATBaM-adapted',4)]):
                base=next(r for r in vals if r['dataset']=='D24' and r['method']==m and r['value']==v and r['stage']==z)['positive']['message_ber']
                rr=[next(r for r in ag if (r['method'],r['parameter'],r['stage'],r['attack'],r['level'])==(m,v,z,mode,lev)) for lev in (10,50)]
                xx=[0,10,50];yy=[base]+[r['ber_mean'] for r in rr]
                ax.plot(xx,yy,marker='o',ms=4,color=color,label=m.replace('-adapted','')+' '+str(v));ax.fill_between(xx,[base]+[r['ber_q10'] for r in rr],[base]+[r['ber_q90'] for r in rr],alpha=.13,color=color)
            ax.set_title('Input '+z[-1]+' / '+('Record deletion' if mode=='delete' else 'Record update'));ax.set_xticks([0,10,50]);ax.set_ylim(-.02,.67);ax.set_xlabel('Attack intensity (%)');ax.set_ylabel('BER');ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=9,ncol=2);fig.savefig(OUT/'forest_heldout_ber.png',dpi=180);fig.savefig(OUT/'forest_heldout_ber.pdf');plt.close(fig)

if __name__=='__main__':
    results=build();figures(*results);print('REPORT',u.rel(OUT/'report.md'))
