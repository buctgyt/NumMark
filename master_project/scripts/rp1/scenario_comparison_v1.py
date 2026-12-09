"""P0 conditions -> P1 scenario comparisons -> bounded P2 receiver diagnostics.

No embedding, training, parameter search or calibration. Frozen experiments are
read-only. Oracle alignment is a diagnostic with extra information, not a baseline.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, hashlib, json, sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import selection_study_common_v1 as u
OUT=ROOT/'reports/rp1_scenario_comparison_v1'
RESULT=ROOT/'results/rp1_scenario_comparison_v1'
SOURCES={}
NAMES={'D04':'OISST','D15':'Hydraulic','D24':'Forest CoverType'}

def track(p):
    p=ROOT/p;SOURCES[u.rel(p)]=u.sha(p);return p
def read(p):return u.read(track(p))
def rows(p):return u.rows(track(p))
def emit(n,r):u.csvwrite(OUT/n,r)
def md(h,rr):return '\n'.join(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |']+['| '+' | '.join(str(x).replace('|','/') for x in r)+' |' for r in rr])+'\n'
def fmt(v):return 'NA' if v is None else f'{v:.5g}'
def span(v,scale=1):
    v=[float(x)*scale for x in v if x is not None]
    return 'NA' if not v else fmt(min(v)) if min(v)==max(v) else fmt(min(v))+'～'+fmt(max(v))
def records():
    rr=[]
    for p in sorted((ROOT/'results/rp1_fair_validation_v1/execution').glob('*/*/*/validation_*/r0/record.json')):
        r=read(p);r['_path']=u.rel(p);rr.append(r)
    assert len(rr)==44
    return rr

AUDIT=[
 dict(method='HGW',function='64位消息提取／给定消息核验',mechanism='预测误差直方图移位',
      adaptation='通用整数表示、稀疏直方图、最多16384个数值单元；A/B为项目碰撞处理方式，不是已确认的论文超参数',
      synchronization='当前按公开数值位置分组；不是按关系表稳定记录ID',side='预测器、峰值、空桶、碰撞等；不访问原始数值',
      budget='统一预算在原生嵌入之后投影，可能撤销消息修改；不能证明投影后仍可逆',
      scope='评价此适配与预算组合，不能推出原论文HGW普遍失败',
      code='src/watermark/benchmark/domain_methods_v5.py;src/watermark/hgw_adapter/core.py',
      paper='baselines_paper/HGW2019 - numerical database watermarking.pdf'),
 dict(method='NSHGW',function='64位消息提取／给定消息核验',mechanism='相邻空桶直方图嵌入',
      adaptation='64组、相邻空桶条件、当前接口只有固定配置',synchronization='当前分组与数值位置相关；有效分组还依赖数据分布',
      side='分组及直方图参数；不访问原始数值',budget='字段上限投影可能破坏原生嵌入；不能把所有失败归因于分组不足',
      scope='本次Forest两输入均有64有效组，失败解释为预算冲突；不能复用DEM的分组不足解释',
      code='src/watermark/literature_v12.py;scripts/rp1/fair_validation_v1.py',paper='沿用已登记机制；本轮未增加原文复现声明'),
 dict(method='SCPW',function='64位消息提取／给定消息核验',mechanism='同字段观测配对与相关扰动',
      adaptation='有限遗传搜索、整数表示、residual_fraction三档；表格按记录顺序配对',
      synchronization='同字段配对依赖记录顺序；不能默认删行后配对保持',side='分组盐值及上下文；不访问原始数值',
      budget='舍入和外部投影可能改变原生提案；统计量按实测变化评价',
      scope='不把理论矩保持直接解释为最终有限样本精确保持',
      code='src/watermark/benchmark/coverage3_methods.py;scripts/rp1/three_adapted_methods_v4.py',
      paper='baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf'),
 dict(method='QIM',function='64信息位＋16校验位，三次重复编码，共240编码位',mechanism='标量抖动量化索引调制',
      adaptation='CRC16、重复编码、HMAC位置抖动及按当前输入长度分240组均为当前实现配置',
      synchronization='依赖输入长度与展平位置；不使用记录ID；接收端重新生成映射',
      side='空JSON仅3字节，不包含参数、密钥及表示规则；无需原始数值',
      budget='强度与字段上限分离；外部投影仍可能改变量化值',
      scope='删除敏感性只归于本QIM实现，不能推广至QIM算法族',
      code='SciWaterBench/owb/methods.py;SciWaterBench/owb/payload.py;src/watermark/benchmark/methods.py',
      paper='baselines_paper/Quantization Index Modulation - A Class of Provably Good Methods for Digital Watermarking and Information Embedding.pdf'),
 dict(method='ATBaM-adapted',function='8×8二值消息，共64信息位',mechanism='Arnold置乱＋记录ID哈希映射＋数值低位修改',
      adaptation='二值消息、长度前缀SHA256、第一数值字段、整数低位；统一比较将平票计为擦除，原生平票置1另存',
      synchronization='公开稳定且唯一的记录ID；字段顺序及整数表示固定；行顺序可以变化',
      side='空JSON3字节不含必需ID与参数；不访问原始数值',budget='投影可能撤销低位修改；间隔降低嵌入位置冗余',
      scope='删行结果限定为剩余ID保持；不等于ID重写或所有消息编码均鲁棒',
      code='src/watermark/benchmark/image_payload_v2.py;src/watermark/benchmark/parameter_tradeoff_v1.py',
      paper='baselines_paper/ATBam An Arnold Transform Based Method on Watermarking Relational Data.pdf')]

def p0(rr):
    for a in AUDIT:
        for p in a['code'].split(';'):track(p)
        if a['paper'].startswith('baselines_paper'):track(a['paper'])
    emit('method_conditions.csv',AUDIT)
    selection=read('results/rp1_fair_validation_v1/selection.json')
    for item in selection['selected']:
        for x in item['candidates']:
            assert u.sha(track(x['source']))==x['source_sha256']
    read('configs/rp1/fair_validation_v1/protocol.json')
    grouped=defaultdict(list);evidence=[];stages=[]
    for r in rr:
        base=(ROOT/r['_path']).parent
        for n,key in [('candidate.npz','candidate_sha256'),('side.json','side_sha256')]:
            assert u.sha(track(base/n))==r[key]
        p=track(f'results/rp1_fair_validation_v1/inputs/{r["dataset"]}/{r["stage"]}.npz')
        assert u.sha(p)==r['input_sha256']
        with np.load(p,allow_pickle=False) as a:shape=list(a['values'].shape)
        assert r['information_bits']==64 and r['field_pass'] and r['budget_pass']
        grouped[(r['dataset'],r['stage'])].append(r)
        evidence.append(dict(dataset=r['dataset'],input=r['stage'],method=r['method'],parameter=r['value'],
            input_shape=shape,input_sha256=r['input_sha256'],payload_sha256=r['payload_sha256'],
            information_bits=64,coded_bits=r['coded_bits'],actual_modified_fraction=r['changed_fraction'],
            nrmse=r['nrmse'],side_file_bytes=r['side_bytes'],available_id_bytes=r['public_id_bytes'],
            id_required=r['method']=='ATBaM-adapted',original_numeric_reference_required=False,
            budget_ticks=r['max_budget_ticks'],support_limit=r['parameters'].get('support_scalars','full input available; selected cells method dependent'),
            exact_configuration_cost_available=False,cost_note='历史默认参数规模计时另列；本记录单次时间不用于成本排名',
            parameters=r['parameters'],source_record=r['_path']))
        stages.append(dict(dataset=r['dataset'],input=r['stage'],method=r['method'],parameter=r['value'],
            proposal_ber=r['native_proposal_detection']['message_ber'],rounded_ber=r['rounded_unbounded_detection']['message_ber'],
            saved_ber=r['positive']['message_ber'],proposal_violation_cells=r['proposal_violation_cells'],
            projection_changed_cells=r['budget_projection_changed_cells'],source_record=r['_path']))
    for key,ss in grouped.items():
        for k in ['input_sha256','payload_sha256','protocol_sha256']:
            assert len({r[k] for r in ss})==1,(key,k)
        assert len({json.dumps(r['max_budget_ticks']) for r in ss})==1
    emit('comparison_conditions.csv',evidence);emit('budget_stage_effects.csv',stages)
    broad=rows('reports/rp1_metrics_presentation_v2/embedding_main.csv')
    groups=defaultdict(list);coverage=[]
    for r in broad:
        g=u.parse(r['comparison_group'])
        structured=isinstance(g,dict) and bool(g)
        if not structured:g={'dataset':r['dataset'],'unstructured_condition':r['comparison_group']}
        # Group by actual input, scoring, representation, budget and required access.
        keys=['dataset','task_model','score_indices','embedding_support','representation','represented_values','budget','function','information_bits','access','informed_group']
        c={k:g.get(k) for k in keys}
        if not structured:c.update(unresolved_method=r['method'],opaque_condition=g['unstructured_condition'])
        h=hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:16]
        if r['repeats']!='0':groups[h].append(r)
        coverage.append(dict(dataset=r['dataset'],method=r['method'],status=r['status'],function=r['function'],
            condition_group=h if r['repeats']!='0' else None,condition_metadata_structured=structured,information_bits=r['information_bits'],
            coded_bits=r['coded_bits'],auxiliary_bytes=r['auxiliary_bytes'],conditions=c,
            comparison_limit='输入条件分组；原生编码、消息内容和参数仍须另查，不是完全公平排名'))
    emit('all_embedding_condition_groups.csv',coverage)
    emit('condition_group_sizes.csv',[dict(group=h,combinations=len(s),methods=[r['method'] for r in s],dataset=s[0]['dataset']) for h,s in groups.items()])
    emit('cost_reference.csv',rows('reports/rp1_fair_validation_v1/existing_cost_reference.csv'))
    # Retain all zero-watermark/presence scope without pretending these recover messages.
    emit('zero_scope.csv',rows('reports/rp1_metrics_presentation_v2/zero_watermark_coverage.csv'))
    (OUT/'P0_conditions.md').write_text('''# P0：关键比较条件核查

逐份核对44份代表成品、6组验证输入和冻结的开发选择。相同数据集／输入组内，输入哈希、64位消息、逐字段预算和评分范围保持一致。不同阶段的消息不强行视为相同。原始成品哈希通过；未改算法、阈值或参数。

'''+md(['方法','机制与适配','接收端前提','预算／结论边界'],[[a['method'],a['mechanism']+'；'+a['adaptation'],a['synchronization'],a['budget']+'；'+a['scope']] for a in AUDIT])+'''
## 可以比较什么

可以比较同一输入与同一信息量下，各配置实际达到的BER、用途变化、修改比例和辅助信息。相同上限不等于相同实际扰动；QIM的240编码位与其余64位不是相同冗余。HGW处理上限、ATBaM单字段修改均须列出，不能按完整输入大小推断修改位置相同。

当前比较回答“这些配置在共同约束下的表现”，不回答“各算法在相同搜索成本下的最优表现”。不能在测试结果上重新调参；默认配置与开发选中配置均保留。开发未合格配置即使某验证输入误差较低，也不能恢复为已选候选。

统一预算是外部约束。提案→舍入→预算处理→保存的误差见[阶段表](budget_stage_effects.csv)。违反预算的原生提案仅作机制对照，不作为可推荐方案。后处理引起失败不证明原算法无法通过其他约束感知适配工作。

## 原文与代码对应

- QIM原文PDF第4—8页定义量化索引与抖动量化；第15—19页讨论攻击模型。项目的固定64位、CRC16、重复3次与长度相关分组是具体实现选择，不能用原文的量化鲁棒性推导关系表删除保证。代码`ScalarMethod.prepare/detect`明确在接收长度下重建位置映射。
- ATBaM原文PDF第4—5页的嵌入／提取算法使用主键，第8页解释主键保持时的顺序不变性。本适配保留ID映射，但采用二值消息和明确哈希编码；平票擦除与论文平票置1的差异已登记。
- HGW、NSHGW、SCPW复用既有机制登记及原生提案诊断；不新增“完整论文复现”声明。HGW A/B仅是适配实现差异。

原文路径及代码见[方法条件表](method_conditions.csv)。本次原文定位仅用作这些具体机制依据，不作新一轮文献全面性声明。

## 全范围与成本边界

22数据集、34项直接嵌入方法的748个登记组合全部保留，639个已有结果登记比较条件，109个未覆盖仍为NA。其中49项旧比较条件缺少结构化字段：21项只保存标识符，28项该字段为空；在本次索引中分别单列，不能凭空视为相同输入。这不表示原始记录已丢失；本轮代表配置另用成品记录完成核查。其余按已有输入／评分／表示／预算／功能字段分组，编码、辅助信息和消息内容的差异仍须额外核对。见[全范围条件索引](all_embedding_condition_groups.csv)。5项存在性方法不进入消息恢复排名；6项零水印的132项登记见[独立范围](zero_scope.csv)，不伪造BER。

35条历史计时仅代表默认实现的旧规模条件，不能填入本次选中参数的成本。空辅助JSON不等于无需任何信息：ATBaM还依赖稳定ID；密钥、公共参数及表示规则也不能省略。缺少同配置受控计时时，成本列明确记NA，不为了补表重复所有计时。
''')
    return selection

def p1(rr,selection):
    sel={(s['dataset'],s['method']):s for s in selection['selected']}
    pairs=defaultdict(list)
    for r in rr:pairs[(r['dataset'],r['method'],str(r['value']))].append(r)
    main=[];checks=[]
    for (d,m,v),a in sorted(pairs.items()):
        a=sorted(a,key=lambda r:r['stage']);assert len(a)==2
        s=sel[d,m];dev=read(f'results/rp1_fair_validation_v1/execution/{d}/{m}/{v}/development/r0/record.json')
        gate=bool(dev['eligible'] and all(r['eligible'] for r in a))
        item=dict(dataset=d,dataset_name=NAMES[d],method=m,parameter=v,
            selection_role='selected_and_default' if str(s['selected'])==v==str(s['default']) else 'selected' if str(s['selected'])==v else 'predeclared_default',
            validated_check_condition=gate,information_bits=64,coded_bits=a[0]['coded_bits'],
            ber_A=a[0]['positive']['message_ber'],ber_B=a[1]['positive']['message_ber'],
            nrmse_A=a[0]['nrmse'],nrmse_B=a[1]['nrmse'],modified_fraction_A=a[0]['changed_fraction'],modified_fraction_B=a[1]['changed_fraction'],
            side_bytes_A=a[0]['side_bytes'],side_bytes_B=a[1]['side_bytes'],public_id_bytes_A=a[0]['public_id_bytes'],public_id_bytes_B=a[1]['public_id_bytes'],
            id_required=m=='ATBaM-adapted',controlled_cost_same_configuration=None,
            cost_reference='cost_reference.csv: historical defaults at other sizes; not joined as current cost',
            source_records=[r['_path'] for r in a])
        for i,r in enumerate(a):
            lab='AB'[i];t=r['task']
            for k in ['task_loss_pp','probability_mae','mhw_changed_cell_days','mhw_changed_fraction','mhw_category_changed','dhw_rmse']:
                item[k+'_'+lab]=t.get(k)
            item['task_clean_'+lab]=t.get('clean',{}).get('macro_f1')
            item['task_raw_'+lab]=t.get('raw',{}).get('macro_f1')
            item['task_marked_'+lab]=t.get('marked',{}).get('macro_f1')
            checks.append(dict(dataset=d,method=m,parameter=v,input=lab,development_eligible=dev['eligible'],
                saved_eligible=r['eligible'],threshold=r['threshold'],positive_detected=r['positive_detected'],
                negative_controls_rejected=r['negative_controls_rejected'],wrong_count=r['wrong_count'],wrong_n=r['wrong_n'],source=r['_path']))
        item['exact_message_both']=max(item['ber_A'],item['ber_B'])==0
        if d=='D04':
            item['strict_member_preservation']=gate and item['exact_message_both'] and max(item['mhw_changed_cell_days_A'],item['mhw_changed_cell_days_B'])==0
            item['strict_category_preservation']=item['strict_member_preservation'] and max(item['mhw_category_changed_A'],item['mhw_category_changed_B'])==0
        else:item['strict_classification_preservation']=gate and item['exact_message_both'] and max(item['task_loss_pp_A'],item['task_loss_pp_B'])<=1e-10
        main.append(item)
    emit('scenario_main.csv',main);emit('appendix_frozen_checks.csv',checks)
    raw=rows('reports/rp1_fair_validation_v1/attack_observations.csv');assert len(raw)==960
    grouped=defaultdict(list)
    for r in raw:grouped[(r['method'],r['parameter'],r['attack'],r['level'])].append(r)
    attack=[]
    for (m,v,mode,level),rs in sorted(grouped.items()):
        b=next(r for r in main if r['dataset']=='D24' and r['method']==m and r['parameter']==v)
        row=dict(method=m,parameter=v,attack=mode,level=int(level),information_bits=64,coded_bits=b['coded_bits'],
            preattack_ber_A=b['ber_A'],preattack_ber_B=b['ber_B'],base_check_condition=b['validated_check_condition'],
            id_rule='retained IDs unchanged',source='reports/rp1_fair_validation_v1/attack_observations.csv')
        for lab in 'AB':
            ss=[r for r in rs if r['stage']=='validation_'+lab];assert len(ss)==30
            for k in ['ber','task_loss_pp','clean_f1','marked_f1']:
                z=np.array([float(r[k]) for r in ss]);row[k+'_mean_'+lab]=float(z.mean());row[k+'_max_'+lab]=float(z.max())
                row[k+'_sd_'+lab]=float(z.std(ddof=1))
        attack.append(row)
    emit('scenario_attacks.csv',attack)
    # Sensitivity is descriptive, not selection or a scientific/operational standard.
    sensitivity=[]
    for r in main:
        for tol in ([0,.001,.01] if r['dataset']=='D04' else [0,.5,1.]):
            score=max(r['mhw_changed_fraction_'+a] if r['dataset']=='D04' else r['task_loss_pp_'+a] for a in 'AB')
            sensitivity.append(dict(scenario='MHW_member_change' if r['dataset']=='D04' else 'fixed_classifier',
                dataset=r['dataset'],method=r['method'],parameter=r['parameter'],max_ber=0,task_tolerance=tol,
                task_tolerance_unit='fraction_of_cell_days' if r['dataset']=='D04' else 'F1_percentage_points',
                observed_worst_task_change=score,meets_example_requirements=r['validated_check_condition'] and r['exact_message_both'] and score<=tol+1e-10,
                note='analyst-defined illustration; not domain standard; not used to select parameters'))
    for r in attack:
        for bt in [0,.05,.1,.2]:
            for tt in [0,.5,1.]:
                sensitivity.append(dict(scenario='attacked_table',dataset='D24',method=r['method'],parameter=r['parameter'],
                    attack=r['attack'],level=r['level'],max_ber=bt,task_tolerance=tt,task_tolerance_unit='F1_percentage_points',
                    meets_example_requirements=r['base_check_condition'] and max(r['ber_mean_'+a] for a in 'AB')<=bt+1e-10 and max(r['task_loss_pp_mean_'+a] for a in 'AB')<=tt+1e-10,
                    note='thresholds apply to per-input attack means, NOT every attack or population; task delta uses attacked clean comparator'))
    emit('tolerance_sensitivity.csv',sensitivity)
    return main,attack

def diagnostic_plan():
    p=RESULT/'diagnostic_plan.json'
    plan=dict(version='scenario-comparison-v1',purpose='distinguish receiver alignment dependence from loss of all message evidence',
        dataset='D24',inputs=['validation_A','validation_B'],saved_candidates=['QIM/2','QIM/10','ATBaM-adapted/1','ATBaM-adapted/4'],
        reorder_and_ids=dict(configurations=['QIM/2','ATBaM-adapted/1','ATBaM-adapted/4'],
            permutation='fixed seed7301; same permutation across methods',cases=['shuffle_rows_keep_ids','rewrite_ids_keep_rows']),
        deletion=dict(configurations=['QIM/2','QIM/10'],level=50,seed=0,source='existing fair-validation attack positions; no new position sampling',
            factors=['original versus received-length bit group map','original versus received-position dither map'],
            variants=4,extra_information='original flat positions and original input length available to oracle only'),
        restrictions=['no embedding','no threshold change','no new parameter selection','no retraining','no new baseline',
            'oracle never receives payload or original values','expected bits used only after decoding','diagnostic not a deployment recommendation'],
        stopping='evaluate all preregistered cases including unfavorable outcomes; no parameter or seed expansion')
    if p.exists():assert read(p)==plan
    else:u.write(p,plan)
    return p

def p2():
    plan=diagnostic_plan();saved=RESULT/'receiver_diagnostics.json'
    if saved.exists():
        r=read(saved);assert r['plan_sha256']==u.sha(plan)
        for p,h in r['source_sha256'].items():assert u.sha(track(p))==h
        return r
    from scripts.rp1 import fair_validation_v1 as f
    mod=f.legacy('owb.methods');payload=f.legacy('owb.payload')
    for name in ['scripts/rp1/fair_validation_v1.py','SciWaterBench/owb/keys.py','SciWaterBench/owb/payload.py',
                 'src/watermark/payload.py','src/watermark/benchmark/runner.py']:track(name)
    decoded=[];oracle=[]
    for stage in ['validation_A','validation_B']:
        c=f.context('D24',stage);k,p=f.credentials('D24',stage,0);truth=np.unpackbits(np.frombuffer(p,np.uint8));n=len(c['x'])
        for v in [2,10]:
            rp=f.record_path('D24','QIM',v,stage);rec=read(rp);base=rp.parent
            with np.load(track(base/'candidate.npz')) as z:y=c['rep'].encode(z['values'])
            att=read(base/'attacks.json');saved_case=next(t for t in att['observations'] if t['attack']=='delete' and t['level']==50 and t['seed']==0)
            ix=f.rng('attack',stage,0,'positions').permutation(n)[:n//2];keep=np.flatnonzero(~np.isin(np.arange(n),ix))
            with np.load(base/'candidate.npz') as z:assert u.fingerprint(z['values'][keep])==saved_case['input_sha256']
            yy=y[keep];indices=(keep[:,None]*y.shape[1]+np.arange(y.shape[1])).ravel()
            original=mod.ScalarMethod('QIM').prepare(y.size,k)._maps
            received=mod.ScalarMethod('QIM').prepare(yy.size,k)._maps
            for bm in ['received','original']:
                for dm in ['received','original']:
                    bits=received[0] if bm=='received' else original[0][indices]
                    aux=received[1] if dm=='received' else original[1][indices]
                    count=np.bincount(bits,minlength=240);assert np.all(count>0),'Unobserved coded groups need explicit erasure handling'
                    ll=mod.lattice_scores(yy.ravel(),v,2*v*aux)
                    scores=np.bincount(bits,weights=ll,minlength=240)/count
                    ans=payload.result(scores);outbits=np.array(ans['decoded_frame_bits'][:64]);ber=float(np.mean(outbits!=truth))
                    if bm==dm=='received':assert abs(ber-saved_case['ber'])<1e-12
                    oracle.append(dict(input=stage,method='QIM',parameter=v,attack='delete',level=50,seed=0,
                        group_map=bm,dither_map=dm,ber=ber,crc=ans['crc_pass'],min_coded_observations=int(count.min()),
                        information_bits=64,coded_bits=240,extra_alignment_information=bm=='original' or dm=='original',
                        candidate_sha256=rec['candidate_sha256'],attacked_fingerprint=saved_case['input_sha256'],source_record=u.rel(rp),
                        decoder_bits=outbits.tolist(),diagnostic_only=True))
        for m,v in [('QIM',2),('ATBaM-adapted',1),('ATBaM-adapted',4)]:
            rp=f.record_path('D24',m,v,stage);rec=read(rp);base=rp.parent
            with np.load(track(base/'candidate.npz')) as z:y=c['rep'].encode(z['values'])
            side=read(base/'side.json');perm=np.random.default_rng(7301).permutation(n)
            for case in ['shuffle_rows_keep_ids','rewrite_ids_keep_rows']:
                yy=y[perm] if case=='shuffle_rows_keep_ids' else y
                ids=c['ids'][perm] if case=='shuffle_rows_keep_ids' else np.array([f'new-public-id/{i}' for i in range(n)])
                obj=f.instance(m,v,c,ids=ids,x=yy);ans=f.decode(obj,c,yy,side,k,p)
                assert np.array_equal(yy,y[perm]) if case=='shuffle_rows_keep_ids' else np.array_equal(yy,y)
                if m=='ATBaM-adapted' and case=='shuffle_rows_keep_ids':assert ans['bits']==rec['positive']['bits']
                if m=='QIM' and case=='rewrite_ids_keep_rows':assert ans['bits']==rec['positive']['bits']
                decoded.append(dict(input=stage,method=m,parameter=v,operation=case,
                    baseline_ber=rec['positive']['message_ber'],ber=ans['message_ber'],erased_bits=ans['erased_bits'],
                    nrmse_after_record_alignment=0,numerical_rows_preserved=True,
                    task_change='not re-evaluated: classifier is record-wise; align predictions/labels by original record identity',
                    candidate_sha256=rec['candidate_sha256'],source_record=u.rel(rp),decoder_bits=ans['bits']))
    result=dict(plan_sha256=u.sha(plan),source_sha256=dict(SOURCES),oracle=oracle,record_operations=decoded,
        counts=dict(new_embeddings=0,new_training=0,new_calibrations=0,reused_deletion_conditions=4,
                    alignment_diagnostic_decodes=len(oracle),new_record_operation_decodes=len(decoded),new_negative_controls=0))
    u.write(saved,result);return result

def report(main,attack,diag):
    emit('alignment_diagnostics.csv',diag['oracle']);emit('record_operation_diagnostics.csv',diag['record_operations'])
    classrows=[r for r in main if r['dataset']!='D04'];science=[r for r in main if r['dataset']=='D04']
    table1=md(['数据集','方法／参数','BER A／B %','F1损失 A／B 百分点','NRMSE范围','辅助文件B范围','完整消息＋F1不降'],[
        [r['dataset_name'],r['method']+'/'+r['parameter'],fmt(100*r['ber_A'])+'/'+fmt(100*r['ber_B']),
         fmt(r['task_loss_pp_A'])+'/'+fmt(r['task_loss_pp_B']),span([r['nrmse_A'],r['nrmse_B']]),span([r['side_bytes_A'],r['side_bytes_B']]),
         '所测条件满足' if r['strict_classification_preservation'] else '不满足；见误差及附录'] for r in classrows])
    table2=md(['方法／参数','BER范围 %','MHW成员变化 A／B 单元日','MHW类别变化 A／B','DHW RMSE A／B ℃·周','辅助文件B范围','完整消息＋成员保持'],[
        [r['method']+'/'+r['parameter'],span([r['ber_A'],r['ber_B']],100),
         str(r['mhw_changed_cell_days_A'])+'/'+str(r['mhw_changed_cell_days_B']),
         str(r['mhw_category_changed_A'])+'/'+str(r['mhw_category_changed_B']),fmt(r['dhw_rmse_A'])+'/'+fmt(r['dhw_rmse_B']),
         span([r['side_bytes_A'],r['side_bytes_B']]),'所测条件满足' if r['strict_member_preservation'] else '不满足；见变化及附录'] for r in science])
    table3=md(['方法／参数','处理','平均BER A／B %','BER标准差 A／B 百分点','受攻击原数据F1 A／B','水印额外F1损失 A／B 百分点'],[
        [r['method']+'/'+r['parameter'],r['attack']+'/'+str(r['level'])+'%',
         fmt(100*r['ber_mean_A'])+'/'+fmt(100*r['ber_mean_B']),fmt(100*r['ber_sd_A'])+'/'+fmt(100*r['ber_sd_B']),
         fmt(r['clean_f1_mean_A'])+'/'+fmt(r['clean_f1_mean_B']),fmt(r['task_loss_pp_mean_A'])+'/'+fmt(r['task_loss_pp_mean_B'])]
        for r in attack if r['level']==50])
    ops=md(['输入','方法／参数','操作','原BER %','操作后BER %'],[
        [r['input'][-1],r['method']+'/'+str(r['parameter']),r['operation'],fmt(100*r['baseline_ber']),fmt(100*r['ber'])] for r in diag['record_operations']])
    alignment=md(['输入','QIM强度','分组映射','抖动映射','BER %'],[
        [r['input'][-1],r['parameter'],r['group_map'],r['dither_map'],fmt(100*r['ber'])] for r in diag['oracle']])
    text='''# RP1 场景化方法比较与关键条件验证

本轮按P0→P1→P2完成。范围仍为22数据集、40项实现；全范围覆盖用于查找候选，主对照复用五种代表方法在三个数据集上的44份成品和960项攻击记录。没有新增嵌入、训练或校准，没有重新选参。

## 1. P0：比较条件与归因

[关键条件核查](P0_conditions.md)及[44份成品条件](comparison_conditions.csv)已核对输入、消息、字段上限、评分范围和成品哈希。比较对象是明确适配实现与参数，不能用项目适配的失败否定整个原算法族。

原生编码冗余、辅助信息、稳定ID及修改范围不完全相同。成本只引用[旧默认规模测量](cost_reference.csv)，不当作选中配置的新计时；同配置受控成本尚缺，主表记NA。3字节空JSON不是全部部署开销。

## 2. P1：场景化主表

表中“完整消息”明确要求本批64信息位BER=0；“F1不降”和“成员保持”是可复算的严格比较条件，不是所有实际用途都必须采用的标准。既有正确性检查未满足者仍标记，不因低BER恢复候选资格。[附录](appendix_frozen_checks.csv)保留原判定，不再用通过次数作为性能指标。阈值容差示例见[敏感性表](tolerance_sensitivity.csv)，不用于重新选择参数。

### 场景A：固定模型评价的数据发布

接收方保持登记的表示、字段及映射条件；不考虑后续删行。要求完整消息和所测固定模型的macro-F1不下降。

'''+table1+'''
F1损失＝表示对照F1−水印F1，负数为本次分数改善，不据此宣称水印提升学习能力。Hydraulic两组原模型F1都为1；Forest两组原F1约0.503、0.436。完整主表还包含概率变化、原始／水印F1、修改比例、信息量与辅助信息。不同模型和数据集的绝对F1不合并排名。

### 场景B：保持科学计算结果的数据发布

OISST每组评分64×366＝23424个单元日。MHW成员、类别、DHW连续量分别评价，不用某一项不变代替全部保持。

'''+table2+'''
HGW在两组都保持MHW成员与类别，NSHGW保持成员但仍改变类别；两者DHW都有非零变化。因此“保持事件成员”与“逐值无变化”的候选集合不同。零水印不修改输入，但其核验目标与辅助信息不同，应按[零水印独立范围](zero_scope.csv)筛选，不能在本表中凭任务零变化获得消息型方法总排名第一。

### 场景C：记录删除／更新后的共享数据

仅Forest；表列50%强度，10%结果也保存在[攻击主表](scenario_attacks.csv)。每个输入30组位置，均值与标准差描述所测位置变化，不是总体保证。删除保留剩余ID；更新保留ID、标签与受保护字段。分类变化相对于同样受攻击的无水印输入。

'''+table3+'''
ATBaM间隔1在当前删除条件下优于间隔4；QIM在更新条件下的BER较低，但删除条件下接近50%。这只支持当前配置与处理条件的选择差异。攻击本身已经降低原始任务分数，因此“水印额外损失小”不能解释为受攻击数据仍保持原任务能力。

所有逐配置数值、比较条件与来源：[场景主表](scenario_main.csv)。这些是已有独立验证上的描述性比较，不是根据验证结果重新选参后得到的新独立测试。

## 3. P2：只补关键接收端证据

先保存[诊断计划](../../results/rp1_scenario_comparison_v1/diagnostic_plan.json)，再执行固定案例。复用Forest两输入的成品；只增加12个重排／ID改写接收端条件和16次映射诊断。后者复用4个既有50%删除条件，不增加攻击种子。全部结果保留，没有按结果扩展参数。

![接收端条件与消息误差](receiver_conditions.png)

左图为数值记录不变时的接收端条件对照；右图固定同一批删除后数值，只改变解码映射。右图不是新增方法排名。

### 3.1 数值不变时，记录顺序和ID的影响

`shuffle_rows_keep_ids`同步重排数值行及其ID；`rewrite_ids_keep_rows`仅换ID，保持数值与顺序。数值本身未被修改；固定逐记录分类器的结果按原记录对齐，不重新训练或重复推理。

'''+ops+'''
QIM强度2在重排后BER为50%和43.75%，仅改写ID时仍为0；ATBaM间隔1在重排后仍为0，仅改写ID时变为62.5%和50%。间隔4在重排后保留原有非零误差，不能写成“重排后全部恢复”。该对照将“值没有变”与“接收端映射条件保持”分开：QIM依赖数值位置，ATBaM依赖稳定ID。结论限定于这些接收端与两个已测输入，不能扩展到所有QIM或关系型水印。

### 3.2 删除后的QIM映射诊断

固定同一批剩余数值，分别切换消息分组与抖动序列采用接收长度映射还是原坐标映射。`original`仅使用原长度、原坐标和密钥；解码器不读取原始数值或期望消息。期望消息只在解码完成后计算BER。

'''+alignment+'''
四个固定删除案例中，原接收映射BER为39.0625%—57.8125%；同时恢复分组与抖动对应后为0%—4.6875%。只修复其中一种对应关系未得到同样改善。这支持“当前位置与长度重建导致同步失效，是这些案例的主要误差来源”，不支持“删除后消息信息已全部消失”。

原坐标对照额外知道删除前的位置关系，属于机制诊断，不是已实现的抗删除QIM，不加入方法主排名。它回答剩余数值中是否仍保留可恢复信息；不能把恢复效果改善解释为部署端无需付出同步或辅助信息成本。16次是同4份删除输入上的配对诊断，不是16个独立样本；残余误差也没有被宣称为零。

## 4. 可用于方法选择的结论

| 具体要求 | 本次比较支持的候选或判断 | 使用前提与不足 |
|---|---|---|
| Hydraulic：无攻击、完整64位恢复、固定模型F1不下降 | QIM强度2、SCPW 0.03／0.1、ATBaM间隔1 | 保持对应映射；仅这两组设备数据与固定模型；同配置受控成本缺失 |
| Forest：无攻击、完整64位恢复、固定模型F1不下降 | QIM强度2、ATBaM间隔1 | SCPW及ATBaM间隔4有消息误差，不能用核验通过替代完整恢复 |
| OISST：完整消息及MHW成员保持 | HGW、NSHGW当前配置 | 若还要求类别保持，本次仅HGW满足；若要求DHW逐值不变，本表五种方法均无满足证据 |
| Forest：预计随机删除50%记录，ID保留 | ATBaM间隔1相对更有依据 | 仍有约4.64%—5.10%平均BER；若要求每次完整恢复，不能推荐为已满足 |
| Forest：更新50%记录，ID与行数保持 | QIM强度2在已比较配置中BER较低 | 平均BER约2.34%—2.60%；任务额外变化相对受攻击原数据，不等于任务绝对质量保持 |
| Forest：仅重新排序记录，保留ID | ATBaM间隔1在两个诊断输入中保持BER=0 | 当前QIM位置映射不满足这一条件；仅单个固定重排，不推广所有处理组合 |
| Forest：仅改写ID，保持数值与顺序 | 当前QIM强度2保持BER=0，ATBaM间隔1明显退化 | 若同时重排或删除，不能沿用本项结论 |

候选仅指本次代表配置，不是40种实现中的全局最优。已有默认和选中配置都列出，未利用验证结果重新训练或重选参数。

1. **选择依赖数据处理协议。** 数值和任务结果不变，仍可能因记录重排或ID改写失去消息对应关系；先检查接收端能保持什么，再比较BER与扰动。
2. **统一预算可能撤销嵌入结构。** Forest的HGW、NSHGW、SCPW预算前后差异已有阶段证据；这是当前适配与约束的冲突，不证明原算法在所有约束感知实现下失败。
3. **低扰动选参不等于鲁棒场景选参。** ATBaM间隔4减少修改，却在已测删除条件下显著增加BER；原先无攻击目标的选择不能直接用于删行场景。
4. **科学结果保持必须按计算对象定义。** MHW成员保持不保证类别和DHW逐值保持；因此方法选择应说明保持哪一项。

以上结论均限于已测实现和输入。低BER不是所有权核验可靠性的充分条件；同配置受控成本和超出现有处理规则的情况保持“未评价”。无需为这些限定再扩展所有数据集或全部方法。

## 5. 完成与停止条件

- P0：全范围条件索引、代表方法机制／原文对应、44份成品与预算阶段核查完成。
- P1：22个代表方法—参数—数据集配置的双输入主表、16组攻击比较、容差敏感性和独立零水印范围完成。
- P2：固定数量接收端对照完成。所有历史数据、阈值与开发选择保持不变；没有新增baseline。
- 剩余7种方法的成本组尚未运行；当前未作全方法速度排名，因此不为本轮选择结论重复扩展计时。新接收端设计、ID恢复算法与新的抗删除QIM属于后续方法改进，本轮不混入benchmark比较。

[核查记录](verification.json)保存来源哈希及执行数量。[诊断原始结果](../../results/rp1_scenario_comparison_v1/receiver_diagnostics.json)保存逐次解码输出。
'''
    (OUT/'report.md').write_text(text)
    u.write(OUT/'tables.json',dict(classification=table1,science=table2,attack50=table3,record_operations=ops,alignment=alignment))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','diagnose','report','all']);args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);RESULT.mkdir(parents=True,exist_ok=True)
    rr=records();selection=p0(rr);main,attack=p1(rr,selection)
    print('P0 complete: 44 records checked; P1 complete:',len(main),'scenario configurations',flush=True)
    if args.action=='prepare':diagnostic_plan();return
    diag=p2()
    if args.action=='diagnose':print(diag['counts']);return
    report(main,attack,diag)
    for p,h in SOURCES.items():assert u.sha(ROOT/p)==h,p
    u.write(OUT/'verification.json',dict(passed=True,source_sha256=SOURCES,script_sha256=u.sha(Path(__file__)),
        counts=dict(validation_records=44,scenario_configurations=len(main),attack_groups=len(attack),**diag['counts']),
        outputs={u.rel(p):u.sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'}))
    print(json.dumps(diag['counts']))

if __name__=='__main__':main()
