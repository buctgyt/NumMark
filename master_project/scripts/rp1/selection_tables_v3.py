"""Two reader-facing selection tables from existing RP1 measurements only."""
from pathlib import Path
from collections import defaultdict
import csv, json, hashlib, statistics as st, math

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_selection_tables_v3'
DOC=ROOT/'docs/RP1_Watermark_Selection_Tables.md'
MANIFEST={}


def read(p):
    p=ROOT/p;MANIFEST[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest();return p
def rows(p):return list(csv.DictReader(read(p).open(encoding='utf-8-sig')))
def js(p):return json.loads(read(p).read_text())
def dump(name, rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
def fmt(x):
    if x is None or x=='':return '未测'
    return '0' if float(x)==0 else f'{float(x):.6g}'
def span(v,scale=1):
    v=[float(x)*scale for x in v if x is not None and x!='']
    if not v:return '不适用'
    if min(v)==max(v):return fmt(min(v))
    if fmt(min(v))==fmt(max(v)):return '约'+fmt(min(v))
    return fmt(min(v))+' ～ '+fmt(max(v))
def tbl(h,rr):
    def esc(x):return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(h)+' |\n|'+'|'.join(['---']*len(h))+'|\n'+''.join('| '+' | '.join(map(esc,r))+' |\n' for r in rr)+'\n'
def short(m):return m.replace('-numeric-adapted','').replace('-cluster-adapted','').replace('-BCH-core-adapted','-BCH').replace('-relational-adapted','-relational').replace('-adapted','')
def ok(r):return r['native_accept_all']=='True' and r['constraints_all']=='True' and (r['payload_mode']!='provided_payload' or float(r['ber_max'])==0)
def compact(parameters):
    if isinstance(parameters,str):parameters=json.loads(parameters)
    if isinstance(parameters,list):
        return '；'.join(dict.fromkeys(compact(x) for x in parameters))
    keys=['strength','profile','support_scalars','gamma','epsilon','group_multiplier','lsb_range','msb_range','arnold_rounds','budget_ticks','amplitude_ticks','width_ticks','residual_fraction','delta_ticks','information_bits']
    return ', '.join(f'{k}={parameters[k]}' for k in keys if k in parameters) or '完整参数见记录'


def build():
    OUT.mkdir(exist_ok=True)
    allrows=rows('reports/rp1_overall_comparison_v1/all_combinations.csv')
    primary=[r for r in allrows if int(r['native_records'])]
    audit=rows('reports/rp1_selection_guide_v2/method_function_audit.csv')
    costs=rows('reports/rp1_selection_guide_v2/cost_profiles.csv')
    curves=rows('reports/rp1_overall_comparison_v1/experiment3_curves.csv')
    baselines=rows('reports/rp1_overall_comparison_v1/experiment3_baselines.csv')
    zeros=rows('reports/rp1_selection_guide_v2/zero_scenarios.csv')
    science=rows('reports/rp1_conditional_analysis_v1/experiment2_scientific_conditions.csv')
    reps=rows('reports/rp1_overall_comparison_v1/representative_configurations.csv')
    lookup={(r['dataset'],r['method']):r for r in primary}

    # Link attacks to the exact source watermark and task records. Do not use the
    # latest dataset-wide task row: it can refer to a different input/model.
    base=[]
    for b in baselines:
        raw=js(b['source_record']);source=js(raw['source_record'])
        assert hashlib.sha256((ROOT/raw['source_record']).read_bytes()).hexdigest()==raw['source_sha256']
        params=raw.get('method_parameters') or source.get('method_parameters') or source.get('parameters')
        assert params is not None
        assert str(source['information_bits'])==b['information_bits']
        base.append(dict(method=b['method'],repeat=b['credential'],parameters=params,
            recovered_parameters=not bool(b['parameters']),information_bits=int(b['information_bits']),coded_bits=b['coded_bits'],
            side_bytes=int(b['side_bytes']),reference_access=raw['capability'].get('original_access'),
            receiver_requirements=raw['capability'].get('row_identity','see source implementation'),
            ber=raw['positive'].get('message_ber'),native_score=raw['positive']['score'],
            native_accepted=raw['validation']['positive_accepted'],
            field_and_budget=source.get('field_constraints_pass') is True and source.get('budget_pass') is True,
            task_before=raw['task_control']['macro_f1'],task_after=raw['task_marked']['macro_f1'],
            f1_loss_pp=100*(raw['task_control']['macro_f1']-raw['task_marked']['macro_f1']),
            input_rows=raw['support_rows'],scored_rows=raw['scored_rows'],
            baseline_record=b['source_record'],watermark_record=raw['source_record'],control_record=raw['control_record'],
            cost_scope='formal scale timing is a separate input; not measured here'))
    dump('owner_attack_baselines.csv',base)
    bs=defaultdict(list)
    for b in base:bs[b['method']].append(b)
    owner=[]
    costlabels={g:f'C{i+1:02d}' for i,g in enumerate(sorted({r['comparable_cost_group'] for r in costs if r['rows']=='65536'}))}
    for a in audit:
        m=a['method'];p=[r for r in primary if r['method']==m];z=[r for r in zeros if r['method']==m]
        c=next((r for r in costs if r['method']==m and r['rows']=='65536' and r['status']=='complete'),None)
        bb=bs[m]
        owner.append(dict(method=m,kind='zero' if z else 'modifying',evaluated_datasets=len(p) if p else sum(r['status']!='encoding_degeneracy' for r in z),
            function_met_datasets=[r['dataset'] for r in p if ok(r)],receiver_requirements=a['receiver_requirements'],
            implementation_limits=a['implementation_limits'],attack_baseline_parameters=[b['parameters'] for b in bb],
            attack_baseline_ber=[b['ber'] for b in bb],attack_baseline_function_met=all(b['native_accepted'] and b['field_and_budget'] and (b['information_bits']==0 or b['ber']==0) for b in bb) if bb else '',
            attack_input='Forest 512 rows, 10 numeric fields' if bb else 'not measured in this attack panel',
            same_attack_artifact_f1_before=[b['task_before'] for b in bb],same_attack_artifact_f1_after=[b['task_after'] for b in bb],
            same_attack_artifact_f1_loss_pp=[b['f1_loss_pp'] for b in bb],
            cost_reference_rows=65536 if c else '',cost_embed_ms=c['embed_or_register_ms'] if c else '',cost_detect_ms=c['detect_or_verify_ms'] if c else '',
            cost_reference_group=c['comparable_cost_group'] if c else '',cost_parameters=json.loads(c['parameters']) if c and c['parameters'] else {},
            cost_display_group=costlabels[c['comparable_cost_group']] if c else '',
            cost_record=c['source_record'] if c else '',
            same_parameters_as_cost=all(b['parameters']==json.loads(c['parameters']) for b in bb) if bb and c and c['parameters'] else '',
            timing_is_same_attack_input=False,zero_results=z))
    dump('owner_methods.csv',owner)
    dump('owner_cost_reference.csv',costs)
    for r in curves:
        bb=bs[r['method']]
        r['parameters']=[b['parameters'] for b in bb]
        r['baseline_records']=[b['baseline_record'] for b in bb]
        r['complete_message_before_attack']=all(b['ber']==0 for b in bb) if r['ber_mean'] else ''
        r['comparison_scope']='current Forest input; native redundancy and credential subsets differ; total BER, not added BER'
    dump('owner_attack_curves.csv',curves)

    # Keep all 639 results. Rank only within their registered comparison groups,
    # and distinguish maintaining the original score from improving performance.
    groups=defaultdict(list)
    for r in primary:groups[r['condition_group']].append(r)
    group_ids={g:f'U{i+1:03d}' for i,g in enumerate(sorted(groups))}
    users=[]; summaries=[]
    for g,rr in sorted(groups.items()):
        valid=[r for r in rr if ok(r)]
        absmean=lambda r:st.mean(abs(float(x)) for x in json.loads(r['loss_values']))
        for r in rr:
            a=absmean(r);signed=st.mean(json.loads(r['loss_values']))
            u=dict(r);u.update(display_group=group_ids[g],candidate=ok(r),task_before_mean=st.mean(json.loads(r['represented_task'])),
                task_after_mean=st.mean(json.loads(r['watermarked_task'])),task_change_mean=signed,absolute_task_change_mean=a,
                preservation_position=1+sum(absmean(x)<a for x in valid) if ok(r) and len(valid)>1 else '',
                performance_position=1+sum(st.mean(json.loads(x['loss_values']))<signed for x in valid) if ok(r) and len(valid)>1 and (r['task_metric']=='macro_f1' or r['task_metric'].startswith('rmse')) else '',
                comparison_size=len(valid),position_note='numeric order within same group; not significance or usability classification; improvements also count as departure for preservation')
            users.append(u)
        best=[r for r in valid if absmean(r)==min(map(absmean,valid))] if valid else []
        summaries.append(dict(display_group=group_ids[g],dataset=rr[0]['dataset'],dataset_name=rr[0]['dataset_name'],
            condition_group=g,observed=len(rr),eligible=len(valid),metric=rr[0]['task_metric'],information_bits=rr[0]['information_bits'],
            reference_access=rr[0]['reference_access'],lowest_change_methods=[r['method'] for r in best],
            eligibility_rule='native positive acceptance + field/budget + complete provided message when applicable',
            scope='only this input/model/parameters; singleton has no demonstrated superiority'))
    dump('user_results.csv',users);dump('user_groups.csv',summaries)
    dump('user_scientific_outputs.csv',science)
    assert len(users)==639 and len(owner)==40
    render(locals())
    read('scripts/rp1/selection_tables_v3.py')
    (OUT/'source_manifest.json').write_text(json.dumps(MANIFEST,ensure_ascii=False,indent=2)+'\n')
    summary=dict(owner_methods=40,user_results=639,datasets=22,groups=len(groups),
                 owner_baselines=len(base),recovered_parameter_records=sum(b['recovered_parameters'] for b in base),
                 attack_points=len(curves),cost_configurations=len(costs),new_experiments=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False))


def render(v):
    users=v['users'];groups=v['groups'];ids=v['group_ids'];base=v['base'];owner=v['owner'];bs=v['bs'];curves=v['curves']
    # Readable annex: every dataset and every actually tested method, including failures.
    detail='''# 数据使用者：全部22个数据集的比较结果

[返回两张选择表](../../docs/RP1_Watermark_Selection_Tables.md)。每个小表控制输入、模型、评分位置、信息位数和参考数据访问类别；原生编码冗余、消息位模式和辅助信息仍可能不同。

先看候选状态，再看水印前后结果。仅满足原生核验、字段／预算要求且指定消息完整恢复的方法进入数值排序。失败结果保留。只有一个候选时不写排名。并列使用相同名次；原始小数排序不等于实际用途差异。

“保持次序”按每份重复结果相对无水印对照的变化绝对值取均值，越小越前；“性能次序”按F1越高或RMSE越低排列。均值及范围来自已保存凭据，不是独立输入或置信区间。科学变化指标对照为0，表示与自身差异为0；不表示科学计算本身的值为0。

'''
    for ds in sorted({r['dataset'] for r in users}):
        rr=[r for r in users if r['dataset']==ds]
        detail+=f'<a id="{ds}"></a>\n\n'+f"## {ds} {rr[0]['dataset_name']}\n\n"
        for g in sorted({r['condition_group'] for r in rr}):
            gg=sorted([r for r in rr if r['condition_group']==g],key=lambda r:(not r['candidate'],float(r['absolute_task_change_mean']),r['method']))
            detail+=f'<a id="{ids[g]}"></a>\n\n'+f"### {ids[g]}：{gg[0]['task_metric']}，信息位{gg[0]['information_bits']}\n\n"
            detail+=f"接收条件：{gg[0]['reference_access']}。变化单位：{gg[0]['loss_unit']}。\n\n"
            detail+=tbl(['方法','主要参数','无水印结果','水印后结果','平均有符号变化','BER范围%','候选','保持／性能次序'],[
                [short(r['method']),compact(r['parameters']),span(json.loads(r['represented_task'])),span(json.loads(r['watermarked_task'])),fmt(r['task_change_mean']),span([r['ber_min'],r['ber_max']],100) if r['ber_min'] else '原生核验',
                 ('是；有历史检查异常' if r['historical_correctness_concern']=='True' else '是') if r['candidate'] else '否：查看核验／约束／BER',str(r['preservation_position'] or '—')+'／'+str(r['performance_position'] or '—')] for r in gg])
            detail+=tbl(['方法','编码位','辅助文件B','实际修改比例','评分样本数','原记录'],[
                [short(r['method']),r['coded_bits'],r['auxiliary_bytes'],r['modified_fraction'],r['full_scored_samples'],
                 ' '.join(f'[重复{i}](../../{p})' for i,p in enumerate(json.loads(r['source_records'])))] for r in gg])
    (OUT/'user_all_datasets.md').write_text(detail)
    od='''# 数据所有者：全部方法、正式攻击与成本参考

[返回两张选择表](../../docs/RP1_Watermark_Selection_Tables.md)。覆盖数量表示当前数据集数量，不是新数据上的成功概率。恢复、成本与任务分别说明来源。

## 全部40项方法的覆盖

'''
    od+=tbl(['成本组','方式／独立信息位／参考访问'],[[label,'／'.join([next(r['kind'] for r in v['costs'] if r['comparable_cost_group']==g),next(r['information_bits'] for r in v['costs'] if r['comparable_cost_group']==g),next(r['reference_access'] for r in v['costs'] if r['comparable_cost_group']==g)])] for g,label in v['costlabels'].items()])
    od+=tbl(['方法','已测数据集','满足当前功能要求的数据集','接收条件','成本组','65,536行嵌入／核验参考ms'],[
        [r['method'],r['evaluated_datasets'],len(r['function_met_datasets']) if r['kind']=='modifying' else '见零水印表',r['receiver_requirements'],r['cost_display_group'] or '未测',fmt(r['cost_embed_ms'])+'／'+fmt(r['cost_detect_ms'])] for r in owner])
    od+='成本参考来自另一个规模实验，不能直接与512行攻击成品合成联合结论；完整分组、参数和处理上限见[231项成本记录](owner_cost_reference.csv)。不同功能和原始参考访问组的时间分别解释。\n\n## Forest正式攻击：同一成品的恢复与任务结果\n\n'
    data=[]
    for m in sorted(bs):
        bb=bs[m];cur=[r for r in curves if r['method']==m]
        vals=[]
        for op in ['delete','update','zero']:
            r=next((r for r in cur if r['attack']==op and r['level']=='50'),None)
            vals.append(fmt(100*float(r['ber_mean'])) if r and r['ber_mean'] else '原生分数' if r else '不支持')
        data.append([short(m),compact([b['parameters'] for b in bb]),span([b['ber'] for b in bb],100),span([b['f1_loss_pp'] for b in bb])]+vals)
    od+=tbl(['方法','参数','未攻击BER范围%','未攻击F1下降范围（百分点）','删除50% BER%','更新50% BER%','置零50% BER%'],data)
    od+='''攻击前F1对照和水印结果来自同一份成品；它们不是第一步主表中另一输入的F1。攻击后BER是总误码，包括攻击前已有错误。不同方法原生冗余、辅助信息和入选重复数量不同。所有操作及强度见[300个曲线点](owner_attack_curves.csv)。

部分旧表参数为空，本轮通过攻击前记录指向的原嵌入记录还原，并核对文件哈希；参数与任务来源见[34份攻击前记录](owner_attack_baselines.csv)。不读取或输出原记录中的密钥和消息内容。

## 不允许修改数据：六项零水印按目标分开

'''
    zr=[]
    for m in sorted({z['method'] for z in v['zeros']}):
        zz=[z for z in v['zeros'] if z['method']==m]
        zr.append([m,'完整性核验' if zz[0]['purpose']=='integrity' else '来源核验',
                   sum(z['same_accepted_all']=='True' and z['status']!='encoding_degeneracy' for z in zz),
                   sum(z['status']=='encoding_degeneracy' for z in zz),
                   span([b for z in zz for b in json.loads(z['certificate_bytes'])]),'; '.join(sorted({z['limits'] for z in zz}))])
    od+=tbl(['方法','目标','原值核验满足数据集','编码退化数据集','证书B范围','限制'],zr)
    od+='零水印保持原数据，但需保存证书／辅助信息；原值核验通过不等于可以检测任意内容变化或证明来源唯一。本项目不开展零水印鲁棒性排名。\n'
    (OUT/'owner_all_methods.md').write_text(od)

    # Small main tables: actionable examples, with complete coverage in annexes.
    oscen=[
        ['Forest，64位消息，比较删除50%记录后的误码','先比较Gort（γ=1，LSB/MSB范围3）与ATBaM（γ=1，ε=3）','BER：Gort 0.57%，ATBaM 4.06%；两者攻击前BER均为0','本次Gort误码更低，但未保证攻击后完整恢复；ATBaM未攻击F1保持','同成品成本未测；大表时间另列'],
        ['Forest，更新50%记录','Gort；同时保留ATBaM、QIM强度10作对照','BER：Gort 3.44%，QIM 6.42%，ATBaM 14.30%','本次Gort误码更低；QIM攻击前平均BER已有0.52%，未满足完整消息要求','同成品成本未测；不能用名次代替恢复要求'],
        ['Forest，更新90%记录','暂不按完整恢复要求推荐','最低平均BER仍约36.41%（QIM），Gort约37.41%','这些配置都存在大量消息错误；第一名也不等于可完整恢复','只覆盖当前输入和参数'],
        ['Forest，置零50%记录','优先检查Gort的当前配置','BER：Gort 0.57%，QIM 7.24%；Gort攻击前BER为0','本次Gort恢复误差更小；仍有攻击后错误','是否允许消息错误需按实际需求判断'],
        ['65,536行、10个数值字段，关注嵌入／检测时间','ATBaM与Gort，同为64位消息、不访问原始数组','ATBaM约308／308 ms；Gort约4,915／4,051 ms','本次ATBaM两个阶段更快；恢复表现另看512行攻击实验','参数已匹配，但输入规模不同，不声明联合最优'],
        ['Hydraulic分类，要求已测F1保持且消息完整','代表输入中QIM强度2；与强度10对照','A输入：F1 1→1，BER=0；强度10为1→0.905；B两者均保持','先将强度2列为该用途的候选，再检查预期的数据处理操作','这批成品的正式攻击与规模成本未测'],
        ['原始数值不允许改变','完整性核验：Camara、KhanHusain、DCT2018；来源核验：Zhao2024','输入保持；证书大小与核验目标见完整表','先按核验目标选择，再看证书和已知限制','BC2009有8项编码退化；CuiXu有部分原值核验失败；不按鲁棒性混排']]
    dump('owner_selection_table.csv',[dict(zip(['need','candidates_and_parameters','evidence','selection_reason','missing_or_limit'],r)) for r in oscen])
    main='''# RP1：两张水印方法选择表

日期：2026-11-02。**先找你的数据和用途，再比较方法及参数。** 本表给出已测设置中的候选与代价；没有设置“科学可用”阈值，也没有计算全部方法的总排名。

BER是消息错误位比例，越低越好。本文简称Gort、ATBaM等均指项目中的适配实现，完整名称与参数见附表。正文展示能够直接解释的使用需求；附表覆盖全部40项方法与22个数据集，失败结果也保留。

## 表一：数据所有者——能否保护数据，成本和代价是什么？

'''
    main+=tbl(['你的需求','候选方法与参数','实际结果','如何选择','缺失证据或限制'],oscen)
    main+='''**同一份Forest成品的任务代价：** ATBaM未攻击F1均保持不变；Gort的F1下降范围为−0.144至0.313个百分点，负数表示得分改善。它们的删除攻击结果不同，因此恢复表现和任务保持确有取舍。这里的F1没有借用其他输入的主表结果。

正式攻击使用固定512行Forest输入；各方法入选重复、编码冗余和辅助信息不同。50%只是便于横向读表的一档，不能代替全部曲线。完整比较见[全部方法、各档攻击与成本](../reports/rp1_selection_tables_v3/owner_all_methods.md)。

## 表二：数据使用者——哪些方法更接近无水印任务结果？

以下每行只比较同一输入、模型和评分位置。候选必须满足原生核验、字段／预算要求，且指定消息BER均为0；失败方法仍在完整表中。**通常按结果保持程度列候选；Bike Sharing另外列出追求较低预测RMSE的选择，说明两个目标可能选出不同方法。** 分数保持不意味着每个预测标签相同，也不代替科学输出评价。已有其他检查异常在附表标出，不因任务分数保持而消失。

'''
    examples=[('D01','QIM','preservation'),('D03','QIM','preservation'),('D03','QIM','performance'),('D04','QIM','preservation'),('D07','QIM','preservation'),('D14','QIM','preservation'),('D15','QIM','preservation'),('D20','QIM','preservation'),('D21','QIM','preservation'),('D25','QIM','preservation')]
    usermain=[]
    units={'macro_f1':'F1百分点','rmse':'相对RMSE变化%','mhw_membership_change_fraction':'事件成员变化比例','slope_change_rmse_degrees':'坡度变化RMSE（度）'}
    cautions={'D01':'4项并列；不能仅凭F1进一步排序','D03':'变化很小；若只追求更低预测RMSE，排序可能不同','D04':'保持事件成员，不代表DHW与事件类别也不变','D07':'这里只评价固定模型重建；不是完整物理方程验证','D14':'F1保持不代替频谱和主频保持','D15':'8项并列；默认QIM在本批数据有3.50—5.87个百分点下降','D20':'F1保持不代替波形和峰序列保持','D21':'F1保持不代替表达排序或重新聚类保持','D25':'当前区域；另一批区域中NSHGW曾因有效分组不足而失败'}
    for ds,anchor,goal in examples:
        g=next(r['condition_group'] for r in users if r['dataset']==ds and r['method']==anchor)
        rr=[r for r in users if r['condition_group']==g and r['candidate']]
        criterion='absolute_task_change_mean' if goal=='preservation' else 'task_change_mean'
        best=[r for r in rr if r[criterion]==min(x[criterion] for x in rr)]
        assert best
        before=[x for r in best for x in json.loads(r['represented_task'])]
        after=[x for r in best for x in json.loads(r['watermarked_task'])]
        losses=[x for r in best for x in json.loads(r['loss_values'])]
        methods='、'.join(short(r['method']) for r in best)
        params='；'.join(short(r['method'])+': '+compact(r['parameters']) for r in best)
        if len(best)>1:
            # Do not merge different scores into a method range: these selected
            # ties must actually share identical before/after values.
            assert len(set(before))==len(set(after))==1
        record=dict(dataset=ds,name=best[0]['dataset_name'],goal=goal,group=ids[g],methods=[r['method'] for r in best],parameters=[json.loads(r['parameters']) for r in best],metric=best[0]['task_metric'],before=before,after=after,changes=losses,ber=0,reason=cautions[ds],source_records=[p for r in best for p in json.loads(r['source_records'])])
        usermain.append(record)
        paramlink=f'[参数与同组方法](../reports/rp1_selection_tables_v3/user_all_datasets.md#{ids[g]})'
        paramtext=compact(best[0]['parameters'])+'；'+paramlink if len(best)==1 else paramlink
        note=cautions[ds] if goal=='preservation' else '本次预测RMSE数值更低，差异很小；不作为未来预测收益保证'
        if any(r['historical_correctness_concern']=='True' for r in best):note+='；部分候选有历史检查异常，见附表'
        scoretext='原数据计算结果作对照；变化见右' if ds in ['D04','D25'] else span(before)+' → '+span(after)
        record['table_row']=[ds+' '+best[0]['dataset_name']+('：降低预测误差' if goal=='performance' else '：保持结果'),methods,paramtext,scoretext,span(losses)+' '+units.get(best[0]['task_metric'],best[0]['loss_unit']),note]
    main+=tbl(['数据集／目标','本组候选','参数','无水印 → 水印后结果','变化范围','选择依据与限制'],[r['table_row'] for r in usermain])
    for r in usermain:r.pop('table_row')
    dump('user_selection_table.csv',usermain)
    main+='''上表全部候选的指定消息BER均为0。OISST、DEM报告与原科学结果的差异，其余任务显示实际任务得分。HGW在Bike Sharing、PDEBench中的最小数值变化都很小，表中第一位只是观测数值次序，不能据此认定具有实际用途优势。

正文列出典型用途示例；**全部22个数据集、所有已测方法和参数都在[完整用途比较表](../reports/rp1_selection_tables_v3/user_all_datasets.md)**，其中分别列出“保持次序”和“性能次序”。只有一个符合要求的方法时不宣布它优于其他方法；缺测和失败不填成任务变化为0。

科学信号、统计量和补充模型仍有各自的评价范围。[科学输出明细](../reports/rp1_selection_tables_v3/user_scientific_outputs.csv)保留是否能关联主任务记录；无法确认共同评分范围的旧汇总，不据此作联合推荐。Shuttle原固定模型较弱，补充模型结果应单独使用；这里不把旧模型分数保持当作有用模型的保证。

## 使用这两张表的顺序

1. 选数据与任务，并确定是否需要完整恢复指定消息；无独立消息接口的方法按自身核验规则比较。
2. 在同一输入和评分范围内比较数值；并列就保留多个候选，不按小数末位强行推荐。
3. 核对参数、ID／顺序要求、辅助信息与实际数据处理操作。不同批次结果分开看；缺项不作“全面最佳”判断。

本轮只整理、还原和核对已有记录，没有新增嵌入、检测、训练或攻击。[数据文件及复核说明](../reports/rp1_selection_tables_v3/README.md)。
'''
    DOC.write_text(main)
    (OUT/'README.md').write_text('''# 两张方法选择表的数据

[直接阅读选择表](../../docs/RP1_Watermark_Selection_Tables.md)。[所有者完整比较](owner_all_methods.md)；[使用者全部22数据集](user_all_datasets.md)。

- owner_selection_table.csv / user_selection_table.csv：正文两表，后者保留精确参数与记录。
- owner_methods.csv：全部40方法；成本字段是独立规模参考，不是攻击成品计时。
- owner_attack_baselines.csv：由34份攻击前记录追溯同成品任务与参数；不保存密钥或消息内容。
- owner_attack_curves.csv：300个原始汇总点；不平滑、不插值。
- user_results.csv：639项，失败也保留；只在原共同条件组排序。user_groups.csv保留全部组。
- user_scientific_outputs.csv：来源关联与评分范围；不自动借用主任务核验状态。

复算：`.venv/bin/python scripts/rp1/selection_tables_v3.py`。复核：`.venv/bin/python scripts/rp1/verify_selection_tables_v3.py`。不执行新实验。
''')


if __name__=='__main__':build()
