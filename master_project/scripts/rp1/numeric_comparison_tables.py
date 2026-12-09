"""Present existing RP1 results as numeric tables. No experiment execution."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import statistics as st

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_numeric_comparison_v1'
DOC = ROOT / 'docs/RP1_Watermark_Selection_Tables.md'
SOURCES = {}
BASE = 'reports/rp1_selection_tables_v3/'
COND = 'reports/rp1_conditional_analysis_v1/'


def read(name):
    p = ROOT / name
    SOURCES[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fmt(v, scale=1, digits=4):
    if v is None or v == '':
        return '—'
    n = float(v) * scale
    if not math.isfinite(n):
        return str(n)
    if n == 0:
        return '0'
    return f'{n:.{digits}g}'


def span(a, b, scale=1):
    x, y = fmt(a, scale), fmt(b, scale)
    return x if a == b else ('约' + x if x == y else x + '～' + y)


def list_span(values, scale=1):
    return span(min(values), max(values), scale) if values else '缺记录'


def table(headers, rows):
    def esc(x):
        return str(x).replace('|', '／').replace('\n', ' ')
    return '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---'] * len(headers)) + '|\n' + ''.join(
        '| ' + ' | '.join(map(esc, row)) + ' |\n' for row in rows) + '\n'


def short(m):
    return m.replace('-numeric-adapted', '').replace('-cluster-adapted', '').replace('-BCH-core-adapted', '-BCH').replace('-adapted', '')


def yes(v):
    return v == 'True'


def write(name, text):
    (OUT / name).write_text(text, encoding='utf-8')


def build():
    OUT.mkdir(exist_ok=True)
    previous = OUT / 'previous_selection_tables.md'
    if not previous.exists():
        previous.write_text(DOC.read_text().replace('../reports/', '../../reports/'), encoding='utf-8')
    allrows = read(COND + 'experiment1_all_conditions.csv')
    users = read(BASE + 'user_results.csv')
    groups = read(BASE + 'user_groups.csv')
    owners = read(BASE + 'owner_methods.csv')
    costs = read(BASE + 'owner_cost_reference.csv')
    attacks = read(BASE + 'owner_attack_curves.csv')
    baselines = read(BASE + 'owner_attack_baselines.csv')
    zero = read(COND + 'experiment1_zero_conditions.csv')
    science = read(BASE + 'user_scientific_outputs.csv')
    params = read(COND + 'experiment3_parameter_pairs.csv')
    methods = [r['method'] for r in owners if r['kind'] == 'modifying']
    datasets = sorted({r['dataset'] for r in allrows})
    names = {r['dataset']: r['dataset_name'] for r in allrows}
    lookup = {(r['dataset'], r['method']): r for r in allrows}
    primary = {(r['dataset'], r['method']): r for r in users}
    owner = {r['method']: r for r in owners}
    bygroup = defaultdict(list)
    for r in users:
        bygroup[r['display_group']].append(r)
    groups_by_id = {r['display_group']: r for r in groups}

    def compat(d, m):
        r = lookup[d, m]
        if (d, m) not in primary:
            return '未评价'
        suffix = ''
        if not yes(r['native_accept_all']):
            suffix += '†'
        if not yes(r['constraints_all']):
            suffix += '‡'
        if r['ber_mean']:
            return fmt(r['ber_mean'], 100) + suffix
        return '核验' + ('通过' if yes(r['native_accept_all']) else '未通过') + suffix

    compat_note = ('数值为未攻击消息BER（%，越低越好），对已有凭据取平均。'
                   '†：至少一份凭据未通过方法自身核验；‡：至少一份未满足字段或预算约束。'
                   '没有独立消息BER的实现显示自身核验状态，不把它的分数与BER混排。'
                   '“未评价”不等于检测失败，具体输入限制见后表。BER显示0时仍须检查†／‡。'
                   '不同数据集和方法的参数、消息量可能不同；本矩阵展示覆盖与结果，不计算总排名。\n\n')
    comp = '# 实验一：全部方法与22个数据集\n\n' + compat_note
    for start in range(0, len(datasets), 6):
        ds = datasets[start:start+6]
        comp += '## ' + '、'.join(ds) + '\n\n'
        comp += '；'.join(d + ' ' + names[d] for d in ds) + '。\n\n'
        comp += table(['方法／BER %'] + ds, [[short(m)] + [compat(d,m) for d in ds] for m in methods])
    comp += '## 未评价的输入限制\n\n'
    comp += table(['数据集', '方法', '已有登记中的原因'], [
        [r['dataset']+' '+r['dataset_name'], short(r['method']), r['availability_reason'] or r['coverage_reason']]
        for r in allrows if r['group'] != 'zero_watermark' and (r['dataset'],r['method']) not in primary])
    comp += '## 六项零水印\n\n原始数据未被修改不代表任何数据修改都能被识别；这里只展示原值核验和证书大小。\n\n'
    zsummary = []
    for m in sorted({r['method'] for r in zero}):
        zz = [r for r in zero if r['method'] == m]
        sizes = [float(v) for r in zz for v in json.loads(r['certificate_bytes']) if v is not None]
        zsummary.append([short(m), '完整性核验' if zz[0]['purpose']=='integrity' else '来源核验',
                         len(zz), sum(yes(r['same_accepted_all']) for r in zz),
                         span(min(sizes),max(sizes),1/1024),zz[0]['limits']])
    ztable = table(['方法','核验目标','已登记数据集数','原值核验均通过的数据集数','证书大小 KiB','限制'],zsummary)
    comp += ztable
    for d in datasets:
        comp += f'### {d} {names[d]}\n\n'
        comp += table(['方法','数值未修改','原值核验均通过','证书 KiB'],[
            [short(r['method']),'是' if yes(r['input_unchanged']) else '否／缺记录',
             '是' if yes(r['same_accepted_all']) else '否',
             list_span(json.loads(r['certificate_bytes']),1/1024)]
            for r in zero if r['dataset']==d])
    write('experiment1_compatibility.md',comp)

    cost_lookup = {(r['method'],int(r['rows'])):r for r in costs}
    cost_groups = defaultdict(list)
    for r in owners:
        if r['cost_display_group']:
            cost_groups[r['cost_display_group']].append(r['method'])
    cost_intro = ('# 实验一：计算成本\n\n各表只在同组、同输入规模内比较。时间单位为毫秒；'
                  '“嵌入／检测”不含单列的初始化时间，零水印对应“生成／核验”。'
                  '231条规模记录中230条有完整计时；Shehab在1,024行记录为规模不兼容，以“—”显示，不能当作零耗时。'
                  '当前是已保存的一次计时，不能将很小的时间差解释为稳定性能差异。'
                  '输入规模相同不代表实际处理数量相同，HGW的核心处理上限为16,384个数值。\n\n')
    cost_doc = cost_intro
    for cid, mm in sorted(cost_groups.items()):
        rr = cost_lookup[mm[0],65536]
        cost_doc += f"## {cid}：{rr['kind']}；独立信息位 {rr['information_bits']}；{rr['reference_access']}\n\n"
        cost_doc += '数据集：'+names[rr['dataset']]+'。\n\n'
        cost_doc += table(['方法']+[f'{n:,}行：嵌入／检测' for n in [1024,2048,4096,8192,16384,32768,65536]],[
            [short(m)]+[fmt(cost_lookup[m,n]['embed_or_register_ms'])+'／'+fmt(cost_lookup[m,n]['detect_or_verify_ms'])
                       for n in [1024,2048,4096,8192,16384,32768,65536]] for m in mm])
        cost_doc += '<details><summary>参数、修改比例与实际处理数量</summary>\n\n'
        cost_doc += table(['方法','65,536行修改比例 %','参数','处理数量'],[
            [short(m),fmt(cost_lookup[m,65536]['modified_fraction'],100),cost_lookup[m,65536]['parameters'],
             cost_lookup[m,65536]['processing_counts']] for m in mm])+'\n</details>\n\n'
    write('experiment1_cost.md', cost_doc)

    def task_table(gid, detail=False):
        rr = bygroup[gid]
        metric = rr[0]['task_metric']
        sci = metric in ['mhw_membership_change_fraction','slope_change_rmse_degrees','dhw_change_rmse_C_weeks']
        if sci:
            label = {'mhw_membership_change_fraction':'事件成员改变比例 % ↓',
                     'slope_change_rmse_degrees':'坡度变化RMSE（度）↓',
                     'dhw_change_rmse_C_weeks':'DHW变化RMSE（℃·周）↓'}[metric]
            scale = 100 if metric == 'mhw_membership_change_fraction' else 1
            headers=['方法','消息BER % ↓',label,'已有结果范围','核验与约束']
            out=[[short(r['method']),fmt(r['ber_mean'],100),fmt(r['loss_mean'],scale),
                  span(r['loss_min'],r['loss_max'],scale), state(r)] for r in rr]
        else:
            label = 'F1下降（百分点）' if metric == 'macro_f1' else '误差相对增加 %'
            headers=['方法','消息BER % ↓','无水印得分','水印后得分',label,'核验与约束']
            out=[[short(r['method']),fmt(r['ber_mean'],100),fmt(r['task_before_mean'],digits=6),
                  fmt(r['task_after_mean'],digits=6),fmt(r['loss_mean']),state(r)] for r in rr]
        text=table(headers,out)
        if detail:
            text += '任务变化范围是已有凭据的最小值至最大值，不是置信区间；负变化表示任务得分改善。\n\n'
            text += '<details><summary>变化范围、编码、修改比例和参数</summary>\n\n'
            text += table(['方法','变化范围（原登记单位）','编码位数','修改比例','辅助信息 B','参数'],[
                [short(r['method']),span(r['loss_min'],r['loss_max'])+' '+r['loss_unit'],
                 r['coded_bits'],r['modified_fraction'],r['auxiliary_bytes'],r['parameters']] for r in rr])
            text += '\n</details>\n\n'
        return text

    def state(r):
        if not yes(r['native_accept_all']) and not yes(r['constraints_all']): return '核验／约束未通过'
        if not yes(r['native_accept_all']): return '核验未通过'
        if not yes(r['constraints_all']): return '约束未通过'
        return '均通过'

    task_doc = '# 实验二：全部22个数据集的主任务数值比较\n\n'
    task_doc += ('包含639个已评价组合，不删除消息有误码或核验失败的方法。'
                 '同一小表对应已核对的输入、数据表示、信息位数、预算、模型和评分位置；'
                 '编码冗余、辅助信息和实际修改比例仍可不同，参数放在展开项内。'
                 '无水印得分使用与水印输入相同数值表示的对照，不将数值表示转换产生的变化算成水印影响。'
                 '不同小表不直接合成排名。科学输出表报告与原始计算结果的差异，不能把差异基准0当作原始科学量。\n\n')
    task_doc += table(['数据集','已评价方法数','比较表'],[
        [names[d],sum(r['dataset']==d for r in users),f'[{d}](#{d})'] for d in datasets])
    for d in datasets:
        task_doc += f'<a id="{d}"></a>\n\n## {d} {names[d]}\n\n'
        for g in groups:
            if g['dataset']!=d: continue
            gid=g['display_group']
            task_doc += f'<a id="{gid}"></a>\n\n### {gid}：{g["metric"]}\n\n'
            task_doc += f"信息位数：{g['information_bits']}；参考数据要求：{g['reference_access']}。\n\n"
            task_doc += task_table(gid,True)
    write('experiment2_tasks.md',task_doc)
    science_doc = '# 实验二：科学计算与信号指标的全部已整理数值\n\n'
    science_doc += ('包含584条“方法—指标—评分范围”汇总，不是584个独立实验。'
                    '这里保留原统计量和单位；不同评分范围分别列出，不混合排名。'
                    '“已关联主任务”只表示找到同一原始记录，不保证不同方法在同一位置评分。\n\n')
    sg=defaultdict(list)
    for r in science:
        sg[(r['dataset'],r['metric'],r['scope'],r['comparison'],r['unit'],r['statistic'])].append(r)
    for key, rr in sorted(sg.items()):
        d,metric,scope,comparison,unit,stat=key
        science_doc += f'## {d} {names[d]}：{metric}\n\n评分范围：{scope}。对照：{comparison}。统计量：{stat}；单位：{unit or "由指标名／原任务定义给出"}。\n\n'
        science_doc += table(['方法','最小值','最大值','已关联主任务'],[
            [short(r['method']),fmt(r['min_value'],digits=6),fmt(r['max_value'],digits=6),
             '是' if yes(r['joined_to_primary']) else '否'] for r in rr])
    write('experiment2_scientific.md',science_doc)

    attacks_by = {(r['method'],r['attack'],int(r['level'])):r for r in attacks}
    baseline_by = defaultdict(list)
    for r in baselines: baseline_by[r['method']].append(r)
    attack_names = {'delete':'删除','update':'更新','replace':'记录替换','zero':'置零','multifaceted':'组合攻击'}
    bm = sorted(m for m,rr in baseline_by.items() if rr[0]['ber'] != '')
    def attack_table(level):
        rr=[]
        for m in bm:
            base=st.mean(float(r['ber']) for r in baseline_by[m])
            vals=[fmt(attacks_by.get((m,a,level),{}).get('ber_mean'),100) for a in ['delete','update','replace','zero']]
            rr.append([short(m),fmt(base,100)]+vals)
        return table(['方法','未攻击BER %']+[f'{attack_names[a]}{level}% BER % ↓' for a in ['delete','update','replace','zero']],rr)
    attack_note = ('Forest CoverType，512行、10个数值字段；每档使用30个共享攻击随机种子。'
                   '报告总BER，包含攻击前已有误码。各方法编码冗余、辅助信息和入选凭据数量不同，'
                   '这是当前配置的比较，不是控制所有实现差异后的机制优劣。'
                   '“—”表示该项没有已保存的可比较BER，不表示0，也不能一概解释为算法不支持。\n\n')
    attack_doc = '# 实验三：鲁棒性与参数权衡\n\n'+attack_note
    for level in [10,30,50,70,90]:
        attack_doc += f'## 攻击强度 {level}%\n\n'+attack_table(level)
    attack_doc += '## 全部操作、强度与结果分布\n\n10%—90%分位数是已有随机攻击结果的分布，不是置信区间。AK无独立消息BER，因此单列其原生分数，不跨方法排名。\n\n'
    for m in sorted(baseline_by):
        attack_doc+=f'### {short(m)}\n\n'
        attack_doc+=table(['操作','强度 %','平均BER %','BER分位区间 %','原生分数均值'],[
            [attack_names[r['attack']],r['level'],fmt(r['ber_mean'],100),span(r['ber_q10'],r['ber_q90'],100),fmt(r['native_score_mean'])]
            for r in attacks if r['method']==m])
    def parameter_table(rr):
        return table(['方法／输入','操作／强度','参数','BER % ↓','F1下降（百分点）'],[
            [short(r['method'])+'／'+r['stage'].replace('validation_',''),attack_names[r['attack']]+' '+r['level']+'%',
             ('strength=' if r['method']=='QIM' else 'gamma=')+r['parameter_'+v],fmt(r['ber_'+v],100),fmt(r['f1_loss_'+v])]
            for r in rr for v in ['a','b']])
    attack_doc += ('## 参数对照\n\n来自独立参数实验的输入A、B，不能与上面的512行主攻击表合并。'
                   'F1对照为执行相同攻击的无水印数据；负值表示水印数据的F1更高。'
                   'QIM参数为strength，ATBaM参数为gamma（嵌入间隔相关参数）；两者不是同一参数。\n\n')
    attack_doc += parameter_table(params)
    write('experiment3_robustness.md',attack_doc)

    # The main document is deliberately numeric-first; all-method coverage is in the linked tables.
    rel='../reports/rp1_numeric_comparison_v1/'
    main = '# RP1：三个核心实验的数值比较与方法选择\n\n'
    main += ('**阅读顺序：先比较数值，再看表下解释，最后看选择建议。** 本页展示代表性完整比较组，'
             '全部40项实现、22个数据集在下方链接中；没有因结果差而删除方法。方法简称均指项目中的适配实现。\n\n')
    main += table(['实验','看什么数值','完整结果'],[
        ['一：兼容性与成本','未攻击BER、核验状态、嵌入与检测时间',f'[40项方法 × 22个数据集]({rel}experiment1_compatibility.md)；[33项方法的7档规模计时]({rel}experiment1_cost.md)'],
        ['二：数据用途影响','原始得分、水印后得分、科学计算变化',f'[639个主任务组合]({rel}experiment2_tasks.md)；[科学与信号指标]({rel}experiment2_scientific.md)'],
        ['三：鲁棒性与参数权衡','各攻击强度的BER、参数变化后的BER与F1',f'[全部攻击与参数结果]({rel}experiment3_robustness.md)']])
    main += '## 一、兼容性与计算成本\n\n### 1.1 同一个方法，换数据后还能否恢复水印？\n\n'+compat_note
    ds=['D01','D04','D15','D24','D25']
    mm=['QIM','WATERMILL','HGW','NSHGW','Shehab','ATBaM-adapted','Gort2017-adapted','DEM-DCT','ECGMetadata','AK']
    main += table(['方法／BER %','信用卡','OISST','Hydraulic','Forest','DEM'],[[short(m)]+[compat(d,m) for d in ds] for m in mm])
    main += ('**怎么读：** 同一行比较数据依赖，同一列比较该数据上的恢复误差。'
             'ECGMetadata即使消息BER为0，仍可能未通过自身核验；DEM-DCT的未评价位置不能计为误码。'
             '这张表只能说明已测配置，不能据覆盖数量宣布全局最优。\n\n')
    main += '### 1.2 相同输入规模，哪些方法更快？\n\n'
    main += ('下表完整列出C06组：Forest、10个数值字段、64位指定消息、检测不访问原始数组。'
             '时间为毫秒，均越低越好；其他功能和辅助信息要求的组另表报告。\n\n')
    main += table(['方法','1,024行嵌入','65,536行嵌入','65,536行检测'],[
        [short(m),fmt(cost_lookup[m,1024]['embed_or_register_ms']),fmt(cost_lookup[m,65536]['embed_or_register_ms']),
         fmt(cost_lookup[m,65536]['detect_or_verify_ms'])] for m in cost_groups['C06']])
    main += ('**怎么读：** ATBaM的嵌入约从5.07 ms增至308 ms；Gort约从78.7 ms增至4,915 ms。'
             '但HGW在大输入上仍只对最多16,384个数值执行核心嵌入，不能把它的低耗时解释为全量处理更快。'
             '计时不包含单列的初始化；这是当前实现的一次计时，不是运行时间的置信区间。'
             'Shehab在1,024行记录为规模不兼容，表中“—”不是零耗时。\n\n')
    main += '### 1.3 原始数值不能修改时：零水印单独比较\n\n'+ztable
    main += '这里的数据集数表示覆盖，不是新数据上的成功概率；零水印不参加下文的鲁棒水印排名。\n\n'
    main += ('## 二、数据用途影响\n\n'
             '各指标的公式、对照和评分范围见[实验二指标定义表](RP1_Experiment2_Metric_Definitions.md)。'
             'F1下降衡量任务性能变化；事件成员比例和坡度变化RMSE衡量计算输出改变，不合成为一个总分。\n\n'
             '### 2.1 分类：水印前后F1变了多少？\n\n')
    main += ('Hydraulic，同一输入、模型、评分位置、64位消息与登记预算；完整列出该组10项方法。'
             'F1越高越好，“F1下降”越大表示退化越多。表中为已有凭据的平均值。'
             '本节无水印对照与水印输入使用相同数值表示。\n\n')
    main += task_table('U144')
    main += ('**怎么读：** QIM强度10的平均F1下降4.684个百分点，消息BER仍为0；'
             'HGW、NSHGW等8项的F1保持1。Shehab同时存在消息误码与任务下降。'
             '因此恢复水印和保持任务结果需要分别比较。QIM的下降范围为3.50—5.87个百分点；'
             '并列方法不能靠这一个F1分数继续排序。\n\n')
    main += '### 2.2 回归：预测误差改变了多少？\n\n'
    main += 'Bike Sharing，同一输入与模型，完整列出本组9项方法。得分为RMSE，越低越好；误差相对增加为负表示预测误差下降。\n\n'
    main += task_table('U016')
    main += ('**怎么读：** QIM的RMSE约从70.9174降到70.9100；GAHSW增至70.9344。'
             '数值有差异，但这组相对变化均很小，不能据此声称水印稳定提高或破坏预测性能。'
             '“预测误差更低”和“保持无水印结果”是不同目标，不应使用同一个排名。\n\n')
    main += '### 2.3 科学事件：OISST的事件成员改变了多少？\n\n'
    main += '同一输入与评分位置，完整列出本组10项方法。0表示这些位置的事件成员没有改变，不代表所有海温计算均不变。\n\n'
    main += task_table('U031')
    main += ('**怎么读：** 本组HGW的事件成员改变比例为0；QIM约1.645%。'
             '这些是具体科学计算输出的差异，不使用人为“可用阈值”，也不推出其他指标同步保持。\n\n')
    main += '### 2.4 地形计算：DEM的坡度误差有多大？\n\n'
    main += '同一DEM区域、共同3,844个评分位置，64位消息；完整列出本组18项方法。坡度变化RMSE越低越接近原始计算结果。\n\n'
    main += task_table('U255')
    main += ('**怎么读：** SDHSW坡度变化约0.0995度，但消息BER约48.96%；'
             'NSHGW约0.233度且BER为0。NSHGW是本组满足核验与约束且完整恢复消息的方法中，坡度变化最小的一个。'
             '这不保证它在其他DEM区域也能恢复水印。\n\n')
    main += (f'其余分类、回归、时间预测和固定重建结果见[22个数据集的逐任务表]({rel}experiment2_tasks.md)。'
             f'PTB-XL波形、HAR频谱等见[科学与信号指标表]({rel}experiment2_scientific.md)。'
             '统计量保持及重新训练、异常检测、聚类等原有补充实验仍保留在[研究层级表](RP1_Three_Core_Experiments_Hierarchy.md)；'
             '22份旧逐字段统计明细目前缺失，本次不据此生成新的统计量排名。\n\n')
    main += '## 三、鲁棒性与参数权衡\n\n### 3.1 相同攻击强度下，消息误码是多少？\n\n'+attack_note+attack_table(50)
    main += ('**怎么读：** 在本次50%删除、更新、替换和置零下，Gort的平均BER均低于ATBaM；'
             '但Gort并不是零误码。QIM更新后的误码较低，删除后的误码约50.54%，说明不能只按一种攻击给方法排名。'
             'AK的原生检测分数单独列在完整表中，未将其当作缺失检测能力。\n\n')
    main += '下面补上同一批Forest成品在攻击前的任务结果，便于同时看恢复表现与任务代价。这里的F1不是其他批次Forest输入的得分。\n\n'
    main += table(['方法','无水印F1','水印后平均F1','F1下降范围（百分点）'],[
        [short(m),fmt(st.mean(float(r['task_before']) for r in baseline_by[m]),digits=6),
         fmt(st.mean(float(r['task_after']) for r in baseline_by[m]),digits=6),
         list_span([float(r['f1_loss_pp']) for r in baseline_by[m]])]
        for m in ['ATBaM-adapted','Gort2017-adapted','QIM']])
    main += '### 3.2 改参数能否同时减少误码和任务变化？\n\n'
    pp=[r for r in params if r['method']=='QIM' and r['attack']=='update' and r['level']=='50']
    main += '以下是另一组参数验证的输入A、B；F1对照为同样经过50%更新的无水印数据。负的F1下降表示得分改善。\n\n'+parameter_table(pp)
    main += ('**怎么读：** 两个输入上，QIM强度2的BER都低于强度10，F1也更接近相同更新后的无水印对照。'
             '该结果支持先比较较低强度；它没有证明任何方法都应降低强度，也没有解决QIM删除记录后的高误码。\n\n')
    main += '## 四、从这些数值作出选择\n\n'
    main += ('**数据所有者：先看实验一，再看实验三，并检查实验二的代价。**\n\n'
             '- Forest的当前攻击配置中，若优先减少50%删除／更新后的误码，Gort比ATBaM更值得先测试；它仍存在错误位。\n'
             '- 若更重视大表处理时间，ATBaM在65,536行成本实验中明显更快。512行攻击结果与大表计时分属不同输入，现有结果还不足以宣布某个配置同时最优。\n'
             '- 若原始数值不允许修改，按核验目标比较六项零水印，不能把它们与修改数据的鲁棒水印合成一个排名。\n\n'
             '**数据使用者：先看实验二，核对消息恢复，再按自己的任务比较。**\n\n'
             '- Hydraulic本组中，HGW、NSHGW等8项同时保持F1和完整消息；默认QIM强度10存在任务下降。\n'
             '- OISST本组中，HGW保持了事件成员；DEM本组中，NSHGW在完整恢复消息的配置里坡度变化最小。两者服务的任务不同，不合并成一个冠军。\n'
             '- 任务指标并列时，保留并列，再比较成本、科学输出和需要的攻击条件；不根据小数末位强行推荐。\n\n'
             '**这些建议的作用是缩小候选范围。** 数值次序不等于统计显著，也不等于新数据上一定保持次序；'
             '没有设置通用的“科学可用”阈值。\n\n')
    main += f'本次只整理现有结果，未新增嵌入、训练、检测或攻击。数据来源、复算与核查见[说明]({rel}README.md)。\n'
    DOC.write_text(main,encoding='utf-8')
    write('source_manifest.json',json.dumps(SOURCES,ensure_ascii=False,indent=2)+'\n')
    write('README.md',f'''# 三个核心实验的数值比较

[正文](../../docs/RP1_Watermark_Selection_Tables.md)先展示数值，再解释与建议。

- [兼容性](experiment1_compatibility.md)：40项实现、22个数据集；34项有失真方法与6项零水印分别报告。
- [成本](experiment1_cost.md)：33项方法、7档规模，共231条；按8个条件组分别比较。
- [主任务](experiment2_tasks.md)：639项，按256个已有条件组列出，失败结果保留。
- [科学与信号指标](experiment2_scientific.md)：584条已有指标与范围汇总；不强制合并评分位置不同的结果。
- [鲁棒性与参数](experiment3_robustness.md)：300个攻击汇总点、34条攻击前记录、16对参数对照。

来源为 `source_manifest.json` 中的现有CSV，逐条原始文件路径仍在这些CSV中。复算：`.venv/bin/python scripts/rp1/numeric_comparison_tables.py`。核查：`.venv/bin/python scripts/rp1/verify_numeric_comparison_tables.py`，见[核查结果](verification.md)。这些命令不会执行实验。旧版长文本推荐表保存在 `previous_selection_tables.md`；历史v3生成脚本仍生成旧版，当前正文应使用本脚本。

数值处理：BER转百分数；任务均值使用已有同凭据配对结果。F1下降为（原始−水印）×100；回归使用原登记相对误差增加。MHW比例转百分数，DEM保留度。范围不是置信区间。零水印的原值核验数量不是修改检测能力；不同编码、辅助信息与实际处理数量保留在附表。本轮未作显著性检验、综合评分或跨功能总排名。

完整统计量和补充任务仍见研究层级表，未将其混入固定模型主任务。部分历史科学指标无法关联相同成品，明确标识，不据此联合推荐。
''')
    summary={'methods':len(owners),'datasets':len(datasets),'registered_combinations':len(allrows),
             'primary_results':len(users),'task_groups':len(bygroup),'cost_results':len(costs),
             'science_summaries':len(science),'attack_points':len(attacks),'parameter_pairs':len(params),'new_experiments':0}
    write('summary.json',json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    build()
