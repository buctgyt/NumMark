"""Read-only presentation of frozen use evidence; no watermark/model execution."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'reports/rp1_use_unified_v1'
OUT = ROOT / 'reports/rp1_use_results_views_v1'
AUDIT = ROOT / 'results/rp1_use_results_views_v1'
SOURCES = {}
MISSING_ARTIFACTS = set()
MODULES = {
    'primary': '主任务', 'scientific_diagnostics': '科学量与信号',
    'anomaly_existing': '异常检测', 'anomaly_normal_coverage': '异常检测正常记录补充',
    'fixed_cluster': '固定中心分组', 'recluster': '重新聚类',
    'continuous_event': '连续事件', 'sql': '关系型查询',
    'training_use': '重新训练', 'independent_input': '独立输入',
    'supplemental_model': '补充模型', 'dem_transfer': 'DEM独立区域',
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def track(p):
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    SOURCES[str(p.relative_to(ROOT))] = sha(p)
    return p


def parse(v):
    if not isinstance(v, str):
        return v
    if not v:
        return None
    if v in ('True', 'False'):
        return v == 'True'
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return v


def rows(p):
    with track(p).open(encoding='utf-8-sig', newline='') as f:
        identifiers={'evidence_id','dataset','dataset_name','method','module','station','input_variant','source_sha256','comparison_group_id','current_comparison_group'}
        return [{k: v if k in identifiers or k.endswith('_sha256') else parse(v) for k, v in r.items()} for r in csv.DictReader(f)]


def load(p):
    return json.loads(track(p).read_text())


def js(v):
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def fmt(v):
    if v is None or v == '':
        return '未登记'
    if isinstance(v, bool):
        return '是' if v else '否'
    if isinstance(v, (int, float)):
        return format(v, '.7g') if math.isfinite(v) else '非有限值'
    if isinstance(v, dict) and 'min' in v and 'max' in v:
        return span([v['min'], v['max']])
    if isinstance(v, list) and v and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in v):
        return span(v)
    return js(v) if isinstance(v, (dict, list)) else str(v)


def span(v):
    v = [a for a in v if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a)]
    if not v:
        return '未登记'
    lo, hi = min(v), max(v)
    return fmt(lo) if lo == hi else f'{fmt(lo)} ～ {fmt(hi)}'


def count(v, n):
    if v is None:
        return '未登记'
    if isinstance(v, bool):
        return '通过' if v else '未通过'
    return f'{v}/{n}'


def diff(a, b):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return None
    return [y - x if isinstance(x, (float, int)) and isinstance(y, (float, int)) else None for x, y in zip(a, b)]


def compact(d, mapping):
    return '；'.join(f'{label}={fmt(d[key])}' for key, label in mapping if d.get(key) is not None) or '见逐项证据'


def leaf_groups(obj, prefix='', dest=None):
    dest = defaultdict(list) if dest is None else dest
    if isinstance(obj, dict):
        for k, v in obj.items():
            leaf_groups(v, f'{prefix}.{k}'.strip('.'), dest)
    elif isinstance(obj, list):
        for v in obj:
            leaf_groups(v, prefix, dest)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        dest[prefix].append(obj)
    return dest


def change_summary(values):
    if not isinstance(values, list):
        return '未登记'
    g = leaf_groups(values)
    keys = [('label_changed_records', '标签改变记录'), ('output_rmse', '输出变化RMSE'),
            ('mhw_membership_changed_cell_days', '事件成员改变单元日'),
            ('dhw_change_rmse_C_weeks', 'DHW变化RMSE(℃·周)')]
    return '；'.join(f'{label}={span(g[k])}' for k, label in keys if k in g) or '详见原始变化字段'


def primary_metrics(r, s):
    metric = s.get('primary_metric') or '见任务定义'
    raw = s.get('full_raw_primary')
    rep = s.get('full_represented_primary')
    wm = s.get('full_watermarked_primary')
    out = dict(metric=metric, raw=fmt(raw), represented=fmt(rep), watermarked=fmt(wm),
               delta=fmt(diff(rep, wm)), affected='未登记', output_change=change_summary(s.get('full_watermark_output_change')),
               task_condition='未登记精确输出条件')
    if s.get('affected_watermarked_primary') is not None:
        out['affected'] = f"n={fmt(s.get('affected_scored_samples'))}；原始={fmt(s.get('affected_raw_primary'))}；表示对照={fmt(s.get('affected_represented_primary'))}；水印后={fmt(s.get('affected_watermarked_primary'))}；Δ={fmt(diff(s.get('affected_represented_primary'), s.get('affected_watermarked_primary')))}；{change_summary(s.get('affected_watermark_output_change'))}"
    preserved = s.get('full_output_preservation_scenario_pass')
    if preserved is not None:
        out['task_condition'] = f"登记的精确输出条件通过 {preserved}/{r['repeats']}；不等于实际用途标准"
    if r['dataset'] == 'D25':
        tasks = s.get('native_task_metrics') or []
        out['output_change'] = '；'.join([
            '坡向MAE(度)=' + span([a['all_interior']['aspect_degrees']['mae'] for a in tasks]),
            '坡向有效配对位置=' + span([a['all_interior']['aspect_degrees']['n'] for a in tasks]),
        ])
        out['affected'] = '受影响差分位置=' + span([a['changed_input_stencil']['positions'] for a in tasks]) + '；坡度变化RMSE(度)=' + span([a['changed_input_stencil']['slope_degrees']['rmse'] for a in tasks])
        out['task_condition'] = '地形变化测量；未设实际用途容差'
    if r['dataset'] == 'D04':
        out['task_condition'] += '；主指标为相对对照的事件变化率，0不代表事件数量为0'
    return out


def other_metrics(r, s):
    m = r['module']; v = r['measured_results']
    out = dict(metric=r['use'], raw='见原始基线详情', represented='见表示对照详情', watermarked='', delta='',
               affected='见来源中的完整/受影响范围', output_change='', task_condition='描述性变化；未设实际用途容差')
    if m == 'scientific_diagnostics':
        g = leaf_groups(v)
        selected = [(k, a) for k, a in g.items() if re.search('rmse|mae|snr|violat|correlation', k, re.I)]
        changes = [(k, a) for k, a in selected if 'metrics.raw' not in k and 'metrics.represented' not in k and 'metrics.watermarked' not in k]
        out['output_change'] = '；'.join(f'{k}={span(a)}' for k, a in changes[:8]) or '见科学量逐项详情'
        out['watermarked'] = '；'.join(f'{k}={span(a)}' for k, a in selected if 'metrics.watermarked' in k) or '相对对照的科学量变化见右列'
        out['raw'] = '；'.join(f'{k}={span(a)}' for k, a in selected if 'metrics.raw' in k) or '见原始量详情'
        out['represented'] = '；'.join(f'{k}={span(a)}' for k, a in selected if 'metrics.represented' in k) or '见表示对照详情'
    elif m == 'anomaly_existing':
        out['metric'] = 'AUROC / AP / FPR / recall'
        out['watermarked'] = compact(s.get('metrics', {}), [(k,k) for k in ('auroc','ap','fpr','recall')])
        out['delta'] = compact(s.get('deltas', {}), [(k,k) for k in ('auroc','ap','fpr','recall')])
        out['output_change'] = compact(s, [('decision_changes','决策改变数'),('score_delta_rmse','分数变化RMSE')])
        out['affected'] = f"覆盖正常周期={s.get('normal_in_support')}；覆盖异常周期={s.get('anomaly_in_support')}；修改正常样本误报可评价={fmt(s.get('modified_normal_fpr_evaluable'))}"
        out['task_condition'] = f"决策保持 {s.get('decisions_preserved')}/{r['repeats']}；正常样本覆盖限制见右列"
    elif m == 'fixed_cluster':
        out['metric'] = 'ARI / NMI；固定中心分组'
        out['watermarked'] = compact(s,[('full_ari_watermarked_range','ARI'),('full_nmi_watermarked_range','NMI')])
        out['delta'] = compact(s,[('full_ari_delta_range','ΔARI'),('full_nmi_delta_range','ΔNMI')])
        out['output_change'] = compact(s,[('full_assignment_changes','分组改变数'),('full_distance_delta_max_range','最大距离变化')])
        out['affected'] = compact(s,[('support_samples','评分子集记录'),('affected_assignment_changes','分组改变数')])
    elif m == 'recluster':
        out['metric'] = '配对分组ARI / 改变记录数'
        out['watermarked'] = compact(s,[('selected_partition_ari','对原分组ARI'),('candidate_external_ari','对外部标签ARI')])
        out['output_change'] = compact(s,[('selected_changes','所选分组改变记录'),('paired_start_changed_fits','配对初始化中改变次数'),('paired_start_total','配对初始化数')])
        out['affected'] = compact(s,[('unmodified_row_changes','未修改记录的分组改变数')])
    elif m in ('continuous_event','anomaly_normal_coverage'):
        s = v['summary']
        if m == 'continuous_event':
            out['metric'] = '固定Q95连续事件'
            out['output_change'] = compact(s,[('changed_days','成员改变日'),('boundary_changes','边界改变'),('lost_events','消失事件'),('new_events','新增事件'),('flow_rmse','流量变化RMSE')])
        else:
            out['metric'] = '正常记录覆盖后的异常检测'
            out['watermarked'] = compact(s,[(k,k) for k in ('auroc','ap','false_positives','false_negatives')])
            out['output_change'] = compact(s,[('decision_changes','决策改变'),('score_delta_rmse','分数变化RMSE')])
        contrasts = [a for a in v['all_contrasts'] if a.get('contrast') == 'watermark']
        out['represented'] = '逐凭据配对基线见详情'
        out['affected'] = f"范围={fmt(r.get('scoring_scope'))}；水印增量对照记录={len(contrasts)}；各范围不混合"
    elif m == 'sql':
        out['metric'] = '固定SQL返回记录 / 聚合 / 分组'
        out['output_change'] = compact(s,[('full_selection_changes','筛选结果改变记录'),('full_group_changes','分组改变记录')])
        out['watermarked'] = compact(s,[('full_selection_preserved','筛选保持次数'),('full_aggregate_preserved','聚合保持次数'),('full_exact_query_preserved','全部查询精确保持次数')])
        out['affected'] = compact(s,[('support_rows','受影响评分范围'),('support_exact_query_preserved','子集全部查询保持次数')])
        out['task_condition'] = f"全部SQL精确保持 {s['full_exact_query_preserved']}/{r['repeats']}；仅当前查询模板"
    elif m == 'training_use':
        out['metric'] = s['primary_metric'] + '；同训练种子配对'
        out['raw'] = fmt(s.get('raw_primary_range'));out['represented'] = fmt(s.get('represented_primary_range'));out['watermarked'] = fmt(s.get('watermarked_primary_range'))
        unit = 'F1百分点' if s['primary_metric'] == 'macro_f1' else '原指标单位'
        out['delta'] = f"退化量（正数变差，{unit}）={fmt(s['watermark_degradation_range'])}"
        out['output_change'] = compact(s,[('output_change_rmse_range','输出变化RMSE'),('paired_model_results','任务配对数')])
        out['affected'] = '在完整干净测试集评分；不从训练修改位置推导局部测试子集'
    elif m == 'independent_input':
        out['metric'] = s.get('primary_metric','见原任务')
        out['delta'] = '退化量（正数变差；来源单位）=' + fmt(s.get('full_primary_degradation_range'))
        out['output_change'] = compact(s,[('full_output_change_rmse_range','输出变化RMSE')])
        out['affected'] = compact(s,[('affected_primary_degradation_range','子集退化量')])
    elif m == 'supplemental_model':
        if 'paired_results' in s:
            rr = s['paired_results'];g=leaf_groups(rr)
            out['watermarked'] = '；'.join(f'{k}={span(a)}' for k,a in g.items() if 'full.watermarked' in k and re.search('macro_f1|accuracy',k))
            out['output_change'] = '；'.join(f'{k}={span(a)}' for k,a in g.items() if re.search('flip|label_changed', k)) or '见配对记录'
        else:
            out['metric']='补充模型 macro-F1'
            out['raw']=fmt(s.get('full_raw_macro_f1'));out['represented']=fmt(s.get('full_represented_macro_f1'));out['watermarked']=fmt(s.get('full_watermarked_macro_f1'))
            out['delta']=fmt(diff(s.get('full_represented_macro_f1'),s.get('full_watermarked_macro_f1')))
            out['output_change']=compact(s,[('full_new_label_changes','标签改变记录')])
            out['affected']=compact(s,[('affected_new_label_changes','子集标签改变记录'),('affected_new_macro_f1_degradation','子集F1退化量')])
    elif m == 'dem_transfer':
        out['metric']='坡度变化RMSE(度)'
        out['raw']='0（原区域输出作为对照）';out['represented']='0（原生整数表示）';out['watermarked']=fmt(s['slope_rmse_degrees']);out['delta']=fmt(s['slope_rmse_degrees'])
        out['output_change']=compact(s,[('aspect_mae_degrees','坡向变化MAE(度)'),('aspect_defined_pairs','坡向有效配对位置'),('original_flat','原始平坦位置')])
    return out


def read_artifacts(s):
    values=[]
    for p in s.get('records') or []:
        if isinstance(p,str) and (ROOT/p).is_file():
            values.append((p,load(p)))
        elif isinstance(p,str):
            MISSING_ARTIFACTS.add(p)
    return values


def modification(s, artifacts):
    if s.get('modified_fraction') is not None:
        return '修改比例=' + fmt(s['modified_fraction'])
    if s.get('changed_training_fraction_range') is not None:
        return '修改训练记录比例=' + fmt(s['changed_training_fraction_range'])
    cells=[];fractions=[]
    for _,v in artifacts:
        c=v.get('changed_scalar_cells',v.get('actual_modified_cells'))
        n=v.get('support_cells',v.get('input_cells'))
        if c is not None:cells.append(c)
        if c is not None and isinstance(n,(int,float)) and n>0:fractions.append(c/n)
    return ('修改数值单元='+span(cells)+'；占允许处理单元比例='+span(fractions)) if cells else '未统一登记；不以处理记录数代替修改量'


def build_view(r, registry):
    s=r['source_row'];m=r['module'];n=r['repeats']
    met=primary_metrics(r,s) if m=='primary' else other_metrics(r,s)
    artifacts=read_artifacts(s) if m=='primary' else []
    params=[]
    for _,a in artifacts:
        p=a.get('method_parameters',a.get('parameters'))
        if p is not None and p not in params:params.append(p)
    conditions=r['comparison_conditions']
    # Strict condition grouping: never pool missing conditions as equivalent.
    cond=conditions.get('source_condition')
    grouping=dict(dataset=r['dataset'],module=m,mode=r['evaluation_mode'],variant=r['input_variant'],
                  conditions=conditions,scoring=r['scoring_scope'],support=r['embedding_support'],
                  information_bits=r['information_bits'],original_required=r['original_required'])
    if not cond:grouping['unresolved_row']=r['evidence_id']
    gid=hashlib.sha256(js(grouping).encode()).hexdigest()[:10]
    flags=[]
    if not cond:flags.append('比较条件不完整，不自动认定可横向排名')
    if m=='primary' and r['dataset']=='D25':flags.append('坡向仅对前后均有定义的位置评分')
    limits=[a for a in r.get('limits',[]) if a]
    if m=='primary':limits += [a for a in [s.get('baseline_limitations'),s.get('affected_scope_limitations')] if a]
    msg=s.get('full_message_recovered',r.get('full_message_recovered'))
    info=r['information_bits']
    if info==0 or info==['0']:message='不适用（存在性检测）'
    else:message=count(msg,n)
    nr=s.get('watermark_nrmse',s.get('watermark_nrmse_range'))
    summary=s.get('summary',s)
    if nr is None and artifacts:nr=[a.get('watermark_normalized_rmse',a.get('normalized_rmse')) for _,a in artifacts]
    return dict(evidence_id=r['evidence_id'],dataset=r['dataset'],dataset_name=registry[r['dataset']]['name'],
        method=r['method'],module=m,module_name=MODULES[m],use=r['use'],input_variant=r['input_variant'],
        comparison_group=gid,group_warning='；'.join(flags) or '同组仅表示登记条件一致；成本及未登记编码条件不自动相等',
        repeats=n,detection=count(r['detection_passes'],n),detection_passes=r['detection_passes'],
        message_recovery=message,information_bits=fmt(info),auxiliary_bytes=fmt(r['auxiliary_bytes']),
        original_required=fmt(r['original_required']),parameters=js(params) if params else '见原始配置；本轮不推断默认值',
        comparison_note=f"消息位数={fmt(info)}；需原始数据={fmt(r['original_required'])}；辅助字节={fmt(r['auxiliary_bytes'])}；处理范围={fmt(r['embedding_support'])}；评分范围={fmt(r['scoring_scope'])}",
        embedding_support=fmt(r['embedding_support']),scoring_scope=fmt(r['scoring_scope']),
        modification=modification(summary,artifacts),distortion='nRMSE='+fmt(nr),
        constraints='字段='+count(r['field_checks'],n)+'；预算='+count(r['budget_checks'],n),
        **met,limits='；'.join(fmt(a) for a in limits),
        source_table=r['source_table'],source_csv_line=fmt(r['source_csv_line']),source_sha256=r['source_sha256'],
        primary_exact_pass=s.get('full_output_preservation_scenario_pass') if m=='primary' else None,
        source_evidence=r)


def csvwrite(p,rr):
    keys=list(dict.fromkeys(k for r in rr for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rr:w.writerow({k:js(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def mdtable(rr,cols):
    def escape(v):return str(v if v is not None else '未登记').replace('|','\\|').replace('\n',' ')
    return '\n'.join(['|'+'|'.join(label for _,label in cols)+'|','|'+'|'.join('---' for _ in cols)+'|']+
                     ['|'+'|'.join(escape(r.get(k)) for k,_ in cols)+'|' for r in rr])


def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'datasets').mkdir(exist_ok=True);AUDIT.mkdir(parents=True,exist_ok=True)
    raw=rows(SRC/'unified_evaluation_main_table.csv')
    index=rows(SRC/'use_impact_main_table.csv')
    registry={r['dataset']:r for r in rows(SRC/'dataset_task_metric_registry.csv')}
    views=[build_view(r,registry) for r in raw]
    assert len(views)==971 and len({r['evidence_id'] for r in views})==971
    # Verify source hashes and row identity (one or several source CSV lines).
    source_cache={};checks=0
    for r in raw:
        p=ROOT/r['source_table'];track(p)
        assert sha(p)==r['source_sha256'],p
        if str(p) not in source_cache:source_cache[str(p)]=rows(p)
        lines=r['source_csv_line'] if isinstance(r['source_csv_line'],list) else [r['source_csv_line']]
        for line in lines:
            row=source_cache[str(p)][line-2]
            assert row['method']==r['method'],(r['evidence_id'],line)
            if row.get('dataset'):assert row['dataset']==r['dataset']
            checks+=1
    groups=Counter(r['comparison_group'] for r in views)
    for r in views:r['same_group_rows']=groups[r['comparison_group']]
    module_order={m:i for i,m in enumerate(MODULES)}
    views.sort(key=lambda r:(r['dataset'],module_order[r['module']],r['comparison_group'],r['method']))
    public=[{k:v for k,v in r.items() if k!='source_evidence'} for r in views]
    csvwrite(OUT/'grouped_use_results.csv',public)
    csvwrite(OUT/'primary_use_results.csv',[r for r in public if r['module']=='primary'])
    zero=[];excluded=[]
    for s in index:
        if s['group']=='zero_watermark':
            v=s.get('zero_verification') or s.get('verification_summary') or {}
            zero.append(dict(dataset=s['dataset'],dataset_name=registry[s['dataset']]['name'],method=s['method'],status=s['status'],
                registration_support=fmt(s.get('registration_support',s.get('support_samples'))),
                own_acceptance=fmt(v.get('self_acceptances',v.get('calibrated_self_pass'))),
                different_content_acceptances=fmt(v.get('other_acceptances',v.get('other_content_accepted'))),
                wrong_credentials=fmt(v.get('wrong_key_message_accepted',v.get('wrong_family_false_count'))),
                wrong_credential_tests=fmt(v.get('wrong_key_message_tests',v.get('wrong_family_count'))),
                certificate_bytes=fmt(v.get('certificate_bytes')),task='原数据不修改，复用原任务；任务保持不证明核验可靠',
                evidence=v,additional_evidence={k:v for k,v in s.items() if v is not None and k.startswith(('zero_','verification_','length_','registration_'))},
                source='reports/rp1_use_unified_v1/use_impact_main_table.csv'))
        elif not s.get('records'):
            excluded.append(dict(dataset=s['dataset'],method=s['method'],status=s['status'],reason=s.get('reason'),source='reports/rp1_use_unified_v1/use_impact_main_table.csv'))
    csvwrite(OUT/'zero_verification.csv',zero);csvwrite(OUT/'incompatible.csv',excluded)
    overview=[]
    for did in sorted(registry):
        rr=[r for r in views if r['dataset']==did];pp=[r for r in rr if r['module']=='primary'];zz=[r for r in zero if r['dataset']==did]
        exact=[r for r in pp if r['primary_exact_pass'] is not None]
        overview.append(dict(dataset=did,name=registry[did]['name'],use=registry[did]['use'],
            methods=len(pp),baseline_limits=fmt(registry[did].get('limitations')),
            detection_all=sum(r['detection_passes']==r['repeats'] for r in pp),
            detection_some=sum(0<r['detection_passes']<r['repeats'] for r in pp),
            detection_none=sum(r['detection_passes']==0 for r in pp),
            exact_all=sum(r['primary_exact_pass']==r['repeats'] for r in exact),
            exact_some_changed=sum(r['primary_exact_pass']<r['repeats'] for r in exact),
            exact_unknown=len(pp)-len(exact),
            extra='；'.join(f'{MODULES[m]}({len({r["method"] for r in rr if r["module"]==m})}方法)' for m in MODULES if m!='primary' and any(r['module']==m for r in rr)) or '—',
            zero_rows=len(zz),details=f'datasets/{did}.md'))
        cols=[('method','方法'),('comparison_group','条件组'),('detection','检测检查'),('message_recovery','完整消息'),('metric','指标'),('raw','原始'),('represented','表示对照'),('watermarked','水印后'),('delta','变化量（主任务Δ水印−表示）'),('output_change','输出变化'),('affected','受影响评分范围'),('distortion','扰动'),('constraints','约束'),('comparison_note','比较条件')]
        text=f'# {did} {registry[did]["name"]} 用途结果\n\n原任务：{registry[did]["use"]}。数据源内各条件分别展示，不按全表总分排名。区间是保存结果的最小/最大值，不是置信区间。\n\n原任务基线限制：{fmt(registry[did].get("limitations"))}。原始模型与补充模型结果分别保留，不能仅凭原模型标签不变认定影响小。\n\n'
        for module in MODULES:
            selected=[r for r in rr if r['module']==module]
            if selected:text+=f'## {MODULES[module]}\n\n'+mdtable(selected,cols)+'\n\n'
        text+='完整参数、消息量、辅助信息、字段/预算、逐条原始来源及限制见[可筛选总表](../index.html)与[CSV](../grouped_use_results.csv)。零水印核验单列，不当成额外任务推理。\n'
        (OUT/'datasets'/f'{did}.md').write_text(text)
    csvwrite(OUT/'dataset_overview.csv',overview)
    # Explicitly chosen explanatory cases, not a frequency or best-method sample.
    case_specs=[('D15','AK','primary','检测通过、分类结果保持','仅支持当前固定分类模型；不代替异常检测或信号评价'),
        ('D04','QIM','primary','科学事件成员发生变化','事件变化率不是温度误差，也不是准确率下降'),
        ('D15','Ontology-guided','anomaly_existing','排序指标保持但固定阈值误报增加','分开阅读AUROC/AP与FPR；本配置检测也未全部通过'),
        ('D01','QIM','sql','数值修改影响查询结果','仅当前SQL模板；没有JOIN或外键结论'),
        ('D21','QIM','recluster','重新聚类改变分组','比较配对初始化；不解释为全部模型性能下降'),
        ('D25','NSHGW','dem_transfer','换区域后检测失败','仅选择N40W105；有效分组不足；对照区域结果在总表保留'),
        ('D19','HGW','training_use','任务变化很小但检测失败','不能仅凭任务变化小判定水印配置成功')]
    cases=[]
    for did,method,module,title,limit in case_specs:
        candidates=[r for r in views if r['dataset']==did and r['method']==method and r['module']==module]
        if module=='dem_transfer':candidates=[r for r in candidates if r['input_variant']=='N40W105']
        assert len(candidates)==1,(did,method,module)
        r=candidates[0]
        cases.append(dict(case=title,dataset=r['dataset_name'],method=method,detection=r['detection'],metric=r['metric'],
            original=r['raw'],represented=r['represented'],watermarked=r['watermarked'],delta=r['delta'],
            output_change=r['output_change'],boundary=limit,evidence_id=r['evidence_id'],source_table=r['source_table'],source_csv_line=r['source_csv_line']))
    csvwrite(OUT/'representative_cases.csv',cases)
    (OUT/'representative_cases.md').write_text('# 代表案例\n\n目的性选择的解释案例，不用于估计全体方法成功比例。失败与保持案例同时保留。\n\n'+mdtable(cases,[('case','现象'),('dataset','数据集'),('method','方法'),('detection','检测'),('watermarked','水印后指标'),('delta','变化量'),('output_change','输出变化'),('boundary','解释边界'),('evidence_id','证据ID')])+'\n')
    write_html(views,overview,cases,zero)
    # Input files must remain byte-identical through presentation generation.
    assert all(sha(ROOT/p)==h for p,h in SOURCES.items())
    receipt=dict(status='VERIFIED_DERIVATION',scope='read-only presentation and source lineage; no new scientific measurement',
        methods=40,datasets=len(overview),registered_combinations=len(index),direct_evaluated=sum(r['methods'] for r in overview),
        direct_incompatible=len(excluded),zero_registered=len(zero),zero_statuses=dict(Counter(r['status'] for r in zero)),
        evidence_rows=len(views),modules=dict(Counter(r['module'] for r in views)),source_csv_identity_checks=checks,
        source_files=len(SOURCES),source_hashes=SOURCES,new_embeddings=0,new_model_training=0,new_inference=0,new_attacks=0,
        missing_original_artifact_count=len(MISSING_ARTIFACTS),missing_original_artifacts=sorted(MISSING_ARTIFACTS),
        interval_rule='observed min/max, not confidence interval',
        known_limits=['No universal usability tolerance','No global ranking across task units','Historical raw evidence may contain retired robustness fields; no such fields used in these views'])
    (AUDIT/'verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2))
    report(overview,receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('source_hashes','modules')},ensure_ascii=False,indent=2))


def write_html(views,overview,cases,zero):
    payload=js(dict(rows=views,overview=overview,cases=cases,zero=zero)).replace('<','\\u003c')
    page=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>数值水印：用途结果</title>
<style>body{font:15px/1.6 system-ui,sans-serif;margin:24px;color:#17283c;background:#f7f9fc}h1{font-size:26px}nav,section{background:white;padding:18px;margin:18px 0;border:1px solid #dae1eb;border-radius:10px}table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #ddd;padding:9px;text-align:left;vertical-align:top;min-width:80px}th{background:#e8eff8;position:sticky;top:0}td{max-width:370px;overflow-wrap:anywhere}input,select,button{font:inherit;padding:7px;margin:5px}pre{white-space:pre-wrap;max-height:450px;overflow:auto;font:12px/1.5 monospace}small{color:#536276}.scroll{overflow:auto;max-height:72vh}.ok{color:#15654c}.bad{color:#a33432}.pill{padding:4px 10px;background:#e8eff8;border-radius:10px}a{color:#195b9b}.hidden{display:none}</style>
<h1>数值水印：用途影响与条件判定</h1><p>40项方法 · 22个数据集 · 618个直接水印已评价组合 · 971条用途证据。零水印单列。</p>
<p><b>数据口径：</b>“检测”指该来源协议的正例与负例检查通过次数，不等同于攻击检出率。区间为保存结果最小—最大值；三组凭据不等于三个独立数据集。精确输出保持是对照条件，不是普遍可用性标准。</p>
<nav><a href="#overview">数据集总览</a>　<a href="#grouped">分组结果</a>　<a href="#cases">代表案例</a>　<a href="#zero">零水印</a>　<a href="report.md">口径与复核</a>　<a href="grouped_use_results.csv">下载CSV</a></nav>
<section id="overview"><h2>数据集总览</h2><p>保持/改变按各任务原先登记的精确输出条件统计；不同任务条件不合并成总分。</p><div class="scroll" id="overviewTable"></div></section>
<section id="grouped"><h2>分组结果</h2><p>默认显示主任务。补充模型、独立输入、科学量、重新训练等可单独筛选。查看来源可展开完整参数、预算、消息、辅助信息和基线。</p>
<label>数据集<select id="dataset"><option value="">全部</option></select></label><label>模块<select id="module"><option value="">全部</option></select></label><input id="search" placeholder="方法、条件组或证据ID"><button id="reset">重置</button><span id="count" class="pill"></span>
<button id="prev">上一页</button><button id="next">下一页</button><span id="pageInfo"></span><div class="scroll" id="results"></div></section><section id="cases"><h2>代表案例</h2><p>用于解释不同现象，不代表随机抽样或最优方法评选。</p><div class="scroll" id="caseTable"></div></section>
<section id="zero"><h2>零水印核验</h2><p>132个登记组合，其中124已评价、8编码退化。原数据不变，任务结果复用；不把输入保持当作核验有效，不运行攻击强度扫描。</p><label>数据集<select id="zeroDataset"><option value="">全部</option></select></label><div class="scroll" id="zeroTable"></div></section>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),esc=x=>String(x??'未登记').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function table(rows,cols){return '<table><thead><tr>'+cols.map(([k,t])=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+cols.map(([k,t])=>'<td>'+esc(r[k])+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const cols=[['method','方法 / 配置'],['detection','检测检查 / 完整消息'],['metric','任务指标'],['raw','原始'],['represented','表示对照'],['watermarked','水印后'],['delta','变化量'],['output_change','输出变化'],['affected','受影响范围'],['modification','修改与扰动'],['source','条件与来源']];
let pageIndex=0;const pageSize=50;
function render(){let rr=D.rows.filter(r=>(!dataset.value||r.dataset===dataset.value)&&(!moduleSelect.value||r.module===moduleSelect.value)&&(!search.value||[r.method,r.evidence_id,r.comparison_group].join(' ').toLowerCase().includes(search.value.toLowerCase())));document.getElementById('count').textContent=rr.length+' 条证据';const pages=Math.max(1,Math.ceil(rr.length/pageSize));pageIndex=Math.min(Math.max(pageIndex,0),pages-1);document.getElementById('pageInfo').textContent=(pageIndex+1)+' / '+pages+' 页（每页最多50条）';rr=rr.slice(pageIndex*pageSize,(pageIndex+1)*pageSize);
document.getElementById('results').innerHTML='<table><thead><tr>'+cols.map(([k,t])=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead><tbody>'+rr.map(r=>'<tr>'+cols.map(([k,t])=>{let value=r[k];if(k==='method')value=r.dataset_name+' / '+r.method+'\n'+r.module_name+' / '+r.input_variant;if(k==='detection')value=r.detection+'；消息 '+r.message_recovery;if(k==='delta')value=r.delta+'；主任务Δ=水印−表示（同单位），训练用途另标退化单位';if(k==='modification')value=r.modification+'；'+r.distortion+'；'+r.constraints;if(k==='source')return '<td><b>'+esc(r.comparison_group)+'</b><br>'+esc(r.group_warning)+'<details><summary>查看参数、完整指标与来源</summary><p>消息位数 '+esc(r.information_bits)+'；辅助字节 '+esc(r.auxiliary_bytes)+'；需要原始数据 '+esc(r.original_required)+'</p><p>参数 '+esc(r.parameters)+'</p><p>处理范围 '+esc(r.embedding_support)+'；评分范围 '+esc(r.scoring_scope)+'</p><p>'+esc(r.task_condition)+'</p><p>'+esc(r.limits)+'</p><a href="../../'+encodeURI(r.source_table)+'">来源表</a> CSV行 '+esc(r.source_csv_line)+'<pre>'+esc(JSON.stringify(r.source_evidence,null,2))+'</pre></details></td>';return '<td>'+esc(value)+'</td>'}).join('')+'</tr>').join('')+'</tbody></table>'}
const dataset=document.getElementById('dataset'),moduleSelect=document.getElementById('module'),search=document.getElementById('search'),zd=document.getElementById('zeroDataset');
D.overview.forEach(r=>{dataset.add(new Option(r.name,r.dataset));zd.add(new Option(r.name,r.dataset))});Array.from(new Map(D.rows.map(r=>[r.module,r.module_name]))).forEach(([k,v])=>moduleSelect.add(new Option(v,k)));moduleSelect.value='primary';
document.getElementById('overviewTable').innerHTML=table(D.overview,[['name','数据集'],['use','主任务'],['methods','已评价直接方法'],['detection_all','全部凭据检测通过'],['detection_some','部分通过'],['detection_none','全部未通过'],['exact_all','精确输出条件全部保持'],['exact_some_changed','至少一次未保持'],['exact_unknown','该条件未登记'],['baseline_limits','原任务基线限制'],['extra','补充用途']]);
document.getElementById('caseTable').innerHTML=table(D.cases,[['case','现象'],['dataset','数据集'],['method','方法'],['detection','检测'],['watermarked','水印后'],['delta','变化'],['output_change','输出变化'],['boundary','解释边界'],['evidence_id','可检索证据ID']]);
function renderZero(){document.getElementById('zeroTable').innerHTML=table(D.zero.filter(r=>!zd.value||r.dataset===zd.value),[['dataset_name','数据集'],['method','方法'],['status','状态'],['registration_support','注册范围'],['own_acceptance','自身接受次数'],['different_content_acceptances','不同内容误接受次数'],['wrong_credentials','错误凭据误接受'],['wrong_credential_tests','错误凭据测试数'],['certificate_bytes','证书字节'],['task','任务处理']])}
function refilter(){pageIndex=0;render()};[dataset,moduleSelect].forEach(x=>x.onchange=refilter);search.oninput=refilter;zd.onchange=renderZero;document.getElementById('prev').onclick=()=>{pageIndex--;render()};document.getElementById('next').onclick=()=>{pageIndex++;render()};document.getElementById('reset').onclick=()=>{dataset.value='';moduleSelect.value='primary';search.value='';refilter()};render();renderZero();
</script></html>'''
    (OUT/'index.html').write_text(page.replace('__PAYLOAD__',payload))


def report(overview,receipt):
    cols=[('name','数据集'),('use','主任务'),('methods','方法'),('detection_all','全部检测通过'),('detection_some','部分通过'),('detection_none','全部未通过'),('exact_all','精确条件全部保持'),('exact_some_changed','至少一次未保持'),('exact_unknown','条件未登记')]
    text='''# 用途影响结果：统一阅读入口

## Material Passport
类型：现有实验结果的只读整理与派生核验。原始来源为冻结CSV与成品记录；本轮未新增嵌入、模型训练、推理或攻击。并非新增实验批次或普遍适用性认证。

先打开[可筛选总表](index.html)，按数据集、用途模块、方法或条件组查看；需要静态文档时使用下方每个数据集的分组表。

| 交付 | 范围 | 文件 |
|---|---|---|
| 数据集总览 | 22个数据集；主任务覆盖和补充用途 | [CSV](dataset_overview.csv) |
| 分组结果 | 971条已有用途证据，含618条主任务 | [全部CSV](grouped_use_results.csv)、[主任务CSV](primary_use_results.csv) |
| 代表案例 | 7个解释案例，包含保持、变化和检测失败 | [阅读](representative_cases.md)、[CSV](representative_cases.csv) |
| 零水印核验 | 132登记；124已评价、8编码退化；单列核验内容 | [CSV](zero_verification.csv) |
| 不兼容项 | 130条直接方法—数据集组合 | [CSV](incompatible.csv) |

## 如何读数

- 原始、表示对照、水印后分列。主任务Δ逐凭据计算“水印后−表示对照”，再取观察范围；不相减两个范围端点。F1保留0—1单位，非百分点。训练用途沿用来源的“退化量”，分类单位另标F1百分点。
- 正负号不是统一好坏：F1通常越大越好，RMSE通常越小越好。OISST事件变化率与DEM坡度变化量以原输出为参照，原始值0表示变化为0。
- 区间是已保存结果最小—最大值，不是置信区间。三组凭据共享输入，不构成三个独立数据集。任务初始化或训练种子与水印凭据分开解释。
- 检测为来源协议完整检查通过次数（包含负例条件），不是最新鲁棒性中的正例检出率。历史负例数量、阈值及访问条件可展开查看。完整消息恢复单列，存在性方法标不适用。
- 全部评分范围与受影响范围分列；处理记录数不等于实际修改记录数。明确可读的成品修改单元数与分母才计算修改比例，缺失写未登记。
- 精确输出保持仅复用原先登记的对照条件。分类标签保持、连续输出精确保持、科学事件保持的含义不同，不合并成跨任务总成功率。不根据本次格式化后的四舍五入判断相等。
- 条件组保留输入、预算、模型、评分范围、消息及访问条件；缺少条件的条目单列，不认定同组。相同组也不证明未登记编码、辅助信息成本或所有实现条件完全一致；不生成全方法排行榜。
- 科学量、补充模型、训练用途、独立输入和原主任务各保留独立记录。零水印的任务输出由输入未修改复用，不伪装成额外任务实验。
- 旧Hydraulic攻击/精度处理字段不进入展示指标。当前鲁棒性仍以[Forest CoverType正式实验](../rp1_covertype_robustness_repeated_v2/report.md)为准，未与本表混算。

## 主任务总览

“全部通过/保持”均指该配置已登记的全部凭据。分母是方法配置数，不是重复次数或独立样本数。

'''+mdtable(overview,cols)+'\n\n## 数据集分组表\n\n'+'\n'.join(f'- [{r["name"]}]({r["details"]})：{r["extra"]}' for r in overview)
    text+='\n\n## 复核\n\n'
    text+=f'保留971个证据ID，核对{receipt["source_csv_identity_checks"]}条原CSV行身份与来源哈希；读取的{receipt["source_files"]}个来源文件在输出前后哈希一致。覆盖数量618＋130＋124＋8＝880；不把971用途记录与880登记组合相加。详细机器复核见[verification.json](../../results/rp1_use_results_views_v1/verification.json)。\n'
    text+='\n## 后续成本实验\n\n按用户要求参考2022综述第III.A/IV.A节、表9/12及图3/6：分别比较嵌入或生成时间与检测时间，并观察数据规模增加时的变化。综述由Forest CoverType构造276、532、888、1124、1338、1692、2237 MB七种规模。后续协议需要说明规模构造、记录数、字段、实际处理范围、计时边界及硬件；不能将复制记录自动解释为新增独立数据，也不能将现有流水线总耗时当作单次检测时间。本轮仅登记此依据，未启动成本实验，之前建议的行数档位不作为已冻结协议。\n'
    (OUT/'report.md').write_text(text)


if __name__ == '__main__':
    main()
