#!/usr/bin/env python3
"""Join saved Experiment 2 results to the 52 metric definitions.

No embedding, training, detection or attacks. Selected missing summaries are
recomputed from saved candidate/control arrays. All ranges remain descriptive.
"""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import re
from collections import defaultdict, Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_experiment2_defined_results_v1'
SOURCES = {}
ROWS = []
RECOVERY = []
DEDUPLICATED = []
RANGE_RESTORATIONS = []


def source(p):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    key = str(p.relative_to(ROOT))
    if key not in SOURCES:
        SOURCES[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def cr(p):
    with source(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def jr(p):
    return json.loads(source(p).read_text())


def parse(x, default=None):
    if not x: return default
    return json.loads(x) if isinstance(x, str) else x


def writecsv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)


def fmt(v):
    if v is None or v == '': return '—'
    if isinstance(v, (float, int)):
        return f'{v:.6g}' if v else '0'
    return str(v).replace('|', '／').replace('\n', ' ')


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(fmt(x) for x in row) + ' |' for row in rows])


def add(i, dataset, method, metric, unit, value=None, *, interval=None,
        before=None, after=None, scope='共同完整评分集合', condition='',
        origin='', repeat='', n='', note='', **extra):
    assert value is None or math.isfinite(float(value))
    r = dict(definition_id=f'E2-{i:02}', dataset=dataset, method=method,
             metric=metric, unit=unit, comparison='X0→Xw', scope=scope,
             condition=condition, before=before, after=after, change=value,
             minimum=interval[0] if interval else value,
             maximum=interval[1] if interval else value,
             value_kind='stored_range' if interval else 'per_record',
             repeat=repeat, scoring_n=n, source=origin, note=note, **extra)
    ROWS.append(r)


def scientific(defs, primary):
    sciencefile = 'reports/rp1_experiment2_systematic_v1/scientific_metric_details.csv'
    # Map to the exact scalar aggregation in the definition, never infer means
    # from min/max ranges. Keep scopes and comparisons separate.
    mapping = {
        'speed': (27, 'rms', 1, '速度单位'),
        'divergence': (28, 'rms', 1, '速度/原始网格索引'),
        'temperature_increment': (29, 'rms', 1, 'K'),
        'temperature_adjacent_difference': (30, 'rms', 1, 'K'),
        'runoff_depth32_mm': (31, 'rms', 1, 'mm'),
        'full_phase_watermark_rmse_mV': (33, 'value', 1, 'mV'),
        'support_watermark_rmse_mV': (33, 'value', 1, 'mV'),
        'full_phase_derivative_change_rmse_mV_per_second': (34, 'value', 1, 'mV/s'),
        'support_derivative_change_rmse_mV_per_second': (34, 'value', 1, 'mV/s'),
        'II__sequence_changed': (35, 'mean', 100, '%'),
        'V5__sequence_changed': (35, 'mean', 100, '%'),
        'all_interior.slope_degrees.rmse': (36, 'value', 1, '度'),
        'all_interior.aspect_degrees.rmse': (37, 'value', 1, '度'),
        'top20_overlap': (38, 'mean', -100, '%'),
        'acc_magnitude_rmse': (39, 'rms', 1, 'g'),
        'acc_spectrum_tv': (40, 'mean', 1, '无量纲'),
        'unmetered_energy_delta': (41, 'rms', 1, 'Wh'),
        'water_binder_ratio_delta': (42, 'rms', 1, '无量纲'),
        'standardized_response_rmse': (43, 'rms', 1, '训练标准差单位'),
    }
    for pollutant in ['PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3']:
        mapping[pollutant+'__daily_mean_delta'] = (44, 'rms', 1, 'μg/m³')
        mapping[pollutant+'__peak_time_set_loss'] = (45, 'mean', 1, '无量纲')
    science_rows=cr(sciencefile)
    scalar_lookup={(r['source_record'],r['metric']):r['value'] for r in science_rows if r['source_record'] and r['value']}
    ptb={r['record']:r for r in jr('results/rp1_scientific_coverage_v1/ptbxl_diagnostics.json')['rows']}
    preserved_cache={}
    for r in science_rows:
        if r['comparison'] != 'watermark' or r['metric'] not in mapping: continue
        i, stat, scale, unit = mapping[r['metric']]
        off = 100 if i == 38 else 0
        trans = lambda v: scale * float(v) + off
        val, bounds = None, None
        if r.get(stat): val = trans(r[stat])
        elif r.get(stat+'_range'):
            bounds = sorted(trans(v) for v in parse(r[stat+'_range']))
            family='rp1_scientific_existing_v1' if r['dataset'] in ['D09','D13','D14','D21'] else 'rp1_scientific_expansion_v2'
            saved=[f"results/{family}/per_record/{r['dataset']}/{r['method']}/r{k}.npz" for k in range(3)]
            if all((ROOT/p).exists() for p in saved):
                values=[]
                for k,p in enumerate(saved):
                    if p not in preserved_cache:
                        with np.load(source(p),allow_pickle=False) as z:
                            preserved_cache[p]={key:z[key] for key in z.files if key.startswith('watermark__') or key in ['embedding_support','day_support']}
                    z=preserved_cache[p];vv=z['watermark__'+r['metric']]
                    mask=(z['embedding_support'] if r['scope']=='embedding_support' else z['day_support']
                          if r['scope']=='support_touched_complete_days' else np.ones(len(vv),bool))
                    a=np.asarray(vv[mask],float);good=np.isfinite(a);valid=a[good]
                    assert len(valid)>0,(p,r['metric'],r['scope'])
                    value=trans(np.sqrt(np.mean(valid*valid)) if stat=='rms' else np.mean(valid))
                    values.append(value)
                    add(i,r['dataset'],r['method'],r['metric'],unit,value,scope=r['scope'],
                        origin=p,repeat=k,n=len(valid),undefined_n=int((~good).sum()),
                        note='从已保存逐记录计算输出恢复均值；已核对原最小—最大值')
                np.testing.assert_allclose([min(values),max(values)],bounds,rtol=1e-10,atol=1e-12)
                RANGE_RESTORATIONS.append(dict(dataset=r['dataset'],method=r['method'],metric=r['metric'],scope=r['scope']))
                continue
        else: continue
        n=r.get('valid_n') or r.get('valid_n_range') or ''
        if i in [33,34]:
            v=ptb[r['source_record']]
            n=v['support_records'] if r['scope']=='embedding_support' else v['eligible_phase_records']
        if i in [36,37]: n=scalar_lookup[(r['source_record'],r['metric'].replace('.rmse','.n'))]
        add(i, r['dataset'], r['method'], r['metric'], unit, val, interval=bounds,
            scope=r['scope'], origin=sciencefile, repeat=r.get('repeat', ''),
            n=n,
            note='仅保留范围，未补写均值' if bounds else '已有逐次结果',
            original_record=r.get('source_record', ''), evidence_id=r.get('evidence_id', ''))

    evidence = jr('results/rp1_scientific_coverage_v1/scientific_evidence.json')
    for r in evidence:
        if r['dataset'] != 'D04': continue
        c = r['task_scopes']['full']['paired_changes']['watermark']
        for i, key, scale, unit in [(25, 'mhw_membership_change_fraction', 100, '%'),
                                     (26, 'dhw_change_rmse_C_weeks', 1, '℃·周')]:
            add(i, 'D04', r['method'], key, unit, c[key]*scale,
                origin='results/rp1_scientific_coverage_v1/scientific_evidence.json',
                repeat=r['repeat'], n=r['task_scopes']['full']['scored_scalar_outputs']//5,
                original_record=r['record'], note='完整评分日期；n为网格—日数；预测输出的5个量分别评分')
    # Restore both event outputs from identical saved prediction arrays. The
    # historical primary task CSV keeps its original DHW label.
    eventfile='reports/rp1_experiment2_completion_v1/oisst_ecg_paired_metrics.csv'
    completed_events=(ROOT/eventfile).exists()
    if completed_events:
        for r in cr(eventfile):
            if r['comparison']!='watermark':continue
            for i,key,unit in [(25,'mhw_change_percent','%'),(26,'dhw_change_rmse_C_weeks','℃·周')]:
                add(i,'D04','ECGMetadata',key,unit,float(r[key]),origin=eventfile,
                    repeat=r['repeat'],n=r['scored_cell_days'],original_record=r['original_record'],
                    note='保存预测数组X0→Xw配对计算；历史主任务登记DHW不改写')
    for r in primary:
        if not completed_events and r['dataset']=='D04' and r['task_metric']=='dhw_change_rmse_C_weeks':
            for k, v in enumerate(parse(r['loss_values'])):
                add(26, 'D04', r['method'], r['task_metric'], '℃·周', v,
                    origin='reports/rp1_selection_tables_v3/user_results.csv', repeat=k,
                    condition=r['display_group'], note='DHW主任务结果；不能计作MHW覆盖')

    # Recover unrounded speed/divergence, temperature increments and cumulative
    # flow from existing arrays, using exactly the established output functions.
    artifacts = jr('results/rp1_evaluation_revision_v1/scientific_artifacts.json')
    artifacts += [r for r in evidence if r['dataset']=='D18']
    current = {p for r in primary for p in parse(r['source_records'], [])}
    cache = {}
    for r in artifacts:
        if r['record'] not in current: continue
        cp = Path(r['control_record']).parent / 'controls.npz'
        if not (ROOT/cp).exists(): cp = cp.with_name('arrays.npz')
        wp = Path(r['record']).parent / 'candidate.npz'
        if str(cp) not in cache:
            with np.load(source(cp), allow_pickle=False) as z:
                cache[str(cp)] = (z['indices'].copy(), z['represented'].astype(float))
        idx, control = cache[str(cp)]
        with np.load(source(wp), allow_pickle=False) as z:
            ids, marked = z['indices'].copy(), z['values'].astype(float)
        lookup = {int(v): j for j, v in enumerate(idx)}
        assert len(set(map(int, ids))) == len(ids)
        x0 = control[[lookup[int(v)] for v in ids]]
        assert marked.shape == x0.shape
        full_n = r.get('full_samples') or r['task_scopes']['full']['scored_records']
        assert len(ids) <= full_n
        d = r['dataset']
        def quantities(x):
            if d == 'D07':
                a=x.reshape(-1,64,64,8,2)
                return {27:np.sqrt((a*a).sum(-1)),
                        28:(a[:,2:,1:-1,:,0]-a[:,:-2,1:-1,:,0])/16 +
                           (a[:,1:-1,2:,:,1]-a[:,1:-1,:-2,:,1])/16}
            if d == 'D18':
                g=x.reshape(-1,4,4,8,5)[...,0]
                return {29:np.diff(x[...,0],axis=-1),
                        30:np.concatenate([np.diff(g,axis=1).reshape(len(x),-1),
                                           np.diff(g,axis=2).reshape(len(x),-1)],axis=1)}
            return {31:x[...,-1].sum(1)}
        before, after = quantities(x0), quantities(marked)
        for i in before:
            delta = after[i]-before[i]
            support_value = float(np.sqrt(np.mean(delta*delta)))
            for scope, n, val in [('embedding_support', len(ids), support_value),
                                   ('full_validation', full_n, support_value*math.sqrt(len(ids)/full_n))]:
                key = {27:'speed',28:'divergence',29:'temperature_increment',
                       30:'temperature_adjacent_difference',31:'runoff_depth32_mm'}[i]
                unit = mapping[key][3]
                add(i, d, r['method'], key, unit, val, scope=scope,
                    origin=str(wp), repeat=r['repeat'], n=n,
                    control_array=str(cp), original_record=r['record'],
                    note='由现有数组复算；可修改范围外的水印增量为0')
        RECOVERY.append(dict(dataset=d,method=r['method'],repeat=r['repeat'],
                             candidate=str(wp),control=str(cp),support=len(ids),full=full_n))
    print('Recovered scientific array pairs:', len(RECOVERY), flush=True)


def supplementary():
    path = 'reports/rp1_experiment2_systematic_v1/supplemental_structured_results.csv'
    sr = cr(path)
    anomaly_seen = {}
    def anomaly(r, c, cond):
        a,b=c['metrics_before'],c['metrics_after']
        identity=r.get('source_record') or r.get('same_primary_record')
        values=(a,b,c.get('score_delta_rmse'))
        if identity in anomaly_seen:
            assert anomaly_seen[identity]==values, identity
            DEDUPLICATED.append(identity)
            return
        anomaly_seen[identity]=values
        for i,key,sign in [(46,'ap',-1),(47,'fpr',1)]:
            add(i,'D15',r['method'],key,'百分点',100*sign*(b[key]-a[key]),
                before=a[key],after=b[key],condition=cond,
                origin=r.get('source_record') or r.get('same_primary_record') or path,
                repeat=r.get('repeat',''),n=a['normal'] if i==47 else a['n'],
                scope='正常验证记录（FPR分母）' if i==47 else '完整正常＋异常验证记录',
                normal_in_support=r.get('normal_in_support',''),
                anomaly_in_support=r.get('anomaly_in_support',''),
                normal_scored=a['normal'], anomaly_scored=a['anomaly'],
                auroc_before=a.get('auroc'),auroc_after=b.get('auroc'),
                recall_before=a.get('recall'),recall_after=b.get('recall'),
                score_delta_rmse=c.get('score_delta_rmse'))
    def cluster(r,c,cond):
        add(48,'D21',r['method'],'external_ari','ARI',c['reference']['ari']-c['candidate']['ari'],
            before=c['reference']['ari'],after=c['candidate']['ari'],condition=cond,
            origin=r.get('source_record') or r.get('record') or path,
            repeat=r.get('repeat',''),n=c['reference']['samples'])
    def recluster(r,c):
        pair=c['pair']; cond='最小SSE选择' if pair=='selected' else '配对初始化 '+pair
        for i,value,metric in [(49,c['original_external']['ari']-c['candidate_external']['ari'],'external_ari'),
                               (50,1-c['partition']['ari'],'partition_ari_loss')]:
            add(i,'D21',r['method'],metric,'ARI',value,
                before=c['original_external']['ari'] if i==49 else None,
                after=c['candidate_external']['ari'] if i==49 else None,
                condition=cond,origin=r.get('same_primary_record') or r.get('source_record') or path,
                repeat=r.get('repeat',''),n=120,
                reference_start=c['reference_start'],candidate_start=c['candidate_start'],
                note='每个初始化分别报告；selected不与start0–4合并')
    def events(r,c,n):
        station=r.get('station')
        if not station:
            case=r.get('input_case','')
            assert re.fullmatch(r'camels_\d{8}',case),(r['source_record'],case)
            station=case.removeprefix('camels_')
            assert Path(r['source_record']).parent.name==station
        add(32,'D19',r['method'],'high_flow_membership_changed','%',100*c['membership_changed']/n,
            scope='连续验证日期',condition='station='+station,origin=r['source_record'],
            repeat=r.get('repeat',''),n=n,changed_days=c['membership_changed'],
            events_before=c['before_events'],events_after=c['after_events'])
    for r in jr('results/rp1_zero_cluster_v1/clustering_records.json'):
        cluster(r,r['contrasts']['full']['watermark'],'固定训练中心；120个验证样本')
    for r in sr:
        m=r['module']
        if m=='anomaly':
            anomaly(r,dict(metrics_before=parse(r['metrics_before']),metrics_after=parse(r['metrics_after']),
                           score_delta_rmse=float(r['score_delta_rmse'])),'已有成品；完整169条验证记录')
        elif m in ['anomaly/existing','anomaly_mixed']:
            anomaly(r,parse(r['comparisons'])['full']['watermark'],
                    '新增正常/异常混合输入；完整169条验证记录' if m=='anomaly_mixed' else '已有成品；完整169条验证记录')
        elif m=='continuous_event_or_anomaly_normal' and r['phase']=='validation':
            if r['events']: events(r,parse(r['events'])['watermark'],int(r['numerical_rows']))
            elif r['anomaly']:
                anomaly(r,parse(r['anomaly'])['full']['watermark'],'新增正常/异常混合输入；完整169条验证记录')
        elif m=='continuous_events': events(r,parse(r['comparisons'])['watermark'],int(r['days']))
        elif m=='cluster': cluster(r,parse(r['comparisons'])['watermark'],'固定训练中心；120个验证样本')
        elif m=='recluster':
            if r['comparisons']:
                for c in parse(r['comparisons'])['watermark']: recluster(r,c)
            else:
                c={k:parse(r[k]) if k in ['original_external','candidate_external','partition'] else r[k]
                   for k in ['pair','reference_start','candidate_start','original_external','candidate_external','partition']}
                recluster(r,c)
        elif m=='training':
            v=parse(r['metrics']);a,b=v['represented'],v['watermarked']
            classification=r['dataset'] in ['D23','D24']
            key='macro_f1' if classification else 'rmse'
            if key not in a: key='rmse_mm_day'
            val=100*(a[key]-b[key]) if classification else b[key]-a[key]
            add(51 if classification else 52,r['dataset'],r['method'],key,
                '百分点' if classification else 'mm/day',val,before=a[key],after=b[key],
                condition='干净测试集；模型随机种子='+r['model_seed'],origin=r['model_record'],
                repeat=r['repeat'],n=a.get('n',''),note='水印训练数据重新训练；与固定模型结果分开')
        elif m=='training_use':
            v=parse(r['phases'])['test'];a,b=v['metrics'][1:3]
            add(52,'D19',r['method'],'rmse','mm/day',b['rmse']-a['rmse'],
                before=a['rmse'],after=b['rmse'],condition='ECGMetadata独立适配；干净测试集',
                origin=r['source_record'],repeat=r['repeat'],n=v['indices_count'])


def stats(primary):
    p='reports/rp1_interface_expansion_v1/statistics_by_field.csv'
    manifest=jr('reports/rp1_experiment2_completion_v1/statistics_recovery.json')
    assert manifest['status']=='complete'
    groups=defaultdict(list);counts=Counter();seen=set();origins=defaultdict(set)
    def consume(rows,origin):
        for r in rows:
            identity=tuple(r[k] for k in ['dataset','method','repeat','scope','field'])
            assert identity not in seen,identity
            seen.add(identity);counts[r['dataset']]+=1;origins[r['dataset']].add(origin)
            mean0,meanw=float(r['represented_mean']),float(r['watermarked_mean'])
            var0,varw=float(r['represented_variance']),float(r['watermarked_variance'])
            for key,a,b in [('mean',mean0,meanw),('variance',var0,varw)]:
                stored=r.get('watermark_'+key+'_delta',r.get(key+'_change'))
                assert math.isclose(b-a,float(stored),rel_tol=1e-9,abs_tol=1e-12)
            groups[(r['dataset'],r['method'],r['scope'],r['field'],r['unit'])].append(
                (mean0,meanw,var0,varw,int(r['n']),int(r['repeat'])))
    for d in manifest['datasets']:
        file=source(d['file']);assert hashlib.sha256(file.read_bytes()).hexdigest()==d['sha256']
        with gzip.open(file,'rt',encoding='utf-8',newline='') as f:consume(csv.DictReader(f),d['file'])
    consume(cr(p),p)
    pairs={(key[0],key[1]) for key in groups}
    expected={(r['dataset'],r['method']) for r in primary}
    assert pairs==expected and len(pairs)==639
    primary_map={(r['dataset'],r['method']):r for r in primary}
    summary=[]
    for (d,m,scope,field,unit),vv in sorted(groups.items()):
        assert len(vv)==3 and {v[5] for v in vv}=={0,1,2}
        a=np.array(vv)
        row=dict(dataset=d,method=m,scope=scope,field=field,unit=unit,
                 mean_before=float(a[:,0].mean()),mean_after=float(a[:,1].mean()),
                 variance_before=float(a[:,2].mean()),variance_after=float(a[:,3].mean()),
                 scoring_n=sorted(set(int(v) for v in a[:,4])),records=3,
                 primary_group=primary_map[d,m]['display_group'])
        for key,i,j in [('mean',0,1),('variance',2,3)]:
            delta=a[:,j]-a[:,i]
            row.update({key+'_signed_change':float(delta.mean()),
                        key+'_abs_change':float(np.abs(delta).mean()),
                        key+'_abs_min':float(np.abs(delta).min()),key+'_abs_max':float(np.abs(delta).max())})
        summary.append(row)
    # Detailed repeated statistics remain in compressed source CSVs; one
    # compact summary avoids duplicating long parameter strings per field.
    writecsv('statistics_summary.csv',summary)
    summary_index=[];folder=OUT/'statistics';folder.mkdir(exist_ok=True)
    for d in sorted(counts):
        rr=[r for r in summary if r['dataset']==d]
        summary_index.append(dict(dataset=d,methods=len({r['method'] for r in rr}),
                                  fields=len({r['field'] for r in rr}),field_records=counts[d],
                                  summary_rows=len(rr),sources=sorted(origins[d]),file=f'statistics/{d}.md'))
        lines=[f'# {d}：逐字段均值与方差保持','',
               '对照为X0→Xw。前后值为各凭据得分的均值；变化量先逐凭据计算绝对值，再报告均值及最小—最大值。范围不是置信区间。不同字段和范围不能合并排名。','',
               '[返回统计量总表](../statistics.md) · [全部字段数值CSV](../statistics_summary.csv)','']
        sections=defaultdict(list)
        for r in rr:sections[(r['scope'],r['field'],r['unit'])].append(r)
        for (scope,field,unit),ss in sections.items():
            lines += [f'## {field} · {scope}','',f'均值单位：{unit}；方差单位为其平方。','',
                table(['方法','均值：无水印→水印后','均值绝对变化','均值变化范围','方差：无水印→水印后','方差绝对变化','方差变化范围','有效值数','条件组'],
                    [[r['method'],f"{fmt(r['mean_before'])} → {fmt(r['mean_after'])}",r['mean_abs_change'],
                      f"{fmt(r['mean_abs_min'])} 至 {fmt(r['mean_abs_max'])}",
                      f"{fmt(r['variance_before'])} → {fmt(r['variance_after'])}",r['variance_abs_change'],
                      f"{fmt(r['variance_abs_min'])} 至 {fmt(r['variance_abs_max'])}",','.join(map(str,r['scoring_n'])),
                      f"[{r['primary_group']}](../../rp1_numeric_comparison_v1/experiment2_tasks.md#{r['primary_group']})"] for r in ss]),'']
        (folder/f'{d}.md').write_text('\n'.join(lines)+'\n')
    writecsv('statistics_index.csv',summary_index)
    lines=['# 实验二：数据统计量保持结果','',
           f'已恢复全部22个数据集、639个方法—数据集组合的均值和方差结果，共{sum(counts.values()):,}条逐字段、逐凭据、分范围记录。没有重新嵌入水印。','',
           '旧618个组合由既有成品复算，新增21个组合直接复用已有明细。统计量在完整验证数组及可修改范围分别计算，与任务评分分母不一定相同。','',
           '<a id="E2-23"></a>','','## E2-23：每个字段的均值保持','',
           '比较 `abs(μw−μ0)`，单位与原字段相同；越小表示均值变化越小。','',
           '<a id="E2-24"></a>','','## E2-24：每个字段的方差保持','',
           '比较 `abs(vw−v0)`，总体方差使用 `ddof=0`；单位为原字段单位的平方。','',
           '## 按数据集查看完整数值','',table(['数据集','方法数','字段数','逐次字段记录','结果表'],
               [[r['dataset'],r['methods'],r['fields'],r['field_records'],f"[查看]({r['file']})"] for r in summary_index]),'',
           '[全部字段汇总CSV](statistics_summary.csv) · [恢复计算与来源记录](../rp1_experiment2_completion_v1/statistics_recovery.json) · [返回实验二结果表](../../docs/RP1_Experiment2_Defined_Results.md)','']
    (OUT/'statistics.md').write_text('\n'.join(lines)+'\n')
    return dict(field_records=sum(counts.values()),pairs=len(pairs),methods=len({m for d,m in pairs}),
                summary_rows=len(summary),datasets=len(counts))


def aggregates():
    groups=defaultdict(list)
    keys=['definition_id','dataset','method','metric','unit','comparison','scope','condition','value_kind']
    for r in ROWS: groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for kk,rr in groups.items():
        row=dict(zip(keys,kk)); scalar=row['value_kind']=='per_record'
        if not scalar: assert len(rr)==1, (kk,len(rr))
        row.update(change_mean=float(np.mean([r['change'] for r in rr])) if scalar else None,
                   change_min=min(r['minimum'] for r in rr),change_max=max(r['maximum'] for r in rr),
                   before_mean=float(np.mean([r['before'] for r in rr])) if all(r['before'] is not None for r in rr) else None,
                   after_mean=float(np.mean([r['after'] for r in rr])) if all(r['after'] is not None for r in rr) else None,
                   records=len(rr) if scalar else '',
                   scoring_n=sorted(set(str(r['scoring_n']) for r in rr)),
                   sources=sorted(set(r['source'] for r in rr)),
                   primary_groups=sorted(set(r.get('primary_comparison_group','') for r in rr if r.get('primary_comparison_group'))),
                   normal_in_support=sorted(set(str(r['normal_in_support']) for r in rr if 'normal_in_support' in r)),
                   note='；'.join(sorted(set(r['note'] for r in rr if r['note']))))
        result.append(row)
    return sorted(result,key=lambda r:(r['definition_id'],r['dataset'],r['scope'],r['condition'],r['metric'],r['method']))


def result_pages(defs, ag):
    categories=[('scientific',25,45,'科学计算与信号指标'),
                ('supplementary',46,52,'异常检测、聚类和重新训练')]
    for filename,lo,hi,title in categories:
        lines=[f'# 实验二：{title}结果', '',
            '对照为 `X0→Xw`。变化值的含义见对应指标定义；不同用途、字段、评分范围和输入不能直接合成排名。', '',
            '均值和范围来自现有重复记录；范围不是置信区间。仅保留范围的历史记录，均值显示“—”，不以区间中点代替。科学输出只报告前后差异，不把差异基准0解释为原始科学量。', '',
            '[返回结果总表](../../docs/RP1_Experiment2_Defined_Results.md) · [逐次结果CSV](measurements.csv) · [汇总CSV](summaries.csv)', '']
        for i in range(lo,hi+1):
            did=f'E2-{i:02}'; definition=defs[i-1]
            lines += [f'<a id="{did}"></a>', '', f'## {did} {definition["use"]}', '',
                      '**指标：** '+definition['metric_and_formula'], '',
                      '**数值方向：** '+definition['direction'], '']
            selected=[r for r in ag if r['definition_id']==did]
            parts=defaultdict(list)
            for r in selected: parts[(r['dataset'],r['scope'],r['condition'],r['metric'],r['unit'])].append(r)
            if i in [23,24]: lines += ['目前可读取的逐字段明细仅覆盖新增21个方法—数据集组合；旧22份统计量明细文件缺失，不将这些缺失项记为0。','']
            for (dataset,scope,condition,metric,unit),rr in parts.items():
                lines += [f'### {dataset} · {metric}', '', f'评分范围：`{scope}`；{condition or "同一用途的已有成品"}；变化量单位：{unit}。', '']
                heads=['方法']+([] if filename=='scientific' else ['无水印值','水印后值'])+['变化均值','变化最小值','变化最大值','评分数量','记录数','主任务条件组']
                lines.append(table(heads,
                    [[r['method']]+([] if filename=='scientific' else [r['before_mean'],r['after_mean']])+[r['change_mean'],r['change_min'],r['change_max'],
                      ', '.join(r['scoring_n']),r['records'],
                      '、'.join(f'[{g}](../rp1_numeric_comparison_v1/experiment2_tasks.md#{g})' for g in r['primary_groups']) or '单独输入／另列条件'] for r in rr]))
                lines.append('')
                if i in [46,47]:
                    lines += [table(['方法','可修改范围中的正常记录数（不等于实际修改数）'],
                                    [[r['method'],', '.join(r['normal_in_support']) or '未记录'] for r in rr]),'']
            if not selected: lines += ['尚无可核实的数值结果。','']
        (OUT/(filename+'.md')).write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    defs=cr('reports/rp1_experiment2_metric_definitions/metric_definitions.csv')
    primary=cr('reports/rp1_selection_tables_v3/user_results.csv')
    assert len(defs)==52 and len(primary)==639
    scientific(defs,primary)
    supplementary()
    statistics=stats(primary)
    # Keep the primary comparison conditions alongside results only where the
    # exact saved record (or preserved same-primary scientific table) matches.
    by_record={p:r for r in primary for p in parse(r['source_records'],[])}
    by_pair={(r['dataset'],r['method']):r for r in primary}
    for r in ROWS:
        i=int(r['definition_id'][-2:])
        p=by_record.get(r.get('original_record')) or by_record.get(r['source'])
        if p is None and i in [23,24,35,38,39,40,41,42,43,44,45]:
            p=by_pair.get((r['dataset'],r['method']))
        if p:
            for key in ['information_bits','coded_bits','auxiliary_bytes','reference_access',
                        'modified_fraction','parameters','ber_mean','native_accept_all','constraints_all']:
                r['primary_'+key]=p[key]
            r['primary_comparison_group']=p['display_group']
    ag=aggregates()
    writecsv('measurements.csv',ROWS)
    writecsv('summaries.csv',ag)
    writecsv('primary_tasks.csv',primary)
    writecsv('recomputed_array_pairs.csv',RECOVERY)
    result_pages(defs,ag)
    coverage=[]
    for i,d in enumerate(defs,1):
        did=f'E2-{i:02}'
        if i<=22:
            ds=d['use'][:3];rr=[r for r in primary if r['dataset']==ds]
            matched=[r for r in rr if ds!='D04' or r['task_metric']=='mhw_membership_change_fraction']
            n=len(matched);methods=n; datasets=1
            link=f'../reports/rp1_numeric_comparison_v1/experiment2_tasks.md#{ds}'
            status='已有数值表'
            note='同一数据集按比较条件分表；参见原表参数与BER'
            if ds=='D04':
                n=methods=32
                link='../reports/rp1_experiment2_defined_results_v1/scientific.md#E2-25'
                note='32种方法的MHW配对结果；原主任务总表中ECGMetadata的DHW记录另行保留'
        else:
            rr=[r for r in ag if r['definition_id']==did]
            n=len(rr);methods=len({r['method'] for r in rr});datasets=len({r['dataset'] for r in rr})
            filename='statistics' if i<=24 else 'scientific' if i<=45 else 'supplementary'
            link=f'../reports/rp1_experiment2_defined_results_v1/{filename}.md#{did}'
            status='已整理数值表' if n else '缺结果'
            note='仅表示有结果；各用途方法数、输入与评分范围见分表'
            if i<=24:
                status='全范围结果已恢复';note='22个数据集、639个组合；完整验证数组与可修改范围分别计算'
                n=statistics['summary_rows'];methods=statistics['methods'];datasets=22
            if i==25: note='32种方法；ECGMetadata由保存的前后预测数组补齐MHW配对结果'
            if i==32: note='代表方法验证：4种方法、3个流域；不表示31种兼容方法均完成连续事件验证'
            if i==51: note='代表方法验证：Forest与HIGGS各4种方法；不是全部方法的重新训练'
            if i==52: note='代表方法验证：CAMELS共5种方法，ECGMetadata只有一次凭据'
        coverage.append(dict(definition_id=did,use=d['use'],metric=d['metric_and_formula'],
                             datasets=datasets,methods=methods,result_rows=n,status=status,result=link,note=note))
    writecsv('definition_result_index.csv',coverage)
    counts=Counter(r['dataset'] for r in primary)
    mainlines=['# RP1 实验二：指标定义与实验结果对应表','',
        '更新：2026-11-02。**已有实验结果，现在按52条指标定义整理为可直接阅读的结果表。** 52条包括交叉解释同一用途的条目，不代表52个独立实验。', '',
        '[指标定义](RP1_Experiment2_Metric_Definitions.md) · [52条对应关系CSV](../reports/rp1_experiment2_defined_results_v1/definition_result_index.csv) · [本轮对应核查与补充计算](../reports/rp1_experiment2_completion_v1/alignment_report.md)', '',
        '## 1. 先看哪些表','',
        table(['内容','当前结果','阅读入口'],[
            ['固定模型与主任务','22个数据集、639个已评价方法—数据集组合；按现有256个比较条件分表','[全部主任务数值](../reports/rp1_numeric_comparison_v1/experiment2_tasks.md)'],
            ['科学计算与信号指标','12个数据集；每项用途分别列方法、变化量、范围和评分范围','[科学结果](../reports/rp1_experiment2_defined_results_v1/scientific.md)'],
            ['异常检测、聚类、重新训练','分别展示AP、FPR、ARI和干净测试集任务得分','[补充任务结果](../reports/rp1_experiment2_defined_results_v1/supplementary.md)'],
            ['均值与方差保持',f"22个数据集、639个组合；{statistics['field_records']:,}条逐字段、逐凭据、分范围记录，已恢复完整数值",'[逐字段结果](../reports/rp1_experiment2_defined_results_v1/statistics.md)']]),'',
        '主任务表保留无水印得分、水印后得分、任务变化、BER及比较条件。科学计算表中的RMSE是两个计算输出的差异；没有真实目标的用途，不把它解释成任务准确率。', '',
        '## 2. 三个数值示例','',
        '以下示例帮助读表，不能据此跨数据集排名，也不构成“可用／不可用”判定。','']
    examples=[]
    for ds,method in [('D15','QIM'),('D03','QIM'),('D25','NSHGW')]:
        r=next(r for r in primary if r['dataset']==ds and r['method']==method)
        before=float(r['task_before_mean']);after=float(r['task_after_mean'])
        label,unit={'D15':('宏F1','百分点'), 'D03':('RMSE','%'), 'D25':('坡度变化RMSE','度')}[ds]
        examples.append([ds+' '+r['dataset_name'],method,label,
                         before if ds!='D25' else '输出差异指标，无单个基准量',after,
                         f"{float(r['loss_mean']):.6g} {unit}",
                         f"{float(r['loss_min']):.6g} 至 {float(r['loss_max']):.6g}"])
    mainlines += [table(['数据集','方法','主指标','无水印值','水印后值／输出差异','变化均值','变化范围'],examples),'',
        'Hydraulic的QIM结果表示宏F1由1降至约0.953159，下降约4.68411个百分点。Bike的负变化表示RMSE略降。DEM的0.232882度是坡度计算输出变化的RMSE，不是坡度本身。','',
        '## 3. 与全部52条定义逐项对应','',
        '“方法数”只表示该用途有记录的方法数，不表示它们具有相同消息量、修改范围或任务输入。科学结果按评分范围分表，不能把可修改范围与完整验证集合的结果直接比较。','']
    for title,lo,hi in [('主任务',1,22),('统计量保持',23,24),('科学计算与信号指标',25,45),('其他任务',46,52)]:
        mainlines += ['### '+title,'',table(['编号','用途','方法数','结果状态','结果表'],
            [[r['definition_id'],r['use'],r['methods'],r['status'],f"[查看]({r['result']})"] for r in coverage[lo-1:hi]]),'']
    mainlines += ['## 4. 本轮补齐内容与覆盖边界','',
        f'- 复用639项主任务结果；整理科学计算、异常检测、聚类和重新训练结果。',
        f'- 对PDEBench、ERA5和CAMELS的{len(RECOVERY)}份既有水印数组与无水印对照复算指定科学指标；没有重新嵌入、训练、检测或运行攻击。',
        f'- 从现存逐记录科学输出恢复{len(RANGE_RESTORATIONS)}项方法—指标—评分范围的逐次得分与均值，均已核对原最小—最大值；不是用区间中点补写均值。',
        f"- 旧618个组合的139,926条统计量明细已由保存成品复算，与新增21个组合的4,662条合并；现在639个组合均有均值、方差结果。", 
        '- 补齐ECGMetadata的MHW配对输出变化，OISST的MHW、DHW分别覆盖32种方法；原主任务总表的DHW登记不改写。',
        '- 异常检测的正常记录覆盖、聚类初始化、重新训练的模型随机种子保留在CSV；不同输入不合并平均。',
        '- 修正CAMELS连续事件的汇总分组：ECGMetadata在3个流域上的单次结果分别报告，不能合并成同一输入的3次重复。',
        '- 连续事件和重新训练保留既定代表方法范围：CAMELS连续事件4种方法，Forest/HIGGS重新训练各4种，CAMELS重新训练5种。它们有对应结果，但不是全方法实验。',
        '- PTB-XL的分类与全范围波形评价使用2,158条符合模型要求的记录；QRS计算使用2,198条数值记录，分别列分母，不把两者当作相同评分范围。',
        '- 这些表整理的是数值变化，不新增统一的用途可用阈值，不按“通过次数”排名。','',
        '[科学与补充任务逐次结果](../reports/rp1_experiment2_defined_results_v1/measurements.csv) · [逐字段统计汇总](../reports/rp1_experiment2_defined_results_v1/statistics_summary.csv) · [来源与复算记录](../reports/rp1_experiment2_defined_results_v1/source_manifest.json)','']
    (ROOT/'docs/RP1_Experiment2_Defined_Results.md').write_text('\n'.join(mainlines))
    manifest=dict(created='2026-11-02',sources=SOURCES,
                  computation='Existing-result extraction plus saved-array metric recomputation; no new embedding/training/detection/attack',
                  primary_rows=len(primary),primary_datasets=len(counts),definitions=len(defs),
                  numeric_measurements=len(ROWS),numeric_summary_rows=len(ag),recomputed_array_pairs=len(RECOVERY),
                  statistics_field_records=statistics['field_records'],statistics_pairs=statistics['pairs'],
                  restored_scientific_metric_ranges=len(RANGE_RESTORATIONS),
                  duplicate_anomaly_entries_removed=len(DEDUPLICATED),
                  coverage=coverage)
    (OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['sources','coverage']},ensure_ascii=False),flush=True)


if __name__=='__main__': main()
