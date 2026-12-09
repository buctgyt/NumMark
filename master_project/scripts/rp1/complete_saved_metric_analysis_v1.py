"""Analyze saved arrays/results only. No watermark, model, or task executors imported."""
from pathlib import Path
import csv
import hashlib
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

R = Path(__file__).resolve().parents[2]
O = R / 'reports/rp1_saved_metric_analysis_20261117_v1'
O.mkdir(exist_ok=True)
SOURCES, CACHE = {}, {}
FIELDS, INPUTS, OUTPUTS, COSTS, CHECKS, EXCLUDED = [], [], [], [], [], []

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def track(p):
    p = R / p
    key = str(p.relative_to(R))
    if key not in SOURCES:
        SOURCES[key] = digest(p)
    return p

def read(p):
    return json.loads(track(p).read_text())

def array(p, key=None):
    p = track(p)
    if key is None:
        return np.load(p, mmap_mode='r')
    with np.load(p) as z:
        return z[key].copy()

def save(name, obj):
    (O / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def csvout(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (O / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def check(name, actual, expected, source, atol=1e-10, rtol=1e-9):
    ok = bool(np.isclose(actual, expected, atol=atol, rtol=rtol))
    CHECKS.append(dict(check=name, actual=float(actual), expected=float(expected), source=source, passed=ok))
    assert ok, (name, actual, expected, source)

FIG = read('reports/rp1_stage_figures_20261117_v4/绘图数据与来源.json')['figures']
RULES = read('configs/rp1/research_three_tables_v21.json')
read('configs/rp1/metric_test_rules_v4_1.json')
read('configs/rp1/scpw_gahsw_task_scope_20261117.json')
INVPATH = 'reports/rp1_metric_figure_audit_20261117_v1/耗时记录明细.csv'
with track(INVPATH).open(encoding='utf-8-sig') as f:
    INVENTORY = list(csv.DictReader(f))
CAP = {r['method']: r for r in read('configs/rp1/htru2_capacity_v1.json')['methods']}
AUDIT = {r['method']: r for r in read('reports/rp1_htru2_parameter_audit_20261115_v1/audit_details.json')}

def context(task, stage, region=''):
    key = (task, stage, region)
    if key in CACHE:
        return CACHE[key]
    if task in ('htru2', 'dry_bean'):
        base = 'reports/rp1_k1_baselines_20261114/' + task + '/data/'
        path = base + ('test.npz' if stage == 'S1' else 'train.npz')
        x = array(path, 'x')
        sd = array(base + 'train.npz', 'x').std(axis=0, ddof=0)
        ids = array(path, 'row_id')
        valid = None
        task_config = read('configs/rp1/k1_remaining_v7.json')['datasets'][task]['config']
        names = read(task_config)['data']['features']
    elif task in ('electricity', 'tourism'):
        c = read('configs/rp1/' + task + '_four_s2_v1.json')
        if stage == 'S1':
            path = 'reports/' + ('rp1_k2_watermark_s1_20261115_v2_gpu' if task == 'electricity' else 'rp1_tourism_watermark_20261116_v1') + '/inputs.npz'
            x = array(path, 'history').T
            sd = array(path, 'training_sd' if task == 'electricity' else 'sd')
            valid = None
        else:
            path = c['train_file']
            x = array(path).T
            meta = 'reports/' + ('rp1_k2_training_20261116_v1' if task == 'electricity' else 'rp1_tourism_training_20261116_v1') + '/public_metadata.npz'
            sd = array(meta, 'sd')
            valid = (np.arange(x.shape[0])[:, None] < array(c['lengths_file'])[None, :]) if task == 'tourism' else None
        ids = None
        names = ['series_' + str(i) for i in range(x.shape[1])]
    elif task == 'weekly':
        path = 'reports/rp1_k3_reconstruction_20261115_v1/baseline/observations.npy'
        x = array(path)
        meta = 'reports/rp1_k3_reconstruction_20261115_v1/baseline/receiver_metadata.npz'
        sd = array(meta, 'sd')
        names = ['grid_' + str(i) for i in array(meta, 'sensor_grid')]
        valid = ids = None
    elif task == 'daily':
        path = 'reports/rp1_k4_mhw_20261115_v1/inputs/' + region + '/arrays.npz'
        x, sd = array(path, 'original'), array(path, 'sd')
        names = ['grid_' + str(i) for i in array(path, 'grid')]
        valid = ids = None
    else:
        raise ValueError(task)
    CACHE[key] = (x, sd, valid, names, ids, path)
    return CACHE[key]

def condition_record(source):
    p = R / source
    if p.is_dir():
        p = p / 'result.json'
    elif p.name != 'result.json' and (p.parent / 'result.json').exists():
        p = p.parent / 'result.json'
    return str(p.relative_to(R)), read(p)

def find_forecast_record(row):
    found = [r for r in INVENTORY if r['算法或条件'] == row['实现'] and r['强度'] and float(r['强度']) == row['α']]
    assert len(found) == 1, (row, len(found))
    source, rec = condition_record(found[0]['来源'])
    if not rec.get('utility'):
        def walk(obj):
            if isinstance(obj, dict):
                yield obj
                for value in obj.values():
                    yield from walk(value)
            elif isinstance(obj, list):
                for value in obj:
                    yield from walk(value)
        candidates = [d for d in walk(read(row['来源'])) if d.get('method') == row['实现'] and d.get('alpha') == row['α'] and d.get('utility')]
        assert len(candidates) == 1, (row, len(candidates))
        assert candidates[0]['recovery'] == rec['recovery']
        rec = dict(rec, utility=candidates[0]['utility'])
    return source, rec

def measure_input(meta, rec, carrier, y, names=None):
    task, stage, region = meta['task'], meta['stage'], meta.get('region', '')
    x, sd, valid, field_names, ids, original = context(task, stage, region)
    if names is not None:
        field_names = names
    assert x.shape == y.shape and x.shape[1] == len(sd), (meta, x.shape, y.shape)
    assert np.isfinite(y).all() and np.isfinite(x).all()
    if valid is not None:
        assert np.array_equal(x[~valid], y[~valid]), 'padding changed'
    frows = []
    for j in range(x.shape[1]):
        a = np.asarray(x[:, j], dtype=np.float64)
        b = np.asarray(y[:, j], dtype=np.float64)
        if valid is not None:
            a, b = a[valid[:, j]], b[valid[:, j]]
        assert len(a) > 0
        delta = b - a
        dm = float(delta.mean())
        # Stable variance difference, including shifts smaller than a raw mean's ULP.
        dc = delta - dm
        dv = float(2 * np.mean((a - a.mean()) * dc) + np.mean(dc * dc))
        var = float(a.var(ddof=0))
        mse = float(np.mean(delta * delta))
        nchanged = int(np.count_nonzero(delta))
        if sd[j] == 0:
            assert nchanged == 0
        r = dict(condition=meta['condition'], field=field_names[j], n=len(a), reference_sd=float(sd[j]),
                 raw_mean=float(a.mean()), mean_delta=dm, raw_variance=var, variance_delta=dv,
                 mse=mse, modified_cells=nchanged, modified_fraction=nchanged / len(a),
                 normalized_mean_change=abs(dm) / sd[j] if sd[j] > 0 else None,
                 normalized_variance_change=abs(dv) / sd[j]**2 if sd[j] > 0 else None,
                 normalized_mse=mse / sd[j]**2 if sd[j] > 0 else None)
        frows.append(r)
    pos = [r for r in frows if r['reference_sd'] > 0]
    nrmse = float(np.sqrt(np.mean([r['normalized_mse'] for r in pos])))
    weighted = float(np.sqrt(sum(r['normalized_mse'] * r['n'] for r in pos) / sum(r['n'] for r in pos)))
    checks = rec.get('input_checks', rec.get('budget', {}))
    old = checks.get('nrmse', checks.get('nrmse_all_fields_train_sd', rec.get('nrmse')))
    if old is not None:
        expected = weighted if task == 'tourism' and stage == 'S2' else nrmse
        check('NRMSE matches historical aggregation', expected, old, meta['source'])
    total = sum(r['n'] for r in frows)
    changed = sum(r['modified_cells'] for r in frows)
    if checks.get('modified_cells') is not None:
        check('modified cells', changed, checks['modified_cells'], meta['source'], atol=0, rtol=0)
    r = dict(meta, original=original, carrier=carrier, scored_cells=total, fields=len(frows),
             nonconstant_fields=len(pos), BER=float(rec['recovery']['ber']),
             information_bits=int(rec['recovery']['information_bits']),
             U01_nrmse_field_equal=nrmse, historical_nrmse=old,
             historical_aggregation='valid-cell-weighted' if task == 'tourism' and stage == 'S2' else 'field-equal',
             U02_mean_change=float(np.mean([r['normalized_mean_change'] for r in pos])),
             U03_variance_change=float(np.mean([r['normalized_variance_change'] for r in pos])),
             U04_modified_percent_field_equal=100 * float(np.mean([r['modified_fraction'] for r in frows])),
             modified_cells=changed, modified_percent_cell_weighted=100 * changed / total)
    FIELDS.extend(frows)
    INPUTS.append(r)
    costs(meta, rec)
    return r

def costs(meta, rec):
    p = (R / meta['source']).parent
    preptime = rec.get('parameter_search_seconds', rec.get('search_seconds'))
    prepsource, prepnote = '', '未记录独立准备时间；不等于0'
    if 'SCPW-k1-v8' == meta['method']:
        prepsource = 'reports/rp1_k1_scpw_20261115_v8/native_key_search/' + meta['task'] + '/' + meta['stage'] + '/result.json'
        preptime = read(prepsource)['seconds']
        prepnote = '原生密钥搜索；同载体三档强度共用，不均摊或重复累计'
    elif preptime is not None:
        prepsource, prepnote = meta['source'], '原生参数搜索；与注册单独记录'
    elif meta['method'].startswith('Medical-CP'):
        prepnote = 'PSO预拟合产物存在，单独耗时未记录；不能把嵌入调用当完整建立成本'
    else:
        prepnote = '未单列；是否包含准备工作需按执行代码解释'
    embed = rec.get('embed_seconds', rec.get('embedding_seconds', rec.get('register_seconds')))
    extract = rec.get('extract_seconds', rec.get('extraction_seconds'))
    side = next((p / n for n in ['receiver_certificate.json', 'extraction_side.json', 'side.json', 'receiver.json'] if (p / n).is_file()), None)
    if side:
        track(side)
    no_dedicated_side = meta['method'] in ['Li-T-lattice64', 'QIM-grouped64-v2', 'ATBaM-lattice64-v1', 'Li2005-lattice64-v1']
    side_bytes = side.stat().st_size if side else (0 if no_dedicated_side else rec.get('side_bytes'))
    total = rec.get('seconds') if embed is None and extract is None else None
    scope = '历史调用计时；包含的适配、读写依原执行代码，不作跨批次纯算法排名'
    if meta['method'] == 'SCPW-k1-v8':
        scope = '嵌入调用不含GA搜索；提取含辅助文件读取'
    if 'PhiMark' in meta['method']:
        scope = '搜索、注册、提取分列；Java调用与序列化包含在相应阶段'
    if 'farfoura_robustness' in meta['source']:
        scope = 'seconds为保护流程总时间，包含嵌入、提取与检查，不能拆成两个阶段'
    manifest = next((q / 'run_manifest.json' for q in [p] + list(p.parents) if (q / 'run_manifest.json').exists() and q != R), None)
    env = {}
    if manifest:
        d = read(manifest)
        for k in ['python', 'workers', 'threads_per_worker', 'ga_threads_per_worker', 'cpu', 'platform', 'device', 'gpu']:
            if k in d:
                env[k] = d[k]
    additional = None
    if meta['task'] == 'htru2' and meta['stage'] == 'S1' and meta['method'] in AUDIT:
        additional = AUDIT[meta['method']]['cost'].get('额外完整ID登记字节')
    COSTS.append(dict(condition=meta['condition'], task=meta['task'], stage=meta['stage'], method=meta['method'],
                      preparation_seconds=preptime, preparation_source=prepsource, preparation_note=prepnote,
                      embedding_or_registration_seconds=embed, extraction_seconds=extract,
                      whole_protection_pipeline_seconds=total, timing_scope=scope,
                      receiver_file_bytes=side_bytes,
                      receiver_file=str(side.relative_to(R)) if side else '',
                      deletion_receiver_extra_ID_bytes=additional,
                      auxiliary_scope=('无独立辅助文件；密钥、记录ID、字段序、格距和算法参数由固定协议提供；0不表示接收端零依赖' if no_dedicated_side else '接收辅助文件；公共映射、任务模型、实验密钥和原始评分参照另列，不把未统计项当0'),
                      environment_record=json.dumps(env, ensure_ascii=False),
                      environment_source=str(manifest.relative_to(R)) if manifest else '未记录', source=meta['source']))

def csvcarrier(path):
    path = track(path)
    with path.open() as f:
        names = next(csv.reader(f))
    return np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64), names

def classification():
    grouped = {}
    for k, rows in FIG.items():
        if not k.startswith('分类_'):
            continue
        for r in rows:
            grouped.setdefault(r['来源'], []).append(r)
    for source, rows in grouped.items():
        v = rows[0]
        task = 'htru2' if v['数据集'] == 'HTRU2' else 'dry_bean'
        stage = 'S1' if v['用途场景'] == '模型输入用途' else 'S2'
        method = v['实现版本']
        original_source = source
        if method == 'Farfoura-rowwise64-v2':
            source = CAP[method]['source_result']
            carrier = CAP[method]['source_carrier']
            rec = read(source)
            y, names = array(carrier), None
        else:
            rec = read(source)
            p = (R / source).parent
            cp = p / ('carrier.csv' if 'completion' in source else 'watermarked/carrier.csv')
            carrier = str(cp.relative_to(R))
            y, names = csvcarrier(carrier)
            idsfile = cp.parent / 'row_ids.npy'
            assert np.array_equal(array(idsfile), context(task, stage)[4]), 'row order mismatch'
        assert rec['recovery']['ber'] == 0
        meta = dict(condition=task + '/' + stage + '/' + method + '/a0.01', task=task, stage=stage,
                    method=method, label=v['算法'], alpha=.01, zero=False, source=source)
        measure_input(meta, rec, carrier, y, names)
        for u in rows:
            path = track(u['逐样本证据'])
            with path.open() as f:
                paired = list(csv.DictReader(f))
            predkey = 'candidate_prediction' if 'candidate_prediction' in paired[0] else 'watermarked_prediction'
            def code(a):
                try:
                    return str(int(float(a)))
                except ValueError:
                    return a
            pred = np.array([code(r[predkey]) for r in paired])
            base = np.array([code(r['original_prediction']) for r in paired])
            truth = np.array([code(r['true_code']) for r in paired])
            def f1(p):
                scores = []
                for c in np.unique(truth):
                    tp = np.sum((p == c) & (truth == c))
                    den = np.sum(p == c) + np.sum(truth == c)
                    scores.append(2 * tp / den if den else 0)
                return float(np.mean(scores))
            change = int(np.count_nonzero(pred != base))
            drop = 100 * (f1(base) - f1(pred))
            check('classification F1 drop', drop, u['宏F1下降（百分点）'], str(path.relative_to(R)))
            check('classification changed count', change, u['分类标签改变数'], str(path.relative_to(R)), 0, 0)
            OUTPUTS.append(dict(meta, model=u['模型'], output_source=u['逐样本证据'],
                                performance_metric='U05' if stage == 'S1' else 'U11a',
                                macro_F1_drop_pp=drop, original_macro_F1=f1(base), watermarked_macro_F1=f1(pred),
                                original_accuracy=float(np.mean(base == truth)), watermarked_accuracy=float(np.mean(pred == truth)),
                                changed_count=change, scored_outputs=len(pred), U08_changed_percent=100 * change / len(pred)))
    print('CLASSIFICATION', len(grouped), flush=True)

def forecast():
    rows = FIG['预测_electricity_柱状图'] + FIG['预测_tourism_柱状图'] + FIG['结论_失真与用途']
    for v in rows:
        source, rec = find_forecast_record(v)
        p = (R / source).parent
        task, stage, method, alpha = v['数据集'], v['用途'], v['实现'], v['α']
        host = p / ('history.npy' if stage == 'S1' else 'train.npy')
        if not host.exists() and 'rp1_task_supplement_' in source:
            host = p / 'watermarked.npy'
        carrier = str(host.relative_to(R))
        y = array(carrier).T
        meta = dict(condition=task+'/'+stage+'/'+method+'/a'+str(alpha), task=task, stage=stage,
                    method=method, label=v['算法'], alpha=alpha, zero=False, source=source)
        measure_input(meta, rec, carrier, y)
        c = read('configs/rp1/' + task + '_four_s2_v1.json')
        u = rec['utility']
        wp = u['watermark']['path'] if 'watermark' in u else u['prediction_path']
        if (R / wp).is_dir():
            wp += '/predictions.npy'
        pred = np.asarray(array(wp), dtype=np.float64)
        base = np.asarray(array(c['clean_prediction']), dtype=np.float64)
        truth = np.asarray(array(c['targets_file']), dtype=np.float64)
        assert pred.shape == base.shape == truth.shape
        old_rmse = float(np.sqrt(np.mean((base - truth)**2, axis=1)).mean())
        new_rmse = float(np.sqrt(np.mean((pred - truth)**2, axis=1)).mean())
        delta = 100 * (new_rmse / old_rmse - 1)
        check('forecast performance change', delta, v['RMSE相对增加（%）'], source, atol=1e-5)
        per = np.sqrt(np.mean((pred - base)**2, axis=1))
        pooled = float(np.sqrt(np.mean((pred - base)**2)))
        hist = u.get('prediction_output_rmse')
        OUTPUTS.append(dict(meta, model='DeepAR', output_source=wp, reference_output=c['clean_prediction'],
                            performance_metric='U06' if stage == 'S1' else 'U11b',
                            original_RMSE=old_rmse, watermarked_RMSE=new_rmse, RMSE_relative_increase_percent=delta,
                            U07_output_RMSE_series_equal=float(per.mean()), output_RMSE_pooled=pooled,
                            historical_output_RMSE=hist, output_series=pred.shape[0], scored_outputs=int(pred.size)))
    print('FORECAST', len(rows), flush=True)

def ocean():
    for task, rows in [('weekly', FIG['重建_20种']), ('daily', FIG['热浪_20种四区域']['records'])]:
        for v in rows:
            if v['用途状态'] != '完成':
                EXCLUDED.append(dict(task=task, method=v['实现'], region=v.get('区域', ''), BER=v['BER'], source=v['来源']))
                continue
            source, rec = condition_record(v['来源'])
            p = (R / source).parent
            host = p / ('observations.npy' if task == 'weekly' else 'sst.npy')
            transposed = not host.exists() and 'rp1_task_supplement_' in source
            if transposed:
                host = p / 'watermarked.npy'
            carrier = str(host.relative_to(R))
            region = v.get('区域', '')
            meta = dict(condition=task+'/'+region+'/'+v['实现']+'/a0.01', task=task, stage='S1' if task == 'weekly' else 'S3',
                        region=region, method=v['实现'], label=v['算法'], alpha=.01, zero=False, source=source)
            saved = array(carrier)
            measure_input(meta, rec, carrier, saved.T if transposed else saved)
            if task == 'weekly':
                u = rec['utility']
                OUTPUTS.append(dict(meta, model='POD', performance_metric='U06',
                                    original_RMSE=v['原始RMSE（℃）'], watermarked_RMSE=v['水印RMSE（℃）'],
                                    RMSE_relative_increase_percent=v['RMSE相对增加（%）'],
                                    U07_output_RMSE_fixed_scope=u['output_rmse_C'], scored_outputs=u['score_cells'],
                                    output_source=source, scope='固定未观测海点；复用已保存输出评分，不重新重建'))
                check('reconstruction output RMSE', u['output_rmse_C'], v['输出变化RMSE（℃）'], source)
            else:
                check('event change ratio', 100*v['改变格点日']/v['评分格点日'], v['改变率（%）'], source)
                eventfile = p / 'utility/arrays.npz'
                basefile = 'reports/rp1_k4_mhw_20261115_v1/baseline/' + region + '/arrays.npz'
                score = array('reports/rp1_k4_mhw_20261115_v1/inputs/' + region + '/arrays.npz', 'score')
                membership = array(eventfile, 'membership')[score]
                original_membership = array(basefile, 'membership')[score]
                assert membership.shape == original_membership.shape
                check('saved event memberships changed count', np.count_nonzero(membership != original_membership), v['改变格点日'], source, 0, 0)
                check('saved event membership denominator', membership.size, v['评分格点日'], source, 0, 0)
                OUTPUTS.append(dict(meta, model='固定海洋热浪程序', performance_metric='U08',
                                    changed_count=v['改变格点日'], scored_outputs=v['评分格点日'],
                                    U08_changed_percent=v['改变率（%）'], output_source=str(eventfile.relative_to(R)),
                                    scope='保存事件归属数组逐位核对；固定格点日范围，不重新运行领域程序'))
        print(task, 'DONE', flush=True)

def zeros():
    entries = []
    for r in INVENTORY:
        s = r['来源']
        if any(n in s for n in ['CuiXu2020-', 'Zhao2024-RSD-', 'PhiMark-k1-v9', 'rp1_phimark_task_expansion_']):
            entries.append(s)
    for source in entries:
        source, rec = condition_record(source)
        p = (R / source).parent
        region = ''
        if 'rp1_phimark_task_expansion_' in source:
            cid = rec['condition']
            if cid.startswith('daily_'):
                task, stage, region = 'daily', 'S3', cid[6:]
            elif cid == 'weekly_S1':
                task, stage = 'weekly', 'S1'
            else:
                task, stage = cid.rsplit('_', 1)
            method = 'PhiMark-task-expansion-v1'
            carrier = str((p / 'carrier.npy').relative_to(R))
            y = array(carrier)
            if task in ['electricity', 'tourism']:
                y = y.T
        else:
            task, stage, method = rec['dataset'], rec['stage'], rec['method']
            if 'PhiMark' in method:
                carrier = str((p / 'carrier.npz').relative_to(R))
                y = array(carrier, 'x')
            else:
                carrier = str((p / 'watermarked/carrier.csv').relative_to(R))
                y, _ = csvcarrier(carrier)
        meta = dict(condition=task+'/'+region+'/'+stage+'/'+method+'/registration', task=task, stage=stage,
                    region=region, method=method, label=method.split('-')[0], alpha=None, zero=True, source=source)
        assert np.array_equal(context(task, stage, region)[0], y), meta
        measure_input(meta, rec, carrier, y)
    assert len(entries) == 21
    print('ZERO', len(entries), flush=True)

classification()
forecast()
ocean()
zeros()

# Join protection and use only when the frozen watermark carrier is identical.
ROB = read('reports/rp1_htru2_deletion_extension_20261117_v1/main_results.json')
JOINT = []
for r in INPUTS:
    if r['task'] != 'htru2' or r['stage'] != 'S1':
        continue
    attacks = [a for a in ROB if a['method'] == r['method'] and a['attack'] == 'delete_random']
    if not attacks:
        continue
    if not r['zero']:
        expected = CAP[r['method']]['source_carrier']
        assert digest(track(r['carrier'])) == digest(track(expected)), 'joint carrier mismatch'
        assert digest(track(expected)) == CAP[r['method']]['source_hashes'][expected], 'carrier differs from frozen joint source'
    baseline = next(a for a in ROB if a['method'] == r['method'] and a['attack'] == 'baseline')
    assert baseline['information_bits'] == r['information_bits'] and baseline['recovery']['ber'] == r['BER']
    joint = dict(r)
    joint['deletion_source'] = 'reports/rp1_htru2_deletion_extension_20261117_v1/main_results.json'
    for a in attacks:
        joint['BER_delete_' + str(round(a['level'] * 100)) + 'percent'] = a['recovery']['ber']
        check('BER denominator', a['recovery']['errors']/a['information_bits'], a['recovery']['ber'], a['source'], 0, 0)
    for u in OUTPUTS:
        if u['condition'] == r['condition']:
            joint[u['model'] + '_F1_drop_pp'] = u['macro_F1_drop_pp']
            joint[u['model'] + '_label_change_percent'] = u['U08_changed_percent']
    JOINT.append(joint)
assert len(JOINT) == 19

csvout('输入指标_逐条件.csv', INPUTS)
csvout('输入指标_逐字段.csv', FIELDS)
csvout('用途与输出指标.csv', OUTPUTS)
csvout('运行开销与辅助信息.csv', COSTS)
csvout('HTRU2_保护失真用途联合对照.csv', JOINT)
csvout('未通过条件_不补用途评分.csv', EXCLUDED)
csvout('已有结果一致性检查.csv', CHECKS)
save('analysis.json', dict(inputs=INPUTS, outputs=OUTPUTS, costs=COSTS, joint=JOINT, excluded=EXCLUDED))
save('source_manifest.json', SOURCES)
unchanged = all(digest(R / p) == h for p, h in SOURCES.items())
assert unchanged
summary = dict(status='PASS', scope='当前PPT修改型正式条件α=0.01；结论页Tourism S2 α=0.05；21个零水印注册单列',
               input_conditions=len(INPUTS), modified_conditions=sum(not r['zero'] for r in INPUTS),
               zero_conditions=sum(r['zero'] for r in INPUTS), field_rows=len(FIELDS), output_rows=len(OUTPUTS),
               joint_rows=len(JOINT), consistency_checks=len(CHECKS), source_files=len(SOURCES),
               source_files_unchanged=unchanged, new_embedding=0, new_extraction=0, new_training=0,
               new_prediction=0, new_attack=0, ppt_modified=False, historical_results_overwritten=False)
save('verification.json', summary)
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
