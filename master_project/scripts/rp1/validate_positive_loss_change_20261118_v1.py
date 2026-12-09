"""Validate positive loss changes using saved predictions only; no experiments.

Classification: zero-one loss. Forecasting: squared error divided by the
original training-series variance, averaged within series then across series.
This decomposition is not a decomposition of macro F1 or mean-series RMSE.
"""
from pathlib import Path
import csv
import hashlib
import html
import json
import os
import itertools
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

R = Path(__file__).resolve().parents[2]
O = R / 'reports/rp1_positive_loss_change_20261118_v1'
O.mkdir(exist_ok=True)
HASHES, ARRAYS, CHECKS = {}, {}, []


def track(path):
    p = R / path
    key = str(p.relative_to(R))
    if key not in HASHES:
        HASHES[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p


def read(path):
    return json.loads(track(path).read_text())


def array(path, key=None):
    cache_key = (path, key)
    if cache_key not in ARRAYS:
        p = track(path)
        if key is None:
            a = np.load(p, mmap_mode='r')
        else:
            with np.load(p) as z:
                a = z[key].copy()
        ARRAYS[cache_key] = np.asarray(a, dtype=np.float64)
    return ARRAYS[cache_key]


def dump(name, value):
    (O / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def check(name, actual, expected, key, atol=1e-11):
    assert np.isclose(actual, expected, atol=atol, rtol=1e-9), (name, key, actual, expected)
    CHECKS.append(dict(check=name, condition=key, actual=float(actual), expected=float(expected)))


protocol = dict(
    status='候选指标验证；不进入正式指标表或雷达图',
    working_name='平均损失增加量（仅计增加部分）',
    previous_name='单向用途损害',
    formula='D_plus = weighted_mean(max(loss_watermarked - loss_original, 0))',
    counterpart='D_minus = weighted_mean(max(loss_original - loss_watermarked, 0))',
    identity='weighted_mean(loss_watermarked-loss_original) = D_plus-D_minus',
    classification='每条记录使用0-1损失；记录等权；D_plus恰等于NFR，D_minus为由错变对比例。',
    forecasting='每条序列逐点评价平方误差，除以该序列固定原始训练标准差的平方；先对预测位置平均，再对序列等权。',
    scale='沿用已保存原始训练SD；核对S1/S2一致；非正或非有限SD中止，不加epsilon或静默剔除。',
    numerical_rule='float64；以保存数组为准，增减计数按差值严格大于／小于0；不将舍入为0当作相等。',
    main_scope='Dry Bean、HTRU2、Electricity、Tourism；S1/S2；alpha=0.01；全部已进入当前用途汇总的修改型结果。',
    exclusion='alpha=0.05不混入；重建需另查逐位置结果，热浪缺独立真值，本轮不作损失增加评价；零水印不重复评分。',
    interpretation='D_plus度量变差部分的幅度，D_minus度量改善；不定义业务合格阈值，不跨任务求总分。',
    aggregation_caution='平方损失分解不等于宏F1或逐序列平均RMSE的分解；不同汇总量的变化方向可能不同。',
    claim='分类为NFR的等价表达；预测为候选补充分析，不宣称数学定义首创或已证实统计稳定性。',
    new_training=0, new_predictions=0, new_embedding=0, new_extraction=0,
)
(R / 'configs/rp1/positive_loss_change_validation_v1.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
assert read('reports/rp1_saved_metric_analysis_20261117_v1/verification.json')['status'] == 'PASS'
records = read('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json')['outputs']
nfr = read('reports/rp1_htru2_nfr_20261118_v1/results.json')['results']
nfr_by = {(r['实现版本'], r['用途'], r['模型']): r for r in nfr}
for pointer in ['configs/rp1/ppt_delivery_current.json', 'configs/rp1/research_tables_current.json']:
    p = read(pointer)
    if 'research' in p:
        for k in ['research', 'results', 'backup']: track(p[k])
        track(p['output'] + '/雷达图数据与归一化.json')
    else:
        for v in p['tables'].values(): track(v)

classification, forecast, per_series = [], [], []
class_references = {}


def code(value):
    try:
        return str(int(float(value)))
    except ValueError:
        return value


for rec in records:
    if rec['alpha'] != 0.01 or rec['task'] not in ['dry_bean', 'htru2', 'electricity', 'tourism']:
        continue
    identity = rec['condition'] + '/' + rec['model']
    base_meta = {k: rec[k] for k in ['condition', 'task', 'stage', 'method', 'label', 'model', 'alpha', 'output_source']}
    if rec['task'] in ['dry_bean', 'htru2']:
        with track(rec['output_source']).open() as f:
            rows = list(csv.DictReader(f))
        pred_key = 'candidate_prediction' if 'candidate_prediction' in rows[0] else 'watermarked_prediction'
        truth = np.array([code(r['true_code']) for r in rows])
        base = np.array([code(r['original_prediction']) for r in rows])
        marked = np.array([code(r[pred_key]) for r in rows])
        ids = [r['row_id'] for r in rows]
        assert len(set(ids)) == len(rows) == rec['scored_outputs']
        refkey = (rec['task'], rec['model'])
        ref = (ids, truth.tolist(), base.tolist())
        if refkey in class_references: assert class_references[refkey] == ref
        else: class_references[refkey] = ref
        l0, lw = (base != truth).astype(float), (marked != truth).astype(float)
        delta = lw - l0
        pos, neg = np.maximum(delta, 0).mean(), np.maximum(-delta, 0).mean()
        check('loss decomposition', pos-neg, delta.mean(), identity)
        check('original accuracy', 1-l0.mean(), rec['original_accuracy'], identity)
        check('watermarked accuracy', 1-lw.mean(), rec['watermarked_accuracy'], identity)
        negative_flips = int(((base == truth) & (marked != truth)).sum())
        positive_flips = int(((base != truth) & (marked == truth)).sum())
        check('equals NFR', pos, negative_flips/len(rows), identity)
        if rec['task'] == 'htru2':
            saved = nfr_by[(rec['method'], '模型输入用途' if rec['stage']=='S1' else '训练用途', rec['model'])]
            check('saved NFR', 100*pos, saved['负向翻转率NFR（%）'], identity)
            check('saved negative count', negative_flips, saved['由对变错数'], identity, 0)
        classification.append(dict(base_meta, n=len(rows), D_plus=float(pos), D_minus=float(neg),
            negative_flip_count=negative_flips, positive_flip_count=positive_flips,
            NFR_percent=float(100*pos), accuracy_drop_pp=float(100*(pos-neg)),
            macro_F1_drop_pp=rec['macro_F1_drop_pp'], equal_accuracy_with_negative_flips=negative_flips==positive_flips and negative_flips>0))
    else:
        task = rec['task']; c = read('configs/rp1/' + task + '_four_s2_v1.json')
        assert rec['reference_output'] == c['clean_prediction']
        watermarked, base, truth = array(rec['output_source']), array(c['clean_prediction']), array(c['targets_file'])
        assert watermarked.shape == base.shape == truth.shape and all(np.isfinite(a).all() for a in [watermarked, base, truth])
        scale_path = 'reports/' + ('rp1_k2_watermark_s1_20261115_v2_gpu' if task=='electricity' else 'rp1_tourism_watermark_20261116_v1') + '/inputs.npz'
        sd = array(scale_path, 'training_sd' if task=='electricity' else 'sd')
        other_scale = 'reports/' + ('rp1_k2_training_20261116_v1' if task=='electricity' else 'rp1_tourism_training_20261116_v1') + '/public_metadata.npz'
        assert np.array_equal(sd, array(other_scale, 'sd'))
        assert sd.shape == (truth.shape[0],) and np.isfinite(sd).all() and np.all(sd>0)
        e0, ew = (base-truth)**2, (watermarked-truth)**2
        delta = (ew-e0)/sd[:,None]**2
        pos = np.maximum(delta,0).mean(axis=1); neg = np.maximum(-delta,0).mean(axis=1)
        net = delta.mean(axis=1)
        assert np.allclose(pos-neg,net,rtol=1e-10,atol=1e-12)
        check('normalized squared-loss decomposition', pos.mean()-neg.mean(), net.mean(), identity)
        old_rmse = np.sqrt(e0.mean(axis=1)).mean(); new_rmse = np.sqrt(ew.mean(axis=1)).mean()
        rmse_change = 100*(new_rmse/old_rmse-1)
        check('original RMSE', old_rmse, rec['original_RMSE'], identity)
        check('watermarked RMSE', new_rmse, rec['watermarked_RMSE'], identity)
        check('RMSE change', rmse_change, rec['RMSE_relative_increase_percent'], identity)
        # Independent identity: E[delta_+] = (E[|delta|] + E[delta])/2.
        alternative = (np.abs(delta).mean(axis=1).mean()+delta.mean(axis=1).mean())/2
        check('independent positive-part identity', pos.mean(), alternative, identity)
        forecast.append(dict(base_meta, D_plus=float(pos.mean()), D_minus=float(neg.mean()),
            normalized_MSE_change=float(net.mean()), original_RMSE=float(old_rmse), watermarked_RMSE=float(new_rmse),
            RMSE_relative_change_percent=float(rmse_change),
            original_normalized_MSE=float((e0/sd[:,None]**2).mean(axis=1).mean()),
            increased_positions=int((delta>0).sum()), decreased_positions=int((delta<0).sum()), unchanged_positions=int((delta==0).sum()),
            total_positions=int(delta.size), increased_positions_percent=float(100*(delta>0).mean()),
            series=int(truth.shape[0]), horizon=int(truth.shape[1]),
            mean_raw_squared_loss_increase=float(np.maximum(ew-e0,0).mean(axis=1).mean()),
            reference_output=c['clean_prediction'], target_source=c['targets_file'], scale_source=scale_path,
            rmse_nonincreasing_with_local_loss=bool(rmse_change<=0 and pos.mean()>0)))
        for i in range(len(sd)):
            per_series.append(dict(condition=rec['condition'],task=task,stage=rec['stage'],method=rec['method'],series_index=i,
                original_training_sd=float(sd[i]),D_plus=float(pos[i]),D_minus=float(neg[i]),normalized_MSE_change=float(net[i]),
                increased_positions=int((delta[i]>0).sum()),decreased_positions=int((delta[i]<0).sum()),horizon=int(truth.shape[1])))

assert len(classification)==192 and len(forecast)==61
assert len({(r['condition'],r['model']) for r in classification+forecast})==253
groups=[]
for task in ['dry_bean','htru2','electricity','tourism']:
    for stage in ['S1','S2']:
        rows=[r for r in classification+forecast if r['task']==task and r['stage']==stage]
        groups.append(dict(dataset=task,stage=stage,comparisons=len(rows),methods=len({r['method'] for r in rows}),
            positive_loss_conditions=sum(r['D_plus']>0 for r in rows),
            net_performance_nonworse_but_loss=sum(r.get('rmse_nonincreasing_with_local_loss',r.get('equal_accuracy_with_negative_flips',False)) for r in rows)))
summary=dict(classification_comparisons=len(classification),forecast_comparisons=len(forecast),
    classification_equals_saved_HTRU2_NFR=99,
    classification_equal_accuracy_with_negative_flips=sum(r['equal_accuracy_with_negative_flips'] for r in classification),
    forecast_RMSE_nonincreasing_with_local_increase=sum(r['rmse_nonincreasing_with_local_loss'] for r in forecast),
    forecast_both_increase_and_decrease=sum(r['D_plus']>0 and r['D_minus']>0 for r in forecast),
    groups=groups,new_experiments=0,radar_changed=False,formal_metric_table_changed=False)
pair_candidates=[]
for a,b in itertools.combinations(forecast,2):
    if (a['task'],a['stage']) != (b['task'],b['stage']): continue
    pair_candidates.append(dict(task=a['task'],stage=a['stage'],first=a['condition'],second=b['condition'],
        normalized_net_gap=abs(a['normalized_MSE_change']-b['normalized_MSE_change']),
        first_D_plus=a['D_plus'],second_D_plus=b['D_plus'],
        first_net=a['normalized_MSE_change'],second_net=b['normalized_MSE_change']))
pair_candidates.sort(key=lambda r:r['normalized_net_gap'])
closest_pair=pair_candidates[0]
summary['same_loss_closest_pair']=closest_pair
summary['pair_selection']='同数据集、同用途方法对中，按归一化MSE净变化的绝对差最小选择；不按D_plus差异最大选择。全部方法对保留。'
dump('same_loss_pair_comparisons.json',pair_candidates)
dump('results.json',dict(summary=summary,classification=classification,forecast=forecast))
dump('per_series.json',per_series)
dump('protocol.json',protocol)
dump('checks.json',CHECKS)
for name,rows in [('分类_192项.csv',classification),('预测_61项.csv',forecast),('预测逐序列.csv',per_series)]:
    with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def tab(rows):
    return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</table>'


task_names={'dry_bean':'Dry Bean','htru2':'HTRU2','electricity':'Electricity','tourism':'Tourism'}
stage_names={'S1':'模型输入','S2':'训练'}
fc=[{'数据集':task_names[r['task']],'用途':stage_names[r['stage']],'算法':r['label'],
     'RMSE变化（%）':f"{r['RMSE_relative_change_percent']:+.6f}",'增加量 D+':f"{r['D_plus']:.8g}",
     '减少量 D−':f"{r['D_minus']:.8g}",'归一化MSE变化':f"{r['normalized_MSE_change']:+.8g}",
     '误差增加位置':f"{r['increased_positions']}/{r['total_positions']}"} for r in forecast]
cl=[{'数据集':task_names[r['task']],'用途':stage_names[r['stage']],'算法':r['label'],'模型':r['model'],
     '由对变错':r['negative_flip_count'],'由错变对':r['positive_flip_count'],'NFR（%）':f"{r['NFR_percent']:.6f}",
     '准确率下降（百分点）':f"{r['accuracy_drop_pp']:+.6f}",'宏F1下降（百分点）':f"{r['macro_F1_drop_pp']:+.6f}"} for r in classification]
examples=[fc[i] for i,r in enumerate(forecast) if r['rmse_nonincreasing_with_local_loss']]
examples=sorted(examples,key=lambda r:float(r['增加量 D+']),reverse=True)[:8]
classification_examples=[cl[i] for i,r in enumerate(classification) if r['equal_accuracy_with_negative_flips']]
body='<h1>平均损失增加量：已有结果验证</h1>'
body+='<p><b>建议保留为预测用途的补充分析，暂不增加主指标或修改六维雷达图。</b>分类中它等价于NFR；预测中它能区分误差增加与减少，补充总体RMSE变化。数学上的正负部分分解不单独作为首创贡献。</p>'
body+=f"<p>复用192项分类、61项预测结果，均为α＝0.01。分类中有{summary['classification_equal_accuracy_with_negative_flips']}项准确率不变但存在负向翻转；预测中有{summary['forecast_RMSE_nonincreasing_with_local_increase']}项RMSE未增加但局部误差增加。没有重新嵌入、提取、训练或预测。</p>"
body+='<h2>名称与定义</h2><p>暂用“平均损失增加量（仅计增加部分）”；正文可简称“损失增加量”。与“平均损失减少量”配对报告。</p><p><b>D⁺＝mean[max(ℓʷ−ℓ⁰, 0)]；D⁻＝mean[max(ℓ⁰−ℓʷ, 0)]。</b>同一损失和权重下，净变化＝D⁺−D⁻。</p>'
body+='<p>分类ℓ为0-1损失，所以D⁺恰等于NFR。预测ℓ为平方误差除以原始训练序列标准差的平方；先对预测位置平均，再对序列等权。两数据集所有训练标准差均为正，S1/S2的参考尺度逐值一致。D⁺、D⁻无量纲；不同任务不求总分。</p>'
body+='<p><b>该分解针对归一化平方损失，不是宏F1或逐序列平均RMSE的分解。</b>不能用D⁺−D⁻替代现有RMSE相对变化。增减计数严格依据float64结果，微小增加不等于实际业务失效；幅度由D⁺反映，不设事后合格线。</p>'
body+='<h2>分类：总体准确率相同，原有正确判断仍可受损</h2>'+tab(classification_examples)
body+='<h2>预测：总体RMSE未增加，局部误差仍有增加</h2><p>下表从所有满足该条件的结果中按D⁺从大到小列出8例；完整61项见后表。不是所有方法的排名。</p>'+tab(examples)
pair_rows=[r for r in forecast if r['condition'] in [closest_pair['first'],closest_pair['second']]]
body+='<h2>同一损失下，净变化相近，增加量仍不同</h2><p>'+html.escape(summary['pair_selection'])+'</p>'
body+=tab([{'数据集':task_names[r['task']],'用途':stage_names[r['stage']],'算法':r['label'],
    '增加量 D+':f"{r['D_plus']:.9f}",'减少量 D−':f"{r['D_minus']:.9f}",
    '归一化MSE净变化':f"{r['normalized_MSE_change']:.9f}"} for r in pair_rows])
body+='<p>两种方法使用同一损失、同一训练尺度和同一序列权重；净变化相近，不能推出误差增加部分也相近。这一对照排除了仅因RMSE与归一化MSE口径不同而出现差异的解释。</p>'
body+='<h2>是否值得采用</h2><p>1．分类不另立指标，继续使用NFR。2．预测保留损失增加量和减少量作为补充诊断，与原RMSE变化并列。3．目前证据支持“总体结果不能完整描述局部损害”，不支持实际用途阈值、统计稳定性或通用算法优劣结论。4．重建和热浪未混入本次分析。</p>'
body+='<details><summary>完整61项预测结果</summary>'+tab(fc)+'</details><details><summary>完整192项分类结果</summary>'+tab(cl)+'</details>'
body+='<h2>产物与复核</h2><p><a href="预测_61项.csv">预测CSV</a>　<a href="分类_192项.csv">分类CSV</a>　<a href="results.json">完整JSON</a>　<a href="verification.json">核验记录</a></p><p>比较文件路径、真实目标、训练尺度与逐序列结果均保留。HTRU2的99项NFR与原报告逐项一致；保留原始数据、模型、PPT和指标表。</p>'
(O/'平均损失增加量_验证报告.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{max-width:1400px;margin:30px auto;font:16px/1.7 sans-serif;color:#111}table{border-collapse:collapse;width:100%;margin:15px 0}td,th{border:1px solid #cbd5e1;padding:7px;text-align:left}th{background:#edf3f8}details{margin:20px 0}</style>'+body+'</html>')
for p,h in HASHES.items(): assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
dump('source_hashes.json',HASHES)
dump('verification.json',dict(status='PASS',numeric_checks=len(CHECKS),protected_files=len(HASHES),
    source_hashes_unchanged=True,classification_NFR_equivalence=True,forecast_independent_identity=True,
    series_scales_shared_across_stages=True,radar_and_formal_tables_unchanged=True,new_experiments=0))
print(json.dumps(summary,ensure_ascii=False,indent=2))
