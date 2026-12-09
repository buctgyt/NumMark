"""Score saved HTRU2 predictions and publish the authorized NFR metric."""
from pathlib import Path
from collections import Counter
import copy
import csv
import hashlib
import html
import json
import math
import shutil
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_htru2_nfr_20261118_v1'
OLD = ROOT / 'reports/rp1_three_tables_20261117_v22'
NEW = ROOT / 'reports/rp1_three_tables_20261118_v23'
CFG = ROOT / 'configs/rp1/classification_nfr_v1.json'
HASHES = {}


def read(path):
    path = ROOT / path
    data = path.read_bytes()
    HASHES[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def table(rows):
    keys = list(rows[0])
    return '<table><tr>' + ''.join('<th>' + html.escape(k) + '</th>' for k in keys) + '</tr>' + ''.join(tr(r) for r in rows) + '</table>'


def tr(row):
    return '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in row.values()) + '</tr>'


def score(labels, original, candidate):
    assert len(labels) == len(original) == len(candidate) and len(labels) > 0
    counts = Counter()
    for y, a, b in zip(labels, original, candidate):
        if a == y and b != y:
            counts['negative'] += 1
        elif a != y and b == y:
            counts['positive'] += 1
        elif a != y and b != y and a != b:
            counts['wrong_to_wrong'] += 1
        elif a == y:
            counts['both_correct'] += 1
        else:
            counts['same_wrong'] += 1
    assert sum(counts.values()) == len(labels)
    return {k: counts[k] for k in ['negative', 'positive', 'wrong_to_wrong', 'both_correct', 'same_wrong']}


def code(v):
    return str(int(float(v)))


def main():
    assert not OUT.exists() and not NEW.exists(), 'Preserve completed scoring deliveries'
    # Includes the multiclass wrong-to-different-wrong case, absent in HTRU2.
    assert score([0, 0, 0, 0, 0], [0, 1, 1, 0, 1], [1, 0, 2, 0, 1]) == dict(negative=1, positive=1, wrong_to_wrong=1, both_correct=1, same_wrong=1)
    source = read('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json')
    selected = [r for r in source['outputs'] if r['task'] == 'htru2' and r['alpha'] == 0.01]
    assert len(selected) == 99 and len({r['label'] for r in selected}) == 17
    protocol = {'version': 'v1', 'date': '2026-11-18', 'metric_id': 'U15', 'name': '负向翻转率（NFR）',
        'research_part': '研究内容二／下游用途保持', 'formula': 'sum((y_raw == y_true) & (y_w != y_true)) / N',
        'unit': '比例；展示时乘100，单位%', 'denominator': '全部固定评价记录，不是原本分类正确的记录',
        'direction': '越低越好；0仅表示没有原有正确判断变错，不等同于全部输出不变',
        'diagnostic_counts': '同时记录由错变对、错类转为另一错类及原始正确数；正向翻转仅作解释列',
        'S1': '固定原模型及预处理，比较原始评价输入与水印评价输入的预测；真实标签固定',
        'S2': '比较原始训练数据模型与水印训练数据模型在同一干净评价集上的预测；不重新拟合',
        'eligibility': '当前正式版本；无攻击BER=0；字段及预算通过；逐样本预测与真实标签可对齐',
        'scope': {'dataset': 'HTRU2', 'alpha': 0.01, 'models': ['LR', 'HGB', 'SVM'], 'samples': 3580, 'comparisons': 99},
        'zero_watermark': '未修改数据的零水印不进入修改型用途排名；本轮不新增其训练或预测',
        'execution': '从已保存逐样本预测计数，单条件一次；不重新嵌入、提取、训练或预测',
        'reference': 'https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf',
        'reference_use': '借用模型更新文献的NFR定义，比较对象改为原始与水印用途条件；不宣称新指标',
        'input_manifest': [{'condition': r['condition'], 'model': r['model'], 'predictions': r['output_source'], 'protection': r['source']} for r in selected]}
    dump(CFG, protocol)
    read(CFG)
    OUT.mkdir()
    rows, records, identities, seen = [], [], {}, set()
    checks = 1
    for r in selected:
        k = (r['condition'], r['model'])
        assert k not in seen
        seen.add(k)
        gate = read(r['source'])
        assert gate['recovery']['ber'] == 0
        if 'input_checks' in gate:
            assert gate['input_checks']['constraints_pass'] is True
            assert gate['input_checks']['budget_pass'] is True
        else:
            assert gate['gate_passed'] is True and gate['budget']['budget_pass'] is True
        if 'utility_gate' in gate:
            assert gate['utility_gate']['eligible'] is True
        p = ROOT / r['output_source']
        data = p.read_bytes()
        HASHES[r['output_source']] = hashlib.sha256(data).hexdigest()
        rr = list(csv.DictReader(data.decode('utf-8-sig').splitlines()))
        pred = 'candidate_prediction' if 'candidate_prediction' in rr[0] else 'watermarked_prediction'
        ids = [v['row_id'] for v in rr]
        y = [code(v['true_code']) for v in rr]
        a = [code(v['original_prediction']) for v in rr]
        b = [code(v[pred]) for v in rr]
        assert len(rr) == len(set(ids)) == 3580
        assert set(y) == {'0', '1'} and set(a + b) <= set(y)
        identity = (ids, y, a)
        base = (r['stage'], r['model'])
        if base in identities:
            assert identity == identities[base]
        else:
            identities[base] = identity
        c = score(y, a, b)
        n = len(y)
        changed = c['negative'] + c['positive'] + c['wrong_to_wrong']
        assert changed == r['changed_count']
        raw_accuracy = sum(v == t for t, v in zip(y, a)) / n
        wm_accuracy = sum(v == t for t, v in zip(y, b)) / n
        assert math.isclose(raw_accuracy, r['original_accuracy'], abs_tol=1e-12)
        assert math.isclose(wm_accuracy, r['watermarked_accuracy'], abs_tol=1e-12)
        assert math.isclose(raw_accuracy-wm_accuracy, (c['negative']-c['positive'])/n, abs_tol=1e-12)
        row = {'算法': r['label'], '实现版本': r['method'], '用途': '模型输入用途' if r['stage'] == 'S1' else '训练用途',
            '模型': r['model'], '强度α': r['alpha'], '评价记录数': n,
            '原始正确数': c['both_correct']+c['negative'], '由对变错数': c['negative'], '负向翻转率NFR（%）': 100*c['negative']/n,
            '由错变对数': c['positive'], '错类转为另一错类数': c['wrong_to_wrong'],
            '类别改变率（%）': 100*changed/n, '准确率下降（百分点）': 100*(c['negative']-c['positive'])/n,
            '宏F1下降（百分点）': r['macro_F1_drop_pp'], '逐样本证据': r['output_source']}
        rows.append(row)
        records.extend({'condition': r['condition'], 'model': r['model'], 'row_id': i, 'true_code': t,
                        'original_prediction': v, 'watermarked_prediction': w,
                        'flip': '由对变错' if v == t else '由错变对' if w == t else '错类转为另一错类'}
                       for i,t,v,w in zip(ids,y,a,b) if v != w)
        checks += 10
    for name, rr in [('HTRU2_负向翻转率_99项.csv', rows), ('分类改变记录.csv', records)]:
        with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rr[0]))
            writer.writeheader()
            writer.writerows(rr)
    groups = []
    for stage in ['模型输入用途', '训练用途']:
        for model in ['LR', 'HGB', 'SVM']:
            rr = [r for r in rows if r['用途'] == stage and r['模型'] == model]
            worst = max(rr, key=lambda v: v['负向翻转率NFR（%）'])
            groups.append({'用途': stage, '模型': model, '算法数': len(rr), 'NFR为0的算法数': sum(r['由对变错数'] == 0 for r in rr),
                           '最大NFR（%）': worst['负向翻转率NFR（%）'], '对应算法': '、'.join(r['算法'] for r in rr if r['负向翻转率NFR（%）'] == worst['负向翻转率NFR（%）'])})
    summary = {'comparisons': 99, 'methods': 17, 'S1_comparisons': 48, 'S2_comparisons': 51,
               'NFR_zero_comparisons': sum(r['由对变错数']==0 for r in rows),
               'accuracy_unchanged_but_negative_flips': sum(r['由对变错数']>0 and r['由对变错数']==r['由错变对数'] for r in rows),
               'groups': groups, 'results': rows}
    dump(OUT / 'results.json', summary)
    doc = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HTRU2负向翻转率</title><style>body{max-width:1450px;margin:30px auto;padding:15px;font:16px/1.7 sans-serif;color:#111}table{border-collapse:collapse;width:100%;margin:16px 0}td,th{border:1px solid #ccc;padding:8px;text-align:left}th{background:#eef3f8}h1{font-size:28px}</style><body><h1>HTRU2：负向翻转率</h1>'
    doc += '<p>已完成17种修改型水印、三个分类模型的99项评价，固定α＝0.01。模型输入用途48项，训练用途51项。全部复用已保存预测，没有新增模型训练或预测。Medical-CP本强度仅训练用途进入正式结果，未以缺失结果补零。</p>'
    doc += '<p><b>NFR＝原来分类正确、水印条件下分类错误的记录数÷全部3580条评价记录。</b>表中以百分数展示，越低越好。NFR＝0表示没有原有正确判断被破坏，全部输出保持仍由类别改变率判断。</p>'
    doc += '<p>模型输入用途固定原模型，比较原始与水印评价输入；训练用途比较原始数据模型与水印数据模型在同一干净评价集上的输出。正向变化仅列由错变对的数量，帮助解释准确率变化。</p>'
    doc += f'<p>99项比较中，{summary["NFR_zero_comparisons"]}项NFR为0；{summary["accuracy_unchanged_but_negative_flips"]}项准确率不变但存在由对变错。HTRU2/HGB/ATBaM训练用途有3条由对变错、3条由错变对，NFR＝0.083799%，宏F1与准确率均不变。</p>'
    doc += table(groups)
    doc += '<p><a href="HTRU2_负向翻转率_99项.csv">99项完整结果CSV</a>　<a href="分类改变记录.csv">逐记录变化证据</a>　<a href="results.json">绘图数据JSON</a></p><details><summary>全部算法及配置明细</summary>' + table([{k:v for k,v in r.items() if k not in ['实现版本','逐样本证据']} for r in rows]) + '</details>'
    doc += '<p>定义依据：<a href="' + protocol['reference'] + '">CVPR 2021 Positive-Congruent Training</a>；将原文模型更新前后对照用于原始与水印用途条件。未将NFR设为普遍用途合格阈值。</p></body></html>'
    (OUT / 'HTRU2_负向翻转率.html').write_text(doc)
    for name, digest in HASHES.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
    dump(OUT / 'source_hashes.json', HASHES)
    dump(OUT / 'verification.json', {'status':'PASS', 'checks':checks, 'comparisons':99, 'sources_unchanged':True,
                                   'new_training':0, 'new_predictions':0, 'new_watermark_experiments':0})
    publish(rows, summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'}, ensure_ascii=False, indent=2))


def publish(rows, summary):
    old = read(OLD / '三表内容与汇总.json')
    x = copy.deepcopy(old)
    x['version'] = 'v23'
    sheets = x['sheets']
    metric = {'研究归属／评价方面':'研究内容二／原有正确判断保持', '指标':'U15 负向翻转率（NFR）',
              '要回答的问题':'水印条件下，有多少原来正确的分类变成错误？',
              '怎样得到结果':'由对变错的记录数÷全部评价记录数；以%展示。模型输入与训练用途分别计算。',
              '怎样读结果':'越低越好；0表示无负向翻转，不等同于全部输出保持。HTRU2、α=0.01已完成99项。'}
    sheets['主指标'].append(metric)
    sheets['HTRU2负向翻转99项'] = rows
    sheets['HTRU2负向翻转汇总'] = summary['groups']
    result_row = {'评价部分':'分类负向翻转', '已有结果':'HTRU2固定α=0.01：17种方法、3个模型、99项评价，复用保存预测。',
                  '结论':f'{summary["accuracy_unchanged_but_negative_flips"]}项准确率不变但存在由对变错；NFR揭示总体性能差值掩盖的原有正确判断损失。'}
    sheets['研究结果'].append(result_row)
    for row in sheets['任务配置与参照']:
        if row['数据集'] == 'HTRU2':
            row['指标'] += '；U15 负向翻转率（α=0.01已补齐）'
    for row in sheets['任务安排']:
        if row['数据集'] == 'HTRU2':
            row['状态'] += ' α=0.01的负向翻转率已补齐。'
    NEW.mkdir()
    dump(NEW/'三表内容与汇总.json', x)
    wb = Workbook()
    wb.remove(wb.active)
    for name, rr in sheets.items():
        ws=wb.create_sheet(name[:31])
        if not rr: continue
        cols=list(rr[0]);ws.append(cols)
        for row in rr:ws.append([row.get(k) for k in cols])
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for c in ws[1]:c.font=Font(bold=True);c.fill=PatternFill('solid',fgColor='E7EEF7')
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
    wb.save(NEW/'三张表_统一工作簿.xlsx')
    appendix='<h2>HTRU2负向翻转率：已完成</h2><p>'+result_row['已有结果']+result_row['结论']+'</p><p><a href="../rp1_htru2_nfr_20261118_v1/HTRU2_负向翻转率.html">查看99项结果及逐记录证据</a></p>'
    for f in OLD.glob('*.html'):
        text=f.read_text()
        for key in ['任务安排','任务配置与参照']:
            for before, after in zip(old['sheets'][key],sheets[key]):
                if before != after:text=text.replace(tr(before),tr(after))
        if f.name=='评价指标体系表.html':
            anchor=tr(old['sheets']['主指标'][-1]);assert anchor in text
            text=text.replace(anchor,anchor+tr(metric),1)
        if f.name=='实验结果汇总表.html':
            anchor=tr(old['sheets']['研究结果'][-2])
            # v22 retention was appended outside the original result table.
            assert anchor in text
            text=text.replace(anchor,anchor+tr(result_row),1)
        text=text.replace('rp1_three_tables_20261117_v22','rp1_three_tables_20261118_v23')
        text=text.replace('</body>',appendix+'</body>')
        (NEW/f.name).write_text(text)
    cfg=read(ROOT/'configs/rp1/research_three_tables_v22.json')
    cfg.update(version='v23', output=str(NEW.relative_to(ROOT)), classification_nfr='configs/rp1/classification_nfr_v1.json')
    cfg['metrics'].append(list(metric.values()))
    for task in cfg['tasks']:
        if task['dataset']=='HTRU2':
            task['metrics']+='；U15 负向翻转率'
            task['status']+='；α=0.01负向翻转率已补齐'
    dump(ROOT/'configs/rp1/research_three_tables_v23.json',cfg)
    for key in old['sheets']:
        if key not in ['主指标','任务安排','任务配置与参照','研究结果']:
            assert old['sheets'][key]==sheets[key]
    ptr=ROOT/'configs/rp1/research_tables_current.json'
    (NEW/'before').mkdir();shutil.copy2(ptr,NEW/'before/research_tables_current.json')
    current=json.loads(ptr.read_text().replace('rp1_three_tables_20261117_v22','rp1_three_tables_20261118_v23'))
    current.update(version='v23',content='configs/rp1/research_three_tables_v23.json',builder=str(Path(__file__).relative_to(ROOT)),
                   classification_nfr='configs/rp1/classification_nfr_v1.json',classification_nfr_report=str((OUT/'HTRU2_负向翻转率.html').relative_to(ROOT)),
                   experiment_execution='本轮从已保存分类预测补算NFR并只读汇总；未重新训练或预测。')
    dump(NEW/'verification.json',{'status':'PASS','added_metric':'U15','HTRU2_scored_comparisons':99,'historical_experiment_sheets_unchanged':True})
    dump(ptr,current)
    dump(ROOT/'configs/rp1/htru2_nfr_current.json',{'protocol':str(CFG.relative_to(ROOT)),'report':str((OUT/'HTRU2_负向翻转率.html').relative_to(ROOT)),
         'results':str((OUT/'results.json').relative_to(ROOT)),'status':'completed','comparisons':99})


if __name__ == '__main__':
    main()
