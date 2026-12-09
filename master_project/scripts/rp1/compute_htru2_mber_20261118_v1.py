"""Read saved BER scores, aggregate attack families equally, and publish v24 tables.

No receiver, attack generator, training, or inference is invoked.
"""
from pathlib import Path
from fractions import Fraction
import csv
import hashlib
import html
import json
import shutil

R = Path(__file__).resolve().parents[2]
O = R / 'reports/rp1_htru2_mber_20261118_v1'
O.mkdir(exist_ok=True)
HASHES = {}


def read(path):
    p = R / path
    HASHES[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def write(path, data):
    (R / path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def table(rows):
    return '<table><thead><tr>' + ''.join('<th>' + html.escape(k) + '</th>' for k in rows[0]) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in r.values()) + '</tr>' for r in rows) + '</tbody></table>'


rob_path = 'reports/rp1_htru2_deletion_extension_20261117_v1/main_results.json'
crop_path = 'reports/rp1_htru2_contiguous_retention_20261117_v1/results.json'
rob, crop = read(rob_path), read(crop_path)
for p in [rob_path.replace('main_results.json', 'verification.json'), crop_path.replace('results.json', 'verification.json')]:
    assert read(p)['status'] == 'PASS'
protocol = {
    'version': '1.0', 'metric_id': 'P13', 'name': '多攻击平均误码率（mBER）',
    'authorization': '用户同意计算mBER，并将雷达图改为嵌入耗时、mBER、最小已测保留比例、NRMSE、宏F1下降、负向翻转率六维。',
    'dataset': 'HTRU2', 'stage': 'S1', 'alpha': 0.01, 'records': 3580,
    'formula': 'mBER = (mean(BER_delete) + mean(BER_noise) + mean(BER_quantization) + mean(BER_crop)) / 4',
    'attack_grids': {
        'delete_random': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95],
        'noise': [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        'quantization': [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1],
        'crop_records_center': [90, 80, 70, 60, 50, 40, 30, 20, 10],
    },
    'strength_semantics': '删除为删去记录比例；噪声与量化沿用保存实验的强度定义和参考尺度；连续截取为目标保留百分比，原存盘行序居中截取。',
    'weights': '四类攻击各占1/4；每类内部固定档位等权。不直接对33项混合平均。',
    'baseline': '不计无攻击／完整数据基线。',
    'BER': '提取水印与原始水印在对应位置上不一致的比特数，占原始水印总比特数的比例；擦除位计错。',
    'missing_rule': '任何攻击档位缺失、重复或评分不一致均中止发布，不跳过或填零。',
    'comparison': '相同数据、攻击网格和既有固定配置；32位和64位标注区分。比较限定于这些攻击类型、强度与接收器版本，不代表所有攻击。',
    'interpretation': '越低，固定攻击集合下的平均误码越少；不是单次完整恢复概率，不另设合格线。保留各类均值与逐强度结果。',
    'zero_watermark': '三种零水印单列；CuiXu2020存在特征退化证据，其低BER不证明鉴别能力，不参与性能排名。',
    'sources': [rob_path, crop_path], 'new_experiments': 0, 'new_extractions': 0,
}
write('configs/rp1/htru2_mber_v1.json', protocol)
grids = protocol['attack_grids']
methods = list(dict.fromkeys(r['method'] for r in rob))
assert len(methods) == 19 and set(methods) == {r['method'] for r in crop}
baseline = {r['method']: r for r in rob if r['attack'] == 'baseline'}
crop_baseline = {r['method']: r for r in crop if r['attack'] == 'baseline'}
details, summary = [], []
for method in methods:
    base = baseline[method]
    bits = base['information_bits']
    # Both saved baselines reference the same carrier result and recover the same payload.
    assert base['source'] == crop_baseline[method]['source']
    assert base['recovery']['ber'] == crop_baseline[method]['recovery']['ber'] == 0
    expected = base['recovery']['extracted_bits']
    assert expected == crop_baseline[method]['recovery']['extracted_bits'] and len(expected) == bits
    means = {}
    for attack, levels in grids.items():
        rows = [r for r in (crop if attack == 'crop_records_center' else rob) if r['method'] == method and r['attack'] == attack]
        key = 'target_retained_percent' if attack == 'crop_records_center' else 'level'
        assert len(rows) == len(levels) and {r[key] for r in rows} == set(levels), (method, attack)
        values = []
        for level in levels:
            r = next(r for r in rows if r[key] == level)
            rec = r['recovery']
            assert r['zero'] == base['zero'] and r['information_bits'] == rec['information_bits'] == bits
            extracted = rec['extracted_bits']
            assert len(extracted) == bits
            errors = sum(b not in (0, 1) or b != truth for b, truth in zip(extracted, expected))
            assert errors == rec['errors'], (method, attack, level, errors, rec['errors'])
            value = Fraction(errors, bits)
            assert abs(float(value) - rec['ber']) < 1e-14
            values.append(value)
            details.append(dict(method=method, zero=base['zero'], information_bits=bits, attack=attack,
                                level=level, errors=errors, ber=float(value),
                                weight=1 / (4 * len(levels)), source=r['source']))
        means[attack] = sum(values, Fraction()) / len(values)
    exact = sum(means.values(), Fraction()) / 4
    summary.append(dict(method=method, zero=base['zero'], information_bits=bits, conditions=33,
                        means={k: float(v) for k, v in means.items()}, mBER=float(exact), exact_mBER=str(exact),
                        baseline_source=base['source'],
                        note='特征退化，单列诊断，不据此排名' if method.startswith('CuiXu') else ''))
assert len(details) == 627 and sum(not r['zero'] for r in summary) == 16
for row in summary:
    independent = sum(r['ber'] * r['weight'] for r in details if r['method'] == row['method'])
    assert abs(independent - row['mBER']) < 1e-14
write(str((O / 'summary.json').relative_to(R)), summary)
write(str((O / 'conditions.json').relative_to(R)), details)
for name, rows in [('逐条件BER.csv', details), ('mBER与四类攻击均值.csv', [
    dict(method=r['method'], zero=r['zero'], information_bits=r['information_bits'], mBER=r['mBER'], **r['means'], note=r['note']) for r in summary])]:
    with (O / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

display = [{'算法': r['method'], '类型': '零水印' if r['zero'] else '修改型', '信息位': r['information_bits'],
            '删除平均BER': round(r['means']['delete_random'], 6), '噪声平均BER': round(r['means']['noise'], 6),
            '量化平均BER': round(r['means']['quantization'], 6), '截取平均BER': round(r['means']['crop_records_center'], 6),
            'mBER': round(r['mBER'], 6), '说明': r['note'] or '固定33项攻击条件'} for r in summary]
intro = '<h1>HTRU2多攻击平均误码率（mBER）</h1><p>已完成19种方法的计算：16种修改型、3种零水印，每种33项保存结果，共627项；没有重新嵌入、提取或训练。</p><p><b>mBER＝（删除平均BER＋噪声平均BER＋量化平均BER＋连续截取平均BER）÷4。</b>四类攻击等权；每类内部按固定强度档位等权。无攻击基线不参与平均，数值越低表示这组攻击下平均误码越少。</p><p>HTRU2模型输入载体，3580条记录，α＝0.01；修改型SelfID为32位，其余64位。三种零水印均为32位，单列展示。CuiXu2020存在特征退化，不能根据其低BER推断鉴别能力。</p>'
body = intro + '<h2>16种修改型方法</h2>' + table([r for r in display if r['类型'] == '修改型'])
body += '<h2>零水印单列</h2>' + table([r for r in display if r['类型'] == '零水印'])
body += '<h2>计算规则</h2><p>删除10%—90%（每10%一档）及95%，共10档；噪声、量化各7档；连续截取保留90%—10%，共9档。保留原始BER，不截断到0.5，不翻转消息。最小已测保留比例仍回答BER＝0的恢复边界，与平均BER分别解释。mBER取决于固定攻击集合，不将不同网格的分数直接混用。</p><p>六维雷达图只展示16种修改型；Farfoura缺少独立嵌入时间，保留空值；SCPW的密钥搜索与嵌入计时分列。坐标缩放只用于展示，不以雷达面积评分。</p>'
(O / 'HTRU2_mBER结果.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{max-width:1350px;margin:30px auto;font:16px/1.65 sans-serif;color:#000}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5e1;padding:7px;text-align:left}th{background:#edf3f8}</style>' + body + '</html>')

# Publish new table versions; preserve prior tables, result arrays, and all experiments.
old = 'reports/rp1_three_tables_20261118_v23'
new = 'reports/rp1_three_tables_20261118_v24'
shutil.copytree(R / old, R / new, dirs_exist_ok=True)
d = read(old + '/三表内容与汇总.json')
metric = {'研究归属／评价方面': '研究内容一／综合鲁棒性', '指标': 'P13 多攻击平均误码率（mBER）',
          '要回答的问题': '在固定的多类攻击下，平均有多少消息位恢复错误？',
          '怎样得到结果': '先对每类攻击的固定强度档位求BER均值，再对删除、噪声、量化、连续截取四类均值等权平均；不计无攻击。',
          '怎样读结果': '越低越好；HTRU2每种33项。逐类均值同时保留；不是完整恢复概率，不设合格线。'}
d['sheets']['主指标'].insert(2, metric)
d['sheets']['HTRU2多攻击mBER'] = display
d['sheets']['HTRU2多攻击627项'] = details
conclusion = {'评价部分': '多攻击综合鲁棒性', '已有结果': 'HTRU2：19种方法，每种33项，共627项保存结果；四类攻击等权。',
              '结论': 'mBER与逐类均值并列，综合反映删除、噪声、量化和连续截取影响；单一删除强度的BER不能替代该汇总。'}
d['sheets']['研究结果'].append(conclusion)
d['version'] = 'v24'; d['new_experiments_by_builder'] = 0
write(new + '/三表内容与汇总.json', d)
cfg = read('configs/rp1/research_three_tables_v23.json')
cfg['version'] = 'v24'; cfg['output'] = new; cfg['metrics'].insert(2, list(metric.values()))
cfg['mBER'] = {'protocol': 'configs/rp1/htru2_mber_v1.json', 'report': str((O / 'HTRU2_mBER结果.html').relative_to(R))}
write('configs/rp1/research_three_tables_v24.json', cfg)
for p in (R / new).glob('*.html'):
    content = p.read_text().replace('rp1_three_tables_20261118_v23', 'rp1_three_tables_20261118_v24')
    if p.name == '评价指标体系表.html':
        # Insert in the actual main metric table, directly after the attack BER row.
        target = '</tr>'; pos = content.index(target, content.index('P05 攻击后误码率')) + len(target)
        content = content[:pos] + '<tr>' + ''.join('<td>' + html.escape(str(v)) + '</td>' for v in metric.values()) + '</tr>' + content[pos:]
    if p.name == '实验结果汇总表.html':
        pos = content.index('</tr>', content.index('评价部分')) + len('</tr>')
        content = content[:pos] + '<tr>' + ''.join('<td>' + html.escape(v) + '</td>' for v in conclusion.values()) + '</tr>' + content[pos:]
    block = '<section><h2>本轮更新：mBER</h2><p>四类攻击等权，每种33项；六维雷达采用嵌入耗时、mBER、最小已测保留比例、NRMSE、宏F1下降、负向翻转率。</p><p><a href="../rp1_htru2_mber_20261118_v1/HTRU2_mBER结果.html">查看19种方法的mBER与逐类均值</a></p></section>'
    content = content.replace('</body>', block + '</body>') if '</body>' in content else content + block
    p.write_text(content)
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
wb = Workbook(); wb.remove(wb.active)
for name, rows in d['sheets'].items():
    ws = wb.create_sheet(name[:31])
    if not rows: continue
    ws.append(list(rows[0]))
    for row in rows:
        ws.append([json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in row.values()])
    ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]: cell.font = Font(bold=True); cell.fill = PatternFill('solid', fgColor='EDF3F8')
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = min(65, max(18, max(len(str(c.value or '')) for c in col[:20]) + 2))
        for c in col: c.alignment = Alignment(vertical='top', wrap_text=True)
wb.save(R / new / '三张表_统一工作簿.xlsx')
pointer = json.loads((R / 'configs/rp1/research_tables_current.json').read_text())
if not (O / 'previous_table_pointer.json').exists():
    write(str((O / 'previous_table_pointer.json').relative_to(R)), pointer)
pointer = json.loads(json.dumps(pointer, ensure_ascii=False).replace('rp1_three_tables_20261118_v23', 'rp1_three_tables_20261118_v24'))
pointer.update(version='v24', content='configs/rp1/research_three_tables_v24.json', builder=str(Path(__file__).relative_to(R)),
               experiment_execution='只读汇总627项已保存攻击评分计算mBER；未运行新实验。',
               mBER='configs/rp1/htru2_mber_v1.json', mBER_report=cfg['mBER']['report'])
for p, digest in HASHES.items():
    assert hashlib.sha256((R / p).read_bytes()).hexdigest() == digest, p
write(str((O / 'source_hashes.json').relative_to(R)), HASHES)
write(str((O / 'verification.json').relative_to(R)), dict(status='PASS', methods=19, modifying=16, zero=3,
      conditions=627, conditions_per_method=33, per_bit_scores_checked=627, aggregation_cross_check=True,
      same_baseline_carrier_checked=True, source_hashes_unchanged=True, new_experiments=0))
write('configs/rp1/htru2_mber_current.json', dict(protocol='configs/rp1/htru2_mber_v1.json', output=str(O.relative_to(R)), report=cfg['mBER']['report']))
write('configs/rp1/research_tables_current.json', pointer)
print(json.dumps(summary, ensure_ascii=False, indent=2))
