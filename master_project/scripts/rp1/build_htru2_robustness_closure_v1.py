"""Publish frozen robustness scores. No experiment modules or receivers are called."""
import csv
import hashlib
import json
import math
import os
from html import escape
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/rp1_closure_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_htru2_robustness_closure_20261115_v1'
SOURCE = ROOT / 'reports/rp1_farfoura_robustness_20261115_v2'
AUDIT = 'reports/rp1_htru2_zero_ber_audit_20261115_v1/HTRU2_全零BER复查.html'
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_text())

def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

DATA = read(SOURCE / 'main_results.json')
METHODS = list(dict.fromkeys(r['method'] for r in DATA))
CUI = 'CuiXu2020-k1-v7'
ATTACKS = {'delete_random': ('随机删除', 'Deleted records (%)'),
           'noise': ('高斯噪声', 'Noise SD / reference SD'),
           'quantization': ('量化舍入', 'Rounding step / reference SD')}
LEVELS = {'delete_random': [.1, .3, .5, .7, .9],
          'noise': [.001, .002, .005, .01, .02, .05, .1],
          'quantization': [.001, .002, .005, .01, .02, .05, .1]}

def label(m):
    for suffix in ['-k1-v7', '-k1-v8', '-k1-v9', '-lattice64-v1', '-lattice64']:
        m = m.replace(suffix, '')
    return m

def rows_for(m, a):
    return sorted([r for r in DATA if r['method'] == m and r['attack'] in ['baseline', a]], key=lambda r: r['level'])

assert len(DATA) == 380 and len(METHODS) == 19
assert sum(r['attack'] != 'baseline' for r in DATA) == 361
for m in METHODS:
    for a, levels in LEVELS.items():
        assert [r['level'] for r in rows_for(m, a)] == [0] + levels
for r in DATA:
    assert r['recovery']['ber'] == r['recovery']['errors'] / r['information_bits']
    assert (ROOT / r['source']).is_file()
# Preserve the complete score objects, including source references and native outputs.
(OUT / 'main_results.json').write_bytes((SOURCE / 'main_results.json').read_bytes())

SUMMARY = [
    {'攻击': '随机删除', '已有结论': '删除10%—90%的五档中，Li-T、QIM、ATBaM、Li2005、Gort2017、Hu2009、SCPW的64位BER均为0；32位SelfID、PhiMark也均为0。',
     '关键解释': 'Farfoura在删除70%、90%时BER为0.0625、0.40625；NSHGW在删除50%、70%、90%时为0.078125、0.25、0.71875。结果按原生最终信息位评分。'},
    {'攻击': '高斯噪声', '已有结论': 'QIM在噪声比例0.001、0.002、0.005时BER为0，0.01时为0.40625；Farfoura、SCPW、PhiMark在0.001时已出现误码。',
     '关键解释': '抗删除表现好不等于抗数值扰动。删除保留幸存记录的原数值，加噪直接改变承载信息的数值。'},
    {'攻击': '量化舍入', '已有结论': 'QIM在0.01时BER为0，0.02时为0.515625，0.05时又为0；Li2005从0.01时的0升至0.02时的0.984375。',
     '关键解释': '量化结果明显非单调。按实际档位报告曲线，不用一个失效阈值概括全部结果。'}
]
SCOPE = 'HTRU2的3580条评价记录；19种方法各一套固定配置，361项攻击及19项无攻击基线。修改型α=0.01，消息为32或64个原始信息位。每个条件执行一次。'
CONCLUSION = '本轮固定配置鲁棒性比较已完成。按随机删除、加噪和量化分别判断；不同算法的冗余、实际失真与辅助信息不同，本轮不合成总体优劣排名。'
CASE = 'CuiXu2020原始32位特征全0，18/19项攻击后特征未变，单列为特征退化案例。其19项攻击仍计入已完成总数，图中与其余18种方法分开。'
RULE = 'BER为提取水印与原始水印在对应位置上不一致的比特数，占原始水印总比特数的比例。采用原生完整提取流程的最终信息位；真正未返回的位计误码。'

# Rebuild all display values from the final score objects (old display_summary had stale NSHGW values).
DELETION = []
DETAIL = []
RETENTION = []
for m in METHODS:
    rs = rows_for(m, 'delete_random')
    note = '当前固定配置结果'
    if m == CUI:
        note = '特征退化案例；单独展示'
    elif m.startswith(('QIM', 'NSHGW')):
        note = '修正接收器结果；使用原始公开ID登记'
    elif m.startswith('Farfoura'):
        note = '逐记录v2；旧版本另行归档'
    row = {'算法': label(m), '类型': '零水印' if rs[0]['zero'] else '修改型', '位数': rs[0]['information_bits']}
    row.update({f'删{int(r["level"]*100)}%': r['recovery']['ber'] for r in rs[1:]})
    row['使用结论'] = note
    DELETION.append(row)
    minimum = min(r['actual_retained_fraction'] for r in rs if r['recovery']['ber'] == 0)
    RETENTION.append({'算法': label(m), '位数': rs[0]['information_bits'], '已测最小BER为0保留比例': minimum,
                      '范围': '随机删除0%、10%、30%、50%、70%、90%；非连续截取或精确临界点'})
for r in DATA:
    DETAIL.append({'算法版本': r['method'], '类型': '零水印' if r['zero'] else '修改型',
                   '展示分组': '特征退化案例' if r['method'] == CUI else '常规比较',
                   '原始信息位数': r['information_bits'], '攻击': ATTACKS[r['attack']][0] if r['attack'] != 'baseline' else '无攻击',
                   '强度': r['level'], '误码数': r['recovery']['errors'], 'BER': r['recovery']['ber'],
                   '原生擦除数': r['recovery']['erasures_counted_as_errors'], '来源': r['source']})
write(OUT / 'minimum_retention_main.json', RETENTION)
with (OUT / 'HTRU2_最终鲁棒性明细.csv').open('w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(DETAIL[0])); w.writeheader(); w.writerows(DETAIL)

plot_records = []
def panel(ax, m, attack):
    rows = rows_for(m, attack)
    xx = [r['level'] * (100 if attack == 'delete_random' else 1) for r in rows]
    yy = [r['recovery']['ber'] for r in rows]
    ax.plot(xx, yy, 'o-', color='#a67619' if m == CUI else '#175e91', linewidth=1.5, markersize=4)
    ax.set_title(f'{label(m)} ({rows[0]["information_bits"]} bits)', fontsize=10)
    ax.set_ylim(-.035, 1.055); ax.set_yticks([0, .25, .5, .75, 1]); ax.grid(alpha=.25)
    if attack == 'delete_random':
        ax.set_xticks([0, 10, 30, 50, 70, 90])
    else:
        ax.set_xscale('symlog', linthresh=.001)
        ax.set_xticks([0, .001, .01, .1]); ax.set_xticklabels(['0', '.001', '.01', '.1'])
        ax.set_xlim(-.00008, .12)
    ax.set_xlabel(ATTACKS[attack][1], fontsize=9); ax.set_ylabel('BER', fontsize=9); ax.tick_params(labelsize=8)
    # Uniform markers and lines; no per-point text, arrows, stars or highlights.
    assert not ax.texts
    plot_records.append({'method': m, 'attack': attack, 'levels': [r['level'] for r in rows],
                         'x': xx, 'ber': yy, 'point_annotations': []})

for attack in ATTACKS:
    for zero, kind in [(False, 'modified'), (True, 'zero')]:
        methods = [m for m in METHODS if rows_for(m, attack)[0]['zero'] == zero and m != CUI]
        cols = 2 if zero else 4
        fig, axes = plt.subplots(math.ceil(len(methods)/cols), cols, figsize=(14, 3.2*math.ceil(len(methods)/cols)), squeeze=False, sharey=True)
        for ax, m in zip(axes.flat, methods): panel(ax, m, attack)
        for ax in list(axes.flat)[len(methods):]: ax.set_visible(False)
        fig.suptitle('HTRU2 | fixed configurations | ' + ('zero-watermark methods' if zero else 'data-modifying methods'), fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, .97])
        for ext in ['png', 'pdf']: fig.savefig(FIG / f'{attack}_{kind}.{ext}', dpi=180)
        plt.close(fig)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, attack in zip(axes, ATTACKS): panel(ax, CUI, attack)
fig.suptitle('CuiXu2020 | feature-degeneracy diagnostic | original feature: all zeros', fontsize=12)
fig.tight_layout(rect=[0, 0, 1, .94])
for ext in ['png', 'pdf']: fig.savefig(FIG / f'cuixu_diagnostic.{ext}', dpi=180)
plt.close(fig)
write(OUT / 'plot_series.json', plot_records)

display = read(SOURCE / 'display_summary.json')
display.update(summary=SUMMARY, deletion=DELETION, round_status='closed', new_experiments=0, publication_only=True)
display.update(new_attack_conditions=0, new_baseline_conditions=0, baseline_new=0,
               baseline_reused=19, corrected_extractions=0, unchanged_attack_scores=361)
display['findings'] = [
    {'问题': '接收器与版本统一', '判断': 'QIM、NSHGW使用修正提取结果；Farfoura使用逐记录v2，旧结果保留。', '后续处理': '本轮结束，复用最终结果。', '依据': 'main_results.json及各行source'},
    {'问题': 'CuiXu2020特征退化', '判断': CASE, '后续处理': '单列诊断图与完整分数。', '依据': AUDIT},
    {'问题': '配置与辅助信息', '判断': 'QIM、ATBaM、Gort采用高覆盖配置；QIM、NSHGW依赖完整原始公开ID。32位与64位在图题中注明。', '后续处理': '结合失真、载体与辅助信息解释各项攻击结果。', '依据': 'reports/rp1_htru2_parameter_audit_20261115_v1/HTRU2_参数与冗余审查.html'},
    {'问题': 'Farfoura用途已补齐', '判断': '同一载体的LR、HGB、SVM三个分类模型预测类别均不变；宏F1与准确率不变。', '后续处理': '同一版本关联保护与用途。', '依据': 'reports/rp1_farfoura_utility_20261115_v1/Farfoura新版本_保护与用途结果.html'},
    {'问题': 'Zhao2024-RSD字符长度检查', '判断': '19项攻击均触发原生全擦除，BER=1。', '后续处理': '保留当前字符表示与长度检查机制的结果。', '依据': AUDIT}
]
write(OUT / 'display_summary.json', display)

CSS = '''body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#24313b;background:#f5f7fa;margin:0}main{max-width:1180px;margin:28px auto;background:white;padding:32px}h1{font-size:28px;color:#111}h2{font-size:21px;margin-top:30px}a{color:#175e91}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dce2e8;padding:10px;text-align:left;vertical-align:top}th{background:#edf2f7}img{max-width:100%;height:auto}.scroll{overflow-x:auto}.lead{font-size:18px}.note{color:#53616d}summary{cursor:pointer;font-weight:bold}figure{margin:20px 0}@media print{body{background:white}main{margin:0;padding:0;max-width:none}a{color:inherit}h1{font-size:23px}h2{font-size:18px}table{font-size:12px}body.onepage{font-size:12px}.onepage main{width:180mm}.onepage td{padding:7px}}@page{size:A4;margin:15mm}'''
def table(rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>'+escape(k)+'</th>' for k in rows[0]) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows) + '</tbody></table></div>'
def link(p, title):
    target = ROOT / p
    return '<a href="'+escape(os.path.relpath(target, OUT), quote=True)+'">'+escape(title)+'</a>'
def page(name, title, body, single=False):
    (OUT / name).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style><body class="'+('onepage' if single else '')+'"><main><h1>'+title+'</h1>'+body+'</main></body></html>')

brief = '<p class="lead">'+CONCLUSION+'</p><p>'+SCOPE+'</p>'+table(SUMMARY)+'<p>'+CASE+'</p><p class="note">'+RULE+'</p>'
brief += '<p>随机删除梯度：10%、30%、50%、70%、90%；噪声和量化比例：0.001、0.002、0.005、0.01、0.02、0.05、0.1。噪声比例指标准差比，量化比例指舍入步长比，均相对于冻结参考尺度。</p>'
brief += '<p>本次仅统一图表与结论，全部评分复用。无新增嵌入、提取、攻击、训练或预测。'+link(AUDIT, '已有机制核查记录')+'。</p>'
page('HTRU2_鲁棒性一页结论.html', 'HTRU2鲁棒性：本轮结论', brief, True)
body = '<p class="lead">'+CONCLUSION+'</p><p>'+SCOPE+'</p><p><a href="HTRU2_鲁棒性一页结论.html">一页结论</a> · <a href="HTRU2_鲁棒性最终汇总.xlsx">Excel结果</a> · <a href="HTRU2_最终鲁棒性明细.csv">逐条件CSV</a> · '+link('reports/rp1_three_tables_20261115_v11/实验结果汇总表.html', '研究结果总表')+'</p>'
body += '<h2>三类攻击的结论</h2>'+table(SUMMARY)+'<p>'+RULE+'</p>'
body += '<p>图中0点为已有无攻击基线。删除横轴为记录删除百分比；加噪和量化横轴采用对称对数刻度，以同时显示0及各档比例。每点是一个固定条件的单次BER，折线只连接已测点。</p>'
for attack, (title, _) in ATTACKS.items():
    body += '<h2>'+title+'</h2>'
    for kind, caption in [('modified', '16种修改型方法'), ('zero', '2种零水印方法；CuiXu2020另列')]:
        stem = f'{attack}_{kind}'
        body += f'<figure><figcaption>{caption} · <a href="figures/{stem}.pdf">PDF</a></figcaption><img src="figures/{stem}.png" alt="{title}：{caption}"></figure>'
body += '<h2>CuiXu2020：特征退化案例</h2><p>'+CASE+'</p><figure><a href="figures/cuixu_diagnostic.pdf">诊断图PDF</a><img src="figures/cuixu_diagnostic.png" alt="CuiXu2020三类攻击诊断"></figure>'
body += '<h2>随机删除BER汇总</h2>'+table(DELETION)
body += '<details><summary>已测最小保留比例</summary><p>按原生BER=0筛选已测随机删除档位；未删除基线也在范围内。此表不代表连续截取结果或精确临界比例。</p>'+table(RETENTION)+'</details>'
body += '<details><summary>配置、修正与核查依据</summary>'+table(display['findings'])+'<p>'+link(AUDIT, '全零BER机制核查')+' · '+link('reports/rp1_htru2_parameter_audit_20261115_v1/HTRU2_参数与冗余审查.html', '参数、载体与辅助信息审查')+' · '+link('reports/rp1_farfoura_utility_20261115_v1/Farfoura新版本_保护与用途结果.html', 'Farfoura同版本用途结果')+'</p></details>'
page('HTRU2_鲁棒性最终汇总.html', 'HTRU2鲁棒性最终汇总', body)

wb = Workbook(); wb.remove(wb.active)
groups = [('阅读说明', [{'项目': '状态', '说明': '本轮已结束；仅整理已保存结果。'}, {'项目': '范围', '说明': SCOPE}, {'项目': '评分', '说明': RULE}, {'项目': '图表分组', '说明': CASE}, {'项目': '结论', '说明': CONCLUSION}]),
          ('三类攻击结论', SUMMARY), ('删除BER', DELETION), ('380项完整明细', DETAIL), ('已测保留比例', RETENTION), ('配置与核查', display['findings'])]
for name, rows in groups:
    ws = wb.create_sheet(name); ws.append(list(rows[0]))
    for row in rows: ws.append(list(row.values()))
    ws.freeze_panes = 'A2'; ws.auto_filter.ref = ws.dimensions
    for col in range(1, ws.max_column+1):
        header = ws.cell(1,col).value
        ws.column_dimensions[get_column_letter(col)].width = 65 if header in ['说明','已有结论','关键解释','判断','依据','来源','范围'] else 30 if col == 1 or header in ['后续处理','使用结论'] else 16
    for row in ws:
        lines = 1
        for c in row:
            c.font = Font(name='微软雅黑',size=11,bold=c.row==1)
            c.alignment = Alignment(wrap_text=True,vertical='top')
            if c.row == 1: c.fill=PatternFill('solid',fgColor='EAF0F5')
            if isinstance(c.value,float): c.number_format='0.000000'
            width=ws.column_dimensions[c.column_letter].width
            lines=max(lines, math.ceil(sum(2 if ord(ch)>127 else 1 for ch in str(c.value))/(width-2)))
        ws.row_dimensions[row[0].row].height=18*lines+8
wb.save(OUT / 'HTRU2_鲁棒性最终汇总.xlsx')

verification = {'status':'PASS','verification_status':'ANALYZED','score_objects_unchanged':DATA==read(OUT/'main_results.json'),
                'methods':19,'attack_scores':361,'baseline_references':19,'plot_series':len(plot_records),
                'new_experiments':0,'new_extractions':0,'new_training':0,'new_predictions':0,
                'note':'Publication checks only; independent delivery verification follows.'}
write(OUT/'verification.json',verification)
write(OUT/'summary.json', {'status':'closed', 'methods':19, 'attack_scores':361, 'baseline_references':19,
                         'main_plot_methods':18, 'diagnostic_plot_methods':1, 'figures':7, 'new_experiments':0})
print(json.dumps(verification,ensure_ascii=False))
