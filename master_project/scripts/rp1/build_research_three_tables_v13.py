"""Publish saved utility evidence and explicit preservation judgments; no model calls."""
from pathlib import Path
from collections import Counter
from html import escape
import csv
import hashlib
import io
import json
import math
import os
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_three_tables_20261115_v13'
if (OUT / 'delivery_manifest.json').exists():
    raise SystemExit('Published delivery is frozen; create a new version for changes.')
OUT.mkdir(exist_ok=True, parents=True)
SOURCES = {}

def raw(path):
    p = ROOT / path
    b = p.read_bytes()
    SOURCES[str(p.relative_to(ROOT))] = hashlib.sha256(b).hexdigest()
    return b

def read(path):
    return json.loads(raw(path))

def rows(path):
    return list(csv.DictReader(io.StringIO(raw(path).decode('utf-8-sig'))))

def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

C = read('configs/rp1/research_three_tables_v13.json')
RULES = read(C['utility_rules'])
OLD_ROOT = 'reports/rp1_three_tables_20261115_v12'
OLD = read(OLD_ROOT + '/三表内容与汇总.json')
raw('scripts/rp1/build_research_three_tables_v13.py')
for p in (ROOT / OLD_ROOT).glob('*'):
    if p.is_file():
        raw(str(p.relative_to(ROOT)))
for t in C['tasks']:
    raw(t['source'])
for p, h in read(OLD_ROOT + '/source_manifest.json')['files'].items():
    assert hashlib.sha256(raw(p)).hexdigest() == h, p

CLASS = []
BASE = {}
for ds in ['dry_bean', 'htru2']:
    base = f'reports/rp1_k1_baselines_20261114/{ds}'
    with np.load(io.BytesIO(raw(base + '/data/test.npz'))) as a:
        BASE[ds] = {k: a[k].copy() for k in ['y', 'row_id']}

def classify(source, s, method, name, ds, stage, alpha, paired, column, batch):
    pp = rows(paired)
    y = np.array([int(x['true_code']) for x in pp])
    y0 = np.array([int(x['original_prediction']) for x in pp])
    yw = np.array([int(x[column]) for x in pp])
    ids = np.array([x['row_id'] for x in pp])
    assert len(pp) == s['metrics']['n'] == len(BASE[ds]['y'])
    assert np.array_equal(ids, BASE[ds]['row_id']) and len(set(ids)) == len(ids)
    assert np.array_equal(y, BASE[ds]['y'])
    changed = int(np.count_nonzero(y0 != yw))
    if 'prediction_changed_count' in s:
        assert changed == s['prediction_changed_count']
    assert math.isclose(s.get('prediction_change_percent', 100 * changed / len(pp)), 100 * changed / len(pp), abs_tol=1e-10)
    CLASS.append({'数据集': 'Dry Bean' if ds == 'dry_bean' else 'HTRU2',
                  '用途场景': '模型输入用途' if stage == 'S1' else '训练用途',
                  '算法': name, '实现版本': method, '强度α': alpha, '模型': s['family'],
                  '评价样本数': len(pp), '分类标签改变数': changed,
                  'U08类别改变率（%）': 100 * changed / len(pp),
                  '宏F1下降（百分点）': s['macro_f1_drop_pp'],
                  '分类决策保持': '满足指定保持要求' if changed == 0 else '发生变化',
                  '结果批次': batch, '来源': source, '逐样本证据': paired})

for row in rows(OLD_ROOT + '/正式分类评分明细.csv'):
    path = row['来源']
    r = read(path)
    assert r['recovery']['ber'] == 0 and r['input_checks']['status'] == 'valid'
    if r['method'] == 'SCPW-k1-v8':
        assert r['utility_gate']['eligible']
    s = next(s for s in r['watermark_results'] if s['family'] == row['模型'])
    paired = str(Path(path).parent / 'watermarked' / s['family'] / 'paired_predictions.csv')
    classify(path, s, r['method'], row['算法'], r['dataset'], r['stage'], r['alpha'],
             paired, 'candidate_prediction', '历史576项；按原实现版本保留')
farpath = 'reports/rp1_farfoura_utility_20261115_v1/summary.json'
far = read(farpath)
for s in far['results']:
    paired = str(Path(farpath).parent / s['family'] / 'paired_predictions.csv')
    classify(farpath, s, far['method'], 'Farfoura-rowwise', far['dataset'], far['stage'], far['alpha'],
             paired, 'watermarked_prediction', 'Farfoura逐记录v2；独立3项')
assert len(CLASS) == 579

CLASS_SUM = []
for ds in ['Dry Bean', 'HTRU2']:
    for stage in ['模型输入用途', '训练用途']:
        rr = [r for r in CLASS if r['数据集'] == ds and r['用途场景'] == stage]
        CLASS_SUM.append({'数据集': ds, '用途场景': stage, '已核对评分': len(rr),
                          '标签完全一致': sum(r['分类标签改变数'] == 0 for r in rr),
                          '标签发生变化': sum(r['分类标签改变数'] > 0 for r in rr),
                          '统计单位': '一个具体版本、强度、阶段与模型；按版本计数'})

joint = read('reports/rp1_htru2_joint_20261115_v1/joint_results.json')
CURRENT = []
for r in joint['modified']:
    u = [x for x in CLASS if x['数据集'] == 'HTRU2' and x['用途场景'] == '模型输入用途'
         and x['实现版本'] == r['method'] and x['强度α'] == 0.01]
    assert len(u) == 3 and {x['模型'] for x in u} == {'LR', 'HGB', 'SVM'}
    CURRENT.append({'算法': r['name'], 'LR改变数': next(x['分类标签改变数'] for x in u if x['模型'] == 'LR'),
                    'HGB改变数': next(x['分类标签改变数'] for x in u if x['模型'] == 'HGB'),
                    'SVM改变数': next(x['分类标签改变数'] for x in u if x['模型'] == 'SVM'),
                    '三个模型均保持': '是' if all(x['分类标签改变数'] == 0 for x in u) else '否'})
assert [r['算法'] for r in CURRENT if r['三个模型均保持'] == '是'] == joint['unchanged_predictions']

MHW_ROOT = 'reports/rp1_k4_mhw_20261115_v1'
mhw = read(MHW_ROOT + '/run_summary.json')
MHW = []
region_names = {r['id']: r['name'] for r in read('configs/rp1/k4_mhw_domain_v1.json')['regions']}
for r in mhw['conditions']:
    u = r['utility']
    eligible = bool(r['gate']['eligible']) if isinstance(r['gate'], dict) else bool(r['gate'])
    assert eligible == bool(u)
    if u:
        assert r['recovery']['ber'] == 0
        count, n = u['changed_grid_days'], u['score_grid_days']
        assert n == u['cells'] * u['score_days'] and 0 <= count <= n
        assert math.isclose(count / n, u['change_fraction'], abs_tol=1e-15)
        assert math.isclose(count / n * 100, u['change_percent'], abs_tol=1e-12)
        assert count == u['lost_member_days'] + u['added_member_days']
    MHW.append({'区域': region_names[r['region']], '算法': r['label'], '实现版本': r['method'],
                '强度α': r['alpha'], '无攻击BER': r['recovery']['ber'],
                '评价格点日数': u['score_grid_days'] if u else '未作用途评价',
                '改变格点日数': u['changed_grid_days'] if u else '未作用途评价',
                'U08热浪成员格点日改变率（%）': u['change_percent'] if u else '未作用途评价',
                '热浪日识别保持': ('满足指定保持要求' if u['changed_grid_days'] == 0 else '发生变化') if u else '不纳入用途',
                '来源': MHW_ROOT + '/conditions/' + r['region'] + '/' + r['method'] + '/a' + format(r['alpha'], 'g') + '/result.json'})
    saved = read(MHW[-1]['来源'])
    assert saved == r
assert len(MHW) == 96
MHW_SUM = []
for region in region_names.values():
    rr = [r for r in MHW if r['区域'] == region]
    good = [r for r in rr if r['热浪日识别保持'] != '不纳入用途']
    MHW_SUM.append({'区域': region, '保护检查条件': len(rr), '完成用途评分': len(good),
                    '热浪日完全一致': sum(r['改变格点日数'] == 0 for r in good),
                    '发生变化': sum(r['改变格点日数'] > 0 for r in good),
                    '不纳入用途': len(rr) - len(good)})
assert sum(r['完成用途评分'] for r in MHW_SUM) == 88

RULE_ROWS = [
    {'用途': '分类／模型输入', '保留的结果': '固定模型对每条评价样本的类别判断', '判定方法': 'U08标签改变数＝0；逐样本完整对齐', '同时报告': 'U05宏F1下降、准确率'},
    {'用途': '分类／训练', '保留的结果': '两套已训练模型在同一干净评价集的类别判断', '判定方法': 'U08标签改变数＝0；逐样本完整对齐', '同时报告': 'U11a宏F1下降、准确率'},
    {'用途': '海洋热浪／领域计算', '保留的结果': '同一批格点日是否属于热浪', '判定方法': 'U08改变格点日数＝0；气候参照和程序固定', '同时报告': '热浪成员格点日改变率'},
    {'用途': '预测、重建', '保留的结果': '当前评价性能影响与连续输出差异', '判定方法': '未设合格线，不作通过／不通过判断', '同时报告': 'U06、U07；训练预测U11b待开展'}]
METRIC = [dict(zip(['研究归属／评价方面', '指标', '要回答的问题', '怎样得到结果', '怎样读结果'], r)) for r in C['metrics']]
SUP = [dict(zip(['研究归属', '补充记录', '怎样得到结果', '说明'], r)) for r in C['supplemental']]
TASK = [{'用途场景': t['scene'], '任务类别／数据集': t['task_type'] + '\n' + t['dataset'],
         '数据结构／输入与输出': t['structure'] + '\n' + t['io'], '选取理由': t['selection_reason'],
         '水印作用阶段': t['watermark'], '当前评价': t['judgment']} for t in C['tasks']]
TASK_DETAIL = [{'任务': t['task'], '数据集': t['dataset'], '用途场景': t['scene'], '模型或程序': t['model'],
                '评价参照': t['comparison_reference'], '指标': t['metrics'], '状态': t['status'], '来源': t['source']} for t in C['tasks']]
DOMAIN = [
    {'依据': '实际用途', '选择理由': '识别持续异常高温事件，服务海洋生态与气候研究。', '依据来源': 'Hobday等，2016'},
    {'依据': '研究问题', '选择理由': '阈值、连续天数和短间隔合并能检验数值改动是否改变事件判断。', '依据来源': '根据公开识别规则提出的案例选择理由'},
    {'依据': '可复现条件', '选择理由': '长期逐日网格海温；固定30年气候基准与作者Python程序。', '依据来源': 'NOAA数据说明与项目冻结配置'},
    {'依据': '覆盖范围', '选择理由': '海洋领域深入案例；四个已测区域不等同于全球或跨领域代表性验证。', '依据来源': '本项目范围；区域代表性尚未另行论证'}]
RESULT = [
    {'评价部分': '无攻击保护／分类', '已有结果': '276个历史保护条件；192个修改型条件进入用途，另12个零水印注册。', '结论': '误码及原生嵌入未完成条件保留原因；新Farfoura保护版本单列。'},
    {'评价部分': 'HTRU2鲁棒性', '已有结果': '19种方法；361项攻击，另19项无攻击基线。', '结论': '本轮已收尾；按固定配置及攻击档位比较。'},
    {'评价部分': 'HTRU2有效消息容量', '已有结果': '99个长度条件，69个合格；77新增、22复用。', '结论': '已测上限与固定接口分开；容量不与不同长度的用途结果拼接。'},
    {'评价部分': '分类用途', '已有结果': f'579项评分已逐样本核对；{sum(r["分类标签改变数"] == 0 for r in CLASS)}项标签完全一致。', '结论': '按具体版本、强度、阶段和模型判断；保留宏F1与准确率变化。'},
    {'评价部分': 'HTRU2当前联合案例', '已有结果': 'S1、α＝0.01、16种修改型、3个模型；5种实现的三个模型标签均保持。', '结论': 'Huang2009、WATERMILL、NSHGW、Hu2009、Farfoura逐记录v2。'},
    {'评价部分': '电力预测用途', '已有结果': '24个保护条件，22项用途评分；原始DeepAR固定。', '结论': '报告RMSE变化；未设用途合格线，训练用途尚未开展。'},
    {'评价部分': '海温重建用途', '已有结果': '24个保护条件，22项用途评分；原始重建基底固定。', '结论': '报告重建RMSE及输出变化；未设用途合格线。'},
    {'评价部分': '热浪识别用途', '已有结果': '96个保护条件；88项用途评分均有热浪日判定变化，8项不纳入。', '结论': '0项满足严格热浪日保持；变化程度仍按原指标报告。'},
    {'评价部分': '零水印用途', '已有结果': '三种方法在两套分类数据、两种作用阶段共12个注册条件。', '结论': '输入不变，复用原始用途证据；不计新增训练或修改型评分。'},
    {'评价部分': '系统设计与实现', '已有结果': '已有登记、筛选、处理、核验及展示；历史系统案例独立保存。', '结论': '当前任务与新增判定规则尚未全部接入系统。'}]

E = lambda s: escape(str(s), quote=True)
def link(path, label):
    target = path if path.startswith('https://') else os.path.relpath(ROOT / path, OUT)
    return f'<a href="{E(target)}">{E(label)}</a>'

def table(rr):
    assert rr and all(list(r) == list(rr[0]) for r in rr)
    assert all(v is not None and str(v).strip() for r in rr for v in r.values())
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + E(k) + '</th>' for k in rr[0]) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + (link(str(v), '保存记录') if k in ['来源', '逐样本证据'] else E(f'{v:.8g}' if isinstance(v, float) else v)) + '</td>' for k, v in r.items()) + '</tr>' for r in rr) + '</tbody></table></div>'

def p(text): return '<p>' + E(text) + '</p>'
def section(title, body): return '<section><h2>' + E(title) + '</h2>' + body + '</section>'
def detail(title, body): return '<details><summary>' + E(title) + '</summary>' + body + '</details>'

TITLES = ['评价方法说明', '评价指标体系表', '实验结果汇总表', '数据集与任务表']
CSS = '''@font-face{font-family:Local;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#24313d;font:16px/1.65 Local,"Microsoft YaHei",sans-serif}main{max-width:1320px;margin:auto;padding:24px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:8px;padding:20px;margin-bottom:18px}h1,h2{color:#111;margin:0 0 12px}h1{font-size:27px}h2{font-size:20px}p{margin:9px 0}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;margin-bottom:12px}a{color:#185d89;text-decoration:none}a:hover{text-decoration:underline}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px}th,td{border:1px solid #dbe3e8;padding:10px;vertical-align:top;text-align:left;white-space:pre-line;overflow-wrap:anywhere}th{background:#edf2f6}tr:nth-child(even){background:#fafbfd}.scroll{overflow:auto}summary{cursor:pointer;font-weight:bold}.lead{font-size:18px}.muted{font-size:13px;color:#596774}.flow{background:#edf4f8;padding:12px;font-weight:bold}.onepage{max-width:1050px}.onepage section{padding:12px 16px;margin-bottom:10px}.onepage h2{font-size:17px}.onepage table{font-size:13px}.onepage p{margin:5px 0}.onepage td,.onepage th{padding:6px 8px}@media(max-width:800px){main{padding:12px}table{min-width:760px}}@page{size:A4 portrait;margin:12mm}@media print{body{background:white;font-size:10pt;line-height:1.45}main,.onepage{max-width:none;padding:0}nav,.downloads{display:none}header,section,details{padding:8px 10px;border-radius:0;margin-bottom:8px;break-inside:avoid}h1{font-size:20pt}h2,.onepage h2{font-size:12pt}.lead{font-size:11pt}.onepage table,table{font-size:9pt;min-width:0}.onepage td,.onepage th{padding:4px 5px}.onepage section{padding:7px 9px}.muted{font-size:8pt}details{display:none}a{color:inherit}}'''

def page(title, lead, body, one=False):
    nav = '<nav>' + ''.join(f'<a href="{t}.html">{t}</a>' for t in ['交付入口'] + TITLES) + '</nav>'
    downloads = '<p class="downloads"><a href="三张表_统一工作簿.xlsx">下载统一Excel</a></p>'
    if one:
        downloads += '<p class="downloads"><a href="评价方法说明.pdf">下载一页PDF</a></p>'
    text = '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>' + title + '</title><style>' + CSS + '</style></head><body><main' + (' class="onepage"' if one else '') + '><header>' + nav + '<h1>' + title + '</h1><p class="lead">' + E(lead) + '</p><p class="muted">v13 · 读取已有结果；本轮未运行实验</p>' + downloads + '</header>' + body + '</main></body></html>'
    (OUT / (title + '.html')).write_text(text)

method_body = section('评价怎样完成', '<p class="flow">明确用途与参照 → 固定水印作用阶段 → 检查保护与载体约束 → 计算用途影响 → 判断指定结果是否保持 → 联合筛选配置</p>' + p('沿用无攻击BER＝0、字段与预算通过及原生嵌入完整性门槛。未通过的条件保留保护结果，不进入用途评价。'))
method_body += section('影响与保持并列判断', table(RULE_ROWS))
method_body += section('已有结果给出的判断', p('HTRU2固定S1、α＝0.01下，5种修改型实现对三个分类模型的标签均保持；热浪88个已评分条件均发生热浪日判定变化。预测与重建报告误差变化，未设合格线。') + p('满足保持要求只指指定输出：分类标签一致不要求概率相同，热浪日一致不代表事件强度一致。原始模型有效性与实际业务要求另行判断。'))
method_body += section('为什么选择海洋热浪', p('海洋热浪有真实科学用途、公开识别规则和长期逐日海温数据。温度阈值、持续天数及短间隔合并使该任务适合检验数值改动是否进一步改变事件判断。四个海域沿用已测案例范围，不作为全球海洋或跨领域代表性证明。'))
method_body += section('规则来源与结论范围', p('指定结果保持借鉴水印中的最近邻／最小生成树保持及科学数据的下游量保持思想。分类标签零改变、热浪日零改变为本项目选定要求；本轮用于已保存结果的事后归类，不追认为历史预登记，不修改旧分数。不同数据集、版本、阶段和模型分别判断。') + '<p class="muted">' + ' · '.join(link(x['url'], label) for x, label in zip(RULES['literature'], ['水印用途保持', '下游量保持', '热浪定义', 'NOAA数据'])) + '</p>')
page('评价方法说明', '评价水印的保护效果与用途影响，并判断是否保持指定任务结果。', method_body, True)

body = ''
for title, sl in [('研究内容一：数据保护评价', slice(0, 4)), ('共用：数据失真与修改范围', slice(4, 7)), ('研究内容二：数据性质保持', slice(7, 9)), ('研究内容二：下游用途保持', slice(9, 15))]:
    body += section(title, table(METRIC[sl]))
body += section('补充指标与对照记录', table(SUP))
body += section('指定结果保持：沿用U08，不新增指标', table(RULE_ROWS) + p(RULES['application']) + p('依据整数改变计数判定，不用显示为0.000%的舍入值。发生变化不等于不能使用；无业务容许范围时不作实际用途合格判断。'))
body += detail('单位与执行规则', p('原始RMSE为0时报告绝对增量；标准化参照与评分范围固定。BER擦除计误码；有效容量按原始信息位计。连续截取未开展，随机删除保留比例另列。') + link(C['utility_rules'], '本轮用途判定规则') + ' · ' + link('configs/rp1/metric_test_rules_v4_1.json', '研究内容一规则'))
page('评价指标体系表', '主指标保持不变；分类和热浪用已有U08补充严格结果保持判定。', body)

body = section('用途场景', table(C['scenarios']))
for scene in [r['用途场景'] for r in C['scenarios']]:
    body += section(scene, table([{k: v for k, v in r.items() if k != '用途场景'} for r in TASK if r['用途场景'] == scene]))
body += section('海洋领域案例的选择依据', table(DOMAIN) + p('海温场重建属于模型输入用途；海洋热浪属于固定领域计算用途。两者使用不同海温产品与任务配置，不混为同一实验。') + '<p>' + link(RULES['literature'][2]['url'], '热浪定义论文') + ' · ' + link(RULES['literature'][3]['url'], 'NOAA OISST数据说明') + '</p>')
body += section('如何理解数据覆盖', p('表格、时间序列和网格用于组织展示。覆盖依据还包括类别不均衡、时间依赖、空间重建与阈值事件判定。整数、浮点数及有效精度作为字段属性登记，不把混合字段数据强行归为单一数值类型。') + p('每项任务说明新增证据；现有结构类别不等于覆盖充分。下一批数据只针对明确缺口选择，本轮不增加任务。'))
body += detail('模型、参照、指标与状态', table(TASK_DETAIL))
page('数据集与任务表', '按用途场景组织任务，说明为什么选、数据怎样使用、结果如何评价。', body)

body = section('现有研究结果', table(RESULT))
body += section('分类：已保存预测的严格保持判定', table(CLASS_SUM) + p('579项为历史576项与新Farfoura3项的按版本证据数，不是579种算法，也不是重复试验成功率。历史Farfoura版本与修正版分开；未通过用途门槛的条件不计入。'))
body += section('HTRU2当前联合案例：同一配置逐模型比较', p('S1；α＝0.01；每模型3580条评价记录；原32／64位消息。下表数字为改变的分类标签数。') + table(CURRENT) + link('reports/rp1_htru2_joint_20261115_v1/HTRU2_保护—用途联合对照.html', '同配置保护与用途证据'))
body += section('海洋热浪：严格保持与影响程度', table(MHW_SUM) + p('88项用途评分均有热浪日判定变化，0项满足严格保持要求；8项无攻击误码条件不纳入。继续保留改变率，不将发生变化解释为全部用途失效。') + table(OLD['marine_heatwave']['summary']))
body += section('预测与重建：保留性能影响', p('电力预测与海温重建各22项用途评分；沿用RMSE相对增加率及已有连续输出变化RMSE，不设置事后通过线。') + table(OLD['electricity_watermark']) + table(OLD['sst_reconstruction']['summary']))
body += section('零水印：原始用途证据复用', table(OLD['zero']) + p('零水印不修改载体数值；当前结论来自已保存的数据一致性证据，不新增模型训练或预测。'))
body += detail('579项分类判定及逐样本证据', table(CLASS))
body += detail('96项热浪条件及判定', table(MHW))
body += detail('保护结果与历史详细分数', link(OLD_ROOT + '/实验结果汇总表.html', '完整保护、鲁棒性、容量及原用途分数') + p('所有旧结果和旧规则保留。当前新增的是用途判定列；原始模型、算法配置、消息与评分不变。'))
page('实验结果汇总表', '已有结果同时回答“影响多少”和“指定结果是否保持”；不同任务分别给出结论。', body)

body = section('本轮交付', ''.join(p('') + f'<p><a href="{t}.html">{t}</a></p>' for t in TITLES))
body += section('先看三个判断', p('分类：已有配置满足固定评价样本上的决策保持要求。热浪：88项已评分条件均未完全保持热浪日判定。预测与重建：继续报告误差影响，未设合格线。'))
body += section('本轮范围', p('仅核对已保存预测、结果计数与版本，生成新规则、HTML、Excel和CSV。没有嵌入、提取、攻击、训练或预测。三项研究内容及原有15项主指标、4项补充记录保持。'))
page('交付入口', '用途评价方法与三张研究表已统一：规则、结果和任务选择依据对应展示。', body)

SHEETS = {'主指标': METRIC, '补充指标': SUP, '用途判定规则': RULE_ROWS, '任务安排': TASK,
          '任务配置与参照': TASK_DETAIL, '海洋案例选择依据': DOMAIN, '研究结果': RESULT,
          '分类保持汇总': CLASS_SUM, 'HTRU2当前16配置': CURRENT, '579项分类判定': CLASS,
          '热浪保持汇总': MHW_SUM, '96项热浪判定': MHW,
          '预测用途原分数': OLD['electricity_watermark'], '重建用途原分数': OLD['sst_reconstruction']['summary'],
          '零水印原证据': OLD['zero']}
wb = Workbook()
wb.remove(wb.active)
for name, data in SHEETS.items():
    ws = wb.create_sheet(name)
    ws.append(list(data[0]))
    for r in data:
        ws.append(list(r.values()))
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    for i, k in enumerate(data[0], 1):
        width = 44 if k in ['选取理由', '水印作用阶段', '当前评价', '已有结果', '结论', '怎样得到结果', '怎样读结果', '选择理由', '判定方法', '评价参照'] else 25
        ws.column_dimensions[get_column_letter(i)].width = width
    for rr in ws:
        lines = 1
        for cell in rr:
            cell.alignment = Alignment(vertical='top', wrap_text=True)
            cell.font = Font(name='微软雅黑', size=11, bold=cell.row == 1)
            if cell.row == 1:
                cell.fill = PatternFill('solid', fgColor='EAF0F5')
            if isinstance(cell.value, float):
                cell.number_format = '0.00000000'
            width = ws.column_dimensions[cell.column_letter].width
            lines = max(lines, sum(max(1, math.ceil(sum(2 if ord(c) > 127 else 1 for c in part) / (width - 2))) for part in str(cell.value).split('\n')))
        ws.row_dimensions[rr[0].row].height = 16 * lines + 10
    with (OUT / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
wb.save(OUT / '三张表_统一工作簿.xlsx')
save('三表内容与汇总.json', {'version': 'v13', 'sheets': SHEETS, 'rules': RULES,
                          'new_experiments': 0, 'new_training': 0, 'new_predictions': 0})
save('用途判定明细.json', {'classification': CLASS, 'classification_summary': CLASS_SUM,
                         'htru2_current': CURRENT, 'mhw': MHW, 'mhw_summary': MHW_SUM})
for path, h in SOURCES.items():
    assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == h, path
save('source_manifest.json', {'files': SOURCES, 'source_files_unchanged': True, 'operation': 'read saved predictions and scores only'})
print(json.dumps({'output': str(OUT), 'classification': CLASS_SUM, 'mhw': MHW_SUM,
                  'sources': len(SOURCES)}, ensure_ascii=False, indent=2))
