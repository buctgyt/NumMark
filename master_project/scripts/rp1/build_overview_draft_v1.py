"""Read frozen results and prepare an overview for author selection; no experiments."""
from pathlib import Path
import csv
import hashlib
import html
import json
import shutil
from collections import defaultdict
from fractions import Fraction
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_overview_draft_20261123_v1'
OUT.mkdir(exist_ok=True)
sources = {}

def read(path):
    p = ROOT / path
    sources[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    return list(csv.DictReader(p.open(encoding='utf-8-sig', newline='')))

protection = read('reports/rp1_results_parameters_20261122_v1/修改型保护条件.csv')
utility = read('reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv')
averages = read('reports/rp1_metric_completion_20261123_v2/多攻击平均误码率.csv')
families = read('reports/rp1_metric_completion_20261123_v2/各类攻击平均误码率.csv')
attacks = read('reports/rp1_stage2_link_audit_v1/攻击结果引用.csv')
nfr = {r['用途评分ID']: r for r in read('reports/rp1_metric_completion_20261123_v2/分类NFR_全部正式评分.csv')}
zero = read('reports/rp1_results_parameters_20261122_v1/零水印注册.csv')
zero_links = read('reports/rp1_method_selection_v1/零水印单列.csv')
report = json.loads((ROOT / 'reports/midterm_20261123_v15/报告正文.json').read_text())
method_table = next(b for b in report['blocks'] if b.get('label') == 'methods')
methods64 = [r[0].split('[')[0] for r in method_table['rows'] if r[2] == '64']
methods32 = ['SelfID']
regions = {'Caribbean': '加勒比海', 'GBR_nearby': '大堡礁附近', 'NE_Pacific': '东北太平洋', 'West_Mediterranean': '西地中海'}
scenarios = []
for dataset, model in [('Dry Bean', 'HGB'), ('HTRU2', 'HGB'), ('Electricity', 'DeepAR'), ('Tourism', 'ETS')]:
    for stage in ['S1', 'S2']:
        scenarios.append(dict(dataset=dataset, stage=stage, region='', model=model, group='表格与预测', label=f'{dataset} {stage}'))
scenarios.append(dict(dataset='周海温', stage='S1', region='', model='POD', group='海温', label='周海温 S1'))
for code, name in regions.items():
    scenarios.append(dict(dataset='日海温', stage='S3', region=code, model='MHW', group='海温', label=name + ' S3'))

def key(r):
    return (r['数据集'], r['用途阶段'], r['区域'], r['算法'])

P, U, M = {}, {}, {}
for r in protection:
    if float(r['强度α']) == .01:
        assert key(r) not in P
        P[key(r)] = r
for r in utility:
    if float(r['强度α']) == .01 and (r['数据集'] not in ['Dry Bean', 'HTRU2'] or r['模型或程序'] == 'HGB'):
        assert key(r) not in U
        U[key(r)] = r
for r in averages:
    if r['水印类型'] != '失真水印':
        continue
    for stage in (['S1', 'S2'] if r['用途'] == 'S1/S2共用' else [r['用途']]):
        k = r['数据集'], stage, r['区域'], r['水印算法']
        assert k not in M
        M[k] = r

metrics = {
    'ber': ('无攻击误码率BER', 'BER以比例表示；0表示该条件完整恢复消息。'),
    'mber': ('多攻击平均误码率mBER', '先对各类攻击的登记档位取平均，再对攻击类别等权平均；只在同一列内比较。表格与预测为四类攻击，海温为五类。'),
    'performance': ('任务性能变化', '分类：宏F1下降，单位为百分点；预测与重建：任务RMSE相对变化，单位为%。负值表示本次结果改善。日海温无独立事件真值，不列性能指标。'),
    'output': ('任务输出变化', '分类：类别改变率（%）；预测：输出变化RMSE（各数据集原始单位）；周海温：输出变化RMSE（℃）；日海温：事件成员改变率（%）。不同列不作数值排名。'),
}

records = []
cells = {}
for bits, methods in [(64, methods64), (32, methods32)]:
    for method in methods:
        for scenario in scenarios:
            k = scenario['dataset'], scenario['stage'], scenario['region'], method
            p, u, m = P.get(k), U.get(k), M.get(k)
            if p:
                assert int(p['原始信息位数']) == bits
            if u:
                assert p and p['保护检查结果'] == '通过' and int(u['消息信息位数']) == bits
                if m:
                    assert u['攻击载体ID'] == m['载体编号']
            values = {
                'ber': float(p['无攻击BER']) if p else None,
                'mber': float(m['mBER']) if m and m['mBER'] else None,
                'performance': float(u['性能变化']) if u and u['性能变化'] else None,
                'output': float(u['输出变化']) if u and u['输出变化'] else None,
            }
            notes = {}
            for metric, value in values.items():
                if value is not None:
                    reason = ''
                elif not p:
                    reason = '本表条件下无对应数值'
                elif p['保护检查结果'] != '通过' and metric != 'ber':
                    reason = '无攻击恢复失败或原生嵌入未完成，不进入正式用途及本轮攻击比较'
                elif metric == 'performance' and scenario['dataset'] == '日海温':
                    reason = '事件识别无独立真值，不采用任务性能指标'
                elif metric == 'mber':
                    reason = '缺少完整登记攻击集合的有效BER，不计算完整mBER'
                else:
                    reason = '本表条件下无对应数值'
                notes[metric] = reason
            r = dict(水印算法=method, 消息长度=bits, 数据集=scenario['dataset'], 用途=scenario['stage'],
                     区域=scenario['region'], 模型或程序=scenario['model'], 强度α=.01,
                     无攻击BER=values['ber'], mBER=values['mber'], 性能指标=u['性能指标'] if u else '',
                     性能变化=values['performance'], 输出指标=u['输出指标'] if u else '', 输出变化=values['output'],
                     NFR百分比=float(nfr[u['用途评分ID']]['NFR百分比']) if u and u['用途评分ID'] in nfr else None,
                     用途评分ID=u['用途评分ID'] if u else '', 攻击载体ID=m['载体编号'] if m else '',
                     保护记录=p['保护记录'] if p else '', 用途结果来源=u['结果来源'] if u else '',
                     实现版本=p['实现版本'] if p else '', 嵌入完整性标注='*' if p and p['保护检查结果'] == '原生嵌入未完成' else '')
            records.append(r)
            for metric in metrics:
                cells[(bits, method, scenario['label'], metric)] = dict(value=values[metric], reason=notes[metric],
                    star=r['嵌入完整性标注'] if metric == 'ber' else '', source=r['保护记录'], uid=r['用途评分ID'])

def fmt(value):
    if value is None:
        return '—'
    if value == 0:
        return '0'
    return f'{value:.5g}'

def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

write_csv('概览表逐配置依据.csv', records)
wb = Workbook(); ws = wb.active; ws.title = '阅读说明'
intro = [
    '总体评价概览表初稿：独立供作者选择，未加入中期报告。',
    '失真水印固定α=0.01；64位与32位分开。所有参评算法均保留，不仅展示筛选后的候选。',
    '分类采用HGB，预测采用Electricity DeepAR和Tourism ETS，周海温采用POD，日海温采用固定MHW程序。',
    'S1模型输入用途；S2训练用途；S3领域固定计算用途。不同用途分列，海区分别列出。',
    '—仅表示该单元格没有可比较的数值；不是0。*表示BER为0但原生嵌入未完成，不能据此纳入用途候选。',
    'Tourism失真水印两种用途共用载体，保护结果复用；用途分数分别列出。',
    'mBER只采用完整登记攻击集合；分类型均值与原始引用另附，缺项不补0。',
    '用途指标来自攻击前含水印数据；mBER来自对应载体的攻击实验，不表示攻击后的任务表现。',
    '无失真水印单列原注册范围；Tourism历史PhiMark注册不改称ETS用途结果。CuiXu2020特征退化记录仅作诊断，不列为推荐。',
]
for line in intro: ws.append([line])
ws.column_dimensions['A'].width = 115
panels = []
for bits, methods in [(64, methods64), (32, methods32)]:
    for metric, (title, note) in metrics.items():
        for group in ['表格与预测', '海温']:
            cols = [s for s in scenarios if s['group'] == group and not (metric == 'performance' and s['dataset'] == '日海温')]
            table_name = f'{bits}_{metric}_{group}'
            sheet = wb.create_sheet(table_name)
            sheet.append([f'{title}；{bits}位；α=0.01']); sheet.append([note])
            head = ['水印算法'] + [s['label'] for s in cols]
            sheet.append(head)
            rows, ht = [], []
            for method in methods:
                row, tds = [method], [f'<th>{html.escape(method)}</th>']
                for s in cols:
                    c = cells[(bits, method, s['label'], metric)]
                    display = fmt(c['value']) + c['star']
                    row.append(c['value'] if c['value'] is not None and not c['star'] else display)
                    tip = c['reason'] or f"原始数值：{c['value']}；{c['uid']}；{c['source']}"
                    tds.append(f'<td title="{html.escape(tip, quote=True)}">{display}</td>')
                rows.append(row); sheet.append(row); ht.append('<tr>'+''.join(tds)+'</tr>')
            panels.append(f'<section class="panel" data-bits="{bits}" data-metric="{metric}" data-group="{group}"><h2>{title} · {group} · {bits}位</h2><p>{note}</p><div class="scroll"><table><thead><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h in head)+'</tr></thead><tbody>'+''.join(ht)+'</tbody></table></div></section>')

lookup_zero = {(r['算法'], r['数据集'], r['注册条件']): r for r in zero_links}
bycarrier = {r['载体编号']: r for r in averages}
zero_rows = []
for r in zero:
    link = lookup_zero.get((r['算法'], r['数据集'], r['注册条件']))
    m = bycarrier.get(link['攻击载体ID']) if link else None
    zero_rows.append(dict(水印算法=r['算法'], 数据集=r['数据集'], 登记范围=r['注册条件'], 消息长度=32,
        无攻击BER=float(r['无攻击BER']), 修改单元数=int(r['修改单元数']),
        mBER=float(m['mBER']) if m and m['mBER'] else None,
        用途证据='历史DeepAR范围，不列为ETS用途证据' if r['数据集']=='Tourism' else '数值不变，复用原始用途结果',
        解释='特征退化诊断，不列为推荐' if r['算法']=='CuiXu2020' else '', 来源=r['结果来源']))
write_csv('无失真水印单列.csv', zero_rows)
for name, rows in [('逐配置依据', records), ('无失真水印', zero_rows), ('分类型攻击均值', families)]:
    s = wb.create_sheet(name); s.append(list(rows[0]));
    for r in rows:s.append(list(r.values()))
for s in wb:
    s.freeze_panes = 'B4' if s.title.startswith(('64_', '32_')) else 'A2'
    for row in s:
        for c in row:
            c.alignment = Alignment(vertical='top', wrap_text=True)
            c.font = Font(name='微软雅黑', size=10)
            if isinstance(c.value, float): c.number_format = '0.#####'
    headerrow = 3 if s.title.startswith(('64_', '32_')) else 1
    for c in s[headerrow]:c.fill=PatternFill('solid', fgColor='E8EEF5'); c.font=Font(name='微软雅黑', size=10, bold=True)
    if s.title != '阅读说明':
        for col in range(1, s.max_column+1):s.column_dimensions[get_column_letter(col)].width=22 if col<14 else 38
    s.auto_filter.ref = f'A{headerrow}:{get_column_letter(s.max_column)}{s.max_row}'
    s.sheet_properties.pageSetUpPr.fitToPage=True
    s.page_setup.orientation='landscape';s.page_setup.paperSize=s.PAPERSIZE_A4;s.page_setup.fitToWidth=1;s.page_setup.fitToHeight=0
wb.save(OUT / '总体评价概览表初稿.xlsx')

zerohtml = '<table><thead><tr>'+''.join(f'<th>{h}</th>' for h in list(zero_rows[0])[:-1])+'</tr></thead><tbody>'
for r in zero_rows:
    zerohtml += '<tr>'+''.join('<td>'+html.escape(fmt(v) if isinstance(v,(float,int)) or v is None else v)+'</td>' for v in list(r.values())[:-1])+'</tr>'
zerohtml += '</tbody></table>'
css='''body{font:16px/1.65 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#17202b;background:#f6f8fa;margin:0}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;color:#000}h2{font-size:21px;color:#000}p{max-width:1100px}header,.panel,details{background:white;border:1px solid #dde3e9;border-radius:8px;padding:20px;margin-bottom:18px}.controls{display:flex;flex-wrap:wrap;gap:16px;background:#eef3f8;padding:14px;margin:18px 0}select{padding:7px;font-size:16px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #dde3e9;padding:9px;text-align:right;white-space:nowrap}th:first-child{text-align:left;position:sticky;left:0;background:white}thead th{background:#edf2f7;text-align:center}tbody tr:nth-child(even){background:#fafbfc}.hidden{display:none}.note{color:#4d5965;font-size:14px}a{color:#135da5}@media print{.controls{display:none}body{background:white}main{padding:0}.panel{break-before:page;border:0}table{font-size:10px}th,td{padding:4px}}'''
js='''function render(){const b=document.querySelector('#bits').value,m=document.querySelector('#metric').value,g=document.querySelector('#group').value;document.querySelectorAll('.panel').forEach(p=>p.classList.toggle('hidden',p.dataset.bits!==b||p.dataset.metric!==m||p.dataset.group!==g));}document.querySelectorAll('select').forEach(s=>s.addEventListener('change',render));render();'''
html_doc = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>总体评价概览表初稿</title><style>'+css+'</style><main><header><h1>总体评价概览表初稿</h1><p>逐项查看水印算法的消息恢复、任务性能与输出变化。表格独立供选择，尚未加入中期报告。</p><p><a href="总体评价概览表初稿.xlsx">下载Excel</a> · <a href="概览表逐配置依据.csv">查看逐配置依据</a></p><p>失真水印固定α=0.01。分类采用HGB；Electricity采用DeepAR；Tourism采用ETS；周海温采用POD。S1为模型输入用途，S2为训练用途，S3为领域固定计算用途。</p></header><div class="controls"><label>消息长度 <select id="bits"><option>64</option><option>32</option></select></label><label>评价指标 <select id="metric">'+''.join(f'<option value="{k}">{v[0]}</option>' for k,v in metrics.items())+'</select></label><label>数据范围 <select id="group"><option>表格与预测</option><option>海温</option></select></label></div>'+''.join(panels)+'<p class="note">—表示该单元格无对应可比较数值，不能视为0；悬停可查看原因。*表示原生嵌入未完成，即使BER为0也不进入用途选择。数值保留五位有效数字，Excel与配套CSV保留原始精度。32位失真水印为SelfID，单独列出。</p><p class="note">用途结果对应攻击前含水印数据。mBER对应其攻击后的消息恢复；不表示受攻击数据的任务表现。Tourism两种用途共用含水印载体，因此保护结果相同。mBER缺少完整攻击集合时不填值，逐类结果见Excel。</p><details><summary>无失真水印：32位消息，按原注册范围单列</summary><p>数据数值保持不变，原始用途结果可复用。Tourism历史PhiMark注册单列，不改称ETS用途结果。CuiXu2020特征退化结果仅作诊断，不作为推荐依据。</p><div class="scroll">'+zerohtml+'</div></details></main><script>'+js+'</script></html>'
font = ROOT / 'papers/dsit2026/fonts/NotoSansSC-Regular.ttf'
shutil.copy2(font, OUT/'NotoSansSC-Regular.ttf')
shutil.copy2(ROOT/'papers/dsit2026/fonts/OFL-NotoSansSC.txt', OUT/'OFL-NotoSansSC.txt')
font_css = '@font-face{font-family:OverviewChinese;src:url("NotoSansSC-Regular.ttf") format("truetype");font-weight:100 900;font-display:swap}body,select{font-family:OverviewChinese,"Microsoft YaHei",sans-serif}'
html_doc=html_doc.replace('</style>',font_css+'</style>')
(OUT / '总体评价概览表初稿.html').write_text(html_doc)
(OUT / '概览表说明.txt').write_text('\n'.join(intro)+'\n')

# Independent arithmetic check: only complete families enter the published mBER.
valid = defaultdict(list)
for r in attacks:
    if r['纳入当前有效BER'] == 'True':
        valid[(r['攻击载体ID'], r['攻击'])].append(Fraction(r['原记录BER']))
arith_checks = 0
for r in averages:
    if not r['mBER']:
        continue
    means = []
    for family in r['攻击集合'].split('、'):
        vals=valid[(r['载体编号'],family)]
        assert vals
        means.append(sum(vals)/len(vals))
    result=float(sum(means)/len(means))
    assert abs(result-float(r['mBER']))<1e-12
    arith_checks+=1
for path, sha in sources.items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==sha
(OUT/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
(OUT/'verification.json').write_text(json.dumps(dict(status='PASS',source_files_unchanged=len(sources),
    protected_utility_links_checked=len(U),complete_mber_arithmetic_checks=arith_checks,
    methods_64=len(methods64),methods_32_distortion=1,methods_zero=3,scenario_columns=len(scenarios),
    new_experiments=0,report_insertion=False),ensure_ascii=False,indent=2)+'\n')
print(OUT)
