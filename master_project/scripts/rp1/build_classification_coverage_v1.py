"""Build classification rules and screening documents; no dataset/model execution."""
from pathlib import Path
import hashlib
import html
import importlib.util
import json
import re
import zipfile
import xml.etree.ElementTree as ET

from k1_execution_notice import add_execution_notice

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/rp1/classification_evaluation_coverage_v1.json'
OUT = ROOT / 'reports/rp1_task_protocol_audit_20261114_v2'
TITLE = '已知类别识别_评价规则与数据覆盖方案'


def build():
    c = json.loads(CONFIG.read_text())
    e = html.escape
    references = {s['id'] for s in c['sources']}
    def text(value):
        return re.sub(r'\b(?:D\d|P\d|M\d)\b', lambda m: f'<a href="#ref-{m[0]}">{m[0]}</a>' if m[0] in references else m[0], e(str(value)))
    def pairs(items):
        return [{'项目': k, '规定': v} for k, v in items]
    def table(rr):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + e(k) + '</th>' for k in rr[0]) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + text(v) + '</td>' for v in r.values()) + '</tr>' for r in rr) + '</tbody></table></div>'
    summary = pairs([
        ('评价范围', c['decision']['scope']), ('怎么评价', c['decision']['metrics']),
        ('数据安排', c['decision']['datasets']), ('接下来做什么', c['decision']['next']),
        ('当前状态', c['decision']['current_status'])
    ])
    metric_rows = [
        {'内容': '宏F1：主指标', '回答什么': '各个类别的识别表现有没有下降？', '统一规定': '先逐类计算F1，再等权平均；二分类也平均两个类别。原始和水印使用同一类别清单。M1'},
        {'内容': '准确率：对照列', '回答什么': '全部样本中有多少被正确分类？', '统一规定': '正确数÷评价记录总数；与宏F1同时给出原始值、水印值和下降幅度。P1、P2、P3'},
        {'内容': '逐类结果：诊断', '回答什么': '是不是某些类别，尤其少数类，受到更大影响？', '统一规定': '保留各类Precision、Recall、F1和样本数，以及混淆矩阵。HTRU2突出展示脉冲星类。P4'},
        {'内容': '类别改变率：已有补充项', '回答什么': '已有模型的哪些预测发生了变化？', '统一规定': '沿用U08，仅用于固定模型读取水印数据；改变可能是改对或变错，另看分类性能。'}
    ]
    candidates_short = [{'数据集／用途': x['name'] + '／' + x['task'], '增加的覆盖': x['coverage'], '本轮取舍': x['decision'] + '。' + x['screen_status'] + '。' + '、'.join(x['sources'])} for x in c['candidates']]
    coverage = [{'覆盖要求': x['requirement'], '理由': x['reason'], '如何核查': x['verification']} for x in c['coverage_requirements']]
    stage_rows = [{'用途': x['name'], '修改哪里': x['watermark_location'], '比较方式': x['compare'], '共同评价': '宏F1、准确率的原始值／水印值／下降值；宏F1对应' + x['primary_metric_id']} for x in c['stages']]
    scoring = pairs([
        ('宏F1计算', c['scoring']['primary']['formula'] + '。分母为0时该类F1记0；二分类也对两个类别等权。'),
        ('准确率', c['scoring']['accuracy']['formula']),
        ('性能下降', c['scoring']['decrease']['formula'] + '，单位百分点；正数下降，负数提高；保留原始值和水印值。'),
        ('类别与记录', c['scoring']['label_set'] + '。' + c['scoring']['population']),
        ('逐类与混淆矩阵', '逐类保存：' + '、'.join(c['scoring']['diagnostics']['per_class']) + '。' + c['scoring']['diagnostics']['confusion_matrix']),
        ('没有预测到某类', c['scoring']['diagnostics']['zero_precision_denominator']),
        ('输出异常', c['scoring']['invalid_output']),
        ('跨数据集比较', c['scoring']['cross_dataset_summary']),
        ('用途是否达标', c['scoring']['tolerance']),
        ('本轮不增加', '；'.join(c['scoring']['exclude_as_common_metrics']))
    ])
    training_names = {
        'data_partitions': '数据划分', 'split_requirements': '类别覆盖', 'leakage_check': '记录隔离',
        'selection': '模型选参', 'dimension_sensitive_parameters': '参数适配', 'preprocessing': '输入处理',
        'repetitions': '执行次数', 'simple_reference': '简单参照', 'minimum_check': '原始能力检查',
        'evidence_strength': '检查结论', 'poor_models': '原始表现不足', 'author_code': '代码来源'
    }
    training = pairs([(name, c['baseline_and_training'][k]) for k, name in training_names.items()])
    detail_names = {'input': '输入', 'output': '输出', 'use': '实际用途', 'coverage': '独特覆盖', 'label_reference': '评价参照', 'split': '划分规则', 'implementation': '实施依据', 'pending': '下一步核验', 'execution_status': '执行状态'}
    details = [{'数据集': x['name'], '项目': label, '规定': x[k]} for x in c['candidates'] for k, label in detail_names.items()]
    alternative_rows = [{'数据集': x['name'], '取舍': x['decision'], '理由': x['reason'] + ' ' + x['source']} for x in c['alternatives']]
    evidence = [{'来源': x['source'], '文献做法': x['finding'], '本项目采用什么': x['adoption']} for x in c['evidence']]
    output_rows = pairs([('共同记录字段', '、'.join(c['scoring']['result_fields'])), ('固定模型用途另存', '、'.join(c['scoring']['S1_extra_fields']))])
    next_rows = [{'顺序': str(x['order']), '下一步': x['action'], '交付物': x['deliverable']} for x in c['next_steps']]
    sources_rows = [{'编号': x['id'], '来源': x['name'], '支持内容': x['supports'], '链接': x['url']} for x in c['sources']]
    tables = [('先看结论', summary), ('分类评价规则', metric_rows), ('数据取舍', candidates_short), ('两种用途', stage_rows),
              ('数据覆盖要求', coverage), ('评分细则', scoring), ('训练与原始检查', training), ('候选数据详情', details),
              ('其他候选取舍', alternative_rows), ('文献依据', evidence), ('结果字段', output_rows), ('下一步', next_rows), ('来源', sources_rows)]
    title = c['title']
    sections = '<section id="metrics"><h2>分类表现怎样检查？</h2>' + table(metric_rows) + '<p><b>下降幅度＝原始分数－水印分数。</b>分数按百分数展示时，差值用百分点；例如准确率93%变为92%，下降1个百分点。计算使用未舍入的分数，负值照实保留。</p></section>'
    sections += '<section id="datasets"><h2>本轮的数据取舍</h2>' + table(candidates_short) + '<p>Dry Bean和HTRU2分别覆盖多分类与二分类、不同数值类型和不同来源。气体数据增加128列传感器特征与时间批次覆盖，官方文件和划分已核验。</p><p><b>HTRU2和气体数据已完成任务实现审查；原始模型表现仍待检查。</b></p></section>'
    sections += '<section id="next"><h2>下一步</h2><p>' + e(c['decision']['next']) + ' 三套数据沿用共同评分规则，不逐个另造指标。</p></section>'
    sections += '<details id="details"><summary>展开规则依据、覆盖要求与实施检查</summary>'
    for anchor, name, rr in [('stages','两种用途怎样比较',stage_rows),('coverage','数据覆盖要求',coverage),('scoring','统一评分细则',scoring),('training','模型与原始能力检查',training)]:
        sections += f'<section id="{anchor}"><h2>{name}</h2>' + table(rr) + '</section>'
    sections += '<section><h2>各数据集的实施准备</h2>'
    for x in c['candidates']:
        rr = pairs([(label, x[k]) for k,label in detail_names.items()])
        sections += '<article id="data-' + x['id'] + '"><h3>' + e(x['name'] + '：' + x['task']) + '</h3><p>' + e(f"官方说明：{x['rows']}条记录、{x['features']}项特征、{x['classes']}类；{x.get("file_status", "文件状态见实施准备")}") + '</p>' + table(rr) + '</article>'
    sections += '</section><section id="alternatives"><h2>其他候选的取舍</h2>' + table(alternative_rows) + '</section>'
    sections += '<section id="evidence"><h2>文献做法与项目规定</h2>' + table(evidence) + '<p>' + e(c['coverage_origin']) + '</p></section>'
    sections += '<section><h2>结果记录与后续交付</h2>' + table(output_rows) + table(next_rows) + '</section>'
    sections += '<section id="sources"><h2>来源</h2><ol>' + ''.join('<li id="ref-' + x['id'] + '"><a href="' + e(x['url'], quote=True) + '">' + e(x['id'] + ' ' + x['name']) + '</a><p>' + e(x['supports']) + '</p></li>' for x in c['sources']) + '</ol></section></details>'
    css = """@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1220px;margin:auto;padding:22px}header,section{background:#fff;padding:24px;border:1px solid #dbe2e8;border-radius:8px;margin-bottom:20px}h1,h2,h3{color:#000}h1{font-size:27px}h2{font-size:21px}h3{font-size:18px}a{color:#225f86}.lead{padding:14px;background:#edf4f8;border-left:4px solid #386e8f}nav{display:flex;flex-wrap:wrap;gap:10px 20px}table{width:100%;border-collapse:collapse;font-size:15px;table-layout:fixed}td,th{border:1px solid #dce3e8;vertical-align:top;text-align:left;padding:12px;overflow-wrap:anywhere}th{background:#edf3f7}th:first-child,td:first-child{width:190px}tbody tr:nth-child(even){background:#fafbfc}.scroll{overflow:auto}details{background:#fff;border:1px solid #dbe2e8;border-radius:8px;padding:18px 24px}summary{font-size:18px;font-weight:bold;cursor:pointer;color:#225f86}details section{border:0;padding:16px 0;margin:0}article{margin:16px 0 28px}li{margin:12px 0}small{color:#58666f}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}h1{font-size:23px}table{min-width:650px;font-size:14px}}@media print{nav{display:none}body{background:white}section{border:0}main{max-width:none;padding:0}tr{break-inside:avoid}@page{size:A4 landscape;margin:12mm}}"""
    script = """<script>function reveal(){const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(!e)return;for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView();}addEventListener('hashchange',reveal);if(location.hash)reveal();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.open=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>d.open=d.dataset.open==='true'));</script>"""
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} v{c['version']}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · K1分类共同规则 v{c['version']}</small><h1>{title}</h1><p class="lead"><b>统一用宏F1和准确率检查分类表现。</b><br>{e(c['decision']['datasets'])}</p><p>两种用途都保留：已有模型读取水印数据，以及用水印数据训练模型。本轮完成新增任务实现审查，已核验文件并固定划分，尚未开展实验。</p><nav><a href="新增分类数据集_任务实现审查.html">新增数据任务实现审查</a><a href="#metrics">怎样评价</a><a href="#datasets">数据取舍</a><a href="#details">规则与依据</a><a href="{TITLE}.xlsx">下载Excel</a><a href="四项任务协议对齐与简化审查.html#K1">返回总表</a></nav></header>{sections}<p><a href="分类评价规则与覆盖配置.json">结构化配置</a> · <a href="K1_豆类品种识别任务配置表.html">Dry Bean具体任务配置</a></p></main>{script}</body></html>'''
    OUT.mkdir(parents=True, exist_ok=True)
    page = add_execution_notice(page)
    (OUT / (TITLE + '.html')).write_text(page)
    (OUT / '分类评价规则与覆盖配置.json').write_text(CONFIG.read_text())
    spec = importlib.util.spec_from_file_location('metric_doc', ROOT / 'scripts/rp1/build_metric_framework_v4.py')
    lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib); lib.OUT = OUT
    lib.make_workbook(tables, filename=TITLE + '.xlsx', verification='classification_workbook_verification.json')
    checks = []
    def check(name, ok):
        checks.append({'check': name, 'passed': bool(ok)})
        assert ok, name
    check('未执行或授权实验', not c['experiments_run'] and not c['experiments_authorized'])
    check('固定两种用途及主指标', [(s['id'], s['primary_metric_id']) for s in c['stages']] == [('S1','U05'),('S2','U11a')])
    check('输出改变率仅S1', c['scoring']['output_disagreement']['stages'] == ['S1'])
    check('实现审查与原始性能分开登记', all('原始模型检查待完成' in x['execution_status'] for x in c['candidates'][1:3]))
    check('覆盖二分类和多分类', any(x['classes']==2 for x in c['candidates']) and any(x['classes']>2 for x in c['candidates']))
    check('所有单元格有内容', all(str(v).strip() for _,rr in tables for row in rr for v in row.values()))
    check('结构化配置一致', CONFIG.read_bytes() == (OUT/'分类评价规则与覆盖配置.json').read_bytes())
    check('候选引用有效', all(set(x['sources']) <= references for x in c['candidates']))
    ns = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,(name,rr) in enumerate(tables,1):
            sh = ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back = [[''.join(cell.itertext()) for cell in row.findall('s:c/s:is',ns)] for row in sh.findall('s:sheetData/s:row',ns)]
            check('Excel一致 '+name, back == [list(rr[0])]+[list(row.values()) for row in rr])
    (OUT/'classification_verification.json').write_text(json.dumps({'passed':True,'scope':'配置与文档一致性，未运行数据实验','config_sha256':hashlib.sha256(CONFIG.read_bytes()).hexdigest(),'checks':checks},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/(TITLE+'.html')),'checks':len(checks),'experiments_run':False},ensure_ascii=False))


if __name__ == '__main__':
    build()
