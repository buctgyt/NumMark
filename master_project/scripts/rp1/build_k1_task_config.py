"""Render K1 task configuration. This script never loads data or trains models."""
from pathlib import Path
import csv
import hashlib
import html
import importlib.util
import itertools
import json
import zipfile
import xml.etree.ElementTree as ET

from k1_execution_notice import add_execution_notice

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/rp1/k1_dry_bean_task_v1.json'
OUT = ROOT / 'reports/rp1_task_protocol_audit_20261114_v2'
TITLE = 'K1_豆类品种识别任务配置表'


def text_params(params):
    return '；'.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in params.items())


def build():
    c = json.loads(CONFIG.read_text())
    d, s, p, select = c['data'], c['split'], c['input'], c['selection']
    count = sum(m['candidate_count'] for m in c['models'])
    overview = [
        ('用途', '根据种子的16项形态特征识别七个品种，评价水印对已有分类与模型训练的影响。'),
        ('数据与标签', f"UCI Dry Bean，{d['expected_rows']}条记录、16项特征；Class为七分类标签。类别顺序：" + '、'.join(d['classes']) + '，编码0—6。'),
        ('模型安排', 'LR、HGB分别覆盖线性方法和树模型；RBF-SVM作同一划分下的参照。三类模型分别报告，不仅保留最高分模型。'),
        ('一次划分', '每类按60%/20%/20%分为训练、开发、评价集；16个特征完全相同的记录整组分配。固定种子20261114，保存行号清单。比例按整组分配后实际值报告。'),
        ('输入顺序', '原始尺度特征 → 嵌入水印 → 保存并重读 → 输入检查 → 标准化（仅LR/SVM）→ 分类。模型始终使用16列。'),
        ('参数选择', f'{count}个不同参数配置各训练一次，只按原始开发集宏F1选参；每类模型保存一个选定配置。并列差≤1e-12时取候选编号最小者。'),
        ('模型复用', select['selected_artifact'] + '。S1直接复用；S2固定选定参数，对每个水印训练条件拟合一次。'),
        ('评价指标', '两种用途都报告宏F1和准确率的原始值、水印值及下降百分点。主指标：S1为U05、S2为U11a；S1另存预测类别改变率U08。标签、类别顺序和评价记录固定。'),
        ('原始模型检查', c['scoring']['quality']),
        ('当前状态', '配置与适配代码已完成，原始基线已运行；选中参数和结果见当前执行记录。')
    ]
    inputs = [
        ('读入与身份', d['column_order'] + '。' + d['row_id'] + '。' + d['missing_policy']),
        ('模型特征', '、'.join(d['features'])),
        ('水印载体', p['mutable_columns'] + '。Class、行号和划分清单单独保管；实际修改列在嵌入前登记。'),
        ('数值保存', p['storage'] + '。' + p['model_dtype']),
        ('基本输入约束', '；'.join(p['hard_constraints']) + '。' + p['on_constraint_violation']),
        ('标准化', 'LR与SVM逐列用训练均值和标准差计算z=(x−μ)/σ，ddof=0；零方差列缩放因子取1。开发与评价数据只变换，不重新估计。HGB直接输入原始尺度特征。'),
        ('其他处理', p['feature_processing'] + '。' + p['derived_features'])
    ]
    split_rows = [
        ('读取文件', '从UCI发布ZIP读取' + d['member'] + '的第一个工作表；首行为列名。' + d['hash_policy']),
        ('建立重复组', s['group_key'] + '。' + s['duplicate_policy']),
        ('检查冲突', s['label_conflict']),
        ('每类排序', s['group_order']),
        ('切分规则', s['cut_rule']),
        ('保存索引', s['row_order'] + '。检查每类在三个集合都有记录，且重复组无交叉。')
    ]
    scoring = [(k, v) for k, v in [
        ('宏F1', c['scoring']['macro_f1']),
        ('U05／U11a', c['scoring']['U05_U11a']),
        ('准确率', c['scoring']['accuracy']),
        ('准确率下降', c['scoring']['accuracy_decrease']),
        ('U08', c['scoring']['U08']),
        ('简单参照', c['scoring']['majority_baseline']),
        ('原始质量记录', c['scoring']['diagnostics']),
        ('异常候选', select['failure']),
        ('评价集使用', select['test_use']),
        ('结论', c['scoring']['interpretation'])
    ]]
    def rows(pairs):
        return [{'配置项': k, '执行规定': v} for k, v in pairs]
    decision_rows = [
        {'要点': '做什么', '说明': '根据豆子的16项形态特征识别品种，检查加水印后是否影响分类用途。'},
        {'要点': '是否用水印数据训练', '说明': '包含。方案分别检查“已有模型读取水印数据”和“用水印数据训练新模型”两种用途。'},
        {'要点': '建议', '说明': '两种用途都保留。先检查原始模型的表现，再评价已有模型读取水印数据，最后评价用水印数据训练模型。'},
        {'要点': '工作量', '说明': '第一种用途复用已有模型；第二种用途对每个水印条件分别训练逻辑回归、HGB和RBF-SVM。参数固定，每个条件各训练一次。'},
        {'要点': '当前进度', '说明': '任务配置与原始基线已完成，水印实验尚未开始。'}
    ]
    stage_comparison = [
        {'对比项': '要回答什么', '① 已有模型读取水印数据': '数据加水印后，已有模型还能否正确识别品种？', '② 用水印数据训练模型': '数据加水印后，用它训练出的模型，分类性能是否改变？'},
        {'对比项': '哪里加水印', '① 已有模型读取水印数据': '用于评价的豆子特征', '② 用水印数据训练模型': '用于训练的豆子特征'},
        {'对比项': '用什么数据训练', '① 已有模型读取水印数据': '原始训练数据', '② 用水印数据训练模型': '水印训练数据；品种标签仍用原始标签'},
        {'对比项': '需要重新训练吗', '① 已有模型读取水印数据': '不需要。原始模型训练完成后保持固定。', '② 用水印数据训练模型': '需要。每个水印条件下，三个模型分别训练一次。'},
        {'对比项': '怎样比较', '① 已有模型读取水印数据': '同一个模型，分别读取原始、水印评价数据，比较分类表现和预测类别。', '② 用水印数据训练模型': '原始数据训练的模型与水印数据训练的模型，读取同一份原始评价数据，比较分类表现。'}
    ]
    model_summary = [
        {'模型': '逻辑回归', '为什么安排': '提供线性分类方法的比较结果。'},
        {'模型': 'HGB（直方图梯度提升树）', '为什么安排': '提供树模型的比较结果，考察更复杂的特征关系。'},
        {'模型': 'RBF-SVM（支持向量机）', '为什么安排': '原研究使用过SVM，本项目用明确的RBF核配置作参照。'}
    ]
    model_rows = []
    candidates = []
    for m in c['models']:
        model_rows.extend(rows([
            (m['id'] + '：作用', m['role'] + '。' + m['rationale']),
            (m['id'] + '：输入', m['preprocessing']),
            (m['id'] + '：固定参数', text_params(m['params'])),
            (m['id'] + '：候选参数', text_params(m['grid']) + f"；共{m['candidate_count']}组")
        ]))
        grid = list(itertools.product(*m['grid'].values()))
        assert len(grid) == m['candidate_count']
        for i, values in enumerate(grid, 1):
            candidates.append({'候选编号': f"{m['id']}-{i:02d}", '模型': m['name'], '候选参数': text_params(dict(zip(m['grid'], values)))})
    stage_rows = []
    stage_keys = {'purpose': '目的', 'watermark_input': '修改位置', 'train_input': '训练数据', 'preprocessing': '预处理', 'model': '模型处理', 'reference': '评价参照', 'metrics': '指标'}
    for stage in c['stages']:
        for key, label in stage_keys.items():
            value = stage[key]
            stage_rows.append({'阶段': stage['id'], '配置项': label, '执行规定': '、'.join(value) if isinstance(value, list) else value})
    tables = [('任务配置', rows(overview)), ('模型参数', model_rows), ('输入处理', rows(inputs)),
              ('水印作用阶段', stage_rows), ('划分细则', rows(split_rows)), ('评分与检查', rows(scoring)),
              ('候选参数清单', candidates), ('输出文件', [{'文件': o['file'], '内容': o['content']} for o in c['outputs']])]
    e = html.escape
    def table(rr):
        return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + e(k) + '</th>' for k in rr[0]) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + e(str(v)) + '</td>' for v in r.values()) + '</tr>' for r in rr) + '</tbody></table></div>'
    sections = '<details id="execution" class="execution"><summary>执行细则：模型参数、输入处理和评分规则（实施时查看）</summary>'
    for i, (name, rr) in enumerate(tables):
        content = table(rr)
        sections += f'<section id="s{i}"><h2>{e(name)}</h2>{content}</section>'
    formula_rows = [{'字段': x['field'], '关系': x['formula'], '依据': x['basis']} for x in p['formula_diagnostics']]
    sections += '<section id="relations"><h2>字段关系检查</h2><p>' + e(c['revision_note']) + '</p><details><summary>查看六项关系与记录方式</summary>' + table(formula_rows) + '<p>' + e(p['diagnostic_output']) + '</p></details></section>'
    runtime = c['runtime']
    sections += '<section id="runtime"><h2>运行环境</h2><p>规定使用Python ' + runtime['python'] + '；' + e(text_params(runtime['packages'])) + '。</p><p>线程设置：' + e(text_params(runtime['threads'])) + '。</p><p>' + e(runtime['record']) + '。本轮未安装环境。</p></section>'
    sections += '<section id="sources"><h2>依据</h2><p>' + e(c['rule_origin']) + '原论文的10折验证分数与本项目一次划分的分数分别记录。</p><ol>' + ''.join('<li><a href="' + e(x['url'], quote=True) + '">' + e(x['name']) + '</a></li>' for x in c['sources']) + '</ol></section>'
    sections += '</details>'
    css = """@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1180px;margin:auto;padding:24px}header,section{background:#fff;border:1px solid #d8e1e7;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#000}h1{font-size:28px}h2{font-size:21px}p{margin:8px 0 16px}a{color:#245e85}nav{display:flex;gap:12px 20px;flex-wrap:wrap}.lead{padding:14px;background:#edf4f8;border-left:4px solid #386d8e}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:15px;table-layout:fixed}th,td{text-align:left;vertical-align:top;border:1px solid #dbe3e9;padding:12px;overflow-wrap:anywhere}th{background:#edf3f7}th:first-child,td:first-child{width:160px}tbody tr:nth-child(even){background:#fafbfc}summary{cursor:pointer;color:#245e85;margin:10px 0}small{color:#566572}li{margin:8px 0}#s3 th:first-child,#s3 td:first-child{width:70px}#s3 th:nth-child(2),#s3 td:nth-child(2){width:130px}#s7 th:first-child,#s7 td:first-child{width:260px}@media(max-width:700px){main{padding:8px}header,section{padding:14px}h1{font-size:24px}table{font-size:14px}th:first-child,td:first-child{width:100px}#s3 table,#s6 table,#s7 table,#relations table{min-width:570px}}@media print{body{background:white}main{padding:0;max-width:none}nav{display:none}section{border:0;padding:12px 0;break-inside:auto}tr{break-inside:avoid}@page{size:A4;margin:12mm}}"""
    css += '''.execution{background:white;border:1px solid #d8e1e7;border-radius:8px;padding:18px 24px;margin:20px 0}.execution>summary{font-size:18px;font-weight:bold}.execution section{border:0;padding:12px 0}#stage-summary th:first-child,#stage-summary td:first-child{width:145px}#model-summary th:first-child,#model-summary td:first-child{width:280px}.recommendation{background:#edf4f8} @media(max-width:700px){#stage-summary table{min-width:610px}#model-summary th:first-child,#model-summary td:first-child{width:140px}.execution{padding:14px}}'''
    reader_sections = '<section id="stage-summary"><h2>水印作用阶段：是否用水印数据训练？</h2><p><b>包含，但只在第二种用途中训练。</b>两种用途分别评价，三类模型都按下面的方式比较。</p>' + table(stage_comparison) + '<p>两种比较分别进行：第一种修改评价数据，第二种修改训练数据；品种标签始终保持原始值。</p></section>'
    reader_sections += '<section class="recommendation" id="recommendation"><h2>我的建议</h2><p><b>两种用途都保留，先做第一种，再做第二种。</b>第一种回答“已有模型还能不能用这份数据”，第二种回答“这份数据还能不能用来训练模型”，两者提供不同的用途证据。</p><p>后续先检查原始模型的表现，再做水印比较。第一种复用已有模型；第二种每个水印条件需要分别训练三个模型，工作量更大。</p></section>'
    reader_sections += '<section id="evaluation-summary"><h2>分类表现用什么检查？</h2><p><b>宏F1为主，准确率作对照。</b>宏F1把每个类别的识别表现等权汇总；准确率表示全部样本中答对的比例。两种用途都报告原始分数、水印分数和下降百分点，另看逐类结果，检查少数类是否受影响。</p><p><a href="已知类别识别_评价规则与数据覆盖方案.html">查看分类共同规则和补充数据取舍</a>。Dry Bean是这一任务类别的一个实例。</p></section>'
    reader_sections += '<section id="model-summary"><h2>为什么用这三个模型？</h2>' + table(model_summary) + '<p>分别报告三个模型的结果，用于观察水印影响是否因方法而异。</p></section>'
    navigation = '''<script>function revealTarget(){const el=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(!el)return;for(let p=el;p;p=p.parentElement){if(p.tagName==='DETAILS')p.open=true;}el.scrollIntoView();}addEventListener('hashchange',revealTarget);if(location.hash)revealTarget();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.wasOpen=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>{d.open=d.dataset.wasOpen==='true'}));</script>'''
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{c['title']} v{c['version']}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · K1配置 v{c['version']} · 阅读顺序已调整</small><h1>{c['title']}</h1><p class="lead"><b>要做的事：检查豆子特征数据加水印后，是否影响品种识别。</b><br>既检查已有模型使用水印数据，也检查用水印数据训练模型。</p><p>采用逻辑回归、HGB、RBF-SVM三个模型。原始分类基线已完成，选中模型已保存；水印实验尚未开始。</p><nav><a href="../rp1_k1_baselines_20261114/K1_三套分类任务配置与原始结果.html">原始分类结果</a><a href="#stage-summary">水印作用阶段</a><a href="#recommendation">实施建议</a><a href="#execution">执行细则</a><a href="{TITLE}.xlsx">下载Excel</a><a href="四项任务协议对齐与简化审查.html#K1">返回总表</a></nav></header>{reader_sections}{sections}<p><a href="K1_任务配置.json">下载结构化配置</a></p></main>{navigation}</body></html>'''
    OUT.mkdir(parents=True, exist_ok=True)
    page = add_execution_notice(page)
    (OUT / (TITLE + '.html')).write_text(page)
    (OUT / 'K1_任务配置.json').write_text(CONFIG.read_text())
    with (OUT / 'K1_候选参数清单.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(candidates[0])); w.writeheader(); w.writerows(candidates)
    spec = importlib.util.spec_from_file_location('metric_doc', ROOT / 'scripts/rp1/build_metric_framework_v4.py')
    lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib); lib.OUT = OUT
    workbook_tables = [('先看任务说明', decision_rows), ('水印作用阶段对照', stage_comparison), ('模型选择说明', model_summary)] + tables
    lib.make_workbook(workbook_tables, filename=TITLE + '.xlsx', verification='K1_workbook_verification.json')
    checks = []
    def check(name, passed):
        checks.append({'check': name, 'passed': bool(passed)})
        assert passed, name
    check('16列与7类固定', len(d['features']) == 16 and len(set(d['features'])) == 16 and len(d['classes']) == 7)
    check('划分一次、无重复抽样', s['count'] == 1 and not s['cv'] and not s['resampling'])
    check('17个唯一候选', len(candidates) == 17 and len({r['候选编号'] for r in candidates}) == 17)
    check('不触发内部CV或早停划分', c['models'][1]['params']['early_stopping'] is False and c['models'][2]['params']['probability'] is False)
    check('复用选定模型且不重新调水印参数', not select['refit'] and not select['watermark_tuning'])
    check('原始基线授权范围', c['experiments_authorized'] is True and c['authorization_scope'].startswith('仅原始分类基线'))
    check('全部表格单元格有内容', all(str(v).strip() for _, rr in workbook_tables for r in rr for v in r.values()))
    check('配置副本一致', (OUT / 'K1_任务配置.json').read_bytes() == CONFIG.read_bytes())
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT / (TITLE + '.xlsx')) as z:
        for i, (name, rr) in enumerate(workbook_tables, 1):
            sheet = ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back = [[''.join(cell.itertext()) for cell in row.findall('s:c/s:is', ns)] for row in sheet.findall('s:sheetData/s:row', ns)]
            check('Excel一致 ' + name, back == [list(rr[0])] + [list(r.values()) for r in rr])
    receipt = {'passed': True, 'scope': '配置与生成文件一致性检查；未执行数据读取或模型训练', 'config_sha256': hashlib.sha256(CONFIG.read_bytes()).hexdigest(), 'checks': checks, 'experiments_run': False}
    (OUT / 'K1_verification.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'report': str(OUT / (TITLE + '.html')), 'checks': len(checks), 'experiments_run': False}, ensure_ascii=False))


if __name__ == '__main__':
    build()
