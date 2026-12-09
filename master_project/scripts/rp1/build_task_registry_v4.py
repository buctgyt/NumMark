"""Render the audited task/metric registry. Reads documents and code; runs no experiments."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import html
import json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/rp1/task_metric_registry_v4_2.json'
COMMON = ['S01', 'U01', 'U04', 'U02', 'U03']


def build(out, metric_tables, workbook, sources):
    def record(path):
        raw = path.read_bytes()
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()
        return raw

    cfg = json.loads(record(CONFIG))
    record(Path(__file__))
    datasets = {r['数据集编号']: r for r in csv.DictReader(
        record(ROOT / cfg['dataset_source']).decode('utf-8-sig').splitlines())}
    selection=json.loads(record(ROOT/'configs/rp1/task_selection_v4_4.json'))
    cfg['removed_tasks']=[]
    for t in cfg['tasks']:
        reason=selection['excluded_datasets'].get(t['dataset_id']) or selection['excluded_tasks'].get(t['task_id'])
        if reason:
            cfg['removed_tasks'].append({'数据集':t['dataset_id']+' · '+datasets[t['dataset_id']]['数据集'], '任务编号':t['task_id'], '任务':t['task'], '处理':'移出当前评价清单', '原因':reason})
    removed={r['任务编号'] for r in cfg['removed_tasks']}
    cfg['tasks']=[t for t in cfg['tasks'] if t['task_id'] not in removed]
    datasets={k:v for k,v in datasets.items() if k not in selection['excluded_datasets']}
    cfg['dataset_domains']={k:v for k,v in cfg['dataset_domains'].items() if k in datasets}
    cfg['selection']=selection
    metrics = {r['编号']: r for _, rows in metric_tables for r in rows}
    from build_task_admission_v4 import build as build_admission
    admission_summary = build_admission(out, cfg, datasets, workbook, sources)
    tasks = cfg['tasks']
    assert len({t['task_id'] for t in tasks}) == len(tasks)
    assert {t['dataset_id'] for t in tasks} == set(datasets)
    visible, details, mappings = [], [], []
    for t in tasks:
        d = datasets[t['dataset_id']]
        assert all(mid in metrics for mid in t['metric_ids'])
        assert all(t[k] for k in t)
        for evidence in t['evidence']:
            record(ROOT / evidence.split('#')[0])
        row = {
            '任务编号': t['task_id'],
            '数据集与任务': f"{t['dataset_id']} · {d['数据集']}\n{t['task']}",
            '评价层面与视角': t['view'],
            '模型或计算程序': t['program'],
            '评价参照': t['reference'],
            '对应指标': '；'.join(mid + ' ' + metrics[mid]['评价指标'] for mid in t['metric_ids']),
            '用途与处理结论': t['decision'] + '。' + t['note'],
        }
        visible.append(row)
        details.append({**row,
            '应用领域': cfg['dataset_domains'][t['dataset_id']],
            '数据结构与数值类型': d['修订后数据结构'] + '；' + d['数值类型'],
            '输入单元与字段': d['记录单位与字段'],
            '受保护字段': d['受保护字段'],
            '水印作用位置': t['watermark_stage'],
            '数据划分': d['数据划分摘要'],
            '评分范围与单位': t['scoring_scope'],
            '任务定位': t['admission']['role'],
            '具体用途': t['admission']['purpose'],
            '独特覆盖或补充作用': t['admission']['coverage'],
            '原始性能或输出基线': t['admission']['原始性能或输出基线'],
            '简单参照': t['admission']['简单参照'],
            '已做质量检查': t['admission']['已做质量检查'],
            '目标与原始输出': t['admission']['target'],
            '可修改输入字段': t['admission']['input_fields'],
            '索引与预测版本': t['admission']['score_binding'],
            '模型程序及数据版本': t['admission']['versions'],
            '结论层级': t['admission']['level'],
            '容差及验收状态': '无有来源的用途验收门槛；当前只支持本行列明的结论层级。',
            '后续处理': t['admission']['gap'],
            '核查来源': '；'.join(t['evidence']),
            '历史结果来源': d['结果来源'],
        })
        for mid in t['metric_ids']:
            mappings.append({'指标编号': mid, '评价指标': metrics[mid]['评价指标'],
                             '关联任务': t['task_id'], '适用范围与状态': t['decision']})
    for mid in COMMON:
        mappings.append({'指标编号': mid, '评价指标': metrics[mid]['评价指标'],
                         '关联任务': f'全部{len(datasets)}个数据集：数据性质评价',
                         '适用范围与状态': '同一输入、字段与保存产物；按各指标有效条件计算，不新增下游任务。'})
    audits = cfg['audit']
    for r in audits:
        for evidence in r['核查来源'].split('；'):
            record(ROOT / evidence.split('#')[0])
    coverage = []
    for did, d in datasets.items():
        related = [t for t in tasks if t['dataset_id'] == did]
        active = [t for t in related if t['admission']['role'] != '结构诊断' and not t['decision'].startswith('暂停')]
        coverage.append({
            '数据集': did + ' · ' + d['数据集'],
            '应用领域': cfg['dataset_domains'][did],
            '数据结构与数值类型': d['修订后数据结构'] + '；' + d['数值类型'],
            '数据性质指标': '、'.join(COMMON),
            '任务编号': '、'.join(t['task_id'] for t in related),
            '已登记用途': '；'.join(t['task'] for t in active) or '分类任务暂停；当前无准入用途',
            '诊断单列': '；'.join(t['task_id'] + ' ' + t['task'] for t in related if t['admission']['role'] == '结构诊断') or '无结构诊断项',
            '选取依据': d['任务匹配说明（事后归纳）'],
            '覆盖解释': '既有数据的用途归纳；结构诊断与完整任务分别呈现，不要求每个数据集覆盖全部视角。',
        })
    tables = [('数据集与任务表', visible), ('任务登记明细', details),
              ('任务审查与去重', audits), ('分类与任务选择规则', cfg['rules']),
              ('指标任务映射', mappings), ('数据集覆盖', coverage)]
    assert all(all(v != '' and v is not None for v in r.values()) for _, rr in tables for r in rr)
    for name, rr in tables:
        with (out / (name + '.csv')).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, list(rr[0]))
            writer.writeheader()
            writer.writerows(rr)
    workbook(tables, filename='数据集与任务表.xlsx', verification='task_workbook_verification.json')
    (out / '任务指标登记.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    render(out, tables, tasks)
    summary = {'version': cfg['version'], 'datasets': len(datasets), 'tasks': len(tasks),
               'admission_review': admission_summary,
               'decisions': dict(Counter(t['decision'] for t in tasks)),
               'audit_items': len(audits), 'selection_rules': len(cfg['rules']),
               'missing_metric_ids': [], 'experiments_run': False}
    (out / 'task_registry_verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def render(out, tables, tasks):
    public = {n: r for n, r in tables if n != '任务登记明细'}
    details = dict(tables)['任务登记明细']
    payload = json.dumps(public, ensure_ascii=False).replace('<', '\\u003c')
    detail_json = json.dumps({r['任务编号']: r for r in details}, ensure_ascii=False).replace('<', '\\u003c')
    task_json = json.dumps({t['task_id']: t['metric_ids'] for t in tasks}, ensure_ascii=False)
    text = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>数据集与任务表 v4.4</title><style>
@font-face{font-family:LocalCN;src:url(ui_font.ttf)}*{box-sizing:border-box}body{margin:0;color:#213746;background:#f4f6f8;font:15px/1.7 LocalCN,"Microsoft YaHei",sans-serif}header{padding:24px 30px;background:#203d50;color:white}h1{font-size:27px;margin:0 0 8px}header p{margin:6px 0}a{color:#206284}header a{color:#c9eaff}main{padding:20px 26px}nav,.bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:14px 0}button,input,select{font:inherit;padding:7px 11px;border:1px solid #b7c9d4;border-radius:5px;background:white;color:#203d50}button{cursor:pointer}button.active{background:#203d50;color:white}input{width:330px;max-width:85vw}.note{background:#e9f0f4;padding:12px 16px}.scroll{overflow:auto;max-height:72vh;background:white;border:1px solid #cbd7de}table{border-collapse:separate;border-spacing:0;table-layout:fixed;width:100%;min-width:1400px}th,td{padding:12px;border-bottom:1px solid #dce5e9;text-align:left;vertical-align:top;white-space:pre-line;overflow-wrap:anywhere}th{position:sticky;top:0;background:#e2edf3;z-index:1}td{font-size:14px}tr:nth-child(even){background:#f7fafb}details{margin-top:8px}summary{cursor:pointer;color:#206284}dt{font-weight:bold;margin-top:8px}dd{margin:0}footer{margin-top:12px;color:#536c7b}
</style><header><h1>数据集与任务表</h1><p>DATASETCOUNT个数据集 · TASKCOUNT项任务登记 · v4.4 · 与评价指标体系表按编号对应</p><p><a href="评价指标体系表_BER统一版.html">评价指标体系表</a> · <a href="数据集与任务表.xlsx">下载Excel</a> · <a href="研究内容二评价规则.html">分类与任务选择规则</a> · <a href="任务准入审查.html">任务准入审查</a></p></header>
<main><div class="note">研究内容二：数据性质保持＋下游用途保持。下游用途按评价参照区分任务性能变化和任务输出保持；同一任务可以采用两个视角。方法与领域分别登记。通过任务、结构诊断和历史补充分别登记；已移除项目见准入清单，本轮未运行实验。</div>
<nav id="tabs"></nav><div class="bar"><input id="search" aria-label="搜索任务" placeholder="搜索数据集、任务或指标"><select id="metric" aria-label="按指标筛选"><option value="">全部指标</option></select><span id="count"></span><a id="csv">下载本页CSV</a></div>
<div class="scroll"><table><colgroup id="cols"></colgroup><thead id="head"></thead><tbody id="body"></tbody></table></div><footer>展开任务编号下的“详情”查看评分范围、数据划分、作用位置、原始基线、准入状态及版本引用。直接波形误差和标准化输入差已并入数据失真，历史数值未修改。</footer></main>
<script>const tables=TABLES,details=DETAILS,taskMetrics=TASKMETRICS;const $=id=>document.getElementById(id);const node=(tag,t)=>{const e=document.createElement(tag);e.textContent=t;return e};let current='数据集与任务表';
const mids=[...new Set(Object.values(taskMetrics).flat().concat(['S01','U01','U04','U02','U03']))].sort();for(const mid of mids){const o=node('option',mid);o.value=mid;$('metric').append(o)}
function render(){const all=tables[current],keys=Object.keys(all[0]);$('head').replaceChildren();$('cols').replaceChildren();const hr=document.createElement('tr');let weights=keys.map(k=>k==='任务编号'||k==='指标编号'||k==='编号'?110:k==='数据集与任务'?260:k==='用途与处理结论'||k==='规则内容'?340:230);let sum=weights.reduce((a,b)=>a+b,0);keys.forEach((k,i)=>{hr.append(node('th',k));const c=document.createElement('col');c.style.width=100*weights[i]/sum+'%';$('cols').append(c)});$('head').append(hr);$('body').replaceChildren();const q=$('search').value.toLowerCase(),m=$('metric').value;
const shown=all.filter(r=>/^d\d{2}(?:-[ts]\d{2})?$/.test(q)&&r['任务编号']?r['任务编号'].toLowerCase().startsWith(q):Object.values({...r,...(details[r['任务编号']]||{})}).join(' ').toLowerCase().includes(q)).filter(r=>!m||(current==='数据集与任务表'?(taskMetrics[r['任务编号']]||[]).includes(m):Object.values(r).join(' ').includes(m)));
for(const r of shown){const tr=document.createElement('tr');keys.forEach((k,i)=>{const td=node('td',r[k]);if(k==='对应指标'||k==='指标编号'){const text=r[k];td.replaceChildren();const parts=text.split(/(U\d{2}[ab]?|S01)/g);for(const part of parts){if(/^(U\d{2}[ab]?|S01)$/.test(part)){const a=node('a',part);a.href='评价指标体系表_BER统一版.html?metric='+encodeURIComponent(part);td.append(a)}else td.append(document.createTextNode(part))}}
if(i===0&&details[r['任务编号']]){const d=document.createElement('details');d.append(node('summary','详情'));const dl=document.createElement('dl');for(const [key,value] of Object.entries(details[r['任务编号']])){if(keys.includes(key))continue;dl.append(node('dt',key),node('dd',value))}d.append(dl);td.append(d)}tr.append(td)});$('body').append(tr)}$('count').textContent=shown.length+' / '+all.length+' 条';$('csv').href=current+'.csv';for(const b of $('tabs').children)b.classList.toggle('active',b.textContent===current)}
for(const name of Object.keys(tables)){const b=node('button',name);b.onclick=()=>{current=name;$('search').value='';$('metric').value='';render()};$('tabs').append(b)}$('search').oninput=render;$('metric').onchange=()=>{current=['S01','U01','U04','U02','U03'].includes($('metric').value)?'数据集覆盖':'数据集与任务表';render()};
const initial=new URLSearchParams(location.search).get('metric');if(initial){$('metric').value=initial;if(['S01','U01','U04','U02','U03'].includes(initial))current='数据集覆盖'}render();</script></html>'''
    text = text.replace('DATASETCOUNT', str(len({t['dataset_id'] for t in tasks}))).replace('TASKCOUNT', str(len(tasks))).replace('TABLES', payload).replace('DETAILS', detail_json).replace('TASKMETRICS', task_json)
    (out / '数据集与任务表.html').write_text(text, encoding='utf-8')
    sections = ''.join(f'<section><h2>{html.escape(r["编号"])}　{html.escape(r["规则主题"])}</h2><p>{html.escape(r["规则内容"])}</p></section>' for r in dict(tables)['分类与任务选择规则'])
    rules = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>研究内容二评价规则 v4.4</title><style>@font-face{font-family:LocalCN;src:url(ui_font.ttf)}body{max-width:1000px;margin:24px auto;padding:0 22px;color:#213746;font:16px/1.8 LocalCN,"Microsoft YaHei",sans-serif}h1{font-size:28px}h2{font-size:20px}section{border-top:1px solid #ccd7de;padding:14px 0}a{color:#206284}</style><h1>研究内容二：分类与任务选择规则</h1><p>v4.4 · 规则整理，不运行实验</p><p><a href="评价指标体系表_BER统一版.html">评价指标体系表</a> · <a href="数据集与任务表.html">数据集与任务表</a> · <a href="分类与任务选择规则.csv">下载规则CSV</a></p>SECTIONS</html>'''.replace('SECTIONS', sections)
    (out / '研究内容二评价规则.html').write_text(rules, encoding='utf-8')
