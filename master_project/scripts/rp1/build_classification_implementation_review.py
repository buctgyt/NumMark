"""Render the task implementation review. No training or watermark execution."""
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
CONFIG = ROOT / 'configs/rp1/classification_implementation_review_v1.json'
OUT = ROOT / 'reports/rp1_task_protocol_audit_20261114_v2'


def build():
    c = json.loads(CONFIG.read_text())
    audit = json.loads((ROOT / c['file_audit']).read_text())
    title = c['title']
    e = html.escape

    def cell(value):
        value = str(value)
        if value.startswith('https://'):
            return '<a href="'+e(value, quote=True)+'">查看来源</a>'
        return e(value)

    def table(rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(v)+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'

    tables = [('审查结论', c['decisions']), ('水印作用阶段', c['stages'])]
    sections = '<section id="decision"><h2>两套数据怎样处理</h2>'+table(c['decisions'])+'</section>'
    sections += '<section id="stages"><h2>是否用水印数据训练？两种用途都做</h2>'+table(c['stages'])+'</section>'
    split_rows = [
        {'数据集':'HTRU2','训练':'10738条','开发（选参）':'3580条','评价':'3580条','划分依据':'按类别分层，完整特征重复组整组分配；一次60/20/20划分。'},
        {'数据集':'气体传感器','训练':'批次1—5，3633条','开发（选参）':'批次6，2300条','评价':'批次7—10，7977条','划分依据':'连续历史记录训练、随后批次选参、未来批次评价；不混排时间。'}]
    tables.append(('数据划分',split_rows))
    sections += '<section id="split"><h2>已确定的数据划分</h2>'+table(split_rows)+'<p>两个数据集的训练、开发、评价集均覆盖各自全部类别。气体评价集内的四个批次也各自覆盖六类。</p><p>划分是本项目的实施规定，已保存逐行清单。论文的重复抽样、交叉验证或逐期更新流程不直接照搬。</p></section>'
    sections += '<section id="next"><h2>接下来做什么</h2><p>'+e(c['next'])+'</p><p>'+e(c['current'])+'</p></section>'
    sections += '<details id="details"><summary>展开：字段问题、源码审查、类别数量与来源</summary>'
    labels = [('purpose','实际用途'),('unique_coverage','增加的覆盖'),('data_checks','文件核验'),('feature_order','输入列顺序'),('field_resolution','字段与版本处理'),('identity','记录身份'),('split','划分'),('split_origin','划分理由与来源差别'),('scoring','评分范围'),('author_code','作者源码'),('reuse_decision','复用决定'),('model_relation','与原论文模型的关系'),('input_plan','输入处理'),('pending','待完成'),('research_conclusion','支持的研究结论')]
    for d in c['datasets']:
        rows = [{'项目':label,'规定与依据':'、'.join(d[key]) if isinstance(d[key],list) else d[key]} for key,label in labels]
        tables.append((d['name'][:24], rows))
        sections += '<section id="'+d['id']+'"><h2>'+e(d['name'])+'</h2>'+table(rows)+'</section>'
    code_rows = []
    for item in c['code_review']:
        link = 'https://github.com/'+item['repo']+'/blob/'+item['revision']+'/'+item['locator']
        rows = [{'项目':key,'核验内容':item[key]} for key in ['来源','已核查内容','本项目处理']]
        rows += [{'项目':'固定版本','核验内容':item['revision']},{'项目':'源码位置','核验内容':link}]
        sections += '<section id="code-'+item['代码']+'"><h2>'+e(item['代码'])+'</h2>'+table(rows)+'</section>'
        code_rows.extend([{'代码':item['代码'],**r} for r in rows])
    tables.append(('源码审查',code_rows))
    counts = []
    for d in c['datasets']:
        for part,values in d['partition_counts'].items():
            counts.append({'数据集':d['name'],'集合':{'train':'训练','dev':'开发','test':'评价'}[part],
                           '总数':str(sum(values.values())),'逐类数量':'；'.join(k+': '+str(v) for k,v in values.items())})
    batches = [{'批次':str(b['batch']),'集合':{'train':'训练','dev':'开发','test':'评价'}[b['split']],
                **{f'类别{k}':str(b['class_counts'].get(str(k),0)) for k in range(1,7)},'合计':str(b['rows'])} for b in audit['gas_drift']['batches']]
    tables += [('划分类别数量',counts),('气体逐批数量',batches),('共同实施规则',c['common_implementation']),('来源',c['sources'])]
    sections += '<section id="counts"><h2>实际类别数量</h2>'+table(counts)+'<h3>气体传感器逐批数量</h3>'+table(batches)+'<p>类别编号保留UCI原始编码。类别6为甲苯；批次3—5没有该类，训练合计仅79条，原始性能检查须单列这一类。</p></section>'
    sections += '<section id="rules"><h2>共同实施规则</h2>'+table(c['common_implementation'])+'</section>'
    sections += '<section id="sources"><h2>来源与可复核文件</h2>'+table(c['sources'])+'<ul>'
    links = [('审查证据/新增数据集/file_audit.json','文件与类别数量核验记录'),('审查证据/新增数据集/htru2_split.csv','HTRU2逐行划分'),('审查证据/新增数据集/gas224_split.csv','气体数据逐行划分'),('审查证据/新增数据集/source_manifest.json','源码版本与文件哈希'),('审查证据/新增数据集/downloads.json','官方数据包来源与哈希')]
    sections += ''.join('<li><a href="'+e(url,quote=True)+'">'+e(label)+'</a></li>' for url,label in links)+'</ul></section></details>'
    css = """@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1220px;margin:auto;padding:22px}header,section,details{background:white;padding:24px;border:1px solid #dbe2e8;border-radius:8px;margin-bottom:20px}h1,h2,h3{color:black}h1{font-size:27px}h2{font-size:21px}h3{font-size:18px}a,summary{color:#225f86}.lead{padding:14px;background:#edf4f8;border-left:4px solid #386e8f}nav{display:flex;flex-wrap:wrap;gap:12px 22px}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:15px}th,td{text-align:left;vertical-align:top;border:1px solid #dce3e8;padding:11px;overflow-wrap:anywhere}th{background:#edf3f7}tr:nth-child(even){background:#fafbfc}th:first-child,td:first-child{width:170px}.scroll{max-width:100%;overflow:auto}details section{border:0;padding:15px 0;margin:0}summary{font-weight:bold;cursor:pointer}#counts table:first-of-type{font-size:14px}#counts th:first-child,#counts td:first-child{width:105px}small{color:#58666f}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}h1{font-size:23px}table{min-width:650px}}@media print{nav{display:none}main{padding:0;max-width:none}body{background:white}section{border:0}tr{break-inside:avoid}@page{size:A4 landscape;margin:12mm}}"""
    js = """<script>function reveal(){const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));if(!e)return;for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}addEventListener('hashchange',reveal);if(location.hash)reveal();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.open=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>d.open=d.dataset.open==='true'));</script>"""
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} v{c['version']}</title><style>{css}</style></head><body><main><header><small>2026-11-14 · v{c['version']} · K1任务实现审查</small><h1>新增数据集的任务实现审查</h1><p class="lead">{e(c['lead'])}</p><p>Dry Bean暂且保留；HTRU2和气体数据均按“表格数据”展示。主指标仍是宏F1下降，准确率作对照。</p><nav><a href="#decision">审查结论</a><a href="#stages">水印作用阶段</a><a href="#split">数据划分</a><a href="#details">证据与细则</a><a href="{title}.xlsx">下载Excel</a><a href="已知类别识别_评价规则与数据覆盖方案.html">分类共同规则</a></nav></header>{sections}</main>{js}</body></html>'''
    page = add_execution_notice(page)
    (OUT/(title+'.html')).write_text(page)
    (OUT/'新增任务实现审查配置.json').write_bytes(CONFIG.read_bytes())
    spec = importlib.util.spec_from_file_location('metric_doc', ROOT/'scripts/rp1/build_metric_framework_v4.py')
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    lib.OUT = OUT
    lib.make_workbook(tables,filename=title+'.xlsx',verification='implementation_workbook_verification.json')
    checks = []
    def check(name,ok):
        checks.append({'check':name,'passed':bool(ok)})
        assert ok,name
    check('未授权或执行实验',not any(c[x] for x in ['experiments_authorized','experiments_run','raw_baselines_run','third_party_code_executed']))
    check('无空白表格单元格',all(str(v).strip() for _,rr in tables for row in rr for v in row.values()))
    check('两种用途保留',len(c['stages'])==2)
    check('HTRU字段采用ARFF顺序',c['datasets'][0]['feature_order']==audit['htru2']['arff_attributes'][:-1])
    for d in c['datasets']:
        check(d['id']+'类别数量与证据一致',d['partition_counts']==audit[d['id']]['partition_counts'])
        path = OUT/'审查证据/新增数据集'/d['manifest']['file']
        check(d['id']+'划分哈希一致',hashlib.sha256(path.read_bytes()).hexdigest()==d['manifest']['sha256'])
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(title+'.xlsx')) as z:
        for i,(name,rr) in enumerate(tables,1):
            sheet=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            rows=[[''.join(cell.itertext()) for cell in row.findall('s:c/s:is',ns)] for row in sheet.findall('s:sheetData/s:row',ns)]
            check('Excel内容 '+name,rows==[list(rr[0])]+[list(r.values()) for r in rr])
    (OUT/'implementation_verification.json').write_text(json.dumps({'passed':True,'scope':'文档、配置和数据准备记录一致性','config_sha256':hashlib.sha256(CONFIG.read_bytes()).hexdigest(),'checks':checks},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/(title+'.html')),'checks':len(checks),'experiments_run':False},ensure_ascii=False))


if __name__=='__main__':
    build()
