"""Plain-language admission lists, derived from the existing per-task decisions."""
import html
import json


def make_tables(tasks, datasets, removed):
    passed, failed, diagnostics, historical = [], [], [], []
    reasons = {
        'D03-T01': ('待补证据', '已有预测结果，但缺少“直接用最近一次观测值预测”的持久性参照。', '补齐相同验证范围的持久性参照，再比较原始模型表现。'),
        'D19-T02': ('待补证据', '累计计算规则已明确，但尚未登记与当前评分范围对应的原始累计输出文件。', '补齐原始累计输出、评分位置和文件版本的对应关系。'),
        'D22-T01': ('质量检查未通过，暂停', '更换为ExtraTrees后，气体类别5的召回仍为0。', '解决该类别无法识别的问题后，再审查分类任务。'),
    }
    for t in sorted(tasks, key=lambda t: t['task_id']):
        tid, did = t['task_id'], t['dataset_id']
        row = {'数据集': did+' · '+datasets[did]['数据集'], '任务编号': tid, '任务': t['task']}
        a = t['admission']; state = t['decision']
        if state.startswith('通过：'):
            reason = ('原始模型通过基线质量检查，可比较水印前后的任务性能。' if state=='通过：性能变化比较' else
                      '原始输出、计算程序及评分范围已核对，可比较输出变化。' if state=='通过：输出变化比较' else
                      '已有模型、原始基线及评价参照通过核查，可作补充用途比较。')
            passed.append({**row, '任务定位': a['role'], '通过依据': reason})
        elif state.startswith(('待补：','暂停：')):
            status, reason, next_step = reasons[tid]
            failed.append({**row, '当前状态':status, '未通过原因':reason, '下一步':next_step})
        elif a['role']=='结构诊断':
            diagnostics.append({**row, '单列原因':'用于解释数据结构变化，不作为独立实际用途任务判定通过或未通过。'})
        else:
            assert state.startswith('历史补充：'),state
            historical.append({**row, '已有结论':'历史批次的原始基线通过。', '当前处理':'保留历史训练用途分析，不并入本轮28项通过任务；不改写或重跑历史实验。'})
    assert len(passed)+len(failed)+len(diagnostics)+len(historical)==len(tasks)
    assert not failed, 'Current selection must contain only admitted uses and separately listed diagnostics/history'
    return [('已通过任务',passed),('已移除项目',removed),('诊断项单列',diagnostics),('历史补充任务',historical)]


def render(out, tables, tasks):
    public=dict(tables[:2]); detail={t['task_id']:{'原始基线':t['admission']['原始性能或输出基线'],'简单参照':t['admission']['简单参照'],'已做质量检查':t['admission']['已做质量检查']} for t in tasks}
    groups=[]
    for title, rows in tables[2:]:
        by_dataset={}
        for r in rows:by_dataset.setdefault(r['数据集'],[]).append(r['任务']+'（'+r['任务编号']+'）')
        content=''.join('<tr><td>'+html.escape(k)+'</td><td>'+html.escape('；'.join(v))+'</td></tr>' for k,v in by_dataset.items())
        explanation='这8项用于解释幅值、导数、频率或排序变化，不放入用途任务的当前任务与移除记录。' if title=='诊断项单列' else '这3项历史训练任务的原始基线已通过；历史批次单列，不并入上面的28项。'
        groups.append(f'<details class="other"><summary>{title}：{len(rows)}项</summary><p>{explanation}</p><div class="scroll"><table class="other-table"><thead><tr><th>数据集</th><th>任务</th></tr></thead><tbody>{content}</tbody></table></div></details>')
    text=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>数据集与任务：当前任务与移除记录</title><style>
@font-face{font-family:LocalCN;src:url(ui_font.ttf)}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#213746;font:16px/1.7 LocalCN,"Microsoft YaHei",sans-serif}header{padding:24px 28px;background:#203d50;color:white}h1{font-size:27px;margin:0 0 8px}header p{margin:5px 0}header a{color:#d3edff}main{max-width:1600px;margin:auto;padding:22px 26px}a{color:#206284}.note{padding:14px 18px;background:#e6eef3;margin-bottom:20px}.tabs,.bar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:16px 0}button,input{font:inherit;padding:10px 14px;border:1px solid #b7c9d4;border-radius:6px;background:white;color:#213746}button{cursor:pointer;font-weight:bold}button.active{background:#203d50;color:white}input{width:350px;max-width:100%}.scroll{overflow:auto;background:white;border:1px solid #cbd7de}#list{max-height:72vh}table{border-collapse:collapse;width:100%;table-layout:fixed;min-width:900px}th,td{text-align:left;vertical-align:top;padding:13px 14px;border-bottom:1px solid #dce5e9;white-space:pre-line;overflow-wrap:anywhere}th{position:sticky;top:0;z-index:1;background:#e2edf3}tr:nth-child(even){background:#f7fafb}details{font-size:14px;margin-top:8px}summary{cursor:pointer;color:#206284}dt{font-weight:bold;margin-top:8px}dd{margin:0}.other{background:white;border:1px solid #cbd7de;padding:15px 18px;margin-top:18px;font-size:15px}.other-table th:first-child{width:28%}h2{font-size:21px;margin-top:25px}.hint{color:#4c6270}.count{font-weight:bold}.pill{display:inline-block;padding:2px 8px;border-radius:4px;background:#fff1d7;color:#805400}
</style><header><h1>数据集与任务：当前任务与移除记录</h1><p>已通过：28项任务，涉及20个数据集　｜　已移除：2个数据集及1项未准入用途任务</p><a href="任务准入审查.xlsx">下载Excel</a> · <a href="任务准入审查_详细证据.html">查看详细审查依据</a> · <a href="数据集与任务表.html">数据集与任务表</a></header>
<main><div class="note"><b>按“数据集＋任务”分别判定。</b>当前保留CAMELS-US的“下一日流量预测”，移除“32日径流深累计”。Bike Sharing和Gas Sensor Drift已从当前评价清单移除。<br>这里的“通过”指任务可用于比较水印前后的性能或输出变化。</div>
<div class="tabs"><button id="pass" class="active">已通过的数据集与任务（28项）</button><button id="fail">已移除项目（4项登记）</button></div>
<p id="explain">以下任务可以纳入本轮用途变化比较。点击“通过依据”中的详情可查看原始基线与质量检查。</p>
<div class="bar"><input id="search" aria-label="搜索数据集或任务" placeholder="搜索数据集名称、编号或任务"><span class="count" id="count"></span><a id="csv">下载当前清单CSV</a></div>
<div class="scroll" id="list"><table><colgroup id="cols"></colgroup><thead id="head"></thead><tbody id="body"></tbody></table></div>
<h2>另外单列的任务</h2><p class="hint">诊断项和历史补充任务不混入上面两张清单。当前保留28项通过＋8项诊断＋3项历史补充＝39项登记；移除的4项只作历史记录。</p>OTHER
<p class="hint">v4.4：根据用户要求移除未准入项目；已通过任务的判定不变，本轮未运行实验。“满足实际用途要求”还需要有来源的用途门槛；详细证据中保留这一结论边界。</p></main>
<script>const tables=PAYLOAD,details=DETAILS;const $=id=>document.getElementById(id);let current='已通过任务';const node=(tag,text)=>{let n=document.createElement(tag);n.textContent=text;return n};
function render(){const all=tables[current],isPass=current==='已通过任务';const keys=Object.keys(all[0]).filter(k=>k!=='任务编号');const widths=isPass?[22,27,12,39]:[22,25,18,35];$('cols').replaceChildren();$('head').replaceChildren();let hr=node('tr','');keys.forEach((k,i)=>{hr.append(node('th',k));let c=document.createElement('col');c.style.width=widths[i]+'%';$('cols').append(c)});$('head').append(hr);$('body').replaceChildren();const q=$('search').value.trim().toLowerCase();const rows=all.filter(r=>/^d[0-9]{2}(?:-[ts][0-9]{2})?$/.test(q)?r['任务编号'].toLowerCase().startsWith(q):Object.values(r).join(' ').toLowerCase().includes(q));for(const r of rows){let tr=node('tr','');keys.forEach(k=>{let td=node('td',r[k]);if(k==='任务'){let small=node('div',r['任务编号']);small.className='hint';td.append(small)}if(k==='通过依据'){let d=node('details','');d.append(node('summary','查看基线与检查'));let dl=node('dl','');for(const [key,value]of Object.entries(details[r['任务编号']]))dl.append(node('dt',key),node('dd',value));d.append(dl);td.append(d)}tr.append(td)});$('body').append(tr)}const ds=new Set(rows.map(r=>r['数据集']));$('count').textContent=rows.length+'项任务 · '+ds.size+'个数据集';$('csv').href=current+'.csv';$('pass').classList.toggle('active',isPass);$('fail').classList.toggle('active',!isPass);$('explain').textContent=isPass?'以下任务可以纳入本轮用途变化比较。展开“通过依据”查看原始基线与质量检查。':'以下项目已移出当前评价清单。Gas Sensor Drift的诊断随数据集一并移除；原始数据和历史实验记录保留。';}
$('pass').onclick=()=>{current='已通过任务';$('search').value='';render()};$('fail').onclick=()=>{current='已移除项目';$('search').value='';render()};$('search').oninput=render;if(new URLSearchParams(location.search).get('status')==='failed')current='已移除项目';render();</script></html>'''
    text=text.replace('PAYLOAD',json.dumps(public,ensure_ascii=False).replace('<','\\u003c')).replace('DETAILS',json.dumps(detail,ensure_ascii=False).replace('<','\\u003c')).replace('OTHER',''.join(groups))
    (out/'任务准入审查.html').write_text(text,encoding='utf-8')
