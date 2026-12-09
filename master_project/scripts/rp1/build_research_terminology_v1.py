"""Generate the living terminology table and a read-only evaluation coverage review."""
from pathlib import Path
import json, csv, html, hashlib, os

R=Path(__file__).resolve().parents[2]
OUT=R/'reports/rp1_evaluation_coverage_20261122_v1'
OUT.mkdir(parents=True,exist_ok=True)
sources={}
def read(rel):
    b=(R/rel).read_bytes();sources[rel]=hashlib.sha256(b).hexdigest()
    return json.loads(b.decode('utf-8-sig'))
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def esc(x):return html.escape(str(x))
def table(rows):
    keys=list(rows[0])
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x[k])+'</td>' for k in keys)+'</tr>' for x in rows)+'</tbody></table></div>'
STYLE='''<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{font:16px/1.8 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#1e2d3b;background:#f6f8fa;margin:0}main{max-width:1450px;padding:32px;margin:auto}h1,h2{color:black;line-height:1.4}h1{font-size:28px}h2{font-size:22px;margin-top:30px}p{max-width:1150px}table{width:100%;border-spacing:0;font-size:14px;background:white}th,td{padding:12px;border-bottom:1px solid #d2dce5;text-align:left;vertical-align:top;min-width:100px}th{background:#e9f0f5;position:sticky;top:0}tr:nth-child(even){background:#f5f8fa}.scroll{overflow:auto;max-height:780px;border:1px solid #d2dce5}a{color:#14618a}input{font:inherit;padding:9px 12px;width:100%;max-width:600px;margin-bottom:15px}.note{background:white;padding:16px 22px;border-left:4px solid #577b94}small{color:#4e6272}details{margin:16px 0}summary{cursor:pointer;font-weight:bold}@media print{body{background:white}main{padding:0}.scroll{overflow:visible;max-height:none}input{display:none}th{position:static}tr{break-inside:avoid}}
</style>'''
term_path='configs/rp1/research_terminology_v1.json'
t=read(term_path)
rows=[{'编号':x['id'],'类别':x['category'],'规范用语':x['preferred'],'英文对照':x['english'],'本项目定义':x['definition'],'使用注意':x['usage_note']} for x in t['entries']]
assert len({x['编号'] for x in rows})==len(rows)
assert len({x['规范用语'] for x in rows})==len(rows)
for p in t['sources']:assert (R/p).is_file(),p
csvpath=R/'docs/数值型数据水印研究术语表.csv'
with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
body='<h1>数值型数据水印研究术语表</h1><p>版本'+esc(t['version'])+' · 2026年11月22日 · '+str(len(rows))+'条。本表用于统一项目论文、报告、PPT及讨论中的用语。部分名称是项目写作约定，不作为行业标准声明。</p>'
body+='<div class="note">后续发现用词不规范时，可以直接指出术语名称或编号，例如“T021保护检查”。修订保留编号并记录版本；涉及指标定义的修改需另行说明适用范围，不改写历史实验。</div>'
body+='<p><a href="数值型数据水印研究术语表.csv">下载CSV</a> · <a href="../configs/rp1/research_terminology_v1.json">维护主文件</a> · <a href="../reports/rp1_evaluation_coverage_20261122_v1/评价覆盖与后续安排.html">查看评价覆盖与后续安排</a></p>'
body+='<h2>几个容易混用的概念</h2><p>数据保护评价包括消息恢复、鲁棒性及其他已登记的保护指标；“保护检查”仅指用途评价前的检查。用途影响评价量化任务变化；用途合格判定还需要事先给定的容许误差。任务性能相对于真实目标计算，任务输出变化相对于原始条件的输出计算。</p>'
body+='<input id="query" aria-label="搜索术语" placeholder="按编号、术语或定义搜索"><section id="terms">'+table(rows)+'</section>'
body+='<h2>更新规则</h2><ol>'+''.join('<li>'+esc(s)+'</li>' for s in t['maintenance']['rules'])+'</ol>'
body+='<p>本表按humanizer-zh要求校对：保留专业术语、指标定义和适用范围，减少含义不清的简称及临时命名。原文引文、接口字段和历史文件名不随文字润色改变。</p>'
body+='''<script>document.getElementById('query').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('#terms tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))})</script>'''
(R/'docs/数值型数据水印研究术语表.html').write_text('<!doctype html><html lang="zh-CN"><title>数值型数据水印研究术语表</title>'+STYLE+'<main>'+body+'</main></html>',encoding='utf-8')

# Support terminology maintenance without rebuilding historical evaluation reports.
import sys
if '--terminology-only' in sys.argv:
    print(json.dumps({'terminology_version':t['version'],'entries':len(rows)},ensure_ascii=False))
    raise SystemExit(0)

data=read('reports/rp1_results_parameters_20261122_v1/汇总数据.json')
robust=read('configs/rp1/htru2_mber_v1.json')
read('configs/rp1/htru2_capacity_current.json');read('configs/rp1/htru2_retention_current.json')
coverage=[]
for x in data['任务结果总览']:
    ds=x['数据集'];h=ds=='HTRU2'
    coverage.append({'数据集':ds,'无攻击恢复与载体约束':f"已评价{x['保护条件数']}个修改型条件；{x['保护检查通过数']}个通过",
      '当前主鲁棒性证据':'已测；S1、α=0.01、固定4类攻击，零水印另列' if h else '当前主结果未覆盖；待补充',
      '容量与最小保留比例':'部分登记实现已测，限于既定消息长度与保留档位' if h else '当前主结果未覆盖；后续按研究主张安排',
      '数据用途评价':f"已完成{x['用途评分数']}项修改型用途评分",
      '用途评价范围':'POD重建性能与输出变化' if ds=='周海温' else '事件成员变化；没有独立事件真值，未作识别准确率评价' if ds=='日海温' else '分类性能与预测类别变化' if ds in ['Dry Bean','HTRU2'] else ('DeepAR' if ds=='Electricity' else 'ETS')+'预测性能与输出变化'})
plan=[
 {'顺序':1,'任务':'冻结跨数据集的数据保护评价方案','具体工作':'逐任务登记载体、算法版本、接收端信息、攻击单元和固定强度；从α=0.01的既有合格载体开始。','产物':'条件清单、输入哈希、复用清单、预计提取成本；不启动执行'},
 {'顺序':2,'任务':'补齐六套数据的基本鲁棒性证据','具体工作':'HTRU2相同条件复用。Dry Bean先验证表格攻击流程，随后处理预测时序和两类海温数据；按已冻结清单执行。','产物':'逐数据集、逐攻击BER与曲线；用途评分引用同一载体已有结果。执行需明确授权'},
 {'顺序':3,'任务':'形成跨数据集的保护与用途对照','具体工作':'同一载体关联无攻击用途变化及攻击后BER；用途阶段不同、消息长度不同和辅助信息条件不同的配置分别注明。','产物':'总体结果表、分任务比较与有范围限定的结论'},
 {'顺序':4,'任务':'开展定向参数研究','具体工作':'依据覆盖结果和机制问题，选择少量代表实现研究α与原生载体选择参数；候选范围先登记。','产物':'已测范围内的参数取舍；不预设最佳值，不根据结果自动扩网格'},
 {'顺序':5,'任务':'补充容量、保留比例与资源开销证据','具体工作':'先整理已有单次耗时及辅助信息；容量和最小保留比例按论文拟主张的范围另行制定测试计划。','产物':'补充指标表及明确的未测范围；固定消息长度不冒充容量实验'}]
attacks=[
 {'数据结构':'表格（Dry Bean、HTRU2）','可比较的基本变换':'登记可修改数值字段上的加性噪声、量化；整记录随机删除','需明确的结构规则':'保留剩余记录的稳定ID与字段关系；如果使用连续截取，说明它仅按登记行序，不解释为时间攻击。'},
 {'数据结构':'预测时序（Electricity、Tourism）','可比较的基本变换':'在真实观测位置施加噪声和量化；观测删除或时间截取按接收器支持范围登记','需明确的结构规则':'排除填充位置；时间、序列ID及剩余观测对应关系不变；不得删除后压缩拼接成另一时间轴，未经登记不插值补值。'},
 {'数据结构':'周海温重建输入','可比较的基本变换':'在既定传感器观测上施加噪声和量化；删除或截取时登记观测位置与周次','需明确的结构规则':'水印载体是已登记观测，不是完整海温场；空间裁剪若只作用于观测子集，按该子集报告，不冒充完整网格实验。'},
 {'数据结构':'日海温事件识别输入','可比较的基本变换':'在既定海区的真实格点日上施加噪声和量化；时间或空间截取分别登记','需明确的结构规则':'海陆掩码、坐标、日期与固定气候参照不改写；时间截取与空间裁剪分开，不与表格行序截取混称。'}]
review={'date':'2026-11-22','execution_authorized':False,'status':'只读覆盖审查与建议，未新增实验授权',
 'assessment':'已开展六套任务的数据用途影响评价及无攻击保护检查；当前主鲁棒性证据集中于HTRU2，尚未完成跨数据集保护评价。',
 'coverage':coverage,'priority':plan,'attack_design_notes':attacks,
 'rules':['沿用准入名单及具体实现；不恢复用户暂停的SCPW扩展或GADEW。','同条件一次，已有结果复用，不自动重试。','对不同用途阶段的同一完整载体按哈希和接收配置核对后去重；不同载体不互相替代。','保护失败条件保留诊断，不为获得用途分数重嵌入。','首批仅评价攻击后消息恢复，引用攻击前用途结果；不启动攻击后重训或用途预测。','没有相同攻击语义与强度网格时，不汇总跨数据集mBER排名。','零水印单列注册范围、辅助信息及已有退化问题，不以低BER单独证明鉴别能力。'],
 'sources':sources}
save(OUT/'评价覆盖与后续安排.json',review)
with (OUT/'评价覆盖表.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(coverage[0]));w.writeheader();w.writerows(coverage)
body='<h1>数据保护与数据用途：评价覆盖与后续安排</h1><p>建议优先补齐不同数据集的鲁棒性证据，再开展定向参数研究。当前已有用途影响评价和无攻击保护检查；尚不能宣称完成六套数据的完整保护与用途联合评价。</p>'
body+='<p><a href="../../docs/数值型数据水印研究术语表.html">研究术语表</a> · <a href="评价覆盖表.csv">覆盖表CSV</a> · <a href="../rp1_results_parameters_20261122_v1/总体结果.html">当前总体结果</a></p>'
body+='<h2>当前实验能否称为评价</h2><p>可以称为“既定条件下的数据用途影响评价”。已有任务、原始对照、固定评分范围和指标，不只是记录程序是否运行成功。结论应限定在保护检查通过的配置。当前未设置统一业务容许误差，因此用途影响评价不等于用途合格判定。海洋热浪只有事件成员变化证据，不能据此声称独立识别准确率得到验证。</p>'
body+='<h2>两方面的评价覆盖</h2>'+table(coverage)
body+='<p>本表沿用当前修改型条件计数；零水印另见总体结果中的注册记录。HTRU2现有鲁棒性、容量与保留比例也仅覆盖登记实现和条件，不表示全部参数都完成评价。其他历史协议的实验若不能对齐当前载体和接收条件，不改名合并。</p>'
body+='<h2>下一步优先级</h2>'+table(plan)
body+='<h2>各数据结构的攻击定义</h2><p>六套主数据都应有数据保护评价，但不要求机械使用相同攻击。先定义真实作用单元，再确定可比较的变换和固定强度。下表是协议设计建议，不是执行参数或已完成结果。</p>'+table(attacks)
body+='<h2>执行边界</h2><ul>'+''.join('<li>'+esc(x)+'</li>' for x in review['rules'])+'</ul>'
body+='<div class="note">本轮新增的是术语表、覆盖审查和任务优先级。未嵌入、提取、攻击、训练或预测；尚未授权启动跨数据集鲁棒性实验。</div>'
(OUT/'评价覆盖与后续安排.html').write_text('<!doctype html><html lang="zh-CN"><title>评价覆盖与后续安排</title>'+STYLE+'<main>'+body+'</main></html>',encoding='utf-8')
assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in sources.items())
assert len(coverage)==6 and sum(x['用途评分数'] for x in data['任务结果总览'])==791
save(OUT/'verification.json',{'status':'PASS','terminology_entries':len(rows),'datasets':len(coverage),'source_hashes_unchanged':sources,'new_experiments':0,'scope':'术语编号、来源存在性、当前覆盖计数及读取源哈希核对；不属于实验重跑。'})
print(json.dumps({'terminology_entries':len(rows),'glossary':str(R/'docs/数值型数据水印研究术语表.html'),'review':str(OUT/'评价覆盖与后续安排.html'),'new_experiments':0},ensure_ascii=False))
