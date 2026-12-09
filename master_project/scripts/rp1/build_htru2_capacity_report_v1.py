"""Summarize saved single-run capacity results. Never embeds or extracts."""
import csv
import json
import math
import os
from html import escape
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_capacity_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
C=json.loads((ROOT/'configs/rp1/htru2_capacity_v1.json').read_text());OUT=ROOT/C['output']
def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
assert (OUT/'completion.json').exists()
DATA=read(OUT/'results.json');INDEX={(r['method'],r['information_bits']):r for r in DATA}
def name(m):
    if m=='QIM-grouped64-v2':return 'QIM'
    if m=='Farfoura-rowwise64-v2':return 'Farfoura-rowwise'
    for s in ['-k1-v7','-k1-v8','-lattice64-v1','-lattice64']:m=m.replace(s,'')
    return m
SUMMARY=[];DETAIL=[]
for s in C['methods']:
    rows=[INDEX[s['method'],L] for L in s['lengths']]
    passed=[r for r in rows if r.get('eligible')];best=max(passed,key=lambda r:r['information_bits']) if passed else None
    all_finished=all(r['status'] in ['completed','reused'] for r in rows)
    if best:
        L=best['information_bits']
        if s['length_support']=='current_interface_fixed':conclusion=f'已验证{L}位；当前接口固定长度'
        elif not all_finished:conclusion=f'已验证至少{L}位；有未完成条件'
        elif L==max(s['lengths']):conclusion=f'至少{L}位；已达测试上限'
        else:conclusion=f'已测网格内最大合格长度：{L}位'
    else:
        conclusion='已测范围内无合格长度' if all_finished else '已完成项无合格长度；有未完成条件'
    SUMMARY.append({'算法':name(s['method']),'测试方式':'变长测试' if s['length_support']=='variable' else '当前固定接口',
                    '测试长度（位）':'、'.join(map(str,s['lengths'])),
                    '合格长度（位）':'、'.join(str(r['information_bits']) for r in passed) if passed else '无',
                    '容量结论':conclusion,
                    '对应NRMSE':best['budget']['nrmse'] if best else '无合格条件',
                    '对应辅助文件字节':best['auxiliary_file_bytes'] if best else '无合格条件'})
    for r in rows:
        reasons=[]
        if r['status'] not in ['completed','reused']:reasons.append('执行异常，保留记录')
        else:
            if r['recovery']['ber']!=0:reasons.append('BER非零')
            if not r['budget']['budget_pass']:reasons.append('失真或不可改字段检查未通过')
            if not r['field_constraints_pass']:reasons.append('数据字段约束未通过')
            if not r['native_embedding_complete']:reasons.append('原生嵌入未完成')
        DETAIL.append({'算法':name(s['method']),'信息位数':r['information_bits'],
                       '执行':'复用' if r['status']=='reused' else '新增一次' if r['status']=='completed' else '执行异常',
                       '误码数':r.get('recovery',{}).get('errors','无输出'),
                       'BER':r.get('recovery',{}).get('ber','无输出'),
                       'NRMSE':r.get('budget',{}).get('nrmse','无输出'),
                       '实际修改比例':r.get('modified_fraction','无输出'),
                       '辅助文件字节':r.get('auxiliary_file_bytes','无输出'),
                       '容量判定':'合格' if r.get('eligible') else '；'.join(reasons),
                       '嵌入耗时（秒）':r['embed_seconds']-r.get('ga_seconds',0) if r.get('embed_seconds') is not None else '历史未分开记录',
                       '原生密钥优化耗时（秒）':r.get('ga_seconds',0) if r['status']!='reused' else '原记录单列' if s['method']=='SCPW-k1-v8' else '不涉及',
                       '提取耗时（秒）':r.get('extract_seconds') if r.get('extract_seconds') is not None else '历史未分开记录',
                       '来源':r.get('source_result',str((OUT/'conditions'/s['method']/f'L{r["information_bits"]}'/'process_error.json').relative_to(ROOT)))})
variable=[r for r in SUMMARY if r['测试方式']=='变长测试']
qualified=sum(bool(r['eligible']) for r in DATA)
maxed=sum('至少1024位' in r['容量结论'] for r in variable)
LEAD=f'HTRU2容量批次已完成：22种修改型方法、99个长度条件；77个新增条件各执行一次，22个复用。{qualified}个条件满足容量判定，{maxed}种变长方法在1024位仍合格。'
RULE='有效消息容量取已登记长度中，BER=0、NRMSE≤0.01且字段约束通过的最大原始信息位数。SCPW还要求原生嵌入完成。最高档通过写“至少”，当前固定接口只说明已验证长度。'
NOTES=[
    '数据为HTRU2原S1评价集3580×8；参考尺度取原始训练数据。候选字段、每单元0.01×训练标准差上限和原生设置沿用已登记配置。',
    '改变消息长度及原生依赖长度的分组；SCPW每个长度各进行一次原生密钥优化，GA规模80×200。没有额外纠错、CRC、重复种子或按结果调参。',
    '容量比较保留各算法自己的载体选择、冗余和数值表示。相同预算不等于相同实际失真，NRMSE与辅助文件大小同时列出。',
    '11种当前固定接口的结果不代表论文算法只能容纳32或64位。图像尺寸、恢复数组或消息映射在这些既有适配中固定，本轮没有另改这些机制。',
    '辅助文件大小按保存文件的实际字节统计；不含公共消息长度、量化尺度、密钥与随数据记录ID。新增条件另保存receiver_schema.json，大小见JSON明细；不是提取总成本。',
    '旧结果按本轮事前登记预算只读核验，不追改历史协议。历史缺少分项耗时的条件保留“未分开记录”，不补跑计时。',
    'SCPW的嵌入耗时扣除并单列原生密钥优化耗时；复用64位条件的原优化记录见既有批次，未重复优化。耗时均为单次观测。',
    '全部容量条件均为无攻击；没有训练分类器、预测、删除、加噪或量化攻击。鲁棒性结果保持冻结。'
]

FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
specs=[s for s in C['methods'] if s['length_support']=='variable']
heat=np.array([[INDEX[s['method'],L].get('recovery',{}).get('ber',np.nan) for L in C['length_grid']] for s in specs])
fig,ax=plt.subplots(figsize=(12,7.8));im=ax.imshow(heat,cmap='YlOrRd',vmin=0,vmax=1,aspect='auto')
ax.set_xticks(range(8),C['length_grid']);ax.set_yticks(range(len(specs)),[name(s['method']) for s in specs])
for i,s in enumerate(specs):
    for j,L in enumerate(C['length_grid']):
        r=INDEX[s['method'],L];ber=heat[i,j]
        text='error' if not np.isfinite(ber) else f'{ber:.3f}'
        if r.get('recovery') and (not r['native_embedding_complete'] or not r['budget']['budget_pass'] or not r['field_constraints_pass']):text+=' *'
        ax.text(j,i,text,ha='center',va='center',fontsize=9,color='white' if ber>.6 else 'black')
ax.set_xlabel('Original information bits');ax.set_title('HTRU2 capacity | fixed distortion budget 0.01 | single run per condition')
fig.colorbar(im,ax=ax,label='No-attack BER',shrink=.8)
fig.text(.01,.015,'* Native embedding incomplete or constraints not met; BER alone does not qualify this condition.',fontsize=9)
fig.tight_layout(rect=[0,.04,1,1])
for ext in ['png','pdf']:fig.savefig(FIG/f'capacity_ber.{ext}',dpi=180)
plt.close(fig)
write(OUT/'plot_series.json',{'methods':[s['method'] for s in specs],'lengths':C['length_grid'],'ber':heat.tolist()})

def table(rows):
    return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+escape(f'{v:.6g}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table></div>'
def link(path,title):return '<a href="'+escape(os.path.relpath(ROOT/path,OUT),quote=True)+'">'+escape(title)+'</a>'
CSS='body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#25313d;background:#f5f7fa;margin:0}main{max-width:1400px;margin:28px auto;padding:30px;background:white}h1{font-size:28px;color:#111}h2{font-size:21px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border:1px solid #dce2e8;text-align:left;vertical-align:top}th{background:#edf2f7}.scroll{overflow-x:auto}a{color:#175e91}img{max-width:100%}.lead{font-size:18px}details{margin:24px 0}summary{cursor:pointer;font-weight:bold}'
body='<p class="lead">'+LEAD+'</p><p>'+RULE+'</p><p><a href="HTRU2_有效消息容量结果.xlsx">Excel</a> · <a href="容量逐条件结果.csv">逐条件CSV</a> · <a href="figures/capacity_ber.pdf">曲线PDF</a> · '+link('configs/rp1/htru2_capacity_v1.json','冻结配置')+'</p>'
body+='<h2>变长方法：已测容量</h2>'+table(variable)
body+='<h2>各消息长度下的BER</h2><p>星号表示原生嵌入未完成或约束未通过；即使BER为0，也不计合格容量。每个格子对应一个固定条件。</p><img src="figures/capacity_ber.png" alt="HTRU2消息长度与无攻击BER">'
body+='<h2>当前固定接口：已有长度验证</h2><p>以下结果均复用已有产物，不把实现长度限制当成算法容量上限。</p>'+table([r for r in SUMMARY if r['测试方式']!='变长测试'])
body+='<details><summary>测试规则与比较条件</summary>'+''.join('<p>'+escape(t)+'</p>' for t in NOTES)+table([{'算法':name(s['method']),'长度支持依据':s['length_rule']} for s in C['methods']])+'</details>'
body+='<details><summary>99个条件的完整结果</summary>'+table(DETAIL)+'</details>'
(OUT/'HTRU2_有效消息容量结果.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HTRU2有效消息容量结果</title><style>'+CSS+'</style><main><h1>HTRU2有效消息容量结果</h1>'+body+'</main></html>')
wb=Workbook();wb.remove(wb.active)
for title,rows in [('容量汇总',SUMMARY),('99条件明细',DETAIL),('规则',[{'项目':'总体结果','说明':LEAD},{'项目':'容量判定','说明':RULE}]+[{'项目':f'规则{i+1}','说明':n} for i,n in enumerate(NOTES)])]:
    ws=wb.create_sheet(title);ws.append(list(rows[0]))
    for r in rows:ws.append(list(r.values()))
    ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    for i,k in enumerate(rows[0],1):ws.column_dimensions[get_column_letter(i)].width=65 if k in ['来源','说明'] else 42 if k in ['容量结论','测试长度（位）','合格长度（位）'] else 26
    for row in ws:
        lines=1
        for cell in row:
            cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1);cell.alignment=Alignment(vertical='top',wrap_text=True)
            if cell.row==1:cell.fill=PatternFill('solid',fgColor='EAF0F5')
            if isinstance(cell.value,float):cell.number_format='0.000000'
            width=ws.column_dimensions[cell.column_letter].width
            lines=max(lines,math.ceil(sum(2 if ord(ch)>127 else 1 for ch in str(cell.value))/(width-2)))
        ws.row_dimensions[row[0].row].height=18*lines+8
wb.save(OUT/'HTRU2_有效消息容量结果.xlsx')
for filename,rows in [('容量汇总表.csv',SUMMARY),('容量逐条件结果.csv',DETAIL)]:
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=dict(status=read(OUT/'completion.json')['status'],methods=22,variable_methods=11,fixed_interface_methods=11,conditions=99,new_conditions=77,reused_conditions=22,qualified_conditions=qualified,methods_at_1024=maxed,new_attacks=0,new_training=0,new_predictions=0,rows=SUMMARY)
write(OUT/'summary.json',summary)
write(OUT/'display_summary.json',dict(lead=LEAD,rule=RULE,summary=SUMMARY,details=DETAIL,notes=NOTES,report=str((OUT/'HTRU2_有效消息容量结果.html').relative_to(ROOT)),counts={k:v for k,v in summary.items() if k!='rows'}))
print(json.dumps({k:v for k,v in summary.items() if k!='rows'},ensure_ascii=False))
