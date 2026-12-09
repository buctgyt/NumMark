"""Publish concise original-program and watermark-use results from saved evidence."""
from html import escape
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
from k4_mhw_domain_v1 import *

def table(rows):
 if not rows:return '<p>无记录</p>'
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'

def main():
 assert load(OUT/'independent_verification.json')['status']=='PASS'
 run=load(OUT/'run_summary.json');rows=run['conditions'];names={r['id']:r['name'] for r in C['regions']};base=[];detail=[];summary=[]
 for r in C['regions']:
  b=load(OUT/'baseline'/r['id']/'result.json')
  base.append({'区域':r['name'],'有效格点':b['cells'],'评价格点日':b['score_grid_days'],'原始热浪成员格点日':b['member_grid_days'],'与评价期相交的逐格点事件':b['events_overlapping_score']})
 for spec in C['methods']:
  group=[r for r in rows if r['method']==spec['id']];s={'水印算法':spec['label'],'完成用途／保护条件':str(sum(r['utility'] is not None for r in group))+' / 12'}
  for alpha in C['alphas']:
   v=[r['utility']['change_percent'] for r in group if r['alpha']==alpha and r['utility'] is not None]
   s['α='+str(alpha)+'：归属改变率（%）']=f'{min(v):.6f}～{max(v):.6f}' if v else '未通过，不评价'
  s['未进入用途的原因']='；'.join(sorted(set(r['gate']['reason'] for r in group if not r['gate']['eligible']))) or '全部通过'
  summary.append(s)
 for r in rows:
  u=r['utility'];cv=r['conversion_utility'];ck=r['input_checks']
  detail.append({'区域':names[r['region']],'水印算法':r['label'],'α':r['alpha'],'无攻击BER':r['recovery']['ber'],'字段与预算':'通过' if ck['status']=='valid' else '未通过','用途状态':'已完成' if u else '未评价：'+r['gate']['reason'],'改变格点日':u['changed_grid_days'] if u else '不计算','固定评价格点日':u['score_grid_days'] if u else '不计算','归属改变率（%）':u['change_percent'] if u else '不计算','仅转换改变率（%）':cv['change_percent'] if cv else '不计算','水印相对转换改变率（%）':u['watermark_vs_conversion_change_percent'] if u else '不计算','NRMSE':ck['nrmse'],'实际修改比例（%）':100*ck['modified_cells']/ck['all_cells'],'最大海温改动（℃）':ck['max_abs_change_C']})
 maxrow=max((r for r in rows if r['utility']),key=lambda r:r['utility']['change_percent']);u=maxrow['utility']
 lead=f"已完成四区域原始热浪识别，以及8种水印、3档强度的96个保护检查条件；{run['utility_completed']}个条件完成用途评价。直接调用作者Python程序，不训练模型。"
 conclusion=f"本批合格条件中，最大事件归属改变率为{u['change_percent']:.6f}%，出现在{names[maxrow['region']]}的{maxrow['label']}、α={maxrow['alpha']}：{u['score_grid_days']:,}个评价格点日中，{u['changed_grid_days']:,}个发生变化。"
 rule=[{'项目':'实际用途','固定规则':'从逐日海温识别持续性异常高温事件，比较水印是否改变事件成员日。'},
 {'项目':'水印作用阶段','固定规则':'只修改2012—2021年海温输入；作者程序、日期、格点、1982—2011年气候参照固定。不用水印数据训练。'},
 {'项目':'气候与事件规则','固定规则':'30年参照、90百分位阈值、±5日窗口、31日平滑；连续至少5日超过阈值，间隔不超过2日的合格事件合并。'},
 {'项目':'评分范围','固定规则':'先识别完整2012—2021年事件，再比较2013—2020年全部932个固定海洋格点。合并事件起止之间的短间隔计入成员日。'},
 {'项目':'主指标','固定规则':'事件归属改变率=改变的格点日数÷全部固定评价格点日数×100%。参照为原始海温的同程序结果。'},
 {'项目':'用途门槛','固定规则':'保存重读后无攻击BER=0，字段与预算通过，才计算水印及转换对照的事件结果；每条件只执行一次。'},
 {'项目':'强度与预算','固定规则':'α为每格点1982—2011年海温标准差的比例；逐单元改动≤α×标准差，NRMSE≤α。原单位float64交付，无裁剪。'},
 {'项目':'转换对照','固定规则':'单列数值格距转换带来的事件变化。相同转换只计算一次；QIM无转换，直接复用原始事件。三个改变率不是可相加的误差分解。'}]
 css='body{margin:0;background:#f4f6f8;color:#202833;font:16px/1.65 "Microsoft YaHei",sans-serif}main{max-width:1400px;margin:auto;padding:28px}section,header,details{background:white;border:1px solid #dce3e9;border-radius:10px;padding:22px;margin-bottom:20px}h1,h2{color:#111}h1{font-size:28px}h2{font-size:21px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse}th,td{border:1px solid #dce3e9;padding:10px;text-align:left;vertical-align:top}th{background:#edf2f6}a{color:#175e91}summary{cursor:pointer;font-weight:bold}.lead{font-size:18px}'
 html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>海洋热浪识别：原始结果与首批水印用途实验</title><style>'+css+'</style><main><header><h1>海洋热浪识别：原始结果与首批水印用途实验</h1><p class="lead">'+lead+'</p><p>'+conclusion+'</p><a href="海洋热浪识别_原始结果与水印用途.xlsx">下载结果表</a> · <a href="../rp1_three_tables_20261115_v5/交付入口.html">三张研究总表</a></header>'
 html+='<section><h2>原始程序识别到了什么</h2>'+table(base)+'<p>一个格点日是一处格点在一天的状态。同一片海洋热浪可能覆盖多个格点，表中逐格点事件数不等于独立空间事件数。</p></section>'
 html+='<section><h2>水印是否改变热浪识别</h2>'+table(summary)+'<p>每档范围来自四个区域中通过门槛的条件；比较具体条件请展开下表。数值为0表示成员日不变，不代表持续时间以外的全部事件属性都保持不变。这里评价输出保持，尚未规定“满足业务要求”的容许阈值。</p></section>'
 html+='<section><h2>本轮固定规则</h2>'+table(rule)+'</section><details><summary>96个条件：BER、失真与逐区域结果</summary>'+table(detail)+'</details>'
 html+='<details><summary>来源、实现与核验</summary><p>采用 Hobday 等（2016）的海洋热浪定义与 ecjoliver/marineHeatWaves 作者程序，固定提交 '+C['author_commit']+'。作者源码已是Python，直接调用完整detect；兼容副本只为两处单元素数组赋值增加.item()。</p><p><a href="https://doi.org/10.1016/j.pocean.2015.12.014">论文</a> · <a href="https://github.com/ecjoliver/marineHeatWaves/blob/'+C['author_commit']+'/marineHeatWaves.py">固定作者源码</a> · <a href="https://www.ncei.noaa.gov/products/optimum-interpolation-sst">NOAA OISST数据来源</a></p><p>水印使用已核验消息型算法的数值适配；八种方案的原生信息位、分组与汇聚规则沿用冻结实现。域内输入组织和尺度映射在本批配置中单独登记。</p><p><a href="../../configs/rp1/k4_mhw_domain_v1.json">执行配置</a> · <a href="data_quality.json">数据核对</a> · <a href="independent_verification.json">独立核验</a> · <a href="run_manifest.json">冻结清单</a> · <a href="run_summary.json">机器可读结果</a></p></details></main></html>'
 (OUT/'海洋热浪识别_原始结果与水印用途.html').write_text(html)
 wb=Workbook();wb.remove(wb.active)
 for title,data in [('原始事件结果',base),('水印用途汇总',summary),('96条件明细',detail),('固定规则',rule)]:
  ws=wb.create_sheet(title);ws.append(list(data[0]))
  for row in data:ws.append(list(row.values()))
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for cell in ws[1]:cell.font=Font(bold=True);cell.fill=PatternFill('solid',fgColor='EAF0F5')
  for row in ws:
   for cell in row:cell.alignment=Alignment(vertical='top',wrap_text=True)
  from openpyxl.utils import get_column_letter
  for j in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(j)].width=28 if title!='固定规则' or j==1 else 100
 wb.save(OUT/'海洋热浪识别_原始结果与水印用途.xlsx')
 dump(OUT/'display_summary.json',{'lead':lead,'conclusion':conclusion,'baseline':base,'summary':summary,'details':detail})
 print(lead,flush=True)

if __name__=='__main__':main()
