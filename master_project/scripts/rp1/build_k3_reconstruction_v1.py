"""Publish concise Chinese report and Excel from verified saved results."""
from html import escape
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from k3_reconstruction_v1 import *
TITLE='海温场重建_原始基线与水印用途'
def table(rows):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+escape(str(k))+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table></div>'
def main():
 assert load(OUT/'independent_verification.json')['status']=='PASS'
 run=load(OUT/'run_summary.json');b=load(OUT/'baseline/result.json');q=load(OUT/'data_quality.json');rows=run['conditions'];u=[r for r in rows if r['utility']]
 baseline=[{'项目':'用途','结果':'每周输入100个位置的海温，重建其余44,119个海洋格点'}, {'项目':'训练／评价','结果':'1990-01-07—2005-12-11（832周）／2005-12-18—2016-12-25（576周）'}, {'项目':'原始重建RMSE','结果':f"{b['reconstruction']['rmse_C']:.6f} ℃"}, {'项目':'训练期平均场参照RMSE','结果':f"{b['training_mean_reference_rmse_C']:.6f} ℃"}, {'项目':'水印作用阶段','结果':'只改评价期100个观测点的海温；用原始数据建立一次模型，水印数据不参与训练'}, {'项目':'评价范围','结果':f"全部{b['reconstruction']['score_cells']:,}个未观测格点周；不评价已输入的100个位置"}]
 summary=[];details=[]
 for spec in C['methods']:
  rs=[r for r in rows if r['method']==spec['id']];entry={'算法':spec['label'],'用途通过':str(sum(r['utility'] is not None for r in rs))+'/3'}
  for a in C['alphas']:
   r=next(r for r in rs if r['alpha']==a);entry[f'α={a:g}：RMSE相对增加（%）']=f"{r['utility']['rmse_relative_increase_percent']:.6f}" if r['utility'] else '有误码，未评价' if r['recovery']['ber'] else '约束未通过'
  summary.append(entry)
 for r in rows:
  v=r['utility'];cv=r['conversion_utility'];details.append({'算法':r['label'],'强度α':r['alpha'],'BER':r['recovery']['ber'],'误码数／信息位':f"{r['recovery']['errors']}/64",'预算与字段':'通过' if r['input_checks']['status']=='valid' else '未通过','修改观测数':r['input_checks']['modified_cells'],'输入RMSE（℃）':r['input_checks']['input_rmse_C'],'重建RMSE（℃）':v['rmse_C'] if v else '未评价','U06 RMSE相对增加（%）':v['rmse_relative_increase_percent'] if v else '未评价','U07 输出变化RMSE（℃）':v['output_rmse_C'] if v else '未评价','转换对照RMSE（℃）':cv['rmse_C'] if cv else '未评价','水印相对转换输出变化（℃）':v['watermark_vs_conversion_output_rmse_C'] if v else '未评价','用途状态':'已完成' if v else '跳过：无攻击误码' if r['recovery']['ber'] else '跳过：约束未通过'})
 changes=[r['utility']['rmse_relative_increase_percent'] for r in u]
 lead=f"原始海温场重建与首批水印实验已完成：8种算法、24个保护条件，{len(u)}个条件通过并完成用途评分。模型只建立1次，水印数据训练0次。"
 conclusion=f"原始重建RMSE为{b['reconstruction']['rmse_C']:.6f} ℃，训练期平均场参照为{b['training_mean_reference_rmse_C']:.6f} ℃。通过条件的重建误差相对变化为{min(changes):.6f}%至{max(changes):.6f}%。正值表示误差增大，负值表示本次固定评价期误差减小。" if changes else '本批没有通过用途前置检查的条件。'
 display={'lead':lead,'conclusion':conclusion,'baseline':baseline,'summary':summary,'details':details};dump(OUT/'display_summary.json',display)
 css='body{font:16px/1.7 sans-serif;color:#243442;background:#f3f5f7;margin:0}main{max-width:1280px;margin:auto;padding:28px}section,header,details{background:white;padding:22px;margin-bottom:18px;border:1px solid #dce3eb;border-radius:8px}h1,h2{color:#111}table{border-collapse:collapse;width:100%}th,td{border:1px solid #dce3eb;padding:10px;text-align:left;vertical-align:top}th{background:#edf3f7}.scroll{overflow:auto}summary{cursor:pointer;font-weight:bold}a{color:#175e91}'
 source='https://github.com/kmanohar/SSPOR_pub/blob/'+C['author_commit']+'/MATLAB/FIG_13_14_ENSO_LS.m'
 body='<header><h1>海温场重建：原始基线与水印用途</h1><p>'+lead+'</p><p>回答的问题：稀疏观测值嵌入水印后，完整海温图还能重建得多准确？</p><a href="'+TITLE+'.xlsx">下载Excel</a></header>'
 body+='<section><h2>任务与原始结果</h2>'+table(baseline)+'<p>'+conclusion+'</p></section>'
 body+='<section><h2>8种算法，按相同强度比较</h2>'+table(summary)+'<p>无攻击BER不为0的条件止于保护检查，不计算重建用途或转换对照。64位消息覆盖576周×100位置的整份观测载体，每个条件只执行一次。</p></section>'
 body+='<details><summary>24个条件与转换对照</summary>'+table(details)+'</details>'
 body+='<details><summary>模型、指标与来源</summary><p>模型：原始训练场逐格点减去均值，完整双精度SVD保留100个POD分量，再用带列主元QR选100个观测位置；无正则化线性求解得到完整场。位置、基底和均值在水印实验中固定。</p><p>来源：<a href="'+source+'">作者MATLAB程序（固定提交）</a>，按原数值流程转为Python。使用GPU精确SVD；QR与线性求解使用SciPy。验证保存的SVD、QR和观测方程，并独立核算所有评分。</p><p>日期与范围：依照项目先前协议按1990—2016年真实日期筛选，排除源文件首帧1989-12-31；前832周训练，后576周全部评价。作者图示仅展示首个评价场，本项目汇总全部评价周。</p><p>U06=100×(水印重建RMSE/原始重建RMSE−1)；U07为水印重建场与原始重建场之差的RMSE。两者均只计算44,119个未观测海点，按格点周等权。原始RMSE以完整海温场为参照，单位℃。</p><p>水印使用全部57,600个观测值，以各位置原始训练期标准差归一化；逐值改动上限α×标准差，NRMSE上限α。不裁剪结果，不额外添加纠错码或CRC。纯精度转换单列，完全相同的转换数组只评分一次。</p><p>当前结果用于比较用途变化；没有设定海洋业务验收阈值。</p><a href="independent_verification.json">独立核验</a> · <a href="run_manifest.json">配置与源码冻结记录</a></details>'
 (OUT/(TITLE+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+TITLE+'</title><style>'+css+'</style><main>'+body+'</main></html>')
 wb=Workbook();wb.remove(wb.active)
 for name,data in [('任务与原始基线',baseline),('算法汇总',summary),('24个条件',details)]:
  ws=wb.create_sheet(name);ws.append(list(data[0]));[ws.append(list(r.values())) for r in data];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for row in ws:
   for c in row:c.alignment=Alignment(vertical='top',wrap_text=True)
  for c in ws[1]:c.font=Font(bold=True);c.fill=PatternFill('solid',fgColor='EAF0F5')
  for i in range(1,ws.max_column+1):ws.column_dimensions[get_column_letter(i)].width=24 if name!='任务与原始基线' else (26 if i==1 else 92)
 wb.save(OUT/(TITLE+'.xlsx'));assert load_workbook(OUT/(TITLE+'.xlsx'))['24个条件'].max_row==25
 print(lead,flush=True)
if __name__=='__main__':main()
