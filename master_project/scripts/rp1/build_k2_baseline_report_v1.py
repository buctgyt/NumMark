"""Report the saved single-run results and fixed task configuration."""
from pathlib import Path
from html import escape as e
import csv,json
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_baselines_20261115';DATA=ROOT/'data/rp1_k2_electricity_v1'
load=lambda p:json.loads(Path(p).read_text())
c=load(ROOT/'configs/rp1/k2_electricity_task_v1.json');summary=load(OUT/'run_summary.json');verify=load(OUT/'independent_verification.json');assert verify['status']=='PASS'
results={r['method']:r for r in summary['conditions']};names={'persistence':'持久性预测','seasonal_24':'日周期预测','seasonal_168':'周周期预测','pooled_regression':'合并回归','catboost':'CatBoost'}
refs=list(c['references']);best=min(refs,key=lambda k:results[k]['primary_mean_series_rmse']);bestvalue=results[best]['primary_mean_series_rmse']
main=[];passed=[]
for key,r in results.items():
 ismodel=key in c['models'];delta=100*(bestvalue-r['primary_mean_series_rmse'])/bestvalue
 ability=ismodel and r['primary_mean_series_rmse']<bestvalue
 if ability:passed.append(key)
 main.append({'方法':names[key],'角色':'待评价模型' if ismodel else '简单参照','客户等权平均RMSE':r['primary_mean_series_rmse'],'相对最佳参照改善（%）':delta,'最低能力检查':('通过' if ability else '未通过') if ismodel else ('最佳简单参照' if key==best else '参照'),'实际拟合次数':r['fit_count']})
series=load(DATA/'series.json')['names'];per=[]
errors={k:np.load(OUT/k/'rmse_per_series.npy') for k in results}
for i,name in enumerate(series):per.append({'客户序列':name,**{names[k]+' RMSE':float(v[i]) for k,v in errors.items()}})
comparison=[]
for model in c['models']:
 for ref in refs:
  diff=errors[model]-errors[ref];comparison.append({'模型':names[model],'参照':names[ref],'误差更小客户数':int((diff<0).sum()),'相同客户数':int((diff==0).sum()),'误差更大客户数':int((diff>0).sum())})
config_rows=[
 {'项目':'数据与任务','固定规则':'Monash Electricity Hourly v3，全部321条序列；以最近30小时递归预测未来168小时。'},
 {'项目':'训练与评价','固定规则':'每条26,304点；前26,136点训练，最后168点评价。一个固定预测起点；不换评价周。'},
 {'项目':'训练输入','固定规则':'全部8,380,026个30→1窗口；Lag1为最近值，Lag30为最早值；不抽样。'},
 {'项目':'缩放','固定规则':'每条序列除以自己的训练期均值；零均值用1。真实未来负荷不参与缩放或训练。'},
 {'项目':'合并回归','固定规则':'跨客户合并；无截距、无正则化；float64分块QR求解完整最小二乘目标。'},
 {'项目':'CatBoost','固定规则':f"固定1.2.8 CPU；1000轮、深度6、16线程、种子20261114。原生自动学习率={results['catboost']['resolved_parameters']['learning_rate']:.9g}；其余解析参数已保存。"},
 {'项目':'学习率与选参','固定规则':'学习率按固定版本仅由训练规模及迭代次数确定；不使用评价集，无开发网格、无早停。'},
 {'项目':'递归输出','固定规则':'一次生成完整168小时；后续步使用已有预测，不读取期间真实值。保留连续输出，不取整、不裁剪。'},
 {'项目':'评分','固定规则':'每客户先算168小时RMSE，再对321个客户等权平均。所有点混合后的RMSE仅作单独诊断。'},
 {'项目':'最低能力','固定规则':'模型的客户等权平均RMSE须低于三种简单参照中最低值；不为每个客户挑参照。'},
 {'项目':'后续模型输入用途','固定规则':'修改预测前321×30个原始历史值；模型、原始缩放量和未来真实目标固定。'},
 {'项目':'后续训练用途','固定规则':'修改训练输入、标签保留独立原始副本；各分支按自身训练尺度建模，在同一干净评价输入及目标上比较。'}]
for title,rows in [('原始基线结果',main),('逐客户RMSE',per),('与简单参照比较',comparison),('可执行配置',config_rows)]:
 with (OUT/(title+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
wb=Workbook();wb.remove(wb.active)
for name,rows in [('原始结果',main),('任务配置',config_rows),('逐客户RMSE',per),('参照比较',comparison)]:
 ws=wb.create_sheet(name);ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:
  ws.column_dimensions[col[0].column_letter].width=95 if col[0].value=='固定规则' else 27
  for cell in col:
   cell.alignment=Alignment(wrap_text=True,vertical='top');cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1)
   if cell.row==1:cell.fill=PatternFill('solid',fgColor='EAF0F5')
   if isinstance(cell.value,float):cell.number_format='0.000000'
 for r in range(1,ws.max_row+1):ws.row_dimensions[r].height=48
wb.save(OUT/'电力负荷预测_原始基线与任务配置.xlsx')
def table(rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(f'{v:.6f}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
statement='、'.join(names[k] for k in passed)+'通过最低能力检查，可进入后续水印用途评价。' if passed else '两个模型均未超过最佳简单参照，当前配置暂不进入主要水印用途评价。'
html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>电力负荷预测：原始基线与任务配置</title><style>@font-face{font-family:Local;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{font:16px/1.7 Local,"Microsoft YaHei",sans-serif;background:#f3f5f7;color:#202b36;margin:0}main{max-width:1260px;margin:auto;padding:26px}header,section,details{background:white;border:1px solid #dde3e9;border-radius:10px;margin:0 0 20px;padding:22px}h1,h2{color:#111}h1{font-size:28px}h2{font-size:21px}table{width:100%;border-collapse:collapse;font-size:15px}th,td{padding:12px;border:1px solid #dce2e8;text-align:left;vertical-align:top}th{background:#eaf0f5}a{color:#175e91}summary{font-weight:bold;cursor:pointer}.scroll{overflow:auto}.lead{font-size:18px}@media(max-width:750px){main{padding:12px}table{min-width:800px}}</style></head><body><main>'''
html+=f'<header><h1>电力负荷预测：原始基线与任务配置</h1><p class="lead">321条序列的原始预测已完成：两个模型各拟合一次，另计算三种简单参照。{e(statement)}</p><p>本轮没有嵌入水印，也没有运行攻击。原始模型和预测已保存，后续实验直接复用。</p><a href="电力负荷预测_原始基线与任务配置.xlsx">下载Excel</a> · <a href="../rp1_three_tables_20261115_v5/数据集与任务表.html">数据集与任务表</a> · <a href="../../configs/rp1/k2_electricity_task_v1.json">执行配置</a></header>'
html+='<section><h2>原始表现：是否优于简单预测？</h2>'+table(main)+f'<p>主分数为每个客户RMSE的等权平均，使用发布数据的数值单位，越低越好。最佳简单参照为{names[best]}。改善为负表示误差更大；每个条件只执行一次，未按结果更换客户、评价周或参数。</p></section>'
html+='<section><h2>数据如何用于预测</h2><p>对每个客户，模型读取评价周之前最近30小时的负荷，先预测第1小时，再把预测值接回输入，连续预测一周。评价周真实负荷只交给评分程序。</p><p>同一套原始基线支持两个后续场景：固定模型使用水印输入，以及用水印训练输入重新建立模型。两种水印实验本轮均未启动。</p></section>'
html+='<section><h2>可直接执行的任务配置</h2>'+table(config_rows)+'</section>'
html+='<details><summary>逐客户结果与简单参照比较</summary>'+table(comparison)+table(per)+'</details>'
html+='<details><summary>来源、版本与核验</summary><p>任务与数据沿用<a href="https://zenodo.org/records/4656140">Monash Electricity Hourly v3</a>，ZIP的MD5与发布值一致。TSF没有horizon字段，因此使用作者调用的168；原始时间戳中的秒值保留，不自行修正时区或夏令时。</p><p><a href="https://github.com/rakshitha123/TSForecasting/tree/d187b057af25a203f8b321ad52edf11bc3c8b619">固定作者代码</a>采用训练期均值缩放、跨客户合并和递归预测。此处用Python执行相同流程：合并回归求相同最小二乘目标；CatBoost固定1.2.8。原仓库没有历史CatBoost环境锁，本次不声明与原论文分数逐值一致。</p><p>作者CatBoost调用不提供参数；本次保留<a href="https://catboost.ai/docs/en/references/training-parameters/common">原生默认机制</a>并固定运行设置。原代码取整及NaN替零的步骤已按先前任务协议改为连续输出和显式异常。</p>'
html+=f'<p>5项合成机制检查通过。保存结果的独立只读核验通过{verify["checks"]}项，{verify["historical_files_unchanged"]}个历史文件未变；核验没有训练或预测。</p><a href="run_manifest.json">运行前冻结清单</a> · <a href="environment.json">环境版本</a> · <a href="independent_verification.json">独立核验</a> · <a href="catboost/resolved_parameters.json">CatBoost实际参数</a></details></main></body></html>'
(OUT/'电力负荷预测_原始基线与任务配置.html').write_text(html,encoding='utf-8')
quality={'status':'completed','data_valid':True,'implementation_checks':'passed','best_reference':best,'best_reference_mean_rmse':bestvalue,'eligible_models':passed,'models':{k:{'mean_series_rmse':results[k]['primary_mean_series_rmse'],'minimum_ability_pass':k in passed} for k in c['models']},'summary_rows':main,'watermark_experiments':False,'scope':'321 published series, one fixed final week, no repeats'}
(OUT/'baseline_quality.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(quality,ensure_ascii=False,indent=2))
