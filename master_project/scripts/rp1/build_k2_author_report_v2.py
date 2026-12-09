"""Publish verified native-author results and a separate historical comparison."""
from pathlib import Path
from html import escape as e
import csv,json
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k2_author_source_20261115_v2';OLD=ROOT/'reports/rp1_k2_baselines_20261115'
def load(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
verify=load(OUT/'independent_verification.json');assert verify['status']=='PASS'
c=load(ROOT/'configs/rp1/k2_author_source_v2.json')
names={'persistence':'持久性预测','seasonal_24':'日周期预测','seasonal_168':'周周期预测','pooled_regression':'合并回归（作者R源码）','catboost':'CatBoost（作者R源码）'}
refs={k:load(OLD/k/'result.json') for k in ('persistence','seasonal_24','seasonal_168')}
models={k:load(OUT/'aligned'/k/'result.json') for k in c['methods']}
best=min(refs,key=lambda k:refs[k]['primary_mean_series_rmse']);bestvalue=refs[best]['primary_mean_series_rmse']
main=[];passed=[]
for key,r in {**refs,**models}.items():
 ismodel=key in models;score=r['primary_mean_series_rmse'];better=score<bestvalue
 if ismodel and better:passed.append(key)
 main.append({'方法':names[key],'结果来源':'本轮作者源码，拟合一次' if ismodel else '复用已保存参照','客户平均RMSE':score,'相对最佳参照误差增加（%）':100*(score-bestvalue)/bestvalue,'与最佳简单参照比较':('优于参照' if better else '未优于参照') if ismodel else ('最佳参照' if key==best else '参照')})
comparison=[]
for k,r in models.items():
 comparison.append({'模型':names[k],'Python适配v1 RMSE':r['python_v1_mean_rmse'],'作者R源码v2 RMSE':r['primary_mean_series_rmse'],'作者取整前RMSE':r['mean_raw_rmse'],'两版取整前预测平均绝对差':r['mean_absolute_raw_difference_from_python_v1'],'客户训练顺序':'与v1相同' if r['source_order_equals_python'] else '按作者tsibble顺序；评分按ID对齐'})
params=models['catboost']['native_parameters']
settings=[
 {'项目':'实验内容','规则':'直接运行作者R入口中的合并回归和CatBoost；全部321客户，以最后168小时作一次固定评价。'},
 {'项目':'源码版本','规则':c['source_commit']+'；下载的源码文件未修改。'},
 {'项目':'数据处理','规则':'作者TSF读取与tsibble组织、每序列训练均值缩放、30→1连续窗口；共8,380,026个训练窗口。'},
 {'项目':'训练与预测','规则':'作者glm无截距回归、catboost.train(train_pool)默认调用；一次训练后递归预测168小时。'},
 {'项目':'随机设置','规则':f"作者R脚本set.seed(1)；CatBoost实际原生种子{params['random_seed']}；每个模型只运行一次。"},
 {'项目':'CatBoost实际参数','规则':f"R包1.2.8；{params['boosting_options']['iterations']}轮；深度{params['tree_learner_options']['depth']}；学习率{params['boosting_options']['learning_rate']:.9g}；无评价集调参。"},
 {'项目':'运行环境','规则':'独立R 4.4.3环境，实际依赖逐项保存；作者未提供完整历史环境锁。进程限16核，训练调用保持原样。'},
 {'项目':'结果处理','规则':'保留作者NA替零和round取整流程；本轮原始预测均有限，NA替零未触发。取整前后预测分别保存。'},
 {'项目':'评分','规则':'主结果直接采用作者逐客户RMSE的算术平均，Python只读核算；作者其他误差输出保留在附录文件，不新增项目主指标。'},
 {'项目':'原生诊断缺值','规则':'作者sMAPE在真实值与预测值均为零时出现0/0；全部评价点均如此的客户产生缺值。原样保留，不影响本轮RMSE；不将缺值替为0或宣称全部诊断有效。'},
 {'项目':'简单参照','规则':'持久性、日周期和周周期直接复用上一轮保存预测；未重新训练或预测。'},
 {'项目':'如何理解参照','规则':'是否优于最佳简单参照是本项目的表现对照；不将它表述为Monash论文的准入要求。'},
 {'项目':'水印作用阶段','规则':'本轮未修改任何输入、未用水印数据训练；只建立原始基线。后续固定模型输入用途与训练用途分别登记。'},
 {'项目':'保存与复用','规则':'保存原生R模型、预测、取整前输出、五种作者误差、运行日志和版本。Python v1全部保留，两个版本不合并求平均。'}]
series=load(ROOT/'data/rp1_k2_electricity_v1/series.json')['names']
errors={k:np.load((OUT/'aligned'/k if k in models else OLD/k)/'rmse_per_series.npy') for k in names}
per=[{'客户':n,**{names[k]:float(v[i]) for k,v in errors.items()}} for i,n in enumerate(series)]
groups=[('原始基线',main),('版本对照',comparison),('运行规则',settings),('逐客户RMSE',per)]
wb=Workbook();wb.remove(wb.active)
for title,rows in groups:
 with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 ws=wb.create_sheet(title);ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:
  ws.column_dimensions[col[0].column_letter].width=100 if col[0].value=='规则' else 30
  for cell in col:
   cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1);cell.alignment=Alignment(wrap_text=True,vertical='top')
   if cell.row==1:cell.fill=PatternFill('solid',fgColor='EAF0F5')
   if isinstance(cell.value,float):cell.number_format='0.00E+00' if 0<abs(cell.value)<1e-6 else '0.000000'
 for row in ws:ws.row_dimensions[row[0].row].height=60
wb.save(OUT/'电力负荷预测_作者源码实验.xlsx')
def table(rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e((f'{v:.3e}' if 0<abs(v)<1e-4 else f'{v:.4f}') if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
conclusion=('、'.join(names[k] for k in passed)+'优于最佳简单参照。') if passed else '两种模型均未优于周周期参照；原始误差与水印引起的变化需要分开报告。'
html='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>电力负荷预测：作者源码实验</title><style>@font-face{font-family:Local;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{font:16px/1.7 Local,"Microsoft YaHei",sans-serif;background:#f3f5f7;color:#202b36;margin:0}main{max-width:1280px;margin:auto;padding:26px}header,section,details{background:white;border:1px solid #dde3e9;border-radius:10px;margin:0 0 20px;padding:22px}h1,h2{color:#111}h1{font-size:28px}h2{font-size:21px}table{width:100%;border-collapse:collapse;font-size:15px}th,td{padding:12px;border:1px solid #dce2e8;text-align:left;vertical-align:top}th{background:#eaf0f5}a{color:#175e91}summary{font-weight:bold;cursor:pointer}.scroll{overflow:auto}.lead{font-size:18px}@media(max-width:750px){main{padding:12px}table{min-width:800px}}</style></head><body><main>'''
html+=f'<header><h1>电力负荷预测：作者源码实验</h1><p class="lead">已直接运行作者R代码：321条客户序列、未来168小时、两个模型各训练一次。{e(conclusion)}</p><p>本轮完成原始基线，未开展水印或攻击。此前Python适配结果保留为历史对照，当前阅读入口采用作者源码结果。</p><a href="电力负荷预测_作者源码实验.xlsx">下载Excel</a> · <a href="../../configs/rp1/k2_author_source_v2.json">可执行配置</a> · <a href="../rp1_three_tables_20261115_v5/数据集与任务表.html">数据集与任务表</a></header>'
html+='<section><h2>原始预测结果</h2>'+table(main)+'<p>RMSE越低越好；相对参照的误差增加为负，表示误差更小。参照来自上一轮保存结果，两个模型结果来自本轮作者代码。</p></section>'
html+='<section><h2>任务与代码从哪里来</h2><p>任务依据Godahewa等人的<a href="https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/eddea82ad2755b24c4e168c5fc2ebd40-Abstract-round2.html">Monash Time Series Forecasting Archive（NeurIPS 2021 Datasets and Benchmarks）</a>。数据为<a href="https://zenodo.org/records/4656140">Electricity Hourly v3</a>，DOI：10.5281/zenodo.4656140。</p><p>直接调用<a href="https://github.com/rakshitha123/TSForecasting/tree/d187b057af25a203f8b321ad52edf11bc3c8b619">作者固定提交</a>中的do_fixed_horizon_global_forecasting。训练、递归预测、取整和评分均由作者函数执行。观察包装只保存产物和计数，没有改写这些计算。</p></section>'
html+='<section><h2>与上一轮有什么不同</h2>'+table(comparison)+'<p>上一轮为Python适配并保留连续输出；本轮使用原生R流程和作者取整设置。CatBoost原生种子为0，上一轮为20261114；软件默认设置与数据组织也按当前作者流程记录。版本差异单独展示，不把两轮结果合并成重复试验统计。</p></section>'
html+='<details><summary>具体配置、保存文件与核验</summary>'+table(settings)+f'<p>独立只读核验通过{verify["checks"]}项，{verify["historical_files_unchanged"]}份历史文件未变；核验未训练模型或调用模型预测。</p><a href="run_manifest.json">运行冻结清单</a> · <a href="independent_verification.json">独立核验</a> · <a href="conditions/catboost/observed/resolved_parameters.json">CatBoost实际参数</a> · <a href="conditions/catboost/observed/packages.csv">R依赖版本</a> · <a href="../rp1_k2_baselines_20261115/电力负荷预测_原始基线与任务配置.html">Python v1历史报告</a></details>'
html+='<details><summary>逐客户RMSE</summary>'+table(per)+'</details></main></body></html>'
(OUT/'电力负荷预测_作者源码实验.html').write_text(html)
quality={'status':'completed','implementation':'author_R_source','data_valid':True,'implementation_checks':'passed','best_reference':best,'best_reference_mean_rmse':bestvalue,'eligible_models':passed,'models':{k:{'mean_series_rmse':r['primary_mean_series_rmse'],'minimum_ability_pass':k in passed} for k,r in models.items()},'summary_rows':main,'comparison_rows':comparison,'quality_rule_origin':'project comparison; not Monash admission rule','watermark_experiments':False,'report':str((OUT/'电力负荷预测_作者源码实验.html').relative_to(ROOT))}
dump(OUT/'baseline_quality.json',quality)
print(json.dumps(quality,ensure_ascii=False,indent=2))
