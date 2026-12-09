"""Publish saved Farfoura v2 protection and utility evidence, without execution."""
import csv,hashlib,html,json,os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_farfoura_utility_20261115_v1';SRC=ROOT/'reports/rp1_farfoura_robustness_20261115_v2'
def read(p):return json.loads(p.read_text())
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(p.relative_to(ROOT))
def link(p,label):return '<a href="'+html.escape(os.path.relpath(p,OUT),quote=True)+'">'+html.escape(label)+'</a>'
def table(rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
assert read(OUT/'verification.json')['status']=='PASS'
for p,h in read(OUT/'result_manifest.json')['files'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
s=read(OUT/'summary.json');b=read(SRC/'baseline/result.json');models={'LR':'逻辑回归','HGB':'HGB','SVM':'RBF-SVM'}
rows=[];detail=[]
for r in s['results']:
 rows.append({'模型':models[r['family']],'原始宏F1':r['original_metrics']['macro_f1'],'水印宏F1':r['metrics']['macro_f1'],'宏F1下降（百分点）':r['macro_f1_drop_pp'],'准确率下降（百分点）':r['accuracy_drop_pp'],'预测改变（条）':r['prediction_changed_count']})
 detail.append({'模型':models[r['family']],'原始准确率':r['original_metrics']['accuracy'],'水印准确率':r['metrics']['accuracy'],'转换对照宏F1':r['conversion_metrics']['macro_f1'],'转换对照准确率':r['conversion_metrics']['accuracy'],'相对转换宏F1下降（百分点）':r['macro_f1_drop_vs_conversion_pp'],'相对转换准确率下降（百分点）':r['accuracy_drop_vs_conversion_pp'],'相对转换预测改变（条）':r['prediction_changed_vs_conversion']})
zero=all(r['prediction_changed_count']==r['prediction_changed_vs_conversion']==0 for r in s['results']);assert zero
conclusion='HTRU2的3580条评价记录上，三个固定分类模型的预测均保持不变，宏F1与准确率下降均为0；仅数值转换的对照也保持不变。'
protection=[{'项目':'无攻击提取','结果':'BER=0，64位完整恢复','判断':'通过用途评价前置检查'},
 {'项目':'实际数据失真','结果':f"NRMSE={b['budget']['nrmse']:.10f}；预算0.01",'判断':'逐单元上限、NRMSE及固定字段检查通过'},
 {'项目':'随机删除','结果':'删10%／30%／50%：BER=0；删70%：0.0625；删90%：0.40625','判断':'当前已测随机删除档位中，保留50%仍能完整恢复'},
 {'项目':'数值扰动','结果':'噪声0.001：BER=0.46875；量化0.001：0，0.002：0.515625','判断':'删除与数值扰动表现不同；完整逐档结果保留'},
 {'项目':'有效载体与辅助信息','结果':'640个有效载体；接收辅助JSON 12358字节','判断':'每条记录最多一个水印位置；数值转换修改21480单元另计'}]
summary=[{'评价方面':'数据保护','本配置结论':'无攻击完整恢复；删除50%仍完整恢复，删除70%和90%出现误码；最小噪声档已出现误码。'},
 {'评价方面':'数据用途','本配置结论':conclusion},
 {'评价方面':'适用范围','本配置结论':'Farfoura-rowwise64-v2，HTRU2，模型输入用途，α=0.01、γ=1、64位；属于已登记数值适配。'}]
dump(OUT/'display_summary.json',dict(rows=rows,conversion_rows=detail,protection=protection,conclusion_rows=summary,conclusion=conclusion,method=s['method'],dataset='HTRU2',stage='模型输入用途',report=rel(OUT/'Farfoura新版本_保护与用途结果.html'),new_utility_scores=3,reused_conversion_scores=3,formal_classification_scores_all_versions=579,historical_classification_scores=576))
wb=Workbook();wb.remove(wb.active)
for name,items in [('保护与用途结论',summary),('分类用途',rows),('转换对照',detail),('保护结果',protection)]:
 ws=wb.create_sheet(name);ws.append(list(items[0]));[ws.append(list(r.values())) for r in items];ws.freeze_panes='A2'
 for cells in ws:
  ws.row_dimensions[cells[0].row].height=90 if len(items[0])<=3 else 44
  for c in cells:
   c.alignment=Alignment(wrap_text=True,vertical='top');c.font=Font(name='微软雅黑',size=11,bold=c.row==1)
   if c.row==1:c.fill=PatternFill('solid',fgColor='EAF0F5')
   if isinstance(c.value,float):c.number_format='0.000000'
 for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=75 if len(items[0])==2 else 44 if len(items[0])==3 else 22
wb.save(OUT/'Farfoura新版本_保护与用途结果.xlsx')
with (OUT/'Farfoura新版本_用途评分.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
css='body{font:16px/1.7 "Microsoft YaHei",sans-serif;background:#f3f5f7;color:#24323f;margin:0}main{max-width:1250px;margin:auto;padding:28px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#111}h1{margin-top:0}.lead{font-size:19px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #dce3e9;padding:11px;text-align:left;vertical-align:top}th{background:#eaf0f5}a{color:#175e91}summary{font-weight:bold;cursor:pointer}'
body='<header><h1>Farfoura新版本：保护与用途结果已配齐</h1><p class="lead">'+conclusion+'</p><p>使用已保存水印数据，原始模型与预处理固定；每个模型仅预测一次，共新增3项用途评分。转换对照逐值核对后复用，新增训练、嵌入、提取及攻击均为0。</p>'+link(OUT/'Farfoura新版本_保护与用途结果.xlsx','下载Excel')+' · '+link(OUT/'Farfoura新版本_用途评分.csv','下载CSV')+'</header>'
body+='<section><h2>同一配置的结论</h2>'+table(summary)+'</section>'
body+='<section><h2>模型输入用途</h2><p>只把原始评价特征替换为水印特征，训练数据、标签、记录顺序、模型与预处理均固定。宏F1对两个类别等权；正的下降值表示性能降低。</p>'+table(rows)+'<p>预测相同表示这批记录的类别输出保持一致。此次没有计算预测概率变化，不据此推断决策边界或所有参数都不受影响。</p></section>'
body+='<section><h2>保护效果与实际失真</h2>'+table(protection)+link(SRC/'HTRU2_鲁棒性最终汇总.html','19种方法完整鲁棒性结果与曲线')+'<p>上方保护与用途结果使用同一份水印数据，SHA256：<code>'+s['carrier_sha256']+'</code>。攻击只用于提取水印；用途评分读取无攻击水印输入。</p></section>'
body+='<details><summary>数值转换对照</summary><p>对原始六个候选字段做同样的整数格转换，不嵌入消息。与历史div10.5对照逐值一致，复用其三份预测和分数。相对原始输入的变化包含转换与水印操作；相对转换对照的变化反映在转换基础上继续嵌入的增量。</p>'+table(detail)+'</details>'
body+='<details><summary>参数、版本与证据</summary><p>固定α=0.01、γ=1、τ=0.5、64位。逐记录选择和PK定位按已登记流程；整数格、预算资格筛选等数值适配保持不变。旧版Farfoura分类分数继续按旧版本保存。现有分类证据为历史576项加本版本3项，共579项，按版本分别展示。</p><p>'+' · '.join([link(ROOT/'configs/rp1/farfoura_utility_v1.json','本次执行配置'),link(OUT/'verification.json','独立核验'),link(OUT/'summary.json','完整分数'),link(SRC/'baseline/result.json','无攻击门槛与预算'),link(ROOT/'configs/rp1/farfoura_robustness_v2.json','水印固定配置')])+'</p></details>'
(OUT/'Farfoura新版本_保护与用途结果.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Farfoura新版本保护与用途结果</title><style>'+css+'</style><main>'+body+'</main></html>')
print(conclusion)
