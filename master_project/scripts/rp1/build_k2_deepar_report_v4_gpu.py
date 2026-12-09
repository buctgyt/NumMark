"""Concise decision report from saved progress or completed, verified output."""
from pathlib import Path
from html import escape
import json, os
ROOT=Path(__file__).resolve().parents[2]; C=json.loads((ROOT/'configs/rp1/k2_deepar_v4_gpu.json').read_text()); OUT=ROOT/C['output_dir']
qpath=OUT/'baseline_quality.json'; q=json.loads(qpath.read_text()) if qpath.exists() else None
verified=(OUT/'independent_verification.json').exists()
failed=(OUT/'pipeline_failed.json').exists() or ((OUT/'condition/exit.json').exists() and json.loads((OUT/'condition/exit.json').read_text())['exit_code']!=0)
status='已完成原始基线，已核验' if verified else ('执行异常，保留现场' if failed else ('GPU原始模型训练中' if (OUT/'condition/started.json').exists() else 'GPU环境检查中，正式重跑尚未启动'))
def e(v):return escape(str(v))
def link(rel,label):return '<a href="'+e(os.path.relpath(ROOT/rel,OUT))+'">'+e(label)+'</a>'
def table(headers,rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
css='body{margin:0;background:#f3f5f7;color:#202b36;font:16px/1.7 "Microsoft YaHei",sans-serif}main{max-width:1160px;margin:auto;padding:26px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:9px;padding:22px;margin-bottom:18px}h1{font-size:27px;color:#111}h2{font-size:21px;color:#111}table{width:100%;border-collapse:collapse}td,th{border:1px solid #dce3e9;padding:12px;text-align:left;vertical-align:top}th{background:#edf2f6}.scroll{overflow:auto}a{color:#175e91}summary{cursor:pointer;font-weight:bold}pre{overflow:auto;font-size:13px}p{margin:9px 0}@media(max-width:650px){main{padding:10px}header,section,details{padding:15px}table{min-width:650px}}'
body='<header><h1>电力负荷预测：采用DeepAR评价水印影响</h1><p><b>做什么：</b>固定DeepAR作为本任务的下游模型，比较水印处理前后的预测误差。</p><p><b>为什么：</b>它在Monash论文Electricity Hourly的平均RMSE比较中最低。后续集中做水印用途评价，不再新增较弱预测模型的实验。</p><p><b>当前状态：</b>'+status+'。水印实验尚未开展。</p></header>'
body+='<section><h2>已经确定的安排</h2>'+table(['项目','安排'],[
 ['主模型','DeepAR；采用作者TSForecasting源码和GluonTS 0.8.0'],
 ['数据与评价区间','321条小时负荷序列；前26136小时训练，最后168小时评分'],
 ['主指标','逐客户RMSE的等权平均；后续计算水印前后的相对增加'],
 ['模型选择依据','论文补充材料第26页表13：DeepAR平均RMSE为477.99，在该表该数据集上最低'],
 ['已有其他结果','合并回归和CatBoost保留为历史基线，后续不新增运行'],
 ['简单参照','复用已有周周期预测结果489.33，不重新运行；用于说明原始预测水平'],
 ['执行次数','CPU首轮在第72轮因会话关闭中断；经用户授权重新在GPU训练一次，保存模型供后续复用']])+'</section>'
if q:
 score=q['models']['deepar']['mean_series_rmse'];delta=q['paper_relative_difference_percent'];weekly=q['weekly_relative_difference_percent']
 body+='<section><h2>原始预测结果</h2>'+table(['结果','平均RMSE','说明'],[
 ['本轮DeepAR',format(score,'.4f'),'321条序列完整评分；单次运行'],['论文DeepAR','477.99','论文表13，用于核对复现水平'],['本轮周周期参照','489.3316','复用同一划分的已保存结果']])+f'<p>本轮相对论文分数变化{delta:+.2f}%；相对周周期参照变化{weekly:+.2f}%。这两项只说明原始预测表现，水印影响尚未测量。</p></section>'
else:
 body+='<section><h2>原始预测结果</h2><p>'+('执行异常详见运行记录，未自动重试。' if failed else '训练完成后，本页自动填入本轮DeepAR分数及与论文、周周期参照的比较。')+'</p></section>'
body+='<section><h2>后续水印作用位置</h2>'+table(['用途场景','修改什么','保持什么','接入状态'],[
 ['模型输入用途','预测时读取的历史负荷，包括原生季节滞后对应的数值','原始DeepAR模型、时间戳与未来168小时真实目标','24个S1条件已登记，等待本次GPU基线核验'],
 ['训练用途','训练时使用的历史负荷输入，并重新训练DeepAR','原始监督目标、干净评价输入、评价目标和模型配置','用途保留；需完成输入与监督目标分离的适配']])+'<p>两种用途沿用无攻击BER=0和载体约束通过的前置规则。原始预测是否超过简单参照单独报告，不作为自动停止水印研究的门槛。</p></section>'
body+='<details><summary>实现、配置与来源</summary><p>直接执行作者的get_deep_nn_forecasts调用；只截取函数定义以避免启动其他数据集和模型。源码文件未修改，观察包装保存输入、模型、预测和评分记录。</p><p>Python 3.7.4、GluonTS 0.8.0；MXNet GPU 1.7.0.post1（CUDA 10.1、cuDNN 7.6.5）及其余依赖已锁定。作者公布了Python和GluonTS版本，未锁定全部间接依赖。</p><p>作者默认：上下文30、预测168、2层LSTM、每层40单元、100轮、每轮50批、批量32；原生滞后最大721，历史输入长751。训练种子20261114，原生学习率调度与模型选择保持默认。</p><p>预测按作者流程生成100条内部样本路径，取原生中位数后取整。这属于一次概率预测的内部计算；不增加训练次数，不汇总多次实验均值或成功率。</p><p>'
body+=link('configs/rp1/k2_deepar_v4_gpu.json','固定配置')+' · '+link(C['source_root']+'/'+C['source_file'],'作者源代码')+' · '+link(str((OUT/'evidence/Monash_NeurIPS2021_supplement.pdf').relative_to(ROOT)),'论文补充材料')+' · '+link('reports/rp1_k2_author_source_20261115_v2/电力负荷预测_作者源码实验.html','历史回归与CatBoost结果')+'</p></details>'
body+='<details><summary>运行与核验记录</summary><p>'+link(str((OUT/'condition/run.log').relative_to(ROOT)),'训练日志')+' · '+link(str((OUT/'run_manifest.json').relative_to(ROOT)),'冻结输入')
if verified:body+=' · '+link(str((OUT/'independent_verification.json').relative_to(ROOT)),'独立只读核验')
body+='</p></details>'
(OUT/'电力负荷预测_DeepAR主模型.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>电力负荷预测：DeepAR主模型</title><style>'+css+'</style><main>'+body+'</main></html>')
print(status)
