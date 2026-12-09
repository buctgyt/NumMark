"""Read-only diagnosis of saved Tourism forecasts. No fitting or prediction calls."""
import csv
import hashlib
import json
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'reports/rp1_tourism_baseline_20261115_v1'
OUT = ROOT / 'reports/rp1_tourism_baseline_diagnosis_20261119_v1'
OUT.mkdir(parents=True, exist_ok=True)
paths = [BASE/'observed/scores_and_predictions.npz', BASE/'observed/samples.npy',
         BASE/'tsf_data/tourism_monthly_dataset.tsf', BASE/'run.log',
         BASE/'observed/resolved_estimator_run.json',
         BASE/'results/fixed_horizon_forecasts/tourism_monthly_deepar_lag_15.txt',
         BASE/'results/fixed_horizon_errors/tourism_monthly_deepar_lag_15_rmse.txt']
paths += list((BASE/'observed/model').glob('*'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
before = {str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()}
raw = (BASE/'tsf_data/tourism_monthly_dataset.tsf').read_text(encoding='cp1252')
rows = [line.split(':') for line in raw.splitlines() if line.startswith('T') and ':' in line]
values = [np.array(r[2].split(','), dtype=float) for r in rows]
saved = np.load(paths[0]); samples = np.load(paths[1])
y = saved['targets']; pred = saved['predictions']; seasonal = saved['seasonal12_predictions']
assert y.shape == pred.shape == seasonal.shape == (366, 24)
assert samples.shape == (366,100,24)
assert np.array_equal(y, np.stack([v[-24:] for v in values]))
assert np.array_equal(seasonal, np.stack([np.tile(v[:-24][-12:],2) for v in values]))
assert np.array_equal(pred, np.loadtxt(paths[5],delimiter=','))
assert np.allclose(pred,np.sort(samples,axis=1)[:,50,:],rtol=1e-6,atol=1e-6)
rmse = np.sqrt(np.mean((pred-y)**2,axis=1))
sr = np.sqrt(np.mean((seasonal-y)**2,axis=1))
assert np.allclose(rmse, saved['rmse'])
assert np.allclose(rmse,np.loadtxt(paths[6]),rtol=1e-10,atol=1e-10)
meanpred = samples.mean(axis=1)
mr = np.sqrt(np.mean((meanpred-y)**2,axis=1))
delta = rmse-sr
entries=[]
for i,(row,v) in enumerate(zip(rows,values)):
    error=pred[i]-y[i]
    train=v[:-24]
    mase_scale=np.abs(train[12:]-train[:-12]).mean()
    entries.append(dict(series_id=row[0],start=row[1],train_months=len(train),
        rmse=float(rmse[i]),seasonal_rmse=float(sr[i]),excess_rmse=float(delta[i]),
        contribution_to_mean_gap=float(delta[i]/366),truth_mean=float(y[i].mean()),
        prediction_mean=float(pred[i].mean()),relative_mean_bias=float(error.mean()/y[i].mean()),
        bias=float(error.mean()),bias_squared_share=float(error.mean()**2/rmse[i]**2),
        first_year_bias=float(error[:12].mean()),second_year_bias=float(error[12:].mean()),
        first_year_rmse=float(np.sqrt(np.mean(error[:12]**2))),second_year_rmse=float(np.sqrt(np.mean(error[12:]**2))),
        predicted_year2_vs_year1=float(pred[i,12:].mean()/pred[i,:12].mean()-1),
        actual_year2_vs_year1=float(y[i,12:].mean()/y[i,:12].mean()-1),
        mase=float(np.abs(error).mean()/mase_scale),
        seasonal_mase=float(np.abs(seasonal[i]-y[i]).mean()/mase_scale)))
ordered=sorted(entries,key=lambda x:x['excess_rmse'],reverse=True)
with (OUT/'逐序列误差诊断.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(ordered)
i=next(i for i,r in enumerate(rows) if r[0]=='T14')
with (OUT/'T14逐月预测对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['forecast_month','truth','saved_median_forecast','seasonal12','saved_sample_mean_diagnostic'])
    for j in range(24):w.writerow([f'{2005+j//12}-{j%12+1:02}',y[i,j],pred[i,j],seasonal[i,j],float(meanpred[i,j])])
log=paths[3].read_text(errors='replace')
epoch_matches=re.findall(r'epoch=(\d+)/100',log)
summary={
    'mode':'saved arrays only; no training, prediction, or experiment replacement',
    'mean_rmse':float(rmse.mean()),'paper_mean_rmse':2359.87,
    'seasonal_mean_rmse':float(sr.mean()),'mean_gap_to_seasonal':float(delta.mean()),
    'better_than_seasonal':int((delta<0).sum()),'worse_than_seasonal':int((delta>0).sum()),
    'T14':entries[i],'T14_share_of_net_seasonal_gap':float(delta[i]/delta.sum()),
    'T14_share_of_total_rmse_sum':float(rmse[i]/rmse.sum()),
    'excluding_T14_diagnostic_only':{'deepar':float(np.delete(rmse,i).mean()),'seasonal':float(np.delete(sr,i).mean())},
    'saved_sample_mean_diagnostic':{'mean_rmse':float(mr.mean()),'T14_rmse':float(mr[i])},
    'mean_mase':float(np.mean([e['mase'] for e in entries])),
    'seasonal_mean_mase':float(np.mean([e['seasonal_mase'] for e in entries])),
    'last_logged_epoch':int(epoch_matches[-1]),
    'scheduler_stopped': 'Early stopping based on learning rate scheduler' in log,
    'author_per_series_forecasts':{'status':'not_located','comparison_completed':False,
        'note':'Official homepage, full public repository tree, releases, paper and appendix checked; aggregate paper score is not a per-series forecast.'},
    'validated':['TSF row order and every held-out target','seasonal12 construction','saved forecast CSV equals NPZ',
        'native sample median equals saved point forecast','R and Python per-series RMSE agree','366 x 24 output shape'],
    'top10':ordered[:10],
    'causal_limit':'T14 explains the gap to the local seasonal baseline; its share of the gap to the paper cannot be determined without author forecasts. Training seed/optimization/early stop causality remains unverified.'
}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
fonts=[str(p) for p in (ROOT/'artifacts/ppt_background/assets').glob('NotoSansSC-*.ttf')]+font_manager.findSystemFonts()
cn=next((f for f in fonts if 'NotoSansCJK' in f or 'NotoSansSC' in f),None)
if cn:
    font_manager.fontManager.addfont(cn)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=cn).get_name()
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(13,4.5),gridspec_kw={'width_ratios':[1.7,1]},layout='constrained')
ax=axs[0]; hist=values[i][:-24][-36:]
ax.plot(np.arange(-35,1),hist/1e6,color='#777777',lw=1.6,label='历史数据')
ax.plot(np.arange(1,25),y[i]/1e6,color='black',lw=2,label='真实值')
ax.plot(np.arange(1,25),pred[i]/1e6,color='#c44e52',lw=2,label='当前DeepAR')
ax.plot(np.arange(1,25),seasonal[i]/1e6,color='#4c72b0',ls='--',lw=1.7,label='季节性参照')
ax.axvline(.5,color='black',lw=.8,ls=':');ax.set(xlabel='相对预测起点的月份',ylabel='数据值（百万）',title='T14：第二年预测水平持续偏低')
ax.legend(loc='lower left',frameon=False,ncol=2,fontsize=10)
top=ordered[:6]; ax=axs[1]
ax.barh([r['series_id'] for r in top][::-1],[r['contribution_to_mean_gap'] for r in top][::-1],color=['#4c72b0']*5+['#c44e52'])
for j,r in enumerate(top[::-1]): ax.text(r['contribution_to_mean_gap']+4,j,f"{r['contribution_to_mean_gap']:.1f}",va='center')
ax.set(xlabel='对平均RMSE差距的贡献',title='相对季节性参照的误差增加',xlim=(0,610))
for ext in ['png','pdf','svg']:fig.savefig(OUT/f'Tourism基线误差定位.{ext}',dpi=220,bbox_inches='tight')
plt.close(fig)
table=''.join(f"<tr><td>{r['series_id']}</td><td>{r['rmse']:.2f}</td><td>{r['seasonal_rmse']:.2f}</td><td>{r['contribution_to_mean_gap']:.2f}</td></tr>" for r in top)
t=entries[i]
html=f'''<!doctype html><meta charset="utf-8"><title>Tourism基线误差定位</title>
<style>body{{max-width:1100px;margin:35px auto;font-family:Arial,'Microsoft YaHei',sans-serif;line-height:1.7;color:#111}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border:1px solid #ddd;text-align:left}}img{{width:100%}}</style>
<h1>Tourism基线误差定位</h1>
<p><b>已定位当前平均RMSE偏高的主要序列：T14。</b>它持续低估未来需求，贡献了模型相对季节性参照净差距的{summary['T14_share_of_net_seasonal_gap']:.2%}。尚未取得作者逐序列预测，不能将该比例解释为对论文差距的解释率。</p>
<p>当前DeepAR平均RMSE为{rmse.mean():.2f}，季节性参照为{sr.mean():.2f}；论文为2359.87。全部366条序列已逐条核对本地预测、原始真值与参照，无重新训练或预测。</p>
<img src="Tourism基线误差定位.png"><h2>误差来自哪里</h2>
<table><tr><th>序列</th><th>DeepAR RMSE</th><th>季节性参照RMSE</th><th>对总体差距的贡献</th></tr>{table}</table>
<p>T14从1985年1月起共264个月，训练截至2004年12月，预测2005—2006年。预测均值比真实均值低{-t['relative_mean_bias']:.2%}；平均偏差的平方占该序列均方误差的{t['bias_squared_share']:.2%}。第二年预测均值比第一年变化{t['predicted_year2_vs_year1']:.2%}，实际变化{t['actual_year2_vs_year1']:.2%}。这支持“持续低估且随预测期扩大”的诊断，不支持将原因直接归为历史某一事件。</p>
<p>仅用于敏感性诊断：移除T14后，DeepAR／季节性参照均值为{summary['excluding_T14_diagnostic_only']['deepar']:.2f}／{summary['excluding_T14_diagnostic_only']['seasonal']:.2f}。正式结果保留全部序列，不删T14、不改分数。268条优于参照，98条差于参照；大尺度序列可主导未归一化RMSE。</p>
<p>用作者已有的尺度归一化指标MASE交叉检查：当前DeepAR为{summary['mean_mase']:.4f}，季节性参照为{summary['seasonal_mean_mase']:.4f}，论文／官网为1.409。当前模型的MASE优于简单参照，但平均RMSE更差；这表明“整体弱于简单参照”应明确限定在当前平均RMSE口径。MASE只作诊断，不替换预定主指标。</p>
<h2>已排查与未确定事项</h2><ul>
<li>原始数据逐行顺序、全部测试目标、24个月切分和预测CSV对应正确；R／Python RMSE一致，未发现评分或数据错位。</li>
<li>作者与当前均为GluonTS 0.8.0；上下文15、预测24、中位数预测与作者公开调用一致。不能用“GluonTS版本不同”解释。</li>
<li>已保存100条预测样本改用均值时，平均RMSE为{mr.mean():.2f}，T14为{mr[i]:.2f}；该诊断未重新抽样，不替换正式结果。中位数／均值差异不能解释主要差距。</li>
<li>日志第{summary['last_logged_epoch']}轮触发原生学习率下限停止。没有作者该次训练日志／随机状态，不能认定停止机制是差距原因，也不能认定多跑几轮就会修复。</li></ul>
<h2>作者结果逐条对照：尚未完成</h2>
<p>检查了作者官网、GitHub完整目录、release及论文补充材料：取得汇总表，尚未找到Tourism DeepAR的366×24预测或366条RMSE文件。仓库README中的results路径是运行后生成目录，不是已发布的文件。之前把“可以逐条对照作者公开预测”说得过于确定。</p>
<p><a href="https://forecastingdata.org/">官网</a> · <a href="https://github.com/rakshitha123/TSForecasting">源码</a> · <a href="evidence/source_ledger.json">检索来源</a></p>
<h2>处理建议</h2><p>保留现有水印实验作为当前固定DeepAR模型的敏感性证据。优先取得作者逐序列预测或模型检查点以区分论文差距来源；取得前不通过删除T14、换种子或按测试结果调参追平2359.87。本轮没有证实适配代码错误，也没有证实重训能修复。若后续调整模型，应先制定仅使用训练期的验证规则，再登记新基线，已有结果不覆盖。</p>
<p><a href="逐序列误差诊断.csv">366条序列明细</a> · <a href="T14逐月预测对照.csv">T14逐月对照</a> · <a href="summary.json">机器可读摘要</a></p>'''
(OUT/'Tourism基线误差定位.html').write_text(html)
after={str(p.relative_to(ROOT)):sha(p) for p in paths if p.is_file()}
assert before==after
(OUT/'verification.json').write_text(json.dumps({'source_hashes_unchanged':True,'inputs':before,'checked_series':366,'checked_target_points':8784,'new_fits':0,'new_predictions':0,'author_per_series_comparison_completed':False},indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
