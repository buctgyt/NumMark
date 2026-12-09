"""Static research plots from verified joint tables; all values remain in CSV."""
from pathlib import Path
import sys,csv,os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_matplotlib_cache')
sys.path.insert(0,'/tmp/rp1_ppt_deps')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_nonqim_joint_v1'
def rows(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))
r=rows('AK双参数系列联合结果.csv')
fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for j,param in enumerate(('gamma','xi')):
 s=[q for q in r if q['参数系列']==param and q['攻击代码']=='update' and q['强度百分比']=='50'];x=[int(q['参数值']) for q in s]
 axs[0,j].plot(x,[float(q['检出率百分比']) for q in s],'o-',label='TPR')
 axs[0,j].plot(x,[float(q['错误密钥误报率百分比']) for q in s],'s--',label='Wrong-key FPR')
 axs[0,j].set(ylim=(-3,103),ylabel='Observed rate (%)',title=f'AK: vary {param} (other parameter = 1)')
 axs[0,j].legend();axs[1,j].plot(x,[float(q['总NRMSE']) for q in s],'o-',color='#b34e32');axs[1,j].set(ylabel='Total NRMSE',xlabel=param,ylim=(0,0.00032))
 change=100*(float(s[-1]['总NRMSE'])/float(s[0]['总NRMSE'])-1)
 axs[1,j].text(.05,.1,f'Endpoint change: {change:+.2f}%',transform=axs[1,j].transAxes)
 if param=='gamma':axs[0,j].annotate('Clean detection fails\nfor 2 of 3 credentials',xy=(8,5.56),xytext=(4,32),arrowprops={'arrowstyle':'->'},fontsize=9)
 for ax in axs[:,j]:ax.set_xticks(x);ax.grid(alpha=.2)
fig.suptitle('RNA-Seq, 50% record update, fixed decision rule Z > 2.75\nSame input; 3 credentials x 30 attack seeds; no per-parameter threshold tuning',fontsize=11)
for ext in ('png','pdf'):fig.savefig(OUT/f'AK_parameter_tradeoffs.{ext}',dpi=200)
plt.close(fig)
r=rows('Forest非QIM参数联合结果.csv')
fig,axs=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
for ax,name in zip(axs,('Shehab','Sion','SCPW')):
 rr=[q for q in r if q['方法']==name and q['强度百分比']=='50']
 for attack,color in [('delete','#4477aa'),('update','#228833'),('zero','#cc6677')]:
  s=sorted([q for q in rr if q['攻击代码']==attack],key=lambda q:float(q['输入总NRMSE']))
  if s:ax.plot([float(q['输入总NRMSE']) for q in s],[100*float(q['BER均值']) for q in s],'o-',label=attack,color=color)
 ax.set(title=name,xlabel='Total NRMSE',ylabel='Mean BER (%)',ylim=(0,100));ax.grid(alpha=.2);ax.legend(fontsize=8);ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2))
fig.suptitle('Forest: within-method parameter changes, 50% record attacks\nInputs differ across methods; SCPW deletion is unsupported',fontsize=11)
for ext in ('png','pdf'):fig.savefig(OUT/f'Forest_nonQIM_tradeoffs.{ext}',dpi=200)
print('Wrote 2 PNG and 2 PDF plots')
