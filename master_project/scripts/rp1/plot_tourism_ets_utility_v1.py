"""Two-panel comparison in figures4papers house style; saved results only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_tourism_ets_utility_20261119_v1'
font=R/'artifacts/ppt_background/assets/NotoSansSC-Regular.ttf'
font_manager.fontManager.addfont(str(font));name=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'font.family':[name,'DejaVu Sans'],'font.size':14,'axes.linewidth':1.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':False})
rows=json.loads((O/'用途结果.json').read_text());names=sorted({r['方法'] for r in rows});lookup={(r['方法'],r['阶段']):r for r in rows}
fig,axes=plt.subplots(1,2,figsize=(16,9),sharey=True,layout='constrained');y=np.arange(len(names))
for stage,offset,color,marker,label in [('S1',-.13,'#0F4D92','o','模型输入用途'),('S2',.13,'#B64342','D','训练用途')]:
 for ax,key in zip(axes,['RMSE相对增加（%）','预测输出RMSE']):
  values=[lookup[n,stage][key] for n in names]
  ax.scatter(values,y+offset,color=color,marker=marker,s=62,label=label,edgecolors='white',linewidths=.5,zorder=3)
for ax,title,xlabel in zip(axes,['(a) 预测性能变化','(b) 预测输出变化'],['平均RMSE相对增加（%）','逐序列预测输出RMSE的均值（原始单位）']):
 ax.set_title(title,pad=18);ax.set_xlabel(xlabel,labelpad=12);ax.set_yticks(y,names);ax.grid(axis='y',alpha=.18);ax.axvline(0,color='#272727',linewidth=1);ax.margins(x=.15);ax.legend(frameon=False,loc='best',fontsize=12)
axes[0].invert_yaxis()
fig.suptitle('Tourism＋ETS：同一份水印数据的两种用途（α=0.01）',fontsize=20)
for ext in ['png','pdf','svg']:fig.savefig(O/f'Tourism_ETS两种用途对照.{ext}',dpi=300,facecolor='white')
plt.close(fig)
