"""Two direct views of the replayed Shehab mechanism; no smoothing."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
P=ROOT/'reports/rp1_shehab_mechanism_v1'
a=pd.read_csv(P/'attack_summary.csv');b=pd.read_csv(P/'partition_summary.csv')
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
attacks=['none','delete','update','zero'];x=np.arange(4)
for off,(config,color,label) in zip([-.18,.18],[('selected','#2878b5','Parameter 0.25'),('upper','#d95f02','Parameter 0.50')]):
    vals=[a[(a.configuration==config)&(a.attack==k)].iloc[0].BER for k in attacks]
    bars=axes[0].bar(x+off,vals,width=.34,color=color,label=label);axes[0].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
    dif=[]
    for k in attacks:
        g=b[(b.configuration==config)&(b.attack==k)].set_index('intended_bit')
        dif.append(g.loc[1,'tail_mean']-g.loc[0,'tail_mean'])
    bars=axes[1].bar(x+off,dif,width=.34,color=color,label=label);axes[1].bar_label(bars,fmt='%.3f',fontsize=8,padding=3)
for ax in axes:
    ax.set_xticks(x,['No attack','Delete 50%','Update 50%','Zero 50%'])
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('BER (unrecovered bits count as errors)');axes[0].set_ylim(0,1);axes[0].legend(frameon=False)
axes[0].set_title('(a) Message recovery')
axes[1].axhline(0,color='black',linewidth=.8);axes[1].set_ylabel('Mean separation: q(bit 1) - q(bit 0)')
axes[1].set_ylim(-.09,.36);axes[1].set_title('(b) Native partition statistic')
fig.savefig(P/'shehab_parameter_reversal.png',dpi=220);fig.savefig(P/'shehab_parameter_reversal.pdf')
plt.close(fig)
