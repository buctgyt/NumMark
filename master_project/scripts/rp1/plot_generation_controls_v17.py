"""Static, exportable figures using existing summary CSV only."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_generation_controls_v17'
data=list(csv.DictReader((OUT/'control_summary.csv').open()))
settings={'MUSE':'m4','TableMark':'gap1','TabWak':'clone2','TimeWak':'h8'}
selected=[]
for m,setting in settings.items():
    for site in ['2','3']:
        selected.append(next(r for r in data if r['method']==m and r['setting']==setting and r['site']==site and r['variant']!='restricted15' and r['task']=='MHW_distribution_days'))
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,7),gridspec_kw={'width_ratios':[1.4,1]},sharey=True)
y=np.arange(len(selected));colors=['#777777','#0072B2','#D55E00']
for j,(rel,label) in enumerate(zip(['UM_shared','UU_independent','MU_independent'],['Original paired U-M','Independent U-C','Independent M-C'])):
    ax.scatter([float(r[rel+'_mean']) for r in selected],y+(j-1)*.17,label=label,c=colors[j],s=32)
means=np.array([float(r['excess_mean']) for r in selected]);lo=np.array([float(r['excess_CI95_low']) for r in selected]);hi=np.array([float(r['excess_CI95_high']) for r in selected])
bx.errorbar(means,y,xerr=np.array([means-lo,hi-means]),fmt='o',color='#333333',capsize=3,ms=4)
bx.axvline(0,c='#999999',lw=1,ls='--')
ax.set_yticks(y,[f"{r['method']} {r['setting']}, site {r['site']} (n={r['n_tables']})" for r in selected])
ax.invert_yaxis()
ax.set_xlabel('Mean MHW distribution distance (days)')
bx.set_xlabel('Mean paired excess (days)')
ax.set_title('Original and independent-reference distances',fontsize=11)
bx.set_title('D(M,C) - D(U,C), pointwise 95% interval',fontsize=11)
ax.legend(loc='lower right',fontsize=8)
for a in [ax,bx]:
    a.grid(axis='x',alpha=.2);a.set_axisbelow(True);a.spines[['top','right']].set_visible(False)
fig.suptitle('Frozen generators and 2025 scoring: tropical sites 2 and 3',fontsize=13,y=.98)
fig.text(.02,.035,'MHW distance = max(annual-day W1, daily occurrence-probability L1). TableMark: original 16 identities.\nNative rows: 512 for MUSE/TableMark/TabWak; 128 for TimeWak. Different functions and sample sizes: no overall ranking.\nIntervals are paired-triplet bootstrap summaries, not simultaneous guarantees or equivalence tests.',fontsize=8)
fig.tight_layout(rect=(0,.12,1,.96))
folder=OUT/'figures';folder.mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(folder/f'mhw_controls.{ext}',dpi=180)
plt.close(fig)
print('FIGURE written')
