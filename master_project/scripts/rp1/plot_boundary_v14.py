"""Scientific figures based only on recorded v14 conditional-repeat results."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'results/rp1_boundary_validation_v14'

if __name__=='__main__':
    with (OUT/'repeat_summary.csv').open() as stream:rows=list(csv.DictReader(stream))
    names=['AK','NSHGW','SDHSW','HGW'];points=['ak_0','nshgw_0','sdhsw_0','hgw_0']
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,field,title in zip(axes,['MHW','DHW48'],['MHW membership preserved','DHW 4/8 states preserved']):
        for k,year in enumerate([2024,2025]):
            rs=[next(r for r in rows if r['dataset']==f'daily_{year}' and r['point']==p) for p in points];v=np.array([int(r[field+'_joint'])/30 for r in rs]);lo=np.array([float(r[field+'_success_CP95_lower']) for r in rs]);hi=np.array([float(r[field+'_success_CP95_upper']) for r in rs]);x=np.arange(4)+(k-.5)*.28
            ax.errorbar(x,v,yerr=[v-lo,hi-v],fmt='o',capsize=4,label=str(year))
        ax.set_xticks(range(4),names);ax.set_ylim(-.06,1.06);ax.set_title(title);ax.grid(axis='y',alpha=.25);ax.legend()
    axes[0].set_ylabel('Joint success fraction')
    fig.suptitle('Exact-result research scenario; n = 30 per fixed year/configuration')
    fig.text(.5,.005,'95% pointwise Clopper-Pearson intervals; not a universal usability threshold. AK: presence only; others: 64-bit message.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.045,1,.95]);folder=OUT/'figures';folder.mkdir(exist_ok=True);fig.savefig(folder/'conditional_repeat_success.png',dpi=180);fig.savefig(folder/'conditional_repeat_success.pdf');plt.close(fig)
