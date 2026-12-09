"""Standalone scientific plots; no experimental dependencies or mutation."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/rp1_covertype_robustness_v1'

def main():
    with (REPORT/'robustness_main_table.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    names=list(dict.fromkeys(r['method'] for r in rows)); attacks=['delete','update','replace','zero','multifaceted']
    colors=['#0072B2','#E69F00','#009E73','#D55E00','#CC79A7']
    for metric,stem,title in [('detection_checks_pass','robustness_curves','Detection checks passed / 3 saved credentials'),
                              ('message_ber_mean','message_ber_curves','Mean information-bit error rate')]:
        fig,axes=plt.subplots(9,3,figsize=(15,27),sharex=True,sharey=True)
        for ax,name in zip(axes.ravel(),names):
            rr=[r for r in rows if r['method']==name]; b=next(r for r in rr if r['attack']=='none')
            def value(r):
                if int(r['evaluated_repeats'])!=3 or r[metric]=='':return np.nan
                return float(r[metric])/(3 if metric=='detection_checks_pass' else 1)
            for a,color in zip(attacks,colors):
                ar=sorted([r for r in rr if r['attack']==a],key=lambda r:int(r['level']))
                ax.plot([0]+[int(r['level']) for r in ar],[value(b)]+[value(r) for r in ar],
                        '-o',color=color,label=a,markersize=3,linewidth=1.2,alpha=.9)
            ax.set_title(name+f" (n={b['support_rows']})",fontsize=9)
            ax.set_ylim(-.04,1.04);ax.set_xticks([0,10,30,50,70,90]);ax.grid(alpha=.2)
            if metric=='message_ber_mean' and b[metric]=='':ax.text(.5,.5,'No recoverable bit message',transform=ax.transAxes,ha='center',fontsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,ncol=5,loc='upper center',bbox_to_anchor=(.5,.981))
        fig.suptitle('Forest CoverType — '+title,fontsize=15,y=.995)
        fig.supxlabel('Attack intensity label (%) — gaps: receiver unsupported or metric not applicable',fontsize=11)
        fig.supylabel(title,fontsize=11)
        fig.tight_layout(rect=(.02,.02,1,.97),h_pad=1.5)
        fig.savefig(REPORT/(stem+'.png'),dpi=160);fig.savefig(REPORT/(stem+'.pdf'));plt.close(fig)
    print('PLOTS_COMPLETE')

if __name__=='__main__':main()
