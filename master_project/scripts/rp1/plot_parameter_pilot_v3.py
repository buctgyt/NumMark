#!/usr/bin/env python3
"""Plot saved pilot CSV only; does not import or execute watermark methods."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_pilot_matplotlib')
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_strength_study_v3'
rows=list(csv.DictReader((OUT/'pilot_results_combined.csv').open()))
fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
for i,m in enumerate(dict.fromkeys(r['method'] for r in rows)):
    rs=sorted([r for r in rows if r['method']==m and r['rms_C']],key=lambda r:float(r['rms_C']))
    x=np.array([float(r['rms_C']) for r in rs]);col=plt.cm.tab10(i)
    ok=np.array([r['exact_claim']=='True' for r in rs])
    label=m+(' [676-week detector]' if m=='SRP-WM' else '')
    for ax,metric in zip(axes,['payload_BER','task_delta','output_difference_rms_C']):
        valid=np.array([bool(r[metric]) for r in rs]);y=np.array([float(r[metric]) if r[metric] else np.nan for r in rs])
        ax.plot(x[valid],y[valid],color=col,alpha=.6,lw=1,label=label)
        ax.scatter(x[valid&ok],y[valid&ok],color=col,s=28)
        ax.scatter(x[valid&~ok],y[valid&~ok],color=col,s=35,marker='x')
for ax in axes:
    ax.set_xscale('log');ax.set_xlabel('Actual SST modification RMS (°C)');ax.grid(alpha=.2)
axes[0].set_title('Message recovery (AK has no message)');axes[0].set_ylabel('Payload bit error rate');axes[0].set_ylim(-.025,.75)
axes[1].set_title('LSTM-SDEIM task error change');axes[1].set_ylabel('Paired mean relative-error difference');axes[1].set_yscale('symlog',linthresh=1e-6);axes[1].axhline(0,color='black',lw=.6)
axes[2].set_title('LSTM-SDEIM output change');axes[2].set_ylabel('Reconstruction difference RMS (°C)');axes[2].set_yscale('symlog',linthresh=1e-6);axes[2].set_ylim(bottom=0)
handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
fig.suptitle('Exploratory RP1 pilot · 52 common evaluation weeks · 10 fixed-model seeds\nDots: native detection + exact claim; crosses: claim not recovered. Detection support differs for SRP-WM.',fontsize=12)
fig.savefig(OUT/'pilot_tradeoffs.png',dpi=180);fig.savefig(OUT/'pilot_tradeoffs.svg')
print(OUT/'pilot_tradeoffs.png')
