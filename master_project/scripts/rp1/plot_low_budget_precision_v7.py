"""Export the frozen five-repeat confirmation; dots are repeats, not confidence bands."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_low_budget_precision_v7'
rows=json.loads((OUT/'validation_table.json').read_text());ops=['none','q2','q4']
fig,axs=plt.subplots(1,3,figsize=(12,4.2),constrained_layout=True)
offset=np.linspace(-.055,.055,5)
for x,op in enumerate(ops):
    rs=sorted([r for r in rows if r['operation']==op],key=lambda r:r['repeat'])
    axs[0].scatter(x-.09+offset,[r['score'] for r in rs],s=25,c='#2674A6',label='Marked' if x==0 else None)
    axs[0].scatter(x+.09+offset,[r['unmarked_score'] for r in rs],s=25,c='#888888',marker='x',label='Processed control' if x==0 else None)
    axs[0].text(x,1.045,f'{sum(r["detection_pass"] for r in rs)}/5 detected',ha='center',fontsize=9)
    axs[1].scatter(x+offset,[r['ber']*100 for r in rs],c='#D55E00',s=25)
    axs[2].scatter(x+offset,[r['accuracy']*100 for r in rs],c='#009E73',s=25)
    axs[2].text(x,99.85,'0 label changes',ha='center',fontsize=9)
axs[0].axhline(rows[0]['threshold'],ls='--',lw=1,c='black',label='Frozen threshold')
axs[0].set_ylim(.3,1.12);axs[0].set_ylabel('Message-match score');axs[0].legend(fontsize=8,loc='lower left')
axs[1].set_ylim(-4,65);axs[1].set_ylabel('Message bit error rate (%)')
axs[2].set_ylim(99.6,100.3);axs[2].set_ylabel('Fixed-classifier accuracy (%)')
for ax in axs:
    ax.set_xticks([0,1,2],['No extra processing','2q rounding','4q rounding']);ax.set_xlim(-.45,2.45)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Hydraulic / QIM, cap 2: fresh-key joint confirmation\n5 new embeddings; same 169 validation windows, classifier and frozen threshold',fontsize=12)
for ext in ['png','pdf']:fig.savefig(OUT/f'joint_validation.{ext}',dpi=180)
