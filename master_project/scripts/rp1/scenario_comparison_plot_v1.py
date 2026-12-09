"""Plot saved scenario diagnostics; no experiments."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_scenario_comparison_v1'
d=json.loads((ROOT/'results/rp1_scenario_comparison_v1/receiver_diagnostics.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(16,5.8),layout='constrained')
rr=d['record_operations'];groups=[(m,v,s) for m,v in [('QIM',2),('ATBaM-adapted',1),('ATBaM-adapted',4)] for s in ['validation_A','validation_B']]
x=np.arange(len(groups));w=.25
for j,(case,label) in enumerate([('baseline','Unchanged'),('shuffle_rows_keep_ids','Rows shuffled, IDs retained'),('rewrite_ids_keep_rows','IDs rewritten, rows retained')]):
    vals=[]
    for m,v,s in groups:
        r=next(r for r in rr if (r['method'],r['parameter'],r['input'])==(m,v,s) and (case=='baseline' or r['operation']==case))
        vals.append(100*r['baseline_ber' if case=='baseline' else 'ber'])
    axes[0].bar(x+(j-1)*w,vals,w,label=label)
axes[0].set_xticks(x,[f'{m.replace("-adapted","")} / {v}\nInput {s[-1]}' for m,v,s in groups],fontsize=9)
axes[0].set_title('Same numerical records, different receiver conditions')
rr=d['oracle'];groups=[(v,s) for v in [2,10] for s in ['validation_A','validation_B']];x=np.arange(4);w=.19
for j,(bm,dm,label) in enumerate([('received','received','Both maps rebuilt'),('original','received','Original group map only'),('received','original','Original dither map only'),('original','original','Both original maps (diagnostic)')]):
    vals=[100*next(r['ber'] for r in rr if (r['parameter'],r['input'],r['group_map'],r['dither_map'])==(v,s,bm,dm)) for v,s in groups]
    axes[1].bar(x+(j-1.5)*w,vals,w,label=label)
axes[1].set_xticks(x,[f'QIM / {v}\nInput {s[-1]}' for v,s in groups],fontsize=9)
axes[1].set_title('Same 50%-deleted values, different coordinate maps')
for ax in axes:
    ax.set_ylim(0,100);ax.set_ylabel('Message BER (%)');ax.legend(loc='upper left',fontsize=8)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Forest CoverType: saved candidates, no re-embedding\nRight: one existing deletion seed per input; original coordinates are extra diagnostic information',fontsize=11)
fig.savefig(OUT/'receiver_conditions.png',dpi=180);fig.savefig(OUT/'receiver_conditions.pdf');plt.close(fig)
