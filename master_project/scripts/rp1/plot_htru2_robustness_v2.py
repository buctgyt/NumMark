"""Standalone publication/export figures from saved results only."""
import json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_htru2_robustness_20261115_v2'
data=json.loads((OUT/'main_results.json').read_text());dest=OUT/'figures';dest.mkdir(exist_ok=True)
for attack,label in [('delete_random','Deleted records (%)'),('noise','Noise SD / reference SD'),('quantization','Rounding step / reference SD')]:
 for zero,kind in [(False,'modified'),(True,'zero')]:
  methods=list(dict.fromkeys(r['method'] for r in data if r['zero']==zero));cols=4 if not zero else 3;rows=math.ceil(len(methods)/cols)
  fig,axes=plt.subplots(rows,cols,figsize=(13,2.7*rows),squeeze=False,sharey=True)
  for ax,m in zip(axes.flat,methods):
   a=sorted([r for r in data if r['method']==m and r['attack'] in (attack,'baseline')],key=lambda r:r['level'])
   xx=[r['level']*(100 if attack=='delete_random' else 1) for r in a];yy=[r['recovery']['ber'] for r in a]
   ax.plot(xx,yy,'o-',color='#15568a',linewidth=1.4,markersize=4);ax.set_ylim(-.03,1.03);ax.set_yticks([0,.25,.5,.75,1]);ax.grid(alpha=.25)
   ax.set_title(m.replace('-k1-v7','').replace('-lattice64-v1','').replace('-lattice64','')+f' ({a[0]["information_bits"]} bits)',fontsize=9)
   if attack=='delete_random':ax.set_xticks([0,10,30,50,70,90])
   else:ax.set_xscale('symlog',linthresh=.001);ax.set_xticks([0,.001,.01,.1]);ax.set_xticklabels(['0','.001','.01','.1'])
   ax.set_xlabel(label,fontsize=8);ax.set_ylabel('BER',fontsize=9);ax.tick_params(labelsize=8)
  for ax in list(axes.flat)[len(methods):]:ax.set_visible(False)
  fig.tight_layout();fig.savefig(dest/f'{attack}_{kind}.png',dpi=180);fig.savefig(dest/f'{attack}_{kind}.pdf');plt.close(fig)
