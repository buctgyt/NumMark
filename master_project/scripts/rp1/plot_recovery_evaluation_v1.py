"""Numeric result figures: empirical points, straight segments, no curve smoothing."""
from pathlib import Path
import sys,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REP=ROOT/'reports/rp1_recovery_evaluation_v1';FIG=REP/'figures';FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def read(name):return list(csv.DictReader((REP/name).open(encoding='utf-8-sig')))
def num(x):return float(x) if x not in ('','None','null') else np.nan
def save(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def main():
 rr=read('robustness_summary.csv');groups=[(512,64),(8192,64),(512,32)]
 for attack in ['delete','update','replace','zero','multifaceted']:
  fig,axes=plt.subplots(1,3,figsize=(16,4.7),sharey=True)
  for ax,(n,L) in zip(axes,groups):
   rows=[r for r in rr if int(r['input_rows'])==n and int(r['message_bits'])==L and r['configuration']=='selected' and r['attack'] in [attack,'none']]
   names=sorted({r['method'] for r in rows if r['attack']==attack});colors=plt.get_cmap('tab20')
   for j,name in enumerate(names):
    data=sorted([r for r in rows if r['method']==name],key=lambda r:int(r['level']));x=np.array([int(r['level']) for r in data]);y=np.array([num(r['BER_mean']) for r in data]);ax.plot(x,y,'o-',lw=1.1,ms=3,color=colors(j),label=name.replace('-adapted',''))
   ax.set_title(f'{n:,} rows / {L} message bits');ax.set_xticks([0,10,30,50,70,90]);ax.set_xlabel('Attacked original records (%)');ax.grid(alpha=.2);ax.set_ylim(-.02,1.03)
   ax.legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(.5,-.19),ncol=2 if len(names)>6 else 1,frameon=False)
  axes[0].set_ylabel('Message BER (erasures included)');fig.suptitle(f'Forest CoverType: {attack}; fixed successful configurations',y=1.02);fig.subplots_adjust(bottom=.34,wspace=.13);save(fig,'robustness_'+attack)
 fail=[r for r in rr if r['configuration']=='selected' and num(r['decoder_failure_fraction'])>0]
 fig,ax=plt.subplots(figsize=(6,3.7))
 for method,attack in sorted({(r['method'],r['attack']) for r in fail}):
  data=sorted([r for r in rr if r['method']==method and r['attack']==attack and r['configuration']=='selected'],key=lambda r:int(r['level']));ax.plot([int(r['level']) for r in data],[num(r['decoder_failure_fraction']) for r in data],'o-',label=method+' / '+attack)
 ax.set(xlabel='Attacked original records (%)',ylabel='Decoder failure fraction',ylim=(-.02,1.03),title='Failures with no returned BER are reported separately');ax.legend();ax.grid(alpha=.2);save(fig,'decoder_failures')
 costs=read('cost_comparison.csv');fig,axes=plt.subplots(1,2,figsize=(11,4.3))
 for ax,metric in zip(axes,['embed_seconds_median','extract_seconds_median']):
  for name in sorted({r['method'] for r in costs if r['scale_rows']}):
   data=sorted([r for r in costs if r['method']==name and r['scale_rows'] and r['status']=='complete'],key=lambda r:int(r['input_rows']))
   ax.plot([int(r['input_rows']) for r in data],[num(r[metric]) for r in data],'o-',label=name.replace('-adapted',''))
  ax.set(xscale='log',yscale='log',xlabel='Real numeric records',ylabel='Seconds (median of timing repeats)',title='Embedding' if metric.startswith('embed') else 'Extraction');ax.grid(alpha=.2,which='both')
 axes[-1].legend(fontsize=7);fig.tight_layout();save(fig,'cost_scale')
 fig,axes=plt.subplots(1,3,figsize=(13,3.7))
 for ax,name in zip(axes,['Sion','Shehab','SCPW']):
  for conf in ['selected','upper']:
   data=sorted([r for r in rr if r['method']==name and r['attack'] in ['update','none'] and r['configuration']==conf],key=lambda r:int(r['level']));ax.plot([int(r['level']) for r in data],[num(r['BER_mean']) for r in data],'o-',label=conf)
  ax.set(xlabel='Updated records (%)',ylabel='BER',title=name,ylim=(-.02,1.03));ax.grid(alpha=.2);ax.legend()
 fig.suptitle('Existing lower parameter vs successful upper configuration; no new parameter search');fig.tight_layout();save(fig,'existing_parameter_robustness')
if __name__=='__main__':main()
