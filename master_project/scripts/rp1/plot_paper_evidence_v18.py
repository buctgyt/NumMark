"""Export paper figures from audited tables and complete-context case CSV."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_paper_evidence_v18';FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
def rows(p):return list(csv.DictReader(p.open()))
def save(fig,name):
    for ext in ['png','pdf']:fig.savefig(FIG/f'{name}.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)
r=rows(OUT/'tables/T2b_repeats.csv');methods=['AK','NSHGW','SDHSW','HGW']
fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax,metric,title in zip(axes,['MHW','DHW48'],['MHW membership preserved','Both DHW states preserved']):
    for year,color,marker,offset in [('2024','#0077BB','o',-.10),('2025','#EE7733','s',.10)]:
        rr=[next(x for x in r if x['display_method']==m and x['dataset'].endswith(year)) for m in methods]
        mean=np.array([int(x[metric+'_joint'])/int(x['n']) for x in rr]);lo=np.array([float(x[metric+'_success_CP95_lower']) for x in rr]);hi=np.array([float(x[metric+'_success_CP95_upper']) for x in rr])
        ax.errorbar(mean,np.arange(4)+offset,xerr=np.array([mean-lo,hi-mean]),fmt=marker,color=color,label=year,capsize=3)
        for i,x in enumerate(rr):ax.annotate(x[metric+'_joint']+'/'+x['n'],(mean[i],i+offset),xytext=(4,-13 if offset>0 else 6),textcoords='offset points',fontsize=8)
    ax.set_title(title,fontsize=11);ax.set_xlim(-.05,1.08);ax.set_xlabel('Joint satisfaction fraction');ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].set_yticks(range(4),['AK: presence, B1','NSHGW: 64 bits, B1','SDHSW: 64 bits, B1','HGW: 64 bits, B2']);axes[0].set_ylim(3.65,-.45);axes[1].legend(loc='lower right',fontsize=9)
fig.suptitle('Fixed-input repetitions: successes and counterexamples',fontsize=13)
fig.text(.02,.015,'n=30 new key/message repetitions per configuration/year; v13 n=3 trials excluded.\nIntervals: existing pointwise 95% Clopper-Pearson. Different functions, side information and budgets; no overall ranking.',fontsize=8)
fig.tight_layout(rect=(0,.10,1,.95));save(fig,'F1_conditional_repeats')
r=rows(OUT/'cases/full_context_timelines.csv')
fig,axes=plt.subplots(2,2,figsize=(12,7.2))
colors={'original':'#0077BB','marked':'#EE7733','restore_MHW':'#009988','restore_DHW':'#009988'}
styles={'original':'-','marked':'--','restore_MHW':':','restore_DHW':':'}
m=[x for x in r if x['cell']=='598' and '2023-12-20'<=x['date']<='2024-01-20'];d=[x for x in r if x['cell']=='650' and '2023-11-14'<=x['date']<='2024-03-06']
md=np.array([x['date'] for x in m],dtype='datetime64[D]');dd=np.array([x['date'] for x in d],dtype='datetime64[D]')
for label,display in [('original','Original'),('marked','Marked'),('restore_MHW','Threshold-restored')]:
    axes[0,0].plot(md,[float(x[label+'_SST_C'])-float(x['MHW_threshold_C']) for x in m],styles[label],c=colors[label],lw=1.4,label=display)
    axes[1,0].step(md,[float(x[label+'_member']) for x in m],where='mid',ls=styles[label],c=colors[label],lw=1.6,label=display)
axes[0,0].axhline(0,c='#777777',lw=.8);axes[0,0].set_title('A  MHW threshold: cell 598',loc='left',fontsize=11);axes[0,0].set_ylabel('SST - fixed threshold (°C)')
axes[1,0].set_title('B  Full-context event membership',loc='left',fontsize=11);axes[1,0].set_ylabel('MHW membership');axes[1,0].set_ylim(-.1,1.2);axes[1,0].set_yticks([0,1])
for ax in axes[:,0]:ax.axvline(np.datetime64('2024-01-02'),color='#777777',lw=.8,ls='--')
axes[0,0].text(.02,.96,'Jan 2: 29.580 → 29.590°C\nThreshold: 29.580806°C',transform=axes[0,0].transAxes,va='top',fontsize=8)
for label,display in [('marked','Marked - Original'),('restore_DHW','Window-restored - Original')]:
    axes[0,1].plot(dd,[float(x[label+'_heat'])-float(x['original_heat']) for x in d],styles[label],color=colors[label],lw=1.5,label=display)
axes[0,1].set_title('C  DHW effective-heat entry: cell 650',loc='left',fontsize=11);axes[0,1].set_ylabel('Effective-heat change (°C)')
axes[0,1].annotate('Jan 8: ΔSST ≈ 0.01°C\nΔeffective heat ≈ 1.010°C',(np.datetime64('2024-01-08'),1.0099883),xytext=(-65,12),textcoords='offset points',fontsize=8,arrowprops={'arrowstyle':'->','lw':.8})
for label,display in [('original','Original'),('marked','Marked'),('restore_DHW','Window-restored')]:
    axes[1,1].plot(dd,[float(x[label+'_dhw']) for x in d],styles[label],color=colors[label],lw=1.5,label=display)
for threshold,date in [(4,'2024-02-05'),(8,'2024-02-25')]:
    axes[1,1].axhline(threshold,c='#999999',lw=.8,ls='--')
    x=next(x for x in d if x['date']==date);val=float(x['marked_dhw'])
    axes[1,1].plot(np.datetime64(date),val,'o',c='#EE7733',ms=4)
    axes[1,1].annotate(date[5:]+f': crosses {threshold}',(np.datetime64(date),val),xytext=(-80,8),textcoords='offset points',fontsize=8)
axes[1,1].set_title('D  84-day accumulation and state changes',loc='left',fontsize=11);axes[1,1].set_ylabel('DHW (°C-weeks)')
for ax in axes[:,1]:ax.axvspan(np.datetime64('2023-11-14'),np.datetime64('2024-02-05'),alpha=.06,color='#0077BB')
for ax in axes.ravel():
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=6));ax.legend(fontsize=7,loc='lower right')
axes[0,1].set_ylim(-.06,1.35)
fig.suptitle('Existing HGW 2024 r000: thresholds, time dependence, and restoration controls',fontsize=12)
fig.text(.01,.01,'All event/heat calculations use the full 2023–2025 context; plots are crops. Shading: complete 84-day input window for Feb 5.\nThe Jan 8 point illustrates the entry nonlinearity; the later DHW differences aggregate multiple modified days, not this point alone.\nRestoration controls are mechanism interventions, not additional watermark baselines or evidence of ecological damage.',fontsize=8)
fig.tight_layout(rect=(0,.10,1,.95));save(fig,'F2_complete_window_cases')
print('PAPER FIGURES saved')
