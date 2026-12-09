"""Paper figures for v19 diagnostics. Display all frozen original-registry configurations."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_temporal_pod_diagnostics_v19'
def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def save(fig,name):
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    fig.savefig(dest/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(dest/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def gen_figure(metrics,name,title):
    rr=rows(OUT/'generation/diagnostic_summary.csv')
    combos=[('MUSE','m2'),('MUSE','m4'),('TableMark','gap1'),('TableMark','gap2'),('TabWak','clone2'),('TimeWak','h8'),('TimeWak','h16')]
    colors={'U':'#1864ab','M':'#d9480f','C':'#2b8a3e'};offset={'U':-.18,'M':0,'C':.18}
    fig,axes=plt.subplots(2,4,figsize=(15,8),constrained_layout=True)
    for i,(metric,label) in enumerate(metrics):
        for site in range(4):
            ax=axes[i,site];sample=next(r for r in rr if r['metric']==metric and int(r['site'])==site)
            if sample['historical_min']:
                ax.axvspan(float(sample['historical_min']),float(sample['historical_max']),color='.75',alpha=.25,label='Real 2012-2020 range')
            if sample['real2025']:ax.axvline(float(sample['real2025']),color='.35',lw=1,ls='--',label='Real 2025')
            for j,(method,setting) in enumerate(combos):
                r=next(r for r in rr if r['method']==method and r['setting']==setting and int(r['site'])==site and r['metric']==metric and r['variant'] in ['standard','original16'])
                for kind in ['U','M','C']:
                    if not r[kind+'_mean']:continue
                    val=float(r[kind+'_mean']);lo=float(r[kind+'_table_q10']);hi=float(r[kind+'_table_q90'])
                    yy=j+offset[kind];ax.hlines(yy,lo,hi,color=colors[kind],lw=1.2)
                    ax.plot(val,yy,'o',ms=3.4,color=colors[kind],label=kind if j==0 else None)
            ax.set_yticks(range(7),[m+' '+s for m,s in combos] if site==0 else ['']*7);ax.set_ylim(6.5,-.55)
            ax.set_xlabel(label);ax.set_title('Site '+str(site));ax.grid(axis='x',alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False)
    fig.suptitle(title+'\nPoints: table means; bars: table 10-90% range. Real-year background is not an acceptance interval.',fontsize=12)
    save(fig,name)
def pod_figure():
    rr=rows(OUT/'pod/paired_comparisons.csv')
    pairs=[('random_20pct_seed11','random_20pct_seed23','pair_01_hidden','Random11 vs Random23'),
           ('random_20pct_seed11','block_nino34','pair_02_hidden','Random11 vs Nino3.4 block'),
           ('random_20pct_seed23','block_nino34','pair_12_hidden','Random23 vs Nino3.4 block')]
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for i,year in enumerate(['weekly_2022','weekly_2019']):
        for j,(aa,bb,support,title) in enumerate(pairs):
            records=[r for r in rr if r['dataset']==year and r['model_A']==aa and r['model_B']==bb and r['support']==support];ax=axes[i,j]
            x=np.array([float(r['output_RMS_C_own_support_B_minus_A']) for r in records])
            y=np.array([float(r['output_RMS_C_B_minus_A']) for r in records]);gate=np.array([r['observed_gate']=='True' for r in records])
            ax.scatter(x[gate],y[gate],s=20,alpha=.65,color='#1864ab',label='Registered detection/input gate met')
            ax.scatter(x[~gate],y[~gate],s=24,alpha=.75,color='#d9480f',marker='x',label='Gate not met')
            lim=max(np.max(abs(x)),np.max(abs(y)))*1.3
            ax.set_xscale('symlog',linthresh=1e-6);ax.set_yscale('symlog',linthresh=1e-6)
            ax.plot([-lim,lim],[-lim,lim],color='.6',lw=.7,ls='--');ax.axvline(0,color='.7',lw=.5);ax.axhline(0,color='.7',lw=.5)
            ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)
            flips=sum(r['output_RMS_C_strict_sign_reversal_vs_own']=='True' for r in records)
            ax.set_title(f"{year[-4:]}: {title}\nShared hidden cells={records[0]['cells']}; direction reversals={flips}/{len(records)}",fontsize=10)
            ax.set_xlabel('B - A output RMS on respective hidden cells (C)')
            ax.set_ylabel('B - A output RMS on shared hidden cells (C)')
            ax.grid(alpha=.15)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('Scoring support changes some POD comparisons\nEach point is one existing product; heterogeneous configurations are not independent superiority trials.',fontsize=12)
    save(fig,'F3_POD_shared_support')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['generation','pod']);args=p.parse_args()
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    if args.stage=='pod':pod_figure()
    else:
        gen_figure([('daily_change_RMS_C','Daily change RMS (C)'),('residual_lag1_corr','Lag-1 residual correlation')],'F1_generation_temporal','Temporal structure in U / M / C')
        gen_figure([('MHW_days','Annual MHW member days'),('complete_event_duration_days','Complete event duration (days)')],'F2_generation_events','Annual membership and complete-event duration')
