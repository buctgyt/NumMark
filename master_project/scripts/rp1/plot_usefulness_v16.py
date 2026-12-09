"""CSV-only publication artifacts; run with existing matplotlib environment."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/rp1_generation_usefulness_v16'


def rows(name):
    with (OUT/name).open() as stream:
        return list(csv.DictReader(stream))


def main():
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    choices=[('MUSE','m4','standard'),('TableMark','gap1','restricted15'),('TabWak','clone2','standard'),('TimeWak','h8','standard')]
    quality=rows('quality_context.csv')
    fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
    for column,site in enumerate(range(4)):
        for row,metric in enumerate(['MHW_days','daily_change_RMS_C']):
            ax=axes[row,column]
            for index,(method,setting,variant) in enumerate(choices):
                for kind,offset,color in [('unmarked',-.12,'#1565a6'),('marked',.12,'#c55024')]:
                    r=next(r for r in quality if (r['method'],r['setting'],r['variant'],int(r['site']),r['metric'],r['kind'])==(method,setting,variant,site,metric,kind))
                    ax.vlines(index+offset,float(r['generated_table_q10']),float(r['generated_table_q90']),color=color,linewidth=3,alpha=.45)
                    ax.plot(index+offset,float(r['generated_mean']),'o',color=color,markersize=5)
                if index==0:
                    ax.axhspan(float(r['historical_min']),float(r['historical_max']),color='#888888',alpha=.14)
                    ax.axhline(float(r['real2025']),color='#222222',linestyle='--',linewidth=1)
            ax.set_xticks(range(4),['MUSE m4','TableMark\ngap1 / 15 IDs','TabWak','TimeWak h8'],rotation=32,ha='right')
            ax.grid(axis='y',alpha=.2)
            ax.set_title(f'Site {site}')
            ax.set_ylabel('MHW member days / year' if row==0 else 'Daily-change RMS (C)')
    fig.suptitle('Generated-data quality context: fixed models and calendar 2025\nHistorical 2012-2020 range is descriptive, not an acceptance band',fontsize=14)
    handles=[Line2D([],[],marker='o',color='#1565a6',label='Unmarked table mean / q10-q90'),Line2D([],[],marker='o',color='#c55024',label='Marked table mean / q10-q90'),Line2D([],[],color='#888888',lw=6,alpha=.3,label='Actual 2012-2020 annual range'),Line2D([],[],color='#222222',ls='--',label='Actual 2025 (one year)')]
    fig.legend(handles=handles,loc='outside lower center',ncol=2,frameon=False)
    for suffix in ['png','pdf']:fig.savefig(dest/f'quality_context.{suffix}')
    plt.close(fig)

    sensitivity=rows('tolerance_sensitivity.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    tasks=['MHW_distribution_days','DHW_states_days','DHW_peak_C_weeks']
    names=['MHW distribution','DHW threshold states','DHW annual peak']
    colors=['#1565a6','#7557a7','#db8126','#16836d']
    for row,site in enumerate([2,3]):
        for column,task in enumerate(tasks):
            ax=axes[row,column]
            for (method,setting,variant),color in zip(choices,colors):
                rr=[r for r in sensitivity if (r['method'],r['setting'],r['variant'],int(r['site']),r['task'])==(method,setting,variant,site,task)]
                rr.sort(key=lambda r:float(r['tolerance']))
                ax.plot([float(r['tolerance']) for r in rr],[int(r['observed_joint_met'])/int(r['n']) for r in rr],marker='o',ms=3,color=color,ls='-' if rr[0]['configuration_FPR1pct_supported']=='True' else '--',label=f'{method} {setting}')
            ax.set_xscale('symlog',linthresh=.05 if column==2 else .5)
            ticks=[0,.05,.1,.25,.5,1,2,4] if column==2 else [0,.5,1,2,5,10,20,50]
            ax.set_xticks(ticks,[str(x) for x in ticks]);ax.tick_params(axis='x',labelsize=8)
            ax.set_ylim(-.02,1.03);ax.grid(alpha=.2)
            ax.set_title(f'Site {site}: {names[column]}')
            ax.set_xlabel('Hypothetical tolerance (C-weeks)' if column==2 else 'Hypothetical tolerance (days)')
            ax.set_ylabel('Observed joint fraction')
    axes[0,0].legend(fontsize=9,frameon=False,loc='lower right')
    fig.suptitle('Same-product detection AND scientific scenario: all validation pairs retained\nDashed: insufficient evidence for configuration FPR < 1%; curves do not certify usability',fontsize=13)
    for suffix in ['png','pdf']:fig.savefig(dest/f'joint_sensitivity.{suffix}')
    plt.close(fig)


if __name__=='__main__':main()
