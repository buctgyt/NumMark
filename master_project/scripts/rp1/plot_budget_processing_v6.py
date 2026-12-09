"""Standalone publication-exportable figures from audited aggregate CSV/JSON."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_budget_processing_v6'
def read(n):return json.loads((OUT/n).read_text())
def main():
    bs=read('budget_main_table.json');ps=read('processing_main_table.json')
    names={'D01':'Credit Default','D04':'OISST','D15':'Hydraulic','D18':'ERA5'}
    labels={'D01':'Accuracy change (pp)','D04':'Changed MHW membership (pp)','D15':'Accuracy change (pp)','D18':'RMSE change (%)'}
    colors={'QIM':'#2674A6','WATERMILL':'#D55E00','HGW':'#009E73'}
    fig,axes=plt.subplots(4,3,figsize=(13,13),constrained_layout=True)
    for i,d in enumerate(names):
        for m in colors:
            rs=sorted([r for r in bs if r['dataset']==d and r['method']==m],key=lambda r:r['budget_cap']);x=[r['budget_cap'] for r in rs]
            axes[i,0].plot(x,[r['detection_pass']/3 for r in rs],'o-',label=m,color=colors[m])
            for j,k in [(1,'nrmse'),(2,'primary_change')]:
                med=[r[k+'_median'] for r in rs];low=[r[k+'_min'] for r in rs];high=[r[k+'_max'] for r in rs]
                axes[i,j].plot(x,med,'o-',color=colors[m]);axes[i,j].fill_between(x,low,high,color=colors[m],alpha=.18)
        axes[i,0].set_ylabel(names[d]+'\nDetection pass / 3');axes[i,0].set_ylim(-.08,1.08)
        axes[i,1].set_ylabel('Watermark nRMSE');axes[i,2].set_ylabel(labels[d])
        for ax in axes[i]:
            ax.set_xticks([2,5,10]);ax.set_xlabel('Registered tick cap');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Budget trade-offs: fixed representation and models\nShading = min/max of 3 paired repeats; HGW / WATERMILL caps yield identical artifacts',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(OUT/('budget_curves.'+ext),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,10),constrained_layout=True)
    ypos=list(range(len(ps)));labels2=[r['dataset']+' '+r['method']+' '+r['operation'] for r in ps]
    for i,r in enumerate(ps):
        if r['detector_evaluable']:
            axes[0].barh(i,r['detection_pass']/r['detector_evaluable'],color='#2674A6')
            axes[0].text(.01,i,f'{r["detection_pass"]}/{r["detector_evaluable"]}',va='center',fontsize=8)
        else:axes[0].text(.01,i,'unsupported receiver',va='center',color='#a34128',fontsize=8)
        for k,offset,color,label in [('processing_primary_change',-.14,'#888888','Processing only'),('added_primary_change',.14,'#D55E00','Added watermark')]:
            med=r[k+'_median'];lo=r[k+'_min'];hi=r[k+'_max']
            axes[1].errorbar(med,i+offset,xerr=[[med-lo],[hi-med]],fmt='o',color=color,label=label if i==0 else None,capsize=2,markersize=4)
    axes[0].set_yticks(ypos,labels2);axes[1].set_yticks(ypos,labels2)
    for ax in axes:ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    axes[0].set_xlim(0,1.1);axes[0].set_xlabel('Detection pass fraction at original frozen threshold')
    axes[1].axvline(0,color='black',linewidth=.5);axes[1].set_xlabel('Task change (pp); OISST: changed MHW membership\nD01/D15: signed accuracy change');axes[1].legend()
    fig.suptitle('Saved-data processing: original thresholds, matched controls\nDots and error bars = median and min/max of 3 embedding repeats',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(OUT/('processing_comparison.'+ext),dpi=180)
if __name__=='__main__':main()
