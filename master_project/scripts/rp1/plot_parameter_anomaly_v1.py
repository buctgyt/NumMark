"""Export matplotlib figures; run in an existing environment with matplotlib."""
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_parameter_anomaly_v1'
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/rp1_parameter_anomaly_v1/mplconfig'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save(fig,name):
    for ext in ('png','pdf','svg'):fig.savefig(OUT/(name+'.'+ext),dpi=180)
    plt.close(fig)


def interval(ax,rs,field,scale=1,color='#2674a6',label=None):
    x=[r['value'] for r in rs];v=[r['ranges'][field] for r in rs]
    ax.plot(x,[scale*r['median'] for r in v],'o-',color=color,label=label)
    ax.fill_between(x,[scale*r['min'] for r in v],[scale*r['max'] for r in v],color=color,alpha=.2)


def parameters():
    rows=json.loads((OUT/'parameter_main_table.json').read_text())
    fig,axes=plt.subplots(4,4,figsize=(14,12),constrained_layout=True)
    names=['QIM','AK','ATBaM-adapted','DCT2010-relational-adapted']
    labels=['Budget cap + strength (ticks)','Embedding interval gamma','Embedding interval gamma','Average group size']
    for i,name in enumerate(names):
        rs=sorted([r for r in rows if r['method']==name],key=lambda r:r['value']);x=[r['value'] for r in rs]
        interval(axes[i,0],rs,'modified_cell_fraction',100);interval(axes[i,1],rs,'nrmse')
        axes[i,2].plot(x,[r['detection_pass']/3 for r in rs],'o-',label='Detection checks')
        if name!='AK':axes[i,2].plot(x,[r['full_message_pass']/3 for r in rs],'s--',label='Full message')
        axes[i,2].set_ylim(-.05,1.08)
        interval(axes[i,3],rs,'classifier_accuracy_delta_pp',color='#c05621')
        axes[i,0].set_ylabel(name.replace('-adapted','')+'\nModified cells (%)')
        axes[i,1].set_ylabel('Watermark nRMSE');axes[i,2].set_ylabel('Passing saved artifacts / 3')
        axes[i,3].set_ylabel('Classifier accuracy change (pp)')
        for ax in axes[i]:ax.set_xticks(x);ax.set_xlabel(labels[i]);ax.grid(alpha=.2)
    axes[0,2].legend(fontsize=8)
    fig.suptitle('Within-method parameter trade-offs on Hydraulic\nFixed inputs and paired credentials; bands = min/max of 3 artifacts (not confidence intervals)',fontsize=12)
    save(fig,'parameter_curves')


def anomaly():
    rows=json.loads((OUT/'anomaly_main_table.json').read_text())
    base=json.loads((ROOT/'results/rp1_parameter_anomaly_v1/anomaly_model/record.json').read_text())
    folder=ROOT/'results/rp1_parameter_anomaly_v1/anomaly/Ontology-guided/current'
    arr=[dict(np.load(folder/f'r{i}'/'scores.npz')) for i in range(3)]
    fig,axes=plt.subplots(1,3,figsize=(16,6),constrained_layout=True)
    normal=~arr[0]['truth'];orig=arr[0]['represented'][normal]
    axes[0].scatter(orig,orig,color='#666666',s=14,label='Unmarked')
    for i,a in enumerate(arr):axes[0].scatter(orig,a['watermarked'][normal],s=17,alpha=.7,label=f'Credential {i}')
    axes[0].axhline(base['threshold'],color='red',linestyle='--',label='Frozen threshold')
    axes[0].set_xlabel('Unmarked normal-cycle score');axes[0].set_ylabel('Watermarked normal-cycle score')
    axes[0].set_title('Ontology-guided: added false alarms');axes[0].legend(fontsize=8)
    for i,a in enumerate(arr):
        axes[1].plot(np.sort(a['watermarked'][normal]),np.arange(1,normal.sum()+1)/normal.sum(),label=f'Credential {i}')
    axes[1].plot(np.sort(orig),np.arange(1,len(orig)+1)/len(orig),'k--',label='Unmarked')
    axes[1].axvline(base['threshold'],color='red',linestyle=':');axes[1].set_xlabel('Anomaly score');axes[1].set_ylabel('Normal-cycle ECDF')
    axes[1].set_title('Same AUROC/AP, different threshold outcomes');axes[1].legend(fontsize=8)
    rs=sorted(rows,key=lambda r:r['score_delta_rmse']['median']);ys=np.arange(len(rs));v=[r['score_delta_rmse'] for r in rs]
    axes[2].errorbar([r['median'] for r in v],ys,xerr=[[r['median']-r['min'] for r in v],[r['max']-r['median'] for r in v]],fmt='o',markersize=3)
    axes[2].set_yticks(ys,[r['method'].replace('-adapted','')+(' *' if not r['modified_normal_fpr_evaluable'] else '') for r in rs],fontsize=6.5)
    axes[2].set_xscale('log');axes[2].set_xlabel('Score-change RMSE (min/median/max)')
    axes[2].set_title('31 methods; * only anomalies modified')
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('Normal-only cooler anomaly detection: saved-artifact evaluation\nModel and threshold frozen from clean training/development; validation n=169 (54 normal / 115 anomaly)',fontsize=12)
    save(fig,'anomaly_scores')


def robustness():
    rows=json.loads((OUT/'robustness_main_table.json').read_text())
    fig,axes=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    colors=['#2674a6','#d55e00','#009e73']
    for i,name in enumerate(('QIM','ATBaM-adapted')):
        values=sorted({r['value'] for r in rows if r['method']==name})
        for j,attack in enumerate(('delete','update','replace','zero')):
            for color,value in zip(colors,values):
                rs=sorted([r for r in rows if r['method']==name and r['value']==value and r['attack']==attack],key=lambda r:r['level'])
                axes[i,j].plot([r['level'] for r in rs],[r['detection_pass']/3 for r in rs],'o-',color=color,label=f'param={value}, detection')
                axes[i,j].plot([r['level'] for r in rs],[r['full_message_pass']/3 for r in rs],'s--',color=color,label=f'param={value}, full message')
            axes[i,j].set_title(name.replace('-adapted','')+' / '+attack);axes[i,j].set_xticks([30,70]);axes[i,j].set_ylim(-.08,1.08)
            axes[i,j].set_xlabel('Attacked units (%)');axes[i,j].grid(alpha=.2)
            if j==0:axes[i,j].set_ylabel('Passing artifacts / 3')
        axes[i,0].legend(fontsize=7)
    fig.suptitle('Parameter and robustness comparison: Hydraulic only\nMatched original controls and frozen thresholds; update/zero severely damage the unmarked classifier baseline',fontsize=12)
    save(fig,'robustness_curves')


if __name__=='__main__':parameters();anomaly();robustness()
