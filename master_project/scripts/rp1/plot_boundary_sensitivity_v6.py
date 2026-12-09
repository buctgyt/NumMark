#!/usr/bin/env python3
"""Render saved v6 CSV/NPZ only. No embedding, scoring or neural inference."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_v6_matplotlib')
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
DAILY=ROOT/'results/rp1_message_boundary_v6'
RECON=ROOT/'results/rp1_reconstruction_sensitivity_v6'
COLORS=['#2364aa','#e67e22','#26966a']
POINTS=['p016','p031','gahsw_b64']
LABELS=['AK (presence, 0 bits)','HGW (64 bits)','GAHSW (64 bits)']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})


def read(path):return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(fig,folder,name):
    for ext in ['png','svg']:fig.savefig(folder/f'{name}.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def daily():
    out=DAILY/'figures';out.mkdir(exist_ok=True)
    purposes=rows(DAILY/'report/purpose_summary.csv')
    req=['MHW_MEMBERS','MHW_STRUCTURE','MHW_TIMING','MHW_CATEGORY','DHW_LEVELS','DHW_GE4','DHW_GE8','DHW_JOINT']
    names=['MHW membership','MHW event structure','MHW structure + timing','MHW structure + category',
           'DHW daily / 7-day levels','DHW >= 4 decisions','DHW >= 8 decisions','Both DHW thresholds']
    vals=np.array([[int(next(r['joint_met'] for r in purposes if r['point']==p and r['purpose']==q)) for p in ['hgw_128','nqim_0.006']] for q in req])
    fig,ax=plt.subplots(figsize=(7.5,6));im=ax.imshow(vals,vmin=0,vmax=30,cmap='Blues',aspect='auto')
    ax.set_xticks([0,1],['HGW128\n64 information bits','QIM0.006\n64 information bits']);ax.set_yticks(range(8),names)
    for i in range(8):
        for j in range(2):ax.text(j,i,f'{vals[i,j]}/30',ha='center',va='center',color='white' if vals[i,j]>17 else 'black')
    fig.colorbar(im,ax=ax,label='Joint requirements met, out of 30 embeddings')
    ax.set_title('Daily 2022: named result-preservation requirements\nDetection and input constraints: 30/30 for both methods',pad=16)
    fig.text(.05,-.015,'Conditional on this fixed host and implementation; not a general usability verdict.',fontsize=9)
    fig.tight_layout();save(fig,out,'requirements')
    data=rows(DAILY/'report/metrics.csv');fig,axes=plt.subplots(2,2,figsize=(11,7))
    fields=[('MHW_changes','Changed MHW cell-days'),('DHW_ge4_changes','Changed DHW >= 4 cell-days'),
            ('DHW_ge8_changes','Changed DHW >= 8 cell-days'),('DHW_max_abs_C_weeks','Maximum DHW difference (C-weeks)')]
    for ax,(field,label) in zip(axes.flat,fields):
        for j,p in enumerate(['hgw_128','nqim_0.006']):
            x=np.array([float(r[field]) for r in data if r['point']==p])
            ax.boxplot([x],positions=[j],widths=.35,showfliers=False,patch_artist=True,boxprops={'facecolor':COLORS[j],'alpha':.25})
            ax.scatter(j+np.linspace(-.12,.12,len(x)),x,s=19,color=COLORS[j],alpha=.8)
        ax.set_xticks([0,1],['HGW128','QIM0.006']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    fig.suptitle('Daily boundary validation: all 30 embeddings per method',y=1.01)
    fig.tight_layout();save(fig,out,'change_distributions')
    case=read(DAILY/'report/cases/hgw_128_r000_DHW4.json')
    with np.load(DAILY/'report/cases/hgw_128_r000_DHW4.npz') as z:a={k:z[k] for k in z.files}
    entry=next(r for r in case['window_contributions'] if r['entry_changed'])
    when=np.datetime64(case['date']);entrydate=np.datetime64(entry['date']);dates=a['dates']
    sel=(dates>=entrydate-np.timedelta64(6,'D'))&(dates<=when+np.timedelta64(5,'D'))
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for ax,orig,cand,ylabel,threshold in [(axes[0],'original_HotSpot','candidate_HotSpot','HotSpot (C)',1.),
                                         (axes[1],'original_DHW','candidate_DHW','DHW (C-weeks)',4.)]:
        ax.plot(dates[sel],a[orig][sel],color=COLORS[0],marker='o',ms=3,label='Original')
        ax.plot(dates[sel],a[cand][sel],color=COLORS[1],marker='x',ms=4,label='Watermarked')
        ax.axhline(threshold,color='black',ls='--',lw=1,label=f'Threshold {threshold:g}')
        ax.axvline(entrydate,color='#888888',ls=':',lw=1);ax.axvline(when,color='#555555',ls=':',lw=1)
        ax.set_ylabel(ylabel);ax.grid(alpha=.2);ax.legend(loc='best',ncol=3)
    axes[0].set_title(f"HGW r000: {entry['date']} changes entry into the DHW accumulation\n{case['date']}: unchanged current input; DHW {case['original_DHW_C_weeks']:.5f} -> {case['candidate_DHW_C_weeks']:.5f}")
    axes[1].set_xlabel('Date (full 84-day window retained in calculation)')
    fig.autofmt_xdate();fig.tight_layout();save(fig,out,'dhw_history_case')
    (out/'README.md').write_text('# 日尺度边界验证图\n\n[用途保持计数](requirements.png) · [SVG](requirements.svg)\n\n[变化分布](change_distributions.png) · [SVG](change_distributions.svg)\n\n[DHW 历史输入案例](dhw_history_case.png) · [SVG](dhw_history_case.svg)\n\n每点为完整嵌入；格点日不是独立重复。案例为回顾性首例，不表示生态损害。图只渲染已保存指标；完整数据见[报告](../report/report.md)。\n')
    return [DAILY/'report/purpose_summary.csv',DAILY/'report/metrics.csv',DAILY/'report/cases/hgw_128_r000_DHW4.json',DAILY/'report/cases/hgw_128_r000_DHW4.npz']


def reconstruction():
    out=RECON/'figures';out.mkdir(exist_ok=True);curves=rows(RECON/'tolerance_curves.csv')
    conditions=['lstm_seed0','pod_random_50pct_seed11','pod_block_nino34']
    titles=['Frozen LSTM seed 0\nunweighted full field','POD random 50%, seed 11\nweighted hidden cells','POD Nino3.4 block\nweighted hidden cells']
    fig,axes=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for i,field in enumerate(['task_RMSE_degradation_C','primary_and_regions_degradation_C']):
        for j,condition in enumerate(conditions):
            ax=axes[i,j]
            for pid,label,color in zip(POINTS,LABELS,COLORS):
                rr=[r for r in curves if r['point']==pid and r['condition']==condition and r['metric']==field]
                x=np.array([float(r['tolerance_C']) for r in rr]);y=np.array([int(r['joint_met']) for r in rr])
                ax.plot(x,y,marker='.',color=color,label=label)
            ax.set_xscale('symlog',linthresh=1e-10);ax.set_xlim(0,1e-3);ax.set_ylim(-.5,30.5)
            ax.set_xticks([0,1e-8,1e-6,1e-4]);ax.set_xticklabels(['0','1e-8','1e-6','1e-4'])
            ax.set_yticks([0,10,20,30]);ax.grid(alpha=.2)
            if i==0:ax.set_title(titles[j])
            if j==0:ax.set_ylabel(('Primary RMSE only' if i==0 else 'Primary + registered regions')+'\nJointly met / 30')
            if i==1:ax.set_xlabel('Assumed allowed RMSE increase (C)')
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.015))
    fig.suptitle('Retrospective sensitivity of existing v5 results; tolerances are analysis parameters',y=1.06)
    fig.text(.05,-.015,'Fixed-grid connections guide the eye; exact empirical steps and pointwise intervals are in CSV. Conditions have different scoring supports.',fontsize=9)
    fig.tight_layout();save(fig,out,'tolerance_curves')
    rr=rows(RECON/'records.csv');fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    for ax,field,label in zip(axes,['task_RMSE_change_C','output_RMS_C','output_max_C'],
                             ['Signed task RMSE change (C)','Output RMS difference (C)','Maximum local output difference (C)']):
        for pid,name,color in zip(POINTS,LABELS,COLORS):
            x=np.sort([float(r[field]) for r in rr if r['point']==pid and r['condition']=='lstm_seed0'])
            unique,count=np.unique(x,return_counts=True);y=np.cumsum(count)/len(x)
            ax.step(unique,y,where='post',color=color,label=name);ax.scatter(unique,y,s=11,color=color)
        ax.set_xlabel(label);ax.grid(alpha=.2);ax.set_ylim(0,1.04)
        if field=='task_RMSE_change_C':ax.axvline(0,color='gray',ls=':',lw=1);ax.ticklabel_format(axis='x',style='sci',scilimits=(0,0))
    axes[0].set_ylabel('Observed fraction <= value');axes[1].legend(fontsize=8,loc='lower right')
    fig.suptitle('Same LSTM seed 0: empirical distributions of 30 embeddings per method')
    fig.tight_layout();save(fig,out,'empirical_distributions')
    joint=rows(RECON/'joint_tolerances.csv');fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,pid,title in zip(axes,POINTS,LABELS):
        rr=[r for r in joint if r['point']==pid and r['condition']=='lstm_seed0']
        xx=sorted({float(r['local_output_tolerance_C']) for r in rr});yy=sorted({float(r['RMSE_tolerance_C']) for r in rr})
        a=np.array([[int(next(r['joint_met'] for r in rr if float(r['local_output_tolerance_C'])==x and float(r['RMSE_tolerance_C'])==y)) for x in xx] for y in yy])
        ax.imshow(a,vmin=0,vmax=30,cmap='Blues',aspect='auto',origin='lower')
        ax.set_xticks(range(len(xx)),[f'{x:g}' for x in xx],rotation=45);ax.set_yticks(range(len(yy)),[f'{y:g}' for y in yy])
        for iy in range(len(yy)):
            for ix in range(len(xx)):ax.text(ix,iy,str(a[iy,ix]),ha='center',va='center',color='white' if a[iy,ix]>17 else 'black')
        ax.set_title(title);ax.set_xlabel('Allowed local output difference (C)')
    axes[0].set_ylabel('Allowed task RMSE increase (C)')
    fig.suptitle('LSTM seed 0: joint empirical counts / 30 for two assumed requirements\nNo recommended tolerance or future-sample guarantee')
    fig.tight_layout();save(fig,out,'joint_requirements')
    (out/'README.md').write_text('# 重建分布与敏感性图\n\n[容差曲线](tolerance_curves.png) · [SVG](tolerance_curves.svg)\n\n[同一模型条件下的经验分布](empirical_distributions.png) · [SVG](empirical_distributions.svg)\n\n[主评分与局部输出联合要求](joint_requirements.png) · [SVG](joint_requirements.svg)\n\n每配置×条件仍为30次既有嵌入，不合并模型种子或掩膜。容差均为分析条件；经验曲线不构成业务可用性或总体保证。代表图与完整57条件表对应，见[报告](../report.md)。\n')
    return [RECON/'tolerance_curves.csv',RECON/'records.csv',RECON/'joint_tolerances.csv']


def main():
    inputs=daily()+reconstruction()
    for root in [DAILY,RECON]:
        folder=root/'figures'
        manifest=dict(renderer_source_sha256=sha(__file__),render_environment=dict(matplotlib=matplotlib.__version__,numpy=np.__version__),
                      source_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
                      output_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'})
        (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Rendered six standalone figures as PNG/SVG from saved results',flush=True)


if __name__=='__main__':main()
