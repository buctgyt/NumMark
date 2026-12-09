"""Figures and complete human-readable tables from saved comparative analysis.

Run using an environment with numpy and matplotlib (faiss_env in this workspace).
"""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_experiment2_systematic_v1'
def read(name):
    with (OUT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    rs=read('primary_comparison.csv');datasets=read('dataset_summary.csv');methods=read('method_summary.csv')
    cats=['not_evaluated','effective_task_preserved','effective_task_degraded','effective_task_mixed',
          'effective_scientific_output_only','watermark_failed','watermark_partial_or_unknown','effective_constraint_failed']
    labels=['Not evaluated','Effective; primary metric preserved','Effective; primary metric degraded',
            'Effective; mixed task directions','Effective; scientific output measured',
            'Detection checks fail (0/3)','Detection checks partial (1/3 or 2/3)','Effective; field constraints fail']
    colors=['#eeeeee','#2a8f79','#d67b29','#e3c95b','#598db9','#b7545b','#9579b2','#555555']
    ds=[r['dataset'] for r in datasets];ms=[r['method'] for r in methods]
    a=np.zeros((len(ms),len(ds)),int)
    for r in rs:a[ms.index(r['method']),ds.index(r['dataset'])]=cats.index(r['joint_category'])
    fig,ax=plt.subplots(figsize=(14,12))
    ax.imshow(a,cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(-.5,len(cats)+.5),len(cats)),aspect='auto')
    ax.set_xticks(range(len(ds)),ds);ax.set_yticks(range(len(ms)),ms)
    ax.tick_params(labelsize=9,length=0)
    ax.set_xticks(np.arange(-.5,len(ds)),minor=True);ax.set_yticks(np.arange(-.5,len(ms)),minor=True)
    ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='minor',bottom=False,left=False)
    ax.set_title('Experiment 2: all 639 evaluated configurations / 22 datasets',fontsize=14,pad=18)
    ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)],loc='upper center',
              bbox_to_anchor=(.45,-.04),ncol=2,fontsize=9,frameon=False)
    fig.subplots_adjust(left=.27,bottom=.17,right=.98,top=.94)
    for ext in ['png','pdf']:fig.savefig(OUT/f'comparison_matrix.{ext}',dpi=200)
    plt.close(fig)
    idx={(r['dataset'],r['method']):r for r in rs}
    names=['HGW','NSHGW','SCPW','QIM'];pt=json.loads((ROOT/'results/rp1_scientific_coverage_v1/ptbxl_diagnostics.json').read_text())['rows']
    fig,axes=plt.subplots(1,3,figsize=(13,4.6))
    for ax,did,label in zip(axes,['D04','D15','D20'],['OISST: changed MHW membership (%)','Hydraulic: macro-F1 loss (pp)','PTB-XL: waveform RMSE (mV)']):
        for i,m in enumerate(names):
            if did=='D20':v=[r['support_watermark_rmse_mV'] for r in pt if r['method']==m]
            else:v=json.loads(idx[did,m]['loss_values']);v=[100*x for x in v] if did=='D04' else v
            ax.plot([i]*len(v),v,'o',color='#205e88',markersize=4,alpha=.7)
            ax.plot([i,i],[min(v),max(v)],color='#205e88',linewidth=1)
        ax.set_xticks(range(4),names);ax.set_ylabel(label,fontsize=10)
        ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('64 information bits; all four methods pass checks on each displayed dataset',fontsize=12)
    fig.text(.5,.015,'Points: three saved credentials. Modification fractions, coding and side information differ; no global ranking.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.93])
    for ext in ['png','pdf']:fig.savefig(OUT/f'conditional_cases.{ext}',dpi=200)
    plt.close(fig)
    header='# 实验二完整分组结果表\n\n由现有结果生成。每行是方法—数据集配置，三组凭据不作为三个独立数据集。所有计数均为描述性统计，不是跨异质任务的方法排名。\n\n'
    zh={'effective_task_preserved':'通过且主指标保持','effective_task_degraded':'通过且主指标下降','effective_task_mixed':'通过但方向不一致',
        'effective_scientific_output_only':'通过、科学输出单列','watermark_failed':'检测0/3','watermark_partial_or_unknown':'检测1/3或2/3','effective_constraint_failed':'检测3/3但约束失败'}
    text=header
    for title,rows,first in [('按数据集',datasets,['dataset','dataset_name']),('按方法',methods,['method'])]:
        keys=first+['evaluated']+list(zh)
        text+='## '+title+'\n\n'+'| '+' | '.join(zh.get(k,{'dataset':'ID','dataset_name':'数据集','method':'方法','evaluated':'已评价'}.get(k,k)) for k in keys)+' |\n'
        text+='|'+'|'.join('---' for k in keys)+'|\n'
        text+=''.join('| '+' | '.join(r.get(k,'') for k in keys)+' |\n' for r in rows)+'\n'
    text+='完整逐配置条件见[primary_comparison.csv](primary_comparison.csv)，原始记录链接和校验值见[primary_credential_details.csv](primary_credential_details.csv)。\n'
    (OUT/'comparison_tables.md').write_text(text)
    print('Created two figures in PNG/PDF and complete tables.')

if __name__=='__main__':main()
