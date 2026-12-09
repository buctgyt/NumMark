"""Export actual BER and utility curves; no composite score or ranking."""
from pathlib import Path
import csv
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'reports/rp1_qim_midpoint_joint_v1'
try:
    import matplotlib
except ImportError:
    sys.path.insert(0, '/tmp/rp1_ppt_deps')
    import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    with (OUT/'QIM四参数联合结果.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    datasets=sorted({r['数据集编号'] for r in rows})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'savefig.dpi':180})
    def select(did,attack,level):
        return sorted((r for r in rows if r['数据集编号']==did and r['攻击代码']==attack
                       and int(r['强度百分比'])==level), key=lambda r:float(r['strength']))
    for attack,level,label in [('update',90,'90% record update'),('delete',50,'50% record deletion')]:
        fig,axes=plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
        for ax,did in zip(axes.flat,datasets):
            rr=select(did,attack,level);x=[float(r['strength']) for r in rr];y=[float(r['BER均值百分比']) for r in rr]
            ax.plot(x,y,'o-',color='#2467a0',lw=1.8)
            ax.set(title=rr[0]['数据集'],xlabel='QIM strength',ylabel='Mean BER (%)',xticks=x)
            ax.set_ylim(bottom=0,top=max(0.1,max(y)*1.22));ax.grid(alpha=.2)
            for xx,yy in zip(x,y):ax.annotate(f'{yy:.3g}',(xx,yy),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
        fig.suptitle(f'{label}: four measured parameter values\nMean over 3 watermarked instances × 30 attack seeds',fontsize=13)
        fig.savefig(OUT/f'QIM_{attack}{level}_BER.png');fig.savefig(OUT/f'QIM_{attack}{level}_BER.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(13,6.5),layout='constrained')
    for ax,did in zip(axes.flat,datasets):
        rr=select(did,'update',90);x=[float(r['strength']) for r in rr]
        ax.plot(x,[float(r['总NRMSE']) for r in rr],'o-',color='#b15c24',lw=1.8)
        ax.set(title=rr[0]['数据集'],xlabel='QIM strength',ylabel='Total NRMSE',xticks=x)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2));ax.set_ylim(bottom=0);ax.grid(alpha=.2)
    fig.suptitle('Original-to-watermarked numerical error\nMean over the same 3 watermarked instances; before attack',fontsize=13)
    fig.savefig(OUT/'QIM_total_NRMSE.png');fig.savefig(OUT/'QIM_total_NRMSE.pdf');plt.close(fig)
    rr=select('D18','update',90);x=[float(r['strength']) for r in rr]
    values=[([float(r['BER均值百分比']) for r in rr],'90% update: mean BER (%)'),
            ([float(r['总NRMSE']) for r in rr],'Total NRMSE'),
            ([float(r['模型变化均值']) for r in rr],'Prediction RMSE increase (%)'),
            ([next(s['mean'] for s in json.loads(r['科学指标']) if s['metric']=='温度时间差变化RMSE') for r in rr],
             'Temperature-increment change RMSE (K)')]
    fig,axes=plt.subplots(1,4,figsize=(14,3.8),layout='constrained')
    for ax,(y,label) in zip(axes,values):
        ax.plot(x,y,'o-',lw=1.8);ax.set(xlabel='QIM strength',ylabel=label,xticks=x);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
    fig.suptitle('ERA5: protection and utility at matched parameter values',fontsize=13)
    fig.savefig(OUT/'ERA5_joint_parameter_curves.png');fig.savefig(OUT/'ERA5_joint_parameter_curves.pdf');plt.close(fig)
    print('Exported 4 figures in PNG and PDF.')


if __name__=='__main__':main()
