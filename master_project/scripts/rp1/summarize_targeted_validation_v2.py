#!/usr/bin/env python3
"""Read-only summaries and scientific figures for the completed v2 run."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def rows(p):
    with Path(p).open() as f:return list(csv.DictReader(f))


def dump(p,value):
    Path(p).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('output');args=parser.parse_args()
    out=Path(args.output).resolve();folder=out/'figures'
    if folder.exists():raise FileExistsError('Preserve existing figures and summaries')
    if json.loads((out/'status.json').read_text())['status']!='COMPLETE':raise ValueError('Completed numerical run required')
    folder.mkdir();os.environ['MPLCONFIGDIR']=str(folder/'.mplconfig')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    sources=[out/'repetitions/metrics.csv',out/'daily_controls/metrics.csv',out/'reconstruction/metrics.csv',Path(__file__).resolve()]
    source_hashes={str(p):sha(p) for p in sources}
    repeat=rows(sources[0]);daily=rows(sources[1]);recon=rows(sources[2])
    # Strict scientific reproduction is a named research requirement, not universal usability.
    verdicts=[]
    for r in repeat:
        base=r['input_constraints_met']=='True' and r['detected']=='True' and r['original_accepts']=='False'
        for task,col in [('MHW','strict_MHW'),('DHW','strict_DHW')]:
            verdicts.append(dict(point=r['point'],repeat=r['repeat'],task=task,requirement='native input constraints + correct-key detection/Original separation + exact named labels',requirement_origin='explicit research scenario; not universal domain standard',verdict='met' if base and r[col]=='True' else 'not_met',scientific_usability='insufficient',scope='fixed 2021 host with unmodified 2013-2020 context; wrong-key evidence separately reported'))
    with (folder/'conditional_suitability.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(verdicts[0]));w.writeheader();w.writerows(verdicts)
    pids=['ak_gamma10001','hgw_128','nqim_0.006'];names=['AK: gamma=10001','HGW: 64 info / 128 coded','QIM: 0.006 C, 64 info']
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for ax,pid,name in zip(axes,pids,names):
        rr=[r for r in repeat if r['point']==pid];xx=np.arange(len(rr))+1
        ax.plot(xx,[int(r['MHW_changes']) for r in rr],'o-',label='MHW member changes',markersize=3)
        ax.plot(xx,[int(r['DHW_changes']) for r in rr],'s-',label='DHW daily-level changes',markersize=3)
        ax.set(xlabel='New key/message replicate',ylabel='Changed cell-days',title=name);ax.grid(alpha=.18);ax.legend(fontsize=8)
    fig.suptitle('Fixed host; new embedding randomness (not new years or ecological events)')
    fig.savefig(folder/'new_embedding_repeats.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    for ax,mechanism,label in zip(axes,['MHW_q90','DHW_MMM','DHW_entry'],['MHW: -1 storage tick','DHW: +1 tick across MMM','DHW: +1 tick across entry']):
        near=sorted([r for r in daily if r['mechanism']==mechanism and r['arm']=='near'],key=lambda r:r['pair'])
        far=sorted([r for r in daily if r['mechanism']==mechanism and r['arm']=='far'],key=lambda r:r['pair'])
        col='MHW_changes' if mechanism=='MHW_q90' else 'DHW_max_abs_C_weeks'
        for a,b in zip(near,far):
            assert a['pair']==b['pair']
            ax.plot([0,1],[float(b[col]),float(a[col])],'-o',alpha=.35,color='#2563a6',markersize=3)
        ax.set_xticks([0,1],['Far','Near']);ax.set(title=label,ylabel='Changed member days' if mechanism=='MHW_q90' else 'Max |DHW change| (C-weeks)');ax.grid(axis='y',alpha=.18)
    fig.suptitle('30 pairs per mechanism; same cell and quarter/month, equal signed modification')
    fig.savefig(folder/'daily_matched_controls.png');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,context in zip(axes,['LSTM_seed0','POD_random_50pct_seed11','POD_block_nino34']):
        for offset,pid,color in [(0,'p016','#2563a6'),(1,'p031','#cd6f23')]:
            rr=[r for r in recon if r['context']==context and r['point']==pid and r['kind']=='paired_placement' and r['arm']=='observed']
            ax.scatter(np.full(len(rr),offset)+np.linspace(-.09,.09,len(rr)),[float(r['output_RMS_C']) for r in rr],color=color,s=15,label=pid+' observed')
            ax.scatter([offset],[0],marker='x',color='black',s=60)
        ax.set_xticks([0,1],['AK pattern','HGW pattern']);ax.set(title=context,ylabel='Output RMS change (C)');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));ax.grid(axis='y',alpha=.18)
    fig.suptitle('Equal per-week signed tick multisets; black x = hidden placement, identical model input')
    fig.savefig(folder/'reconstruction_observed_hidden.png');plt.close(fig)
    (folder/'README.md').write_text('''# 第二轮实验图与条件化结果

数据来自[主报告](../report/report.md)的已完成数值阶段。图只展示预定指标，没有据图重新选择配置。英文坐标用于科研图导出，单位与分母保留。

![新密钥重复](new_embedding_repeats.png)

每个点是一组新密钥／消息下的格点日改变数，三个方法有不同检测功能与辅助信息，不能仅据此统一排名。

![日机制配对](daily_matched_controls.png)

每条线对应同格点同季度／同月、相同符号和大小的单点修改对照。MHW成员计数与DHW连续量是不同单位；DHW跨MMM面板的零连续变化并不意味着日等级不变，等级变化见主报告。

![重建位置对照](reconstruction_observed_hidden.png)

两臂逐周非零整数扰动多重集相同。隐藏臂未改变模型读取的数据，核验后复用Original输出；这些点不算新的独立神经推理。不同模型的评分权重不同，不跨面板排名。

[条件适用性表](conditional_suitability.csv)按“输入约束＋正确密钥检测及Original拒绝＋严格指定标签保持”这一研究用途逐成品判定；科学用途的通用可接受偏差仍缺。错误密钥检验和不确定性见主报告，未被省略为总体可靠性保证。
''')
    # Matplotlib's generated font cache is not part of the scientific artifact.
    import shutil
    shutil.rmtree(folder/'.mplconfig',ignore_errors=True)
    dump(folder/'manifest.json',dict(source_sha256=source_hashes,output_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()},environment=dict(numpy=np.__version__,matplotlib=matplotlib.__version__),selection='all prespecified repeats and controls; descriptive plots',conditional_rows=len(verdicts)))
    print('Figures and conditional summary complete:',folder)


if __name__=='__main__':main()
