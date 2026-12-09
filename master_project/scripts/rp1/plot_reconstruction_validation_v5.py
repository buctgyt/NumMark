"""Export fixed-condition counts; never pool model conditions into trials."""
import os,csv,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_reconstruction_validation_v5'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'runtime/plot_cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def main():
    with (OUT/'report/condition_summary.csv').open() as f:r=list(csv.DictReader(f))
    conditions=sorted({x['condition'] for x in r},key=lambda x:(not x.startswith('lstm'),int(x.removeprefix('lstm_seed')) if x.startswith('lstm') else x))
    pids=['p016','p031','gahsw_b64'];index={(x['condition'],x['point']):x for x in r}
    fig,axes=plt.subplots(1,2,figsize=(10.8,8),sharey=True,layout='constrained')
    for ax,field,title in zip(axes,['RECON_OUTPUT_joint_met','RECON_NO_INCREASE_joint_met'],['Scored output exactly preserved','Recorded task RMSE not increased']):
        data=np.array([[int(index[c,p][field]) for p in pids] for c in conditions]);im=ax.imshow(data,vmin=0,vmax=30,cmap='Blues',aspect='auto')
        for i in range(len(conditions)):
            for j in range(3):ax.text(j,i,f'{data[i,j]}/30',ha='center',va='center',color='white' if data[i,j]>16 else 'black',fontsize=8)
        ax.set_xticks(range(3),['AK\n0 info bits','HGW\n64 info bits','GAHSW\n64 info bits']);ax.set_yticks(range(len(conditions)),[c.replace('lstm_seed','LSTM seed ').replace('pod_','POD ').replace('_',' ') for c in conditions],fontsize=8)
        ax.set_title(title,fontsize=11)
    fig.colorbar(im,ax=axes,shrink=.6,label='Joint passes among 30 fresh embeddings / condition')
    fig.suptitle('Fixed reconstruction use requirements on the 2014–2020 host\nIncludes input and observed detection gates; not general scientific usability',fontsize=12)
    out=OUT/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'condition_counts.png',dpi=180);fig.savefig(out/'condition_counts.svg');plt.close(fig)
    (out/'README.md').write_text('# 固定条件下的用途通过数\n\n![用途通过数](condition_counts.png)\n\n每个单元格分母为该固定条件下的 30 次新嵌入；同一行两列是不同研究要求。模型种子、掩膜及格点没有被当作额外独立重复。颜色仅表示满足所列要求及输入/观测检测门槛的次数，不表示已确认实际科学用途可用。LSTM 与 POD 的评分支持和权重不同。\n\n数据：[condition_summary.csv](../report/condition_summary.csv)。[SVG 导出](condition_counts.svg)。\n')
    z=np.load(out/'temporal_series.npz');dates=z['dates'];i=int(z['repeat'])
    fig,ax=plt.subplots(2,1,figsize=(10.5,4.8),sharex=True,layout='constrained')
    ax[0].plot(dates,z['sensor_input_RMS_C'],color='#2266aa',lw=1);ax[0].set_ylabel('Sensor-input RMS (C)')
    ax[1].plot(dates,np.where(z['output_RMS_C']>0,z['output_RMS_C'],np.nan),color='#b45c18',lw=1);ax[1].set_ylabel('Output RMS (C, log scale)');ax[1].set_xlabel('Week');ax[1].set_yscale('log')
    for a in ax:
        a.grid(alpha=.2)
    ax[0].ticklabel_format(axis='y',style='sci',scilimits=(-3,3))
    fig.suptitle(f'AK p016 repeat {i:03d}, frozen LSTM seed 0: observed-input vs output changes\nRetrospective case; fixed 2014–2020 host; no forecast or usability claim',fontsize=11)
    fig.savefig(out/'temporal_propagation.png',dpi=180);fig.savefig(out/'temporal_propagation.svg');plt.close(fig)
    dump(OUT/'runtime/plot_environment.json',dict(python=sys.executable,version=sys.version,numpy=np.__version__,matplotlib=matplotlib.__version__,scope='render saved CSV/NPZ only; no model execution or changed scientific scores'))
    dump(out/'manifest.json',dict(source_sha256=sha(__file__),data_sha256=sha(OUT/'report/condition_summary.csv'),outputs={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='manifest.json'}))

if __name__=='__main__':main()
