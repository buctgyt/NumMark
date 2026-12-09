"""Rendering only: read completed CSV/JSON using an existing Matplotlib runtime."""
import os,csv,json,sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_v8_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_comparable_best_v8';FINAL=OUT/'extended_range'
rows=lambda p:list(csv.DictReader(p.open()))
selected={r['point']:r for r in rows(FINAL/'daily_selected_2014_2020.csv')};future={r['point']:r for r in rows(FINAL/'confirmation_2021.csv')};ids=['qim_0.0001','hgw_128','gahsw_b64','rcv_13']
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,(pk,fk,title) in zip(axs,[('MHW_change_rate','MHW_rate','MHW membership'),('DHW_change_rate','DHW_rate','DHW daily level')]):
    x=np.arange(4);ax.bar(x-.18,[100*float(selected[p][pk]) for p in ids],.36,label='2014-2020: selection');ax.bar(x+.18,[100*float(future[p][fk]) for p in ids],.36,label='2021: temporal check');ax.set_xticks(x,['QIM','HGW','GAHSW','RCV']);ax.set_yscale('log');ax.set_ylabel('Changed cell-days (%)');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Same 64-bit message; best scanned parameters; auxiliary information differs',fontsize=11);fig.savefig(OUT/'message64_comparison.png',dpi=180);fig.savefig(OUT/'message64_comparison.pdf');plt.close(fig)
case=json.loads((OUT/'AK_temporal_event_example.json').read_text())['data'];dates=np.array([r['date'] for r in case],dtype='datetime64[D]')
fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained');axs[0].plot(dates,[r['original_C'] for r in case],'-o',label='Original',markersize=3);axs[0].plot(dates,[r['watermarked_C'] for r in case],'--x',label='AK',markersize=4);axs[0].plot(dates,[r['threshold_C'] for r in case],label='MHW daily threshold');axs[0].set_ylabel('SST (C)');axs[0].legend();axs[0].set_title('One altered value changes four retrospective event labels');axs[1].step(dates,[int(r['original_MHW']) for r in case],where='mid',label='Original');axs[1].step(dates,[int(r['watermarked_MHW']) for r in case],where='mid',linestyle='--',label='AK');axs[1].set_ylabel('MHW label');axs[1].set_yticks([0,1]);axs[1].legend();fig.savefig(OUT/'AK_event_example.png',dpi=180);plt.close(fig)
(OUT/'plot_runtime.json').write_text(json.dumps(dict(python=sys.executable,matplotlib=matplotlib.__version__,numpy=np.__version__,scope='Rendering completed numerical CSV/JSON only; not used to rerun science or neural inference'),indent=2)+'\n')
