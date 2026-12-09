"""Re-layout Figure 2 from saved BER values; never run watermark experiments."""
from pathlib import Path
import json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;F=P/'figures'
src=P/'evidence/htru2_joint.json';rows=json.loads(src.read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'mathtext.fontset':'dejavuserif','pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6})
fig=plt.figure(figsize=(7.1,3.1))
gs=fig.add_gridspec(1,4,width_ratios=[1,1,1,.045],left=.18,right=.95,bottom=.21,top=.90,wspace=.17)
axs=[fig.add_subplot(gs[i]) for i in range(3)];cax=fig.add_subplot(gs[3])
settings=[('delete_random',['10','30','50','70','90'],'(a) Deletion','Deleted records (%)'),('noise',['.001','.002','.005','.01','.02','.05','.1'],'(b) Gaussian noise',r'Noise scale $\beta$'),('quantization',['.001','.002','.005','.01','.02','.05','.1'],'(c) Quantization',r'Step scale $\beta$')]
matrices={}
for i,(ax,(kind,ticks,title,xlabel)) in enumerate(zip(axs,settings)):
 z=np.array([[a['ber'] for a in row['attacks'][kind]] for row in rows]);matrices[kind]=z.tolist()
 im=ax.imshow(z,aspect='auto',vmin=0,vmax=1,cmap='cividis',interpolation='nearest')
 ax.set_xticks(range(len(ticks)),ticks,fontsize=8.3,rotation=45 if i else 0)
 ax.set_yticks(range(len(rows)),[x['name'] for x in rows],fontsize=8.5)
 ax.set_title(title,fontsize=9,pad=7);ax.set_xlabel(xlabel,fontsize=8.5,labelpad=3)
 ax.set_xticks(np.arange(-.5,len(ticks),1),minor=True);ax.set_yticks(np.arange(-.5,len(rows),1),minor=True)
 ax.grid(which='minor',color='white',linewidth=.35);ax.tick_params(which='minor',bottom=False,left=False)
 ax.tick_params(left=False,labelleft=i==0)
 for spine in ax.spines.values():spine.set_visible(False)
cb=fig.colorbar(im,cax=cax,ticks=[0,.5,1]);cb.ax.tick_params(labelsize=8.5);cb.set_label('BER',fontsize=9)
for ext in ['pdf','png']:fig.savefig(F/('benchmark_robustness.'+ext),dpi=300,bbox_inches='tight',pad_inches=.04)
plt.close(fig)
(P/'checks/benchmark_rewrite/figure2_layout.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'algorithms':[x['name'] for x in rows],'BER':matrices,'equal_panel_widths':True,'minimum_label_font_pt':8.3,'special_point_annotations':False,'new_experiments':0},indent=2)+'\n')
print('Redrew Figure 2; saved BER data unchanged')
