"""Vector figures for NumMark, using frozen summaries only."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parent; F=P/'figures'; F.mkdir(exist_ok=True)
m=json.loads((P/'evidence/htru2_joint.json').read_text())
xy=json.loads((P/'evidence/electricity_paired.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'mathtext.fontset':'dejavuserif','pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.6,'ytick.major.width':.6})
blue='#28658a'; orange='#ad572b'; ink='#25313a'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.03)
 fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.03)
 plt.close(fig)
# Fig. 1: shared admission rule, separate protection and use paths.
fig,ax=plt.subplots(figsize=(7.1,2.65)); ax.set(xlim=(0,10.7),ylim=(-.25,4));ax.axis('off')
def box(x,y,w,h,text,color=ink,fill='white'):
 ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=color,lw=.75))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.5,linespacing=1.35,color=ink)
def arrow(a,b,color=ink): ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'-|>','lw':.8,'color':color,'shrinkA':1,'shrinkB':1})
box(.05,2.65,2.05,.8,'Watermark embedding\nSaved carrier')
box(2.65,2.65,1.95,.8,'Clean recovery\nBER = 0\nCarrier constraints')
arrow((2.1,3.05),(2.65,3.05))
box(.05,1.25,2.05,.7,'Independent attacks',orange,'#fcf5f0');arrow((1.075,2.65),(1.075,1.95),orange)
box(.05,.15,2.05,.65,'Message recovery\nBER by attack',orange);arrow((1.075,1.25),(1.075,.8),orange)
ax.text(1.075,-.13,'Protection',ha='center',fontsize=8,fontweight='bold',color=orange)
ys=[2.65,1.4,.15]
texts=['Model input (S1)\nFixed original model','Training input (S2)\nRetrain on\nwatermarked features','Domain computation (S3)\nFixed program and reference']
for y,t in zip(ys,texts): box(5.2,y,2.65,.8,t,blue,'#f1f6f9')
ax.plot([4.6,4.9,4.9],[3.05,3.05,.55],color=blue,lw=.8)
for y in ys:arrow((4.9,y+.4),(5.2,y+.4),blue)
box(8.55,1.4,2.05,.8,'Task performance\nOutput agreement',blue)
for y in ys:
 ax.plot([7.85,8.2],[y+.4,y+.4],color=blue,lw=.8)
ax.plot([8.2,8.2],[.55,3.05],color=blue,lw=.8);arrow((8.2,1.8),(8.55,1.8),blue)
ax.text(9.575,.85,'Compared with\noriginal-data results',ha='center',va='center',fontsize=7.2,linespacing=1.4)
ax.text(6.525,-.13,'Utility before attack',ha='center',fontsize=8,fontweight='bold',color=blue)
ax.text(3.625,2.25,'Utility admission',ha='center',fontsize=7.4)
ax.text(.05,3.76,'Common condition: data version, payload, key, carrier, budget, and receiver information',fontsize=8)
fig.subplots_adjust(left=.01,right=.995,bottom=.02,top=.98);save(fig,'benchmark_framework')
# Fig. 2: all three registered attacks, with a common BER colour scale.
fig=plt.figure(figsize=(7.1,3.25));gs=fig.add_gridspec(1,4,width_ratios=[5,7,7,.3],left=.19,right=.95,bottom=.18,top=.9,wspace=.13)
axs=[fig.add_subplot(gs[i]) for i in range(3)];c=fig.add_subplot(gs[3]);names=[x['name'] for x in m]
settings=[('delete_random',['10','30','50','70','90'],'(a) Deletion','Deleted records (%)'),('noise',['.001','.002','.005','.01','.02','.05','.1'],'(b) Noise',r'Noise scale $\beta$'),('quantization',['.001','.002','.005','.01','.02','.05','.1'],'(c) Quantization',r'Step scale $\beta$')]
for i,(ax,(kind,ticks,title,xlabel)) in enumerate(zip(axs,settings)):
 z=np.array([[v['ber'] for v in x['attacks'][kind]] for x in m]);im=ax.imshow(z,aspect='auto',vmin=0,vmax=1,cmap='cividis',interpolation='nearest')
 ax.set_xticks(range(len(ticks)),ticks,fontsize=6.8,rotation=45 if i else 0);ax.set_yticks(range(len(names)),names,fontsize=7.3)
 ax.set_xlabel(xlabel,labelpad=3,fontsize=7.3);ax.set_title(title,fontsize=8,pad=7)
 ax.set_xticks(np.arange(-.5,len(ticks),1),minor=True);ax.set_yticks(np.arange(-.5,16,1),minor=True);ax.grid(which='minor',color='white',linewidth=.3);ax.tick_params(which='minor',bottom=False,left=False)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.tick_params(left=False,labelleft=(i==0))
cb=fig.colorbar(im,cax=c,ticks=[0,.5,1]);cb.ax.tick_params(labelsize=7);cb.set_label('BER',fontsize=8)
save(fig,'benchmark_robustness')
# Fig. 3: matched conditions, common scales; connecting segments indicate pairs, not uncertainty.
fig,axs=plt.subplots(1,3,figsize=(7.1,2.65),sharex=True,sharey=True)
names=list(dict.fromkeys(x['method'] for x in xy))
for k,(ax,alpha) in enumerate(zip(axs,[.001,.01,.05])):
 for y,name in enumerate(names):
  matches=[x for x in xy if x['method']==name and x['alpha']==alpha]
  if not matches:continue
  q=matches[0];ax.plot([q['s1'],q['s2']],[y-.09,y+.09],c='.65',lw=.7,zorder=1)
  ax.scatter(q['s1'],y-.09,s=21,c=blue,marker='o',zorder=3)
  ax.scatter(q['s2'],y+.09,s=24,facecolors='white',edgecolors=orange,marker='s',linewidths=.85,zorder=3)
 ax.axvline(0,c='.35',lw=.7,ls='--',zorder=0);ax.set_xlim(-.23,1.2);ax.set_xticks([0,.5,1]);ax.set_yticks(range(len(names)),names)
 ax.set_ylim(7.5,-.6);ax.set_title(f'({chr(97+k)}) '+r'$\alpha = '+str(alpha)+'$',fontsize=8)
 ax.grid(axis='y',color='.92',lw=.5);ax.tick_params(axis='y',length=0)
handles=[Line2D([],[],color=blue,marker='o',linestyle='None',markersize=4,label='Model input'),Line2D([],[],color=orange,marker='s',markerfacecolor='white',linestyle='None',markersize=4,label='Training input')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.57,1.02),ncol=2,frameon=False,fontsize=8)
fig.supxlabel('Relative RMSE change (%)',fontsize=8,y=.01)
fig.subplots_adjust(left=.14,right=.99,top=.79,bottom=.18,wspace=.14);save(fig,'benchmark_findings')
print('Rendered three vector figures from frozen results.')
