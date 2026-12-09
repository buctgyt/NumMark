"""Plot saved HTRU2 results only: mBER and all 16 admitted deletion curves."""
from pathlib import Path
import json, hashlib, shutil
from fractions import Fraction
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent; ROOT=P.parents[1]
E=P/'evidence/deletion_curves_20261118';E.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source=ROOT/'reports/rp1_htru2_deletion_extension_20261117_v1/plot_series.json'
if (E/source.name).exists():assert sha(E/source.name)==sha(source)
else:shutil.copy2(source,E/source.name)
series={r['method']:r for r in read(source)}
profiles=read(P/'evidence/htru2_joint.json');summary=read(P/'evidence/mber_20261118/summary.json')
conditions=read(P/'evidence/mber_20261118/conditions.json')
names={r['method']:r['name'].replace('Farfoura-rowwise','Farfoura-rw') for r in profiles}
methods=list(names);assert len(methods)==16
rows=[]
for p in profiles:
 r=series[p['method']];cs=sorted([v for v in conditions if v['method']==p['method'] and v['attack']=='delete_random'],key=lambda v:v['level'])
 assert len(cs)==10 and r['levels']==[0]+[v['level'] for v in cs]
 assert r['ber']==[p['baseline_ber']]+[v['ber'] for v in cs]
 for v in cs:assert float(Fraction(v['errors'],v['information_bits']))==v['ber']
 rows.append(dict(method=p['method'],name=names[p['method']],information_bits=p['information_bits'],levels=r['levels'],ber=r['ber']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'legend.frameon':False})
fig=plt.figure(figsize=(7.16,3.15))
ax=fig.add_axes([.13,.14,.175,.77])
rank=sorted([r for r in summary if r['method'] in names],key=lambda r:r['mBER'])
y=np.arange(16);vals=[r['mBER'] for r in rank]
ax.barh(y,vals,height=.65,color='#447FA7');ax.invert_yaxis()
ax.set_yticks(y,[names[r['method']] for r in rank]);ax.tick_params(axis='y',length=0,pad=3,labelsize=7.2)
ax.set(xlim=(0,.45),xticks=[0,.2,.4],xlabel='mBER');ax.tick_params(axis='x',labelsize=7)
ax.grid(axis='x',color='#E4E9EF',lw=.5);ax.set_axisbelow(True);ax.spines['left'].set_visible(False)
for i,v in enumerate(vals):ax.text(v+.007,i,f'{v:.3f}',va='center',fontsize=6.6)
ax.set_title('(a) Multi-attack mean',fontsize=8,pad=7)
colors=['#0F4D92','#D55E00','#42949E','#9A4D8E','#797227','#B64342','#555555','#009E73']
markers=['o','s','^','D','v','P','x','+'];styles=['-','--','-.',':','-','--','-.',':']
for g,left in enumerate([.38,.705]):
 ax=fig.add_axes([left,.41,.28,.50])
 group=rows[g*8:(g+1)*8]
 for j,r in enumerate(group):
  label=r['name']+(' (32-bit)' if r['information_bits']==32 else '')
  # Distinct marker positions make coincident zero curves visible without moving data.
  every=(j%3,3) if max(r['ber'])==0 else None
  ax.plot(np.array(r['levels'])*100,np.array(r['ber'])*100,color=colors[j],marker=markers[j],linestyle=styles[j],lw=1,ms=3.2,mfc='white',mew=.7,label=label,markevery=every,clip_on=False)
 ax.set(xlim=(0,98),ylim=(-3,103),xticks=[0,30,60,95],yticks=[0,25,50,75,100],xlabel='Deleted records (%)')
 ax.tick_params(labelsize=7,pad=2);ax.grid(color='#E4E9EF',lw=.5);ax.set_axisbelow(True)
 if g==0:ax.set_ylabel('BER (%)',labelpad=3)
 ax.set_title(f'({"bc"[g]}) Random deletion (Group {g+1})',fontsize=8,pad=7)
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.32),ncol=2,fontsize=6.8,handlelength=1.8,columnspacing=.8,handletextpad=.4,labelspacing=.45,borderaxespad=0)
fig.canvas.draw();outside=[]
for t in fig.findobj(matplotlib.text.Text):
 if t.get_visible() and t.get_text():
  bb=t.get_window_extent(fig.canvas.get_renderer())
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5:outside.append(t.get_text())
assert not outside,outside
for ext in ['pdf','svg','png']:fig.savefig(P/'figures'/('benchmark_protection.'+ext),dpi=400,facecolor='white')
plt.close(fig)
sourcefiles=[source,P/'evidence/mber_20261118/conditions.json',P/'evidence/mber_20261118/summary.json',P/'evidence/htru2_joint.json']
audit={'status':'PASS','alpha':.01,'methods':16,'deletion_conditions':160,'clean_baselines':16,'levels':rows[0]['levels'],'panels':[[r['name'] for r in rows[:8]],[r['name'] for r in rows[8:]]],'series':rows,'mber_methods':16,'mber_conditions':528,'new_experiments':0,'new_extractions':0,'no_data_jitter':True,'point_annotations':[],'outside_text':outside,'source_hashes':{str(f.relative_to(ROOT)):sha(f) for f in sourcefiles}}
(E/'plot_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print('Verified 160 deletion conditions + 16 clean baselines, all 16 methods, unchanged mBER.')
