"""One fixed-alpha utility figure; only reads frozen scores, never runs experiments.
Style: figures4papers heatmap conventions; English MHW panel follows PPT page 8.
"""
from pathlib import Path
import json,csv,hashlib,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize,TwoSlopeNorm
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
P=Path(__file__).resolve().parent; OUT=P/'evidence/utility_figure_20261119';OUT.mkdir(exist_ok=True)
SOURCES={}
def read(name):
 p=P/name;SOURCES[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 return list(csv.DictReader(p.open(encoding='utf-8-sig'))) if p.suffix=='.csv' else json.loads(p.read_text())
classes=read('supplement/S2_classification_current.csv')
registered=read('evidence/comparison_20261117/classification_conditions.json')
continuous=read('evidence/tourism_ets_20261119/fixed_alpha_matrix.json')
methods=[x['method'] for x in continuous]+['GAHSW','SCPW','Medical-CP']
assert len(methods)==len(set(methods))==23
reg={(x['dataset'],x['stage'],x['method']):x for x in registered if x['alpha']==.01}
cs={(x['Dataset'],x['Use'],x['Algorithm'],x['Model']):x for x in classes if float(x['Alpha'])==.01}
ct={x['method']:x for x in continuous}
cols=[]
for stage in ['S1','S2']:
 for ds in ['Dry Bean','HTRU2']:
  for model in ['LR','HGB','SVM']:cols.append(dict(stage=stage,dataset=ds,model=model,kind='classification',tick=model))
 for ds in ['Electricity','Tourism']+(['SST'] if stage=='S1' else []):cols.append(dict(stage=stage,dataset=ds,model={'SST':'POD','Tourism':'ETS','Electricity':'DeepAR'}[ds],kind='continuous',tick={'Electricity':'E','Tourism':'T','SST':'SST'}[ds]))
for region,short in [('NE_Pacific','NEP'),('West_Mediterranean','WM'),('GBR_nearby','GBR'),('Caribbean','CAR')]:cols.append(dict(stage='S3',dataset=region,model='Hobday',kind='event',tick=short))
def cell(method,c):
 if c['kind']=='classification':
  k=(c['dataset'],c['stage'],method)
  if k not in reg:return {'status':'not_evaluated'}
  r=reg[k]
  if not r['admitted']:
   assert (*k,c['model']) not in cs
   return {'status':'excluded'}
  r=cs[(*k,c['model'])]
  return dict(status='admitted',performance=float(r['F1_loss_pp']),output=float(r['Changed_percent']))
 if method not in ct:return {'status':'not_evaluated'}
 if c['kind']=='event':
  v=ct[method]['mhw']['regions'][c['dataset']]
  return {'status':'excluded'} if v is None else dict(status='admitted',performance=v,output=v)
 k='sst' if c['dataset']=='SST' else c['dataset'].lower()+'_'+c['stage'];r=ct[method][k]
 return {'status':'excluded'} if not r['admitted'] else dict(status='admitted',performance=r['relative'],output=r['output_rmse'])
records=[dict(method=m,alpha=.01,**c,**cell(m,c)) for m in methods for c in cols]
assert sum(x['status']=='admitted' for x in records)==321
assert sum(x['status']=='admitted' and x['kind']!='event' for x in records)==260
# No omitted algorithm and no seed repetition: one saved score per plotted cell.
assert len({(x['method'],x['stage'],x['dataset'],x['model']) for x in records})==len(records)
plt.rcParams.update({'font.family':['DejaVu Sans'],'font.size':8,'axes.linewidth':.7,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none'})
DIVERGE=LinearSegmentedColormap.from_list('benefit_loss',['#42949E','#FFFFFF','#B64342'])
BLUE=LinearSegmentedColormap.from_list('preservation',['#FFFFFF','#A8CDE4','#0F4D92'])
scales={'f1':(DIVERGE,TwoSlopeNorm(vmin=-.4,vcenter=0,vmax=.4)), 'error':(DIVERGE,TwoSlopeNorm(vmin=-6,vcenter=0,vmax=6)), 'event':(BLUE,Normalize(0,.9)), 'decision':(BLUE,Normalize(0,2.5)), 'Electricity':(BLUE,Normalize(0,80)), 'Tourism':(BLUE,Normalize(0,400)), 'SST':(BLUE,Normalize(0,.035))}
for x in records:
 if x['status']=='admitted':
  key='f1' if x['kind']=='classification' else 'event' if x['kind']=='event' else 'error'
  assert scales[key][1].vmin<=x['performance']<=scales[key][1].vmax,(x,key)
  key='decision' if x['kind']=='classification' else 'event' if x['kind']=='event' else x['dataset']
  assert scales[key][1].vmin<=x['output']<=scales[key][1].vmax,(x,key)
# Compact view: keep task performance and S3 event preservation; output ranges stay in text.
# All-excluded rows contain no utility value and are identified explicitly in the manuscript.
omitted=['Sion','Shehab','Zhou2007','Sardroudi2010']
assert all(x['status']=='excluded' for x in records if x['method'] in omitted)
displayed=[m for m in methods if m not in omitted]
fig=plt.figure(figsize=(7.16,4.15),facecolor='white')
ax=fig.add_axes([.175,.235,.815,.595]);n=len(cols)
ax.set(xlim=(-.5,n-.5),ylim=(len(displayed)-.5,-.5))
ax.set_xticks(range(n),[c['tick'] for c in cols]);ax.xaxis.tick_top();ax.tick_params(axis='x',length=0,pad=2,labelsize=7.5)
ax.set_yticks(range(len(displayed)),[m.replace('Farfoura-rowwise','Farfoura-rw') for m in displayed]);ax.tick_params(axis='y',length=0,pad=3,labelsize=8)
for spine in ax.spines.values():spine.set_visible(False)
for i,m in enumerate(displayed):
 for k,c in enumerate(cols):
  x=cell(m,c);status=x['status']
  if status=='admitted':
   key='f1' if c['kind']=='classification' else 'event' if c['kind']=='event' else 'error'
   cmap,norm=scales[key];color=cmap(norm(x['performance']))
  else:color='#E0E0E0' if status=='excluded' else '#F6F6F6'
  ax.add_patch(Rectangle((k-.5,i-.5),1,1,fc=color,ec='#DDDDDD',lw=.25))
  if status!='admitted':ax.text(k,i,'×' if status=='excluded' else '·',ha='center',va='center',fontsize=8,color='#666666')
for stage in ['S1','S2','S3']:
 ids=[i for i,c in enumerate(cols) if c['stage']==stage];lo,hi=min(ids),max(ids)
 title={'S1':'S1  Model input','S2':'S2  Training input','S3':'S3  Fixed-domain\ncomputation'}[stage]
 ax.text((lo+hi)/2,-4.2 if stage!='S3' else -4.5,title,ha='center',va='center',fontsize=8,fontweight='bold',clip_on=False)
 ax.plot([lo-.5,hi+.5],[-3.25,-3.25],lw=.9,color='#222222',clip_on=False)
 if lo:ax.axvline(lo-.5,lw=1.2,color='#222222')
groups=[]
for k,c in enumerate(cols):
 g=(c['stage'],c['dataset'] if c['kind']=='classification' else 'Continuous' if c['kind']=='continuous' else 'Marine heatwave')
 if not groups or groups[-1][0]!=g:groups.append([g,[k]])
 else:groups[-1][1].append(k)
for (stage,name),ids in groups:
 ax.text(sum(ids)/len(ids),-2.0,name,ha='center',va='center',fontsize=7.5,clip_on=False)
 if min(ids):ax.axvline(min(ids)-.5,lw=.65,color='#555555')
for x,key,label,ticks in [(.175,'f1','Macro-F1 loss (pp)',[-.4,0,.4]),(.46,'error','Relative RMSE change (%)',[-6,0,6]),(.745,'event','Event membership change (%)',[0,.45,.9])]:
 cmap,norm=scales[key];ca=fig.add_axes([x,.117,.235,.018]);cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=ca,orientation='horizontal',ticks=ticks,format=FuncFormatter(lambda v,pos:f'{v:g}'))
 cb.ax.tick_params(labelsize=7.5,length=2,pad=1);cb.outline.set_linewidth(.4);ca.set_title(label,fontsize=7.5,pad=5)
fig.text(.015,.045,'×  Excluded by clean gate     ·  Not evaluated     E: Electricity (DeepAR); T: Tourism (ETS)',fontsize=7.5)
fig.text(.015,.008,'NEP: NE Pacific; WM: W Mediterranean; GBR: Great Barrier Reef; CAR: Caribbean.',fontsize=7.5)
layout=[{'metric':'performance_and_event_preservation','columns':cols,'methods':displayed,'omitted_all_excluded':omitted}]
fig.canvas.draw()
# Text stays within the exported figure; annotation values and styles are not recomputed scores.
rend=fig.canvas.get_renderer();outside=[]
for t in fig.findobj(matplotlib.text.Text):
 if t.get_visible() and t.get_text():
  bb=t.get_window_extent(rend)
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5:outside.append(t.get_text())
assert not outside,outside
for ext in ['pdf','svg','png']:fig.savefig(P/'figures'/('benchmark_utility_scenarios.'+ext),dpi=400,facecolor='white')
plt.close(fig)
(OUT/'cells.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
with (OUT/'cells.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['method','alpha','stage','dataset','model','kind','tick','status','performance','output']);w.writeheader();w.writerows(records)
(OUT/'verification.json').write_text(json.dumps({'status':'PASS','alpha':.01,'methods':methods,'performance_cells':321,'output_cells':0,'retained_output_values_in_audit':260,'displayed_methods':displayed,'omitted_all_excluded':omitted,'new_experiments':0,'outside_text':outside,'layout':layout,'source_hashes':SOURCES,'style_reference':'https://github.com/ChenLiu-1996/figures4papers/tree/main/figure_RNAGenScape','ppt_reference':'reports/rp1_ppt_delivery_20261118_v16/已取得的阶段性成果_10页汇报版_08.png'},ensure_ascii=False,indent=2)+'\n')
print('Rendered compact 19-row utility view; 321 performance/event values, alpha=0.01; four all-excluded rows named in text.')
