"""Render the same physical-scale figure in publication ink or revision ink."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
records=list(csv.DictReader((D/'data/figure3_cells.csv').open(encoding='utf-8-sig')))
assert len(records)==483
groups=[
 ('Classification','Macro-F1 loss (pp)', [('Dry Bean','LR','Bean LR'),('Dry Bean','HGB','Bean HGB'),('Dry Bean','SVM','Bean SVM'),('HTRU2','LR','HTRU2 LR'),('HTRU2','HGB','HTRU2 HGB'),('HTRU2','SVM','HTRU2 SVM')]),
 ('Forecast / reconstruction','Relative RMSE change (%)',[('Electricity','DeepAR','Electricity'),('Tourism','ETS','Tourism'),('SST','POD','SST')]),
 ('Marine heatwaves','Changed grid-days (%)',[(k,'Hobday',l) for k,l in [('NE_Pacific','NE Pacific'),('West_Mediterranean','W. Med.'),('GBR_nearby','GBR'),('Caribbean','Caribbean')]])]
for name,ink in [('clean','#171717'),('marked','#1041A0')]:
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.3,'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42})
 fig,axes=plt.subplots(1,3,figsize=(7.1,2.35),gridspec_kw={'width_ratios':[1.06,1.04,1]})
 fig.subplots_adjust(left=.115,right=.983,bottom=.27,top=.83,wspace=.86)
 for ax,(title,unit,rows) in zip(axes,groups):
  ax.set_title(title,fontsize=8.4,fontweight='bold',pad=7)
  for i,(ds,model,label) in enumerate(rows):
   for st,shift,mk in [('S1',-.13,'o'),('S2',.13,'s'),('S3',0,'D')]:
    vals=[float(r['performance']) for r in records if r['dataset']==ds and r['model']==model and r['stage']==st and r['status']=='admitted']
    if not vals:continue
    y=i+shift
    ax.plot([min(vals),max(vals)],[y,y],lw=1.0,color=ink,linestyle='--' if st=='S2' else '-')
    ax.plot(np.median(vals),y,marker=mk,ms=3.3,mec=ink,mfc='white' if st=='S2' else ink,color=ink)
  ax.set_ylim(len(rows)-.5,-.55);ax.set_yticks(range(len(rows)),[r[2] for r in rows]);ax.tick_params(axis='y',length=0,pad=3)
  ax.set_xlabel(unit,fontsize=7.2);ax.spines[['top','right','left']].set_visible(False);ax.axvline(0,ls=':',lw=.6,color=ink,zorder=0)
  ax.tick_params(axis='x',length=2);ax.margins(x=.065)
 handles=[Line2D([0],[0],color=ink,marker=mk,markersize=4,linestyle=ls,mfc=fill,lw=1) for mk,ls,fill in [('o','-',ink),('s','--','white'),('D','-',ink)]]
 fig.legend(handles,['S1  fixed model','S2  refitted model','S3  fixed program'],loc='lower center',bbox_to_anchor=(.53,0),ncol=3,frameon=False)
 fig.savefig(D/'figures'/f'utility_{name}.pdf');plt.close(fig)
