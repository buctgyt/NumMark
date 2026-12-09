"""Standalone Figure 1 proposal. Does not update the manuscript or its figures."""
from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
P=Path(__file__).resolve().parent
PAPER=P.parents[1]
PROTECTED=[PAPER/n for n in ['manuscript_content.json','manuscript_en.tex','manuscript_zh.tex','manuscript_en.pdf','manuscript_zh.pdf','figures/benchmark_framework.pdf','figures/benchmark_framework.png','plot_framework_terms.py']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
before={str(p):sha(p) for p in PROTECTED}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.4,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
INK='#243746'; MUTED='#607080'; BLUE='#285B7F'; WARM='#985229'; LINE='#CCD8E0'
fig=plt.figure(figsize=(7.2,3.65),facecolor='white')
ax=fig.add_axes([.015,.015,.97,.97]);ax.set(xlim=(0,12),ylim=(0,6));ax.axis('off')
texts=[];inside=[]
def txt(x,y,s,size=8.4,color=INK,weight='normal',ha='center'):
 t=ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,weight=weight,linespacing=1.35,zorder=4);texts.append(t);return t

def card(x,y,w,h,fill='white',edge=LINE,lw=.6,r=.08):
 patch=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fill,edgecolor=edge,linewidth=lw,zorder=1)
 ax.add_patch(patch);return patch

def arrow(points,color=MUTED,head=True,lw=.8):
 if len(points)>2:
  xs,ys=zip(*points[:-1]);ax.plot(xs,ys,color=color,lw=lw,zorder=2)
 ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>' if head else '-',mutation_scale=7,lw=lw,color=color,shrinkA=0,shrinkB=0,zorder=2))

# A compact entry ribbon. The saved carrier is the shared input to both branches.
for x,w,title in [(.05,1.7,'Original\ndata'),(2.08,1.8,'Watermark\nadapter'),(4.2,1.9,'Watermarked\ndata')]:
 card(x,4.82,w,.78,fill='#F0F3F6',edge='none',r=.09)
 txt(x+w/2,5.21,title,8.4,weight='normal')
arrow([(1.75,5.21),(2.08,5.21)])
arrow([(3.88,5.21),(4.2,5.21)])
# Distortion belongs to the original/watermarked pair, not to the attacks.
ax.plot([.9,.9,5.15,5.15],[4.82,4.59,4.59,4.82],lw=.6,color=LINE,zorder=0)
txt(2.98,4.59,'Input distortion · NRMSE',7.4,MUTED).set_bbox(dict(facecolor='white',edgecolor='none',pad=2))

# The short protection route stays in one horizontal band.
card(6.48,4.67,5.45,1.2,fill='#FCF3EC',edge='none',r=.12)
txt(6.72,5.63,'Protection evaluation',9,WARM,'bold','left')
txt(7.18,5.16,'Attack',8.1)
txt(8.9,5.16,'Extract',8.1)
txt(11.0,5.16,'BER · mBER',8.3,WARM,'bold')
arrow([(7.65,5.16),(8.35,5.16)],WARM)
arrow([(9.46,5.16),(10.21,5.16)],WARM)
txt(10.85,4.86,'vs original message',6.9,MUTED)
arrow([(6.1,5.21),(6.48,5.21)],WARM)

# Utility: admission, parallel scenarios, and two distinct comparisons.
card(.05,.10,11.88,4.05,fill='#F3F7FA',edge='none',r=.12)
txt(.31,3.85,'Utility evaluation',9.4,BLUE,'bold','left')
txt(.31,3.55,'Unattacked data',7.3,MUTED,ha='left')
card(3.91,3.51,2.48,.56,fill='white',edge='#AFC3D1',r=.09)
txt(5.15,3.79,'Clean gate passed',8.1,BLUE,weight='normal')
# The vertical path originates at the saved watermarked data.
arrow([(5.8,4.82),(5.8,4.36),(5.15,4.36),(5.15,4.07)],BLUE)
arrow([(5.15,3.51),(5.15,3.34)],BLUE,head=False)
ax.plot([2.12,9.88],[3.34,3.34],lw=.7,color='#91A9BA',zorder=2)

xs=[.31,4.19,8.07]; centers=[2.12,6.0,9.88]
scenarios=[
 ('S1','Model input','Fixed fitted model','Watermarked evaluation inputs'),
 ('S2','Training input','Refit on watermarked data','Evaluate on clean inputs'),
 ('S3','Fixed-domain computation','Fixed rules and historical reference','Watermarked observations')]
for x,c,(tag,title,line1,line2) in zip(xs,centers,scenarios):
 arrow([(c,3.34),(c,3.12)],BLUE)
 patch=card(x,1.92,3.62,1.2,edge='#D5E0E7',r=.07)
 card(x+.13,2.70,.43,.28,fill='#E1ECF3',edge='none',r=.04)
 txt(x+.345,2.84,tag,7.4,BLUE,'bold')
 txt(x+.62,2.84,title,7.8,BLUE,'bold','left')
 txt(c,2.46,line1,7.2)
 txt(c,2.16,line2,7.2,MUTED)
 for t in texts[-4:]:inside.append((t,patch))

# S1 and S2 feed both comparisons; S3 feeds preservation only.
# Small directed routes prevent the shared-metric ambiguity of the old figure.
arrow([(2.12,1.92),(2.12,1.70),(6.0,1.70)],BLUE,head=False)
arrow([(6.0,1.92),(6.0,1.70)],BLUE,head=False)
arrow([(3.99,1.70),(3.99,1.43)],BLUE)
arrow([(6.0,1.70),(7.96,1.70),(7.96,1.43)],BLUE)
arrow([(9.88,1.92),(9.88,1.43)],BLUE)

card(.31,.35,5.38,1.08,edge='none',r=.07)
txt(.52,1.19,'Task performance',8.7,BLUE,'bold','left')
txt(5.46,1.19,'S1 · S2',7.0,MUTED,ha='right')
txt(.52,.84,'Score against fixed targets; compare with baseline',7.3,ha='left')
txt(.52,.53,'Macro-F1 loss  ·  Relative RMSE change',7.3,MUTED,ha='left')
card(6.25,.35,5.42,1.08,edge='none',r=.07)
txt(6.46,1.19,'Output preservation',8.7,BLUE,'bold','left')
txt(11.44,1.19,'S1–S3',7.0,MUTED,ha='right')
txt(6.46,.84,'Compare outputs with the original-data baseline',7.3,ha='left')
txt(6.46,.53,'Label / event membership changes  ·  Output RMSE',7.3,MUTED,ha='left')

fig.canvas.draw();renderer=fig.canvas.get_renderer();outside=[];overflow=[]
for t in texts:
 b=t.get_window_extent(renderer)
 if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:outside.append(t.get_text())
for t,p in inside:
 b=t.get_window_extent(renderer);pb=p.get_window_extent(renderer)
 if b.x0<pb.x0+1 or b.x1>pb.x1-1 or b.y0<pb.y0+1 or b.y1>pb.y1-1:overflow.append((t.get_text(), b.x1-pb.x1, pb.x0-b.x0))
assert not outside, outside
assert not overflow, overflow
for ext in ['png','pdf','svg']:
 fig.savefig(P/f'figure1_preview.{ext}',dpi=320,bbox_inches='tight',pad_inches=.04,facecolor='white')
assert before=={str(p):sha(p) for p in PROTECTED}
(P/'preview_check.json').write_text(json.dumps({'status':'PASS','text_outside_canvas':outside,'scenario_text_overflow':overflow,'paper_files_unchanged':before,'preview_only':True,'new_experiments':0},indent=2)+'\n')
print(P/'figure1_preview.png')
