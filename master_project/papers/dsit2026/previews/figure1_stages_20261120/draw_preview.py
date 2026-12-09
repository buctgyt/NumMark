"""Standalone three-stage NumMark overview; publication files are read-only.

Dimensions are in typographic points. Only 9 pt headings and 8 pt labels
are used; all geometry and icons are exported as vectors.
"""
from pathlib import Path
import hashlib,json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Polygon,Arc,PathPatch
from matplotlib.path import Path as MPath

P=Path(__file__).resolve().parent; PAPER=P.parents[1]
protected=[PAPER/n for n in ['manuscript_content.json','manuscript_en.tex','manuscript_zh.tex','manuscript_en.pdf','manuscript_zh.pdf','figures/benchmark_framework.pdf','figures/benchmark_framework.png','plot_framework_terms.py']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
original={str(p):sha(p) for p in protected}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
GRAY='#475569'; GFILL='#F8FAFC'; BLUE='#0369A1'; BFILL='#F0F9FF'; ORANGE='#C2410C'; OFILL='#FFF7ED'; SOFT='#CBD5E1'
fig=plt.figure(figsize=(7.2,4.25),facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,518.4),ylim=(0,306));ax.axis('off')
texts=[];contained=[]

def txt(x,y,text,heading=False,color=GRAY,ha='center',rotation=0):
    t=ax.text(x,y,text,fontsize=9 if heading else 8,weight='bold' if heading else 'normal',
              color=color,ha=ha,va='center',rotation=rotation,linespacing=1.25,zorder=6)
    texts.append(t); return t

def panel(x,y,w,h,fill=GFILL,edge='none',lw=1.2,r=5):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fill,edgecolor=edge,lw=lw,zorder=1)
    ax.add_patch(p); return p

def rounded_path(points,r=4):
    vertices=[points[0]];codes=[MPath.MOVETO]
    for i in range(1,len(points)-1):
        a,b,c=points[i-1],points[i],points[i+1]
        dab=math.dist(a,b); dbc=math.dist(b,c); rad=min(r,dab/2,dbc/2)
        q=(b[0]+(a[0]-b[0])*rad/dab,b[1]+(a[1]-b[1])*rad/dab)
        z=(b[0]+(c[0]-b[0])*rad/dbc,b[1]+(c[1]-b[1])*rad/dbc)
        vertices += [q,b,z];codes += [MPath.LINETO,MPath.CURVE3,MPath.CURVE3]
    vertices.append(points[-1]);codes.append(MPath.LINETO)
    return MPath(vertices,codes)

def line(points,color=GRAY,arrow=True,dashed=False,lw=1.1,double=False):
    p=rounded_path(points)
    ax.add_patch(FancyArrowPatch(path=p,arrowstyle='<->' if double else '-|>' if arrow else '-',
        mutation_scale=7,lw=lw,color=color,linestyle=(0,(2.8,2.2)) if dashed else '-',zorder=3))

def table_icon(cx,cy):
    ax.add_patch(Rectangle((cx-10,cy-7),20,14,facecolor='white',edgecolor=GRAY,lw=.85,zorder=3))
    ax.add_patch(Rectangle((cx-10,cy+2),20,5,facecolor='#DCE5EE',edgecolor='none',zorder=3))
    for x in [cx-3.3,cx+3.3]:ax.plot([x,x],[cy-7,cy+7],color=GRAY,lw=.7,zorder=4)
    for y in [cy-2.4,cy+2.3]:ax.plot([cx-10,cx+10],[y,y],color=GRAY,lw=.7,zorder=4)

def temporal_icon(cx,cy):
    ax.plot([cx-10,cx-10,cx+10],[cy+7,cy-7,cy-7],color=GRAY,lw=.85,zorder=3)
    ax.plot([cx-9,cx-6,cx-3,cx,cx+3,cx+6,cx+9],[cy-3,cy+1,cy-2,cy+5,cy+1,cy+3,cy+6],color=GRAY,lw=1.15,zorder=4)

def grid_icon(cx,cy):
    for i in range(4):
        for j in range(4):
            color=['#E6EDF3','#C2D0DC','#8BA2B5','#526F86'][(i+2*j)%4]
            ax.add_patch(Rectangle((cx-9+i*4.5,cy-8+j*4.5),4.2,4.2,facecolor=color,edgecolor='white',lw=.3,zorder=3))

def model_icon(x,y,refresh=False):
    # A small fitted model with either a lock or a refitting arrow.
    nodes=[(x-5,y+3),(x-5,y-4),(x+3,y)]
    for a,b in [(nodes[0],nodes[2]),(nodes[1],nodes[2])]:ax.plot([a[0],b[0]],[a[1],b[1]],color=BLUE,lw=.9,zorder=4)
    for nx,ny in nodes:ax.add_patch(plt.Circle((nx,ny),1.8,color=BLUE,zorder=5))
    if refresh:
        ax.add_patch(Arc((x,y),19,19,theta1=30,theta2=315,color=BLUE,lw=1.1,zorder=4))
        ax.add_patch(Polygon([(x+7.2,y-6.5),(x+4.3,y-6.8),(x+7,y-3.3)],facecolor=BLUE,zorder=4))
    else:
        ax.add_patch(Arc((x+5,y+7),6,7,theta1=0,theta2=180,color=BLUE,lw=1,zorder=4))
        ax.add_patch(Rectangle((x+2,y+2),6,6,facecolor=BFILL,edgecolor=BLUE,lw=.9,zorder=5))

def domain_icon(x,y):
    for dy in [-3,2]:
        xx=[x-8+i*.8 for i in range(21)]
        yy=[y+dy+1.8*math.sin((v-x)*.55) for v in xx]
        ax.plot(xx,yy,color=BLUE,lw=1,zorder=4)
    ax.plot([x-8,x-8,x+8],[y+8,y-7,y-7],color=BLUE,lw=.75,zorder=4)

# Three aligned stage containers, approximately 25 / 43 / 30 percent wide.
for x,w in [(1,128),(137,216),(361,156)]:panel(x,4,w,298,GFILL)
txt(65,289,'Embedding & distortion',True)
txt(245,289,'Evaluation protocol',True)
txt(439,289,'Metrics & baselines',True)

# Stage 1: carrier preparation and the registered constraints.
p=panel(23,219,98,55,'white',SOFT,r=4)
txt(72,261,r'Original data $X$',True)
for cx,fn,name in [(39,table_icon,'Table'),(72,temporal_icon,'Time'),(105,grid_icon,'Grid')]:
    fn(cx,242);txt(cx,226,name)
line([(72,219),(72,202)])
p=panel(23,116,98,86,'white',GRAY,r=4)
t=txt(72,185,'Watermark\nadapter',True);contained.append((t,p))
t=txt(72,165,r'Message $m$, key, $\alpha$');contained.append((t,p))
t=txt(72,153,'Carrier constraints');contained.append((t,p))
t=txt(72,141,r'Reference scale $s_j$');contained.append((t,p))
t=txt(72,126,r'$|X^w_{ij}-X_{ij}|\leq\alpha s_j$');contained.append((t,p))
line([(72,116),(72,103)])
p=panel(23,67,98,36,'white',GRAY,r=4)
txt(72,91,'Saved carrier',True)
txt(72,77,r'$X^w$')
# The distortion reference stays local to Stage 1.
line([(23,246),(15,246),(15,85),(23,85)],GRAY,double=True,lw=.9)
txt(7,166,r'$\mathrm{NRMSE}_X$',rotation=90)

# The same saved carrier enters two independent paths.
line([(121,85),(132,85),(132,241),(151,241)],GRAY)
line([(132,163),(151,163)],BLUE)
ax.plot(132,163,'o',color=GRAY,ms=2.5,zorder=4)

# Stage 2, protection: attacks and native extraction; scoring appears once.
panel(143,206,204,69,OFILL)
txt(150,263,'Protection · attacked',True,ORANGE,ha='left')
txt(185,241,'Attacks',True,ORANGE)
txt(185,226,'Noise · deletion')
txt(185,214,'Quant. · retention')
line([(216,241),(257,241)],ORANGE)
txt(292,241,'Extraction',True,ORANGE)
txt(292,225,'Receiver info')
line([(327,241),(367,241)],ORANGE)

# Stage 2, utility: a true serial filter with an explicit rejected branch.
panel(143,17,204,184,BFILL)
txt(150,193,'Utility · unattacked',True,BLUE,ha='left')
# A hexagonal filter, unlike the surrounding scenario cards.
ax.add_patch(Polygon([(151,163),(161,185),(328,185),(338,163),(328,142),(161,142)],
                     closed=True,facecolor='white',edgecolor=BLUE,lw=1.2,zorder=2))
txt(244,175,'Clean gate',True,BLUE)
txt(244,161,'BER = 0 · complete embedding')
txt(244,149,'Carrier constraints satisfied')
line([(310,185),(310,188)],GRAY)
txt(300,194,'Fail: protection log')
line([(244,142),(244,136),(152,136),(152,40.5)],BLUE,arrow=False)
txt(205,136,'Pass',color=BLUE).set_bbox(dict(facecolor=BFILL,edgecolor='none',pad=1.8))

scenario_centers={}
for tag,y,title,body,icon in [
 ('S1',96,'S1  Model input','Watermarked inputs → fixed model',lambda x,y:model_icon(x,y,False)),
 ('S2',61,'S2  Training input',r'Refit on $X^w$; clean evaluation',lambda x,y:model_icon(x,y,True)),
 ('S3',26,'S3  Fixed-domain',r'Watermarked obs. → rules + ref.',domain_icon),
]:
    p=panel(162,y,178,29,'white','#B6D2E2',lw=1.1,r=4)
    icon(176,y+14.5)
    t1=txt(192,y+21,title,True,BLUE,ha='left')
    t2=txt(192,y+8,body,ha='left')
    contained.extend([(t1,p),(t2,p)])
    cy=y+14.5;scenario_centers[tag]=cy
    line([(152,cy),(162,cy)],BLUE)

# Two separate directed routes. The S3 line never joins the performance bus.
line([(340,110.5),(348,110.5)],BLUE,arrow=False)
line([(340,75.5),(348,75.5),(348,117),(367,117)],BLUE)
line([(348,89),(356,89),(356,57.5),(367,57.5)],BLUE)
line([(340,40.5),(356,40.5),(356,57.5)],BLUE)

# Stage 3: nearby baseline references replace the perimeter-spanning line.
p=panel(367,206,144,69,'white',ORANGE,r=4)
txt(439,261,'Protection robustness',True,ORANGE)
txt(439,242,r'$\mathrm{BER}(\hat m,m)$ · mBER')
txt(439,226,r'Original $m$: scoring only')
txt(439,214,'Equal weight per attack type')

p=panel(367,151,144,42,'white',SOFT,r=4)
txt(439,179,'Original-data baseline',True)
txt(439,164,'Outputs and task scores')

p=panel(367,96,144,42,'white',BLUE,r=4)
txt(439,127,'Task performance',True,BLUE)
txt(439,113,r'S1, S2 · fixed targets $y$')
txt(439,101,r'$\Delta F1,\;\Delta E$')
line([(439,151),(439,138)],GRAY,dashed=True,lw=.9)

p=panel(367,26,144,48,'white',BLUE,r=4)
txt(439,63,'Output preservation',True,BLUE)
txt(439,49,r'S1–S3 · output vs baseline')
txt(439,35,'Decisions · RMSE · events')
line([(503,151),(514,151),(514,80),(502,80),(502,74)],GRAY,dashed=True,lw=.9)

# Content topology check independent of how the paths are rendered.
graph={
 'carrier':['attacks','gate'], 'attacks':['extract'], 'extract':['robustness'],
 'gate':['S1','S2','S3','rejection'], 'S1':['performance','preservation'],
 'S2':['performance','preservation'], 'S3':['preservation'],
 'rejection':['protection_log'], 'baseline':['performance','preservation'],
}
def reachable(start,blocked=()):
    todo=[start];seen=set()
    while todo:
        n=todo.pop()
        if n in seen or n in blocked:continue
        seen.add(n);todo.extend(graph.get(n,()))
    return seen
assert 'performance' not in reachable('S3')
assert {'performance','preservation'}<=reachable('S1') & reachable('S2')
assert not {'S1','S2','S3'} & reachable('carrier',blocked=['gate'])
assert not {'performance','preservation'} & reachable('rejection')
fig.canvas.draw();renderer=fig.canvas.get_renderer()
outside=[];overflows=[]
for t in texts:
    b=t.get_window_extent(renderer)
    if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:outside.append(t.get_text())
for t,p in contained:
    b=t.get_window_extent(renderer);pb=p.get_window_extent(renderer)
    if b.x0<pb.x0 or b.x1>pb.x1 or b.y0<pb.y0 or b.y1>pb.y1:overflows.append((t.get_text(),b.x1-pb.x1))
assert not outside,outside
assert not overflows,overflows
for ext in ['png','pdf','svg']:
    fig.savefig(P/f'figure1_stage_preview.{ext}',dpi=320,facecolor='white')
plt.close(fig)
assert original=={str(p):sha(p) for p in protected}
(P/'verification.json').write_text(json.dumps({'status':'PASS','preview_only':True,'font_sizes_pt':[8,9],
    'no_text_outside_canvas':not outside,'no_scenario_text_overflow':not overflows,
    'S3_reaches_task_performance':False,'utility_requires_gate':True,'rejected_conditions_have_no_utility':True,
    'paper_files_unchanged':original,'new_experiments':0},ensure_ascii=False,indent=2)+'\n')
print(P/'figure1_stage_preview.png')
