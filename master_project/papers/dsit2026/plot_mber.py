"""Plot existing PPT mBER scores; no embedding, extraction, attacks, or training."""
from pathlib import Path
from fractions import Fraction
import json,hashlib,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent;ROOT=P.parents[1];E=P/'evidence/mber_20261118';E.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
paths=['reports/rp1_htru2_mber_20261118_v1/'+n for n in ['summary.json','conditions.json','verification.json','source_hashes.json']]+['configs/rp1/htru2_mber_v1.json']
hashes={}
for f in paths:
 src=ROOT/f;hashes[f]=sha(src);dest=E/src.name
 if dest.exists():assert sha(dest)==sha(src)
 else:shutil.copy2(src,dest)
summary=read(E/'summary.json');conditions=read(E/'conditions.json');protocol=read(E/'htru2_mber_v1.json')
assert read(E/'verification.json')['status']=='PASS'
# Existing source manifest includes mutable research-table metadata; only original attack records are needed here.
for f in ['reports/rp1_htru2_deletion_extension_20261117_v1/main_results.json','reports/rp1_htru2_contiguous_retention_20261117_v1/results.json']:
 assert sha(ROOT/f)==read(E/'source_hashes.json')[f];hashes[f]=sha(ROOT/f)
profiles=read(P/'evidence/htru2_joint.json');names={r['method']:r['name'] for r in profiles}
rows=[r for r in summary if not r['zero']];assert set(names)=={r['method'] for r in rows}
for r in rows:
 means=[]
 for attack,grid in protocol['attack_grids'].items():
  ss=[v for v in conditions if v['method']==r['method'] and v['attack']==attack]
  assert len(ss)==len(grid) and {v['level'] for v in ss}==set(grid)
  for v in ss:assert float(Fraction(v['errors'],v['information_bits']))==v['ber']
  mu=sum((Fraction(v['errors'],v['information_bits']) for v in ss),Fraction())/len(ss)
  assert abs(float(mu)-r['means'][attack])<1e-14;means.append(mu)
 assert sum(means,Fraction())/4==Fraction(r['exact_mBER'])
 assert abs(float(sum(means,Fraction())/4)-r['mBER'])<1e-14
 assert next(v for v in profiles if v['method']==r['method'])['information_bits']==r['information_bits']
rows=sorted(rows,key=lambda r:r['mBER'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(3.5,3.55));fig.subplots_adjust(left=.32,right=.985,bottom=.13,top=.98)
y=np.arange(len(rows));v=[r['mBER'] for r in rows]
ax.barh(y,v,height=.65,color='#447FA7');ax.invert_yaxis()
ax.set_yticks(y,[names[r['method']].replace('Farfoura-rowwise','Farfoura-rw') for r in rows]);ax.tick_params(axis='y',length=0,pad=3,labelsize=8)
ax.set(xlim=(0,.445),xticks=[0,.1,.2,.3,.4],xlabel='mBER (lower is better)');ax.grid(axis='x',color='#E4E9EF',lw=.6);ax.set_axisbelow(True)
ax.spines['left'].set_visible(False);ax.spines['bottom'].set_linewidth(.6)
for i,x in enumerate(v):ax.text(x+.006,i,f'{x:.3f}',ha='left',va='center',fontsize=7.5)
fig.canvas.draw();outside=[]
for t in fig.findobj(matplotlib.text.Text):
 if t.get_visible() and t.get_text():
  bb=t.get_window_extent(fig.canvas.get_renderer())
  if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5:outside.append(t.get_text())
assert not outside,outside
for ext in ['pdf','svg','png']:fig.savefig(P/'figures'/('benchmark_mber.'+ext),dpi=400,facecolor='white')
plt.close(fig)
(E/'source_manifest.json').write_text(json.dumps(hashes,indent=2)+'\n')
(E/'plot_audit.json').write_text(json.dumps({'status':'PASS','methods':16,'conditions':528,'per_method':33,'K':4,'N_k':[10,7,7,9],'alpha':.01,'rows':[dict(name=names[r['method']],**r) for r in rows],'new_experiments':0,'new_extractions':0,'outside_text':outside},ensure_ascii=False,indent=2)+'\n')
print('mBER: 16 methods, 528 saved conditions, four equally weighted attack families.')
