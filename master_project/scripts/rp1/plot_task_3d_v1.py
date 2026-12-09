"""3D views of existing task scores; no change to metrics or ranking."""
from pathlib import Path
import csv
import json
import hashlib
import base64
import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_task_ranking_v1'
with (OUT/'matrix_values.csv').open(encoding='utf-8-sig') as f:
    rows = list(csv.DictReader(f))
methods = list(dict.fromkeys(r['method'] for r in rows))
datasets = list(dict.fromkeys(r['dataset'] for r in rows))
names = {r['dataset']: r['dataset_name'] for r in rows}
names['D25'] = 'DEM Terrain'
short = lambda s: s.replace('-adapted', '').replace('-numeric', '').replace('-relational', '').replace('-BCH-core', '-BCH')
data = [dict(x=methods.index(r['method']), y=datasets.index(r['dataset']),
             score=float(r['relative_rank_score']), delta=float(r['mean_signed_change']),
             loss=float(r['mean_degradation']), metric=r['primary_metric'],
             method=r['method'], dataset=r['dataset'], name=names[r['dataset']],
             bits=int(r['message_bits']), modified=float(r['modified_fraction_mean'])) for r in rows]
assert len(data) == 529 and all(0 <= r['score'] <= 100 for r in data)
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(19, 12.4), facecolor='white')
ax = fig.add_axes([.015, .28, .78, .66], projection='3d')
x = np.array([r['x'] for r in data]); y = np.array([r['y'] for r in data]); z = np.array([r['score'] for r in data])
cmap = plt.get_cmap('viridis'); norm = Normalize(0, 100)
ax.bar3d(x-.30, y-.30, np.zeros_like(z), .60, .60, z,
         color=cmap(norm(z)), edgecolor=(.1,.2,.3,.18), linewidth=.15, shade=True)
# A zero score is a visible base marker, never an invented positive-height bar.
zero = z == 0
ax.scatter(x[zero], y[zero], np.zeros(zero.sum()), c=[cmap(0.)], s=9, depthshade=False)
present = {(r['x'],r['y']) for r in data}
missing = [(i,j) for i in range(29) for j in range(22) if (i,j) not in present]
ax.scatter([p[0] for p in missing], [p[1] for p in missing], np.zeros(len(missing)),
           c='#aeb8c2', marker='x', s=7, linewidths=.5, depthshade=False)
ax.set(xlim=(-.8,28.8), ylim=(-.8,21.8), zlim=(0,105),
       xticks=np.arange(29), yticks=np.arange(22), zticks=[0,25,50,75,100],
       xticklabels=[f'M{i+1:02}' for i in range(29)], yticklabels=datasets,
       xlabel='Watermark method', ylabel='Dataset', zlabel='Relative task-degradation rank score')
ax.tick_params(axis='x', labelsize=7, pad=0, labelrotation=65)
ax.tick_params(axis='y', labelsize=7, pad=0)
ax.set_box_aspect((29,22,13)); ax.view_init(elev=28, azim=-57)
for a in [ax.xaxis,ax.yaxis,ax.zaxis]:
    a.pane.fill=False
    a._axinfo['grid'].update(color=(.65,.7,.75,.22), linewidth=.5)
cax = fig.add_axes([.80,.38,.013,.39])
fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,label='Lower = less degradation within the dataset')
cax.yaxis.set_label_position('left')
fig.text(.035,.965,'Task impact across 29 watermark methods and 22 datasets',fontsize=20,weight='bold')
fig.text(.035,.935,'X: watermark method   |   Y: dataset   |   Z: relative rank score (0–100)',fontsize=12,color='#425466')
fig.text(.835,.855,'DATASETS',fontsize=10,weight='bold')
for i,d in enumerate(datasets):
    fig.text(.835,.83-i*.023,f'{d}  {names[d]}',fontsize=8.3,color='#334155')
fig.text(.04,.24,'METHODS  (M01–M21: complete coverage; M22–M29: partial coverage)',fontsize=10,weight='bold')
for i,m in enumerate(methods):
    col=i//10; row=i%10
    fig.text(.04+col*.30,.215-row*.016,f'M{i+1:02}  {short(m)}',fontsize=8.8,color='#334155')
fig.text(.04,.025,'Height is relative rank, not % task loss. Ties share ranks; an all-tied row scores 50. Grey x = NA; a base dot = score 0.\n'
         'Existing BER=0 configurations; original validation tasks; no attack. Use the interactive view to inspect occluded bars.',fontsize=9,color='#526274')
for ext in ['png','pdf']:
    fig.savefig(OUT/f'04_task_impact_3d.{ext}',dpi=180,facecolor='white')
plt.close(fig)

payload = json.dumps(dict(data=data, methods=methods, datasets=datasets, names=names), ensure_ascii=False)
html = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RP1｜三维任务影响图</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fb;color:#172b42;font:14px system-ui,sans-serif}header{padding:24px 30px 14px}h1{font-size:24px;margin:0 0 9px}p{line-height:1.65;margin:6px 0;color:#53667c}.layout{display:grid;grid-template-columns:minmax(600px,1fr) 290px;gap:14px;padding:0 24px 20px}.plot,.side{background:white;border:1px solid #dce5ef;border-radius:12px}.tools{padding:13px 18px;border-bottom:1px solid #e8eef5;display:flex;gap:14px;flex-wrap:wrap;align-items:center}select,button{font:inherit;padding:6px;border:1px solid #cad6e3;border-radius:5px;background:white;color:#263d54}canvas{display:block;width:100%;height:690px;touch-action:none;cursor:grab}.side{padding:16px;max-height:790px;overflow:auto}.side h2{font-size:15px;margin:0 0 10px}.side div{padding:4px 0;font-size:12px}.badge{color:#6d8096;font-size:12px}.tip{position:fixed;display:none;pointer-events:none;z-index:5;background:#102237ed;color:white;padding:12px 15px;border-radius:9px;font-size:12px;line-height:1.8;max-width:370px}.foot{padding:0 24px 24px}.legend{height:10px;background:linear-gradient(90deg,#19325c,#207f98,#58b799,#e7d75a);width:220px;border-radius:5px}.scale{width:220px;display:flex;justify-content:space-between;font-size:11px;color:#66788f}@media(max-width:1000px){.layout{display:block}.side{margin-top:12px;max-height:300px}canvas{height:570px}}
</style><header><h1>方法 × 数据集 × 任务影响得分</h1><p>拖动旋转，滚轮缩放，鼠标指向柱子查看实际指标。全部使用已有结果；综合排名保持不变。</p></header>
<div class="layout"><section class="plot"><div class="tools"><label>方法 <select id="methods"><option value="all">全部29种</option><option value="full">完整覆盖21种</option><option value="partial">部分覆盖8种</option><option value="top">综合排名前8种</option></select></label><label>数据集 <select id="datasets"><option value="all">全部22个</option><option value="classification">分类任务</option><option value="regression">回归／预测／重建</option><option value="scientific">事件／地形计算</option></select></label><button id="reset">重置视角</button><button id="download">保存当前视图</button></div><canvas id="c"></canvas><div style="padding:0 18px 14px"><div class="legend"></div><div class="scale"><span>0：排名靠前</span><span>100：排名靠后</span></div><p class="badge">柱高＝同一数据集内的相对排名得分。×：不兼容／无结果；底部实心点：得分为0。筛选只改变显示，不重新计算得分。</p></div></section><aside class="side" id="key"></aside></div>
<div class="foot"><p><b>注意：</b>得分不是任务退化百分比。并列取平均名次；一行全部并列时为50分，不能解释为退化50%。实际F1、RMSE等变化见鼠标提示。不同方法的消息长度、修改范围及辅助信息未统一，这不是共同预算下的算法总排名。</p></div><div class="tip" id="tip"></div>
<script>const P=__PAYLOAD__;
const c=document.getElementById('c'),ctx=c.getContext('2d'),tip=document.getElementById('tip');
const meth=document.getElementById('methods'),dat=document.getElementById('datasets');
P.datasets.forEach(d=>{let o=document.createElement('option');o.value=d;o.textContent=d+' '+P.names[d];dat.appendChild(o)});
let yaw=-.65,pitch=.57,zoom=1,W=1000,H=690,faces=[],tops=[],drag=null,moved=false;
const esc=s=>String(s).replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
function color(v,k=1){const stops=[[25,50,92],[32,127,152],[88,183,153],[231,215,90]];let t=Math.min(2.999999,v/100*3),a=Math.floor(t),f=t-a;return `rgb(${stops[a].map((x,i)=>Math.round((x*(1-f)+stops[a+1][i]*f)*k)).join(',')})`}
function filtered(){let ms=P.methods.map((_,i)=>i).filter(i=>meth.value==='full'?i<21:meth.value==='partial'?i>=21:meth.value==='top'?i<8:true);let ds=P.datasets.map((_,i)=>i).filter(i=>{let t=P.data.find(r=>r.y===i).metric;return dat.value==='all'?true:dat.value==='classification'?t==='macro_f1_drop_pp':dat.value==='regression'?t==='rmse_relative_increase_percent':dat.value==='scientific'?['mhw_membership_change_percent','slope_change_rmse_degrees'].includes(t):P.datasets[i]===dat.value});return {ms,ds}}
function draw(){let f=filtered(),nx=f.ms.length,ny=f.ds.length;faces=[];tops=[];ctx.clearRect(0,0,W,H);ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
 const sx=Math.max(nx,7),sy=Math.max(ny,7),scale=Math.min((W-190)/(Math.abs(Math.cos(yaw))*sx+Math.abs(Math.sin(yaw))*sy), (H-155)/(Math.sin(pitch)*(sx+sy)*.65+12*Math.cos(pitch)))*zoom;
 function proj(x,y,z){let X=x-(nx-1)/2,Y=y-(ny-1)/2;let u=X*Math.cos(yaw)-Y*Math.sin(yaw),v=X*Math.sin(yaw)+Y*Math.cos(yaw);return [W/2+u*scale,H*.60+(v*Math.sin(pitch)-z*Math.cos(pitch))*scale,v]}
 function line(a,b,col='#dae3ee'){let p=proj(...a),q=proj(...b);ctx.strokeStyle=col;ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke()}
 for(let x=0;x<nx;x++)line([x,0,0],[x,ny-1,0]);for(let y=0;y<ny;y++)line([0,y,0],[nx-1,y,0]);
 const frontY=Math.cos(yaw)>0?ny+.5:-1,frontX=Math.sin(yaw)>0?nx+.5:-1;line([-2,-2,0],[-2,-2,12],'#8a9eb4');for(let z=0;z<=100;z+=25){let p=proj(-2,-2,z*.12);ctx.fillStyle='#566b81';ctx.font='11px system-ui';ctx.fillText(z,p[0]-28,p[1]+4)}
 const selected=P.data.filter(r=>f.ms.includes(r.x)&&f.ds.includes(r.y));const known=new Set(selected.map(r=>r.x+','+r.y));
 for(let i=0;i<nx;i++)for(let j=0;j<ny;j++)if(!known.has(f.ms[i]+','+f.ds[j])){let p=proj(i,j,0);ctx.fillStyle='#bac5d2';ctx.font='13px system-ui';ctx.fillText('×',p[0]-4,p[1]+4)}
 let bars=selected.map(r=>({r,x:f.ms.indexOf(r.x),y:f.ds.indexOf(r.y)})).sort((a,b)=>proj(a.x,a.y,0)[2]-proj(b.x,b.y,0)[2]);
 for(let b of bars){let {r,x,y}=b,h=r.score*.12,w=.30;let pts=[[x-w,y-w,0],[x+w,y-w,0],[x+w,y+w,0],[x-w,y+w,0],[x-w,y-w,h],[x+w,y-w,h],[x+w,y+w,h],[x-w,y+w,h]].map(p=>proj(...p));
 let poly=[[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7],[4,5,6,7]];poly=poly.map((v,i)=>({v,i,depth:v.reduce((s,j)=>s+pts[j][2],0)/4})).sort((a,b)=>a.i===4?1:b.i===4?-1:a.depth-b.depth);
 for(let q of poly){let a=q.v.map(j=>pts[j]);ctx.beginPath();a.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fillStyle=color(r.score,q.i===4?1:q.i%2?.88:.72);ctx.fill();ctx.strokeStyle='#ffffff28';ctx.lineWidth=.4;ctx.stroke();faces.push({poly:a,r})}
 let p=proj(x,y,h);tops.push({p,r});if(r.score===0){ctx.fillStyle=color(0);ctx.beginPath();ctx.arc(p[0],p[1],3,0,Math.PI*2);ctx.fill()}}
 ctx.font='11px system-ui';ctx.fillStyle='#38516a';for(let i=0;i<nx;i++){let p=proj(i,frontY,0);ctx.save();ctx.translate(p[0],p[1]);ctx.rotate(-.7);ctx.fillText('M'+String(f.ms[i]+1).padStart(2,'0'),0,0);ctx.restore()}
 for(let j=0;j<ny;j++){let p=proj(frontX,j,0);ctx.fillText(P.datasets[f.ds[j]],p[0],p[1])}
 ctx.fillStyle='#516980';ctx.font='12px system-ui';ctx.fillText('X: 水印方法   Y: 数据集   Z: 相对排名得分（越低越好）',20,28);ctx.fillText(selected.length+' 个已有结果 · '+(nx*ny-selected.length)+' 个 NA',20,48);
 document.getElementById('key').innerHTML='<h2>方法编号</h2>'+f.ms.map(i=>'<div><b>M'+String(i+1).padStart(2,'0')+'</b> '+esc(P.methods[i])+'</div>').join('')+'<h2 style="margin-top:20px">数据集编号</h2>'+f.ds.map(i=>'<div><b>'+P.datasets[i]+'</b> '+esc(P.names[P.datasets[i]])+'</div>').join('');}
function resize(){W=c.clientWidth;H=c.clientHeight;let d=window.devicePixelRatio||1;c.width=W*d;c.height=H*d;ctx.setTransform(d,0,0,d,0,0);draw()}
function inside(x,y,p){let ok=false;for(let i=0,j=p.length-1;i<p.length;j=i++){let a=p[i],b=p[j];if(((a[1]>y)!=(b[1]>y))&&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]))ok=!ok}return ok}
c.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,yaw,pitch];c.setPointerCapture(e.pointerId);tip.style.display='none';c.style.cursor='grabbing'});
c.addEventListener('pointerup',()=>{drag=null;c.style.cursor='grab'});c.addEventListener('pointercancel',()=>{drag=null});
c.addEventListener('pointermove',e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*.007;pitch=Math.max(.15,Math.min(1.35,drag[3]+(e.clientY-drag[1])*.005));draw();return}let b=c.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,r=null;for(let i=faces.length-1;i>=0;i--)if(inside(x,y,faces[i].poly)){r=faces[i].r;break}if(!r){let a=tops.find(t=>Math.hypot(t.p[0]-x,t.p[1]-y)<7);if(a)r=a.r}if(!r){tip.style.display='none';return}
 let units={macro_f1_drop_pp:'宏平均F1下降（百分点）',rmse_relative_increase_percent:'RMSE相对增加（%）',mhw_membership_change_percent:'事件成员改变（%）',slope_change_rmse_degrees:'坡度差异RMSE（°）'};
 tip.innerHTML='<b>'+esc(r.method)+'</b><br>'+esc(r.name)+'<br>相对排名得分：'+r.score.toFixed(2)+'<br>'+units[r.metric]+'：'+r.delta.toPrecision(6)+'<br>消息长度：'+r.bits+' bit<br>实际修改比例：'+(r.modified*100).toPrecision(4)+'%';tip.style.display='block';tip.style.left=Math.min(e.clientX+15,innerWidth-380)+'px';tip.style.top=Math.min(e.clientY+12,innerHeight-200)+'px'});
c.addEventListener('pointerleave',()=>tip.style.display='none');c.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.45,Math.min(2.5,zoom*Math.exp(-e.deltaY*.001)));draw()},{passive:false});
meth.onchange=dat.onchange=()=>{tip.style.display='none';draw()};document.getElementById('reset').onclick=()=>{yaw=-.65;pitch=.57;zoom=1;draw()};document.getElementById('download').onclick=()=>{let a=document.createElement('a');a.download='RP1_task_impact_3d.png';a.href=c.toDataURL();a.click()};window.addEventListener('resize',resize);resize();document.fonts.ready.then(resize);
</script></html>'''.replace('__PAYLOAD__', payload)
# Embed only needed glyphs, keeping the offline HTML readable without local CJK fonts.
from fontTools import subset
from fontTools.ttLib import TTFont
font = TTFont(ROOT/'artifacts/ppt_background/assets/NotoSansSC-Regular.ttf')
sub = subset.Subsetter(); sub.populate(text=html); sub.subset(font)
font.flavor = 'woff'; buf = io.BytesIO(); font.save(buf)
font_data = base64.b64encode(buf.getvalue()).decode()
html = html.replace('system-ui', 'RP1Text,system-ui')
html = html.replace('<style>', '<style>@font-face{font-family:RP1Text;src:url(data:font/woff;base64,'+font_data+') format("woff");font-weight:100 900;}')
(OUT/'04_task_impact_3d.html').write_text(html)
(OUT/'3d_data.json').write_text(payload+'\n')
(OUT/'3d_verification.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256((OUT/'matrix_values.csv').read_bytes()).hexdigest(),points=len(data),missing=len(missing),score='unchanged relative_rank_score',range=[min(z),max(z)],new_experiments=0,offline_html=True),indent=2)+'\n')
print('Created 3D PNG, PDF and standalone offline HTML: 529 bars, 109 NA; scores unchanged.')
