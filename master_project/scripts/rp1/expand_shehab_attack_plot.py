"""Expand the last slide to five existing attacks without changing other slides."""
from pathlib import Path
import csv,json,hashlib
from pptx import Presentation
from pptx.util import Cm,Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_shehab_five_attacks_ppt';O.mkdir(exist_ok=True)
source=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_汇报精简版.pptx'
dest=source.with_name('已取得的阶段性成果_汇报精简版_五类攻击对比.pptx')
p=Presentation(source);s=p.slides[-1];old=[z._element.xml for z in p.slides]
raw=R/'reports/rp1_common_protection_comparison_v4/全部条件与用途.csv'
r=[z for z in csv.DictReader(raw.open(encoding='utf-8-sig')) if z['方法']=='Shehab' and z['强度百分比']=='50']
assert len(r)==25 and len({z['比较组'] for z in r})==1
assert all(z['解码异常次数']=='0' and z['BER有效次数']==z['观测数']=='90' and float(z['无攻击BER最大'])==0 for z in r)
params=[.25,.3125,.375,.4375,.5];sd=1560.8252448097358;xs=[v*sd for v in params]
styles=[('delete','删除','333333',None,'circle'),('update','更新','333333','dash','triangle'),('replace','替换','777777','dot','square'),('zero','置零','376FA4',None,'diamond'),('multifaceted','混合','555555','dashdot','cross')]
ys={a:[100*float(next(z for z in r if z['攻击代码']==a and float(z['参数'].split('=')[1].split('（')[0])==v)['BER均值']) for v in params] for a,*_ in styles}
for sh in list(s.shapes):
 if 4.4<=sh.top/360000<15.6 and sh.left/360000<11.5:s.shapes._spTree.remove(sh._element)
K=72/2.54;W=p.slide_width/360000;H=p.slide_height/360000
for suffix in ['Regular','Bold']:pdfmetrics.registerFont(TTFont('SC'+suffix,str(R/f'artifacts/ppt_background/assets/NotoSansSC-{suffix}.ttf')))
c=canvas.Canvas(str(O/'overlay.pdf'),pagesize=(W*K,H*K));issues=[]
def box(x,y,w,h,fill):
 c.setFillColor(HexColor('#'+fill));c.rect(x*K,(H-y-h)*K,w*K,h*K,fill=1,stroke=0)
def text(t,x,y,w,h=.6,size=12,bold=False,color='000000',align='center'):
 tbox=s.shapes.add_textbox(Cm(x),Cm(y),Cm(w),Cm(h));tf=tbox.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
 pp=tf.paragraphs[0];pp.alignment=PP_ALIGN.CENTER if align=='center' else PP_ALIGN.LEFT;pp.space_before=pp.space_after=Pt(0);pp.line_spacing=Pt(size*1.25);rr=pp.add_run();rr.text=t;rr.font.name='Microsoft YaHei';rr.font.size=Pt(size);rr.font.bold=bold;rr.font.color.rgb=RGBColor.from_string(color)
 for tag in ['a:ea','a:cs']:
  e=OxmlElement(tag);e.set('typeface','Microsoft YaHei');rr._r.get_or_add_rPr().append(e)
 fn='SCBold' if bold else 'SCRegular';tw=pdfmetrics.stringWidth(t,fn,size)
 if tw>w*K:issues.append(t)
 c.setFont(fn,size);c.setFillColor(HexColor('#'+color));tx=x*K+(w*K-tw)/2 if align=='center' else x*K;c.drawString(tx,(H-y-h/2)*K-size*.35,t)
def line(x,y,xx,yy,color='DADADA',dash=None,width=.7):
 sh=s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Cm(x),Cm(y),Cm(xx),Cm(yy));sh.line.color.rgb=RGBColor.from_string(color);sh.line.width=Pt(width)
 if dash:sh.line.dash_style={'dash':MSO_LINE_DASH_STYLE.DASH,'dot':MSO_LINE_DASH_STYLE.ROUND_DOT,'dashdot':MSO_LINE_DASH_STYLE.DASH_DOT}[dash]
 c.setStrokeColor(HexColor('#'+color));c.setLineWidth(width);c.setDash({'dash':[5,3],'dot':[1,3],'dashdot':[5,2,1,2]}.get(dash,[]));c.line(x*K,(H-y)*K,xx*K,(H-yy)*K);c.setDash([])
def marker(x,y,color,kind):
 d=.14
 if kind=='cross':
  line(x-d/2,y-d/2,x+d/2,y+d/2,color,width=1);line(x-d/2,y+d/2,x+d/2,y-d/2,color,width=1);return
 typ={'circle':MSO_SHAPE.OVAL,'triangle':MSO_SHAPE.ISOSCELES_TRIANGLE,'square':MSO_SHAPE.RECTANGLE,'diamond':MSO_SHAPE.DIAMOND}[kind]
 sh=s.shapes.add_shape(typ,Cm(x-d/2),Cm(y-d/2),Cm(d),Cm(d));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string('FFFFFF');sh.line.color.rgb=RGBColor.from_string(color);sh.line.width=Pt(1)
 c.setFillColor(HexColor('#FFFFFF'));c.setStrokeColor(HexColor('#'+color));c.setLineWidth(1)
 xx=x*K;yy=(H-y)*K;dd=d*K/2
 if kind=='circle':c.circle(xx,yy,dd,fill=1,stroke=1)
 elif kind=='square':c.rect(xx-dd,yy-dd,2*dd,2*dd,fill=1,stroke=1)
 else:
  path=c.beginPath();pts=[(xx,yy+dd),(xx-dd,yy-dd),(xx+dd,yy-dd)] if kind=='triangle' else [(xx,yy+dd),(xx-dd,yy),(xx,yy-dd),(xx+dd,yy)]
  path.moveTo(*pts[0])
  for pt in pts[1:]:path.lineTo(*pt)
  path.close();c.drawPath(path,fill=1,stroke=1)
box(1.1,4.4,10.5,11.2,'FFFFFF')
text('保护效果',1.38,4.6,10.1,.8,16,True)
text('50%攻击后平均BER（%）',1.38,5.43,10.1)
for i,(a,label,color,dash,kind) in enumerate(styles):
 x=1.48+i*2.02;line(x,6.47,x+.55,6.47,color,dash,1.5);marker(x+.275,6.47,color,kind);text(label,x+.65,6.17,1.1,.6)
px=2.53;py=7.15;pw=8.65;ph=6.55
for v in [0,25,50,75,100]:
 yy=py+ph*(1-v/100);line(px,yy,px+pw,yy);text(str(v),1.23,yy-.25,1.15,.5)
line(px,py,px,py+ph,'777777');line(px,py+ph,px+pw,py+ph,'777777')
for x in xs:
 u=px+(x-xs[0])/(xs[-1]-xs[0])*pw;text(f'{x:.0f}',u-.48,13.85,.96)
text('允许修改幅度（米）',1.88,14.7,9.1,.7,14)
for a,label,color,dash,kind in styles:
 pts=[(px+(x-xs[0])/(xs[-1]-xs[0])*pw,py+ph*(1-y/100)) for x,y in zip(xs,ys[a])]
 for (x,y),(xx,yy) in zip(pts,pts[1:]):line(x,y,xx,yy,color,dash,1.5)
 for x,y in pts:marker(x,y,color,kind)
# Update only the conclusion, keeping its exact position and type styling.
conclusion='删除、更新、替换及混合攻击的BER下降，置零BER上升；用途代价增加。'
sh=next(sh for sh in s.shapes if sh.has_text_frame and sh.text.startswith('删除BER：'))
sh.text_frame.paragraphs[0].runs[0].text=conclusion
box(1.38,16.45,31.1,1.25,'F0F0F0')
c.setFont('SCBold',18);c.setFillColor(HexColor('#000000'));assert pdfmetrics.stringWidth(conclusion,'SCBold',18)<30.5*K
c.drawString(1.65*K,(H-17.075)*K-18*.35,conclusion)
s.notes_slide.notes_text_frame.text+='\n本次补入50%更新、替换、混合攻击，与删除、置零共五类。每个参数和攻击条件均为90个BER有效观测，解码异常为0。更新与替换曲线接近，以不同线型和标记区分。\n'+json.dumps(ys,ensure_ascii=False)+'\n来源：'+str(raw)
assert not issues,issues
p.save(dest);c.save()
check=Presentation(dest);assert len(check.slides)==10
assert all(check.slides[i]._element.xml==old[i] for i in range(9))
# Reconstruct preview from the unchanged previous page and the replacement chart.
base=pymupdf.open(R/'reports/rp1_stage_results_ppt_v2/新增结果页_版式预览（替代字体）.pdf');pdf=pymupdf.open();pdf.insert_pdf(base,from_page=7,to_page=7);overlay=pymupdf.open(O/'overlay.pdf');pdf[0].show_pdf_page(pdf[0].rect,overlay,0);pdf.save(O/'最后一页_五类攻击预览.pdf');pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.6,1.6)).save(O/'最后一页_五类攻击预览.png')
with (O/'五类攻击与用途.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.writer(f);wr.writerow(['预算系数','允许修改幅度_米']+[n+'BER百分比' for _,n,*_ in styles]);wr.writerows([[v,xs[i]]+[ys[a][i] for a,*_ in styles] for i,v in enumerate(params)])
(O/'verification.json').write_text(json.dumps({'output':str(dest),'source_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'attacks':list(ys),'parameters':params,'observations_per_condition':90,'previous_nine_slides_unchanged':True,'new_experiments':False,'text_overflow':issues,'preview':'Noto Sans SC; reconstructed PDF, not native PowerPoint'},ensure_ascii=False,indent=2))
print(dest)
print(json.dumps({a:[v[0],v[-1]] for a,v in ys.items()},ensure_ascii=False))
