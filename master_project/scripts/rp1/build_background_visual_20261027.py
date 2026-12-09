"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_visual_20261027.py
"""
from pathlib import Path
import csv, hashlib, io, json, zipfile
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from PIL import Image
import pymupdf


import math, ast
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_background_visual_20261027'
OUT.mkdir(parents=True,exist_ok=True)
FONT='Microsoft YaHei'
W,H=1600,900
INK='163449'; TEAL='087F8C'; ORANGE='C86B3C'; MUTED='667C8A'
WHITE='FFFFFF'; BG='FFFFFF'; GRID='DBE5E9'; PALE='EAF5F5'; WARM='FCF1E9'; SOFT='F4F7F9'
for weight in ['Regular','Bold']:
    pdfmetrics.registerFont(TTFont('SC'+weight,str(ROOT/f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')))
slides=[]
def rect(x,y,w,h,fill=WHITE,stroke=None,radius=0):
    slides[-1]['items'].append(dict(kind='rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke,radius=radius))
def circle(x,y,d,fill=WHITE,stroke=None):
    slides[-1]['items'].append(dict(kind='circle',x=x,y=y,w=d,h=d,fill=fill,stroke=stroke))
def txt(s,x,y,w,size=28,color=INK,bold=False,align='left',h=None):
    slides[-1]['items'].append(dict(kind='text',s=s,x=x,y=y,w=w,h=h or size*1.45,size=size,color=color,bold=bold,align=align))
def line(x,y,x2,y2,color=GRID,width=2,dash=False):
    slides[-1]['items'].append(dict(kind='line',x=x,y=y,x2=x2,y2=y2,color=color,width=width,dash=dash))
def path(points,color=TEAL,width=3,dash=False):
    for (x,y),(xx,yy) in zip(points,points[1:]):line(x,y,xx,yy,color,width,dash)
def arrow(x,y,x2,y2,color=MUTED,width=3):
    line(x,y,x2,y2,color,width)
    ang=math.atan2(y2-y,x2-x)
    for off in [-.55,.55]:line(x2,y2,x2-13*math.cos(ang+off),y2-13*math.sin(ang+off),color,width)
def start(n,title,subtitle,notes):
    slides.append(dict(title=title,notes=notes,items=[]))
    rect(0,0,W,H,WHITE)
    circle(64,44,10,TEAL)
    txt('研究背景',88,34,400,21,TEAL,True)
    txt(title,64,90,1472,47,INK,True)
    if subtitle:txt(subtitle,66,160,1468,28,MUTED)
    txt('数值型数据水印',66,853,900,17,MUTED)
    txt(f'{n:02} / 03',1390,850,146,20,MUTED,align='right')
def sheet(x,y,w,h,label,tag=None,col=TEAL,muted=False):
    rect(x+7,y+7,w,h,SOFT,GRID,10)
    rect(x,y,w,h,WHITE,GRID,10)
    txt(label,x+16,y+12,w-32,24,col,True)
    # Abstract numerical cells: editable vectors; exact values are illustrative.
    top=y+55;cw=(w-32)/3
    for row in range(2):
        for j in range(3):
            rect(x+16+j*cw,top+row*23,cw-5,18,SOFT if muted else PALE)
    if tag:
        rect(x+16,y+h-39,w-32,28,SOFT if muted else PALE,None,6)
        txt(tag,x+20,y+h-37,w-40,19,MUTED if muted else col,True,align='center')
def shield(x,y,s,col=TEAL):
    pts=[(x+s*.5,y),(x+s*.91,y+s*.17),(x+s*.85,y+s*.64),(x+s*.5,y+s),(x+s*.15,y+s*.64),(x+s*.09,y+s*.17),(x+s*.5,y)]
    path(pts,col,4)
    path([(x+s*.29,y+s*.46),(x+s*.44,y+s*.62),(x+s*.73,y+s*.31)],col,5)
def lens(x,y,s,col=TEAL):
    circle(x,y,s*.67,WHITE,col);line(x+s*.57,y+s*.57,x+s*.92,y+s*.92,col,5)
def chart(x,y,w,h,col=ORANGE):
    line(x,y+h,x+w,y+h,MUTED,2)
    for i,f in enumerate([.35,.75,.52,.95]):rect(x+10+i*w*.23,y+h-h*f,w*.13,h*f,col,None,3)
def network(x,y,s,col=ORANGE):
    pos=[(x,y),(x,y+s*.6),(x+s*.55,y+s*.3),(x+s,y+s*.08),(x+s,y+s*.52)]
    for a,b in [(0,2),(1,2),(2,3),(2,4)]:line(pos[a][0]+7,pos[a][1]+7,pos[b][0]+7,pos[b][1]+7,col,2)
    for xx,yy in pos:circle(xx,yy,14,WHITE,col)
def wave(x,y,w,h,col=ORANGE):
    pts=[(x+w*i/9,y+h*f) for i,f in enumerate([.7,.5,.65,.15,.48,.25,.6,.38,.55,.3])]
    path(pts,col,4)

# Preserve prior checked scientific conditions and sources in speaker notes.
old=ROOT/'scripts/rp1/build_background_explained_20261027.py'
notes={}
for node in ast.walk(ast.parse(old.read_text())):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='start':
        notes[ast.literal_eval(node.args[0])]=ast.literal_eval(node.args[3])
# Verify a specific existing event; only read saved results.
event_src=ROOT/'reports/rp1_paper_evidence_v18/cases/full_context_events.json'
timeline_src=ROOT/'reports/rp1_paper_evidence_v18/cases/full_context_timelines.csv'
events=json.loads(event_src.read_text())
before=next(r for r in events['events']['original'] if r['original_cell']==598 and r['start']=='2024-01-03')
after=next(r for r in events['events']['marked'] if r['original_cell']==598 and r['start']=='2024-01-02')
assert before['end']==after['end']=='2024-01-11'
assert before['duration_days']==9 and after['duration_days']==10
assert not before['censored'] and not after['censored']
assert 'hgw_0/r000' in events['source']
series=[r for r in csv.DictReader(timeline_src.open()) if r['cell']=='598']
point=next(r for r in series if r['date']=='2024-01-02')
assert float(point['original_SST_C'])<float(point['MHW_threshold_C'])<float(point['marked_SST_C'])
assert abs(float(point['marked_SST_C'])-float(point['original_SST_C'])-.01)<1e-7
assert point['lat']=='-17.625' and point['lon']=='146.625'
for prefix,start_date,days in [('original','2024-01-03',9),('marked','2024-01-02',10)]:
    dates=[r['date'] for r in series if '2023-12-28'<=r['date']<='2024-01-14' and float(r[prefix+'_member'])==1]
    assert dates[0]==start_date and dates[-1]=='2024-01-11' and len(dates)==days


start(1,'水印保护共享数据','失真水印：支持数据溯源与泄露追踪',
      notes[1]+'\n新版图示使用来源S与接收方A/B/C的组合标识。泄露副本提取S·B后，对应来源S和接收方B。为不同接收方分配不同标识是图示明确的前提，不声称所有失真水印默认具有追踪功能。灰色分支和高亮B分支均是原理示意。')
# Original numerical data and a short embedded identifier.
sheet(74,333,225,172,'数据源 S',None)
for i,t in enumerate(['12.6   0.38   105','13.1   0.41   108']):
    txt(t,94,393+i*28,185,20,TEAL)
txt('原始数值数据',80,530,220,25,MUTED,align='center')
arrow(314,419,372,419,TEAL)
circle(390,371,96,PALE)
shield(412,389,52,TEAL)
txt('嵌入标识',363,482,150,28,INK,True,align='center')
# Distribution tree with three individually identified numerical copies.
line(487,419,531,419,TEAL,3);line(531,287,531,555,GRID,3)
for y,name,active in [(225,'A',False),(359,'B',True),(493,'C',False)]:
    arrow(531,y+62,574,y+62,TEAL if active else GRID)
    sheet(590,y,222,116,'接收方 '+name,'标识 S·'+name,col=TEAL if active else MUTED,muted=not active)
# Leak path from B only.
arrow(834,419,914,419,ORANGE,4)
txt('泄露副本',824,365,104,23,ORANGE,True,align='center')
sheet(937,333,230,172,'待核验数据','标识待提取',col=ORANGE)
lens(1202,378,55,ORANGE)
arrow(1180,419,1288,419,ORANGE,3)
txt('提取',1193,454,78,23,MUTED,align='center')
txt('S·B',1322,316,210,62,ORANGE,True)
txt('来源：S',1326,411,205,30,INK,True)
txt('接收方：B',1326,464,205,30,INK,True)
txt('不同接收方使用不同标识',547,629,610,24,MUTED,align='center')
# Zero-watermarking remains a distinct visual route, no full-width box.
line(67,690,1533,690,GRID,1.5)
txt('无失真水印',74,724,250,31,TEAL,True)
txt('原始数值不变',74,771,250,24,MUTED)
for x,label,kind in [(395,'数据特征','table'),(785,'登记凭据','certificate'),(1170,'重新计算并核验','lens')]:
    if kind=='table':
        for i in range(3):
            for j in range(3):rect(x+j*19,733+i*17,13,11,TEAL)
    elif kind=='certificate':
        rect(x,726,47,60,WHITE,TEAL,4);line(x+9,742,x+37,742,TEAL,2);line(x+9,754,x+30,754,TEAL,2);circle(x+27,767,17,PALE,TEAL)
    else:lens(x,730,52,TEAL)
    txt(label,x+73,741,320,27,INK)
arrow(650,757,741,757,GRID,3);arrow(1043,757,1127,757,GRID,3)

start(2,'水印保护与数据用途的需求','共享同一份数值数据，需要兼顾两端',
      notes[2].replace('矛盾','评价关系')+'\n本页用并列需求取代冲突框架，不暗示水印保护和用途保持必然对立。小图是结构和任务示意，不是实验图表。')
# Three numerical structures float above the shared data.
for xx,title,kind in [(560,'数值表','table'),(780,'时间序列','wave'),(1010,'科学网格','grid')]:
    txt(title,xx-31,245,188,24,MUTED,align='center')
    if kind=='table':
        for i in range(3):
            for j in range(3):rect(xx+15+j*22,291+i*17,17,12,PALE,TEAL)
    elif kind=='wave':wave(xx,295,115,54,TEAL)
    else:
        for i in range(3):
            for j in range(4):rect(xx+j*22,291+i*17,18,13,['DBEFEF','A0D0CF','54A6AC'][(i+j)%3])
# Protected numerical data at the center, with source and tasks as peers.
circle(645,385,270,SOFT)
sheet(700,418,160,156,'数值数据','含水印',TEAL)
# Left: protection icon and three concise labels.
shield(166,336,94,TEAL)
txt('水印保护',108,461,330,38,TEAL,True)
txt('可靠核验',108,531,330,29,INK)
txt('来源识别',108,581,330,29,INK)
txt('副本追踪',108,631,330,29,INK)
arrow(622,520,443,520,TEAL,3)
# Right: task branches with informative native icons.
line(936,520,1010,520,ORANGE,3);line(1010,415,1010,690,GRID,2)
for y,kind,label,desc in [(395,'chart','统计分析','统计量与分布'),(525,'network','机器学习','预测与任务表现'),(655,'wave','科学计算','事件与信号特征')]:
    arrow(1010,y+26,1082,y+26,ORANGE,3)
    if kind=='chart':chart(1110,y-8,75,62,ORANGE)
    elif kind=='network':network(1110,y-2,73,ORANGE)
    else:wave(1110,y-3,81,58,ORANGE)
    txt(label,1220,y-18,310,31,INK,True)
    txt(desc,1220,y+30,310,25,MUTED)
txt('数据用途',1212,316,320,38,ORANGE,True)
txt('同时评价水印效果与任务变化',574,755,900,33,INK,True,align='center')
txt('嵌入修改可能影响后续使用',591,803,865,23,MUTED,align='center')

start(3,'小幅数值变化，也可能改变事件识别','某次海洋热浪事件识别结果发生了变化',notes[3])
# Left: numeric input change, with a transparent threshold illustration.
txt('OISST · HGW',76,241,420,25,TEAL,True)
txt('1月2日',76,295,420,31,INK,True)
txt('约 +0.01 ℃',76,343,470,58,TEAL,True)
txt('跨过当天识别阈值',78,424,460,29,MUTED)
# This is a conceptual relation, not a quantitative-axis scientific plot.
line(87,567,470,567,ORANGE,2,True)
txt('固定阈值',85,531,185,22,ORANGE)
circle(159,608,16,TEAL);circle(370,491,16,ORANGE)
arrow(180,608,365,510,ORANGE,3)
txt('水印前',107,648,159,24,TEAL,True,align='center')
txt('水印后',320,458,164,24,ORANGE,True,align='center')
txt('阈值关系示意，位置不按数值比例',77,707,465,18,MUTED)
# Right: same calendar, one added day; editable circular day markers.
txt('同一位置 · 2024年1月',630,245,895,29,INK,True)
txt('2日',756,311,58,22,MUTED,align='center')
for d in range(3,12):txt(str(d)+'日',756+(d-2)*66,311,58,22,MUTED,align='center')
for y,label,start,col in [(384,'水印前',3,TEAL),(509,'水印后',2,ORANGE)]:
    txt(label,590,y+9,139,28,col,True)
    for d in range(2,12):
        x=759+(d-2)*66
        circle(x,y,48,WHITE if d<start else col,GRID if d<start else None)
        if d>=start:path([(x+13,y+24),(x+22,y+33),(x+36,y+15)],WHITE,3)
    txt('1月'+str(start)+'—11日',877,y+62,530,25,MUTED)
# Added January 2 emphasized through a short bracket.
line(783,441,783,495,ORANGE,2,True)
arrow(783,459,783,499,ORANGE,2)
# Outcomes shown as typography, without banners or full-width cards.
txt('开始日期',660,657,320,24,MUTED)
txt('提前 1 天',660,699,410,42,ORANGE,True)
txt('持续时间',1140,657,350,24,MUTED)
txt('9 → 10 天',1140,699,355,42,INK,True)
txt('同一阈值与完整事件规则；南纬17.625°、东经146.625°',637,793,895,19,MUTED)
# All visible wording is declarative and all long banners are removed.
assert not any('？' in a.get('s','') or '?' in a.get('s','') for sl in slides for a in sl['items'])
assert not any(a['kind']=='rect' and a['w']>1200 and 25<a['h']<300 for sl in slides for a in sl['items'])
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='三页_图示重设计版研究背景；文字和图形可编辑'
    pdf=OUT/'版式预览_替代字体.pdf'
    c=canvas.Canvas(str(pdf),pagesize=(W,H))
    issues=[]
    for sn,sl in enumerate(slides,1):
        ps=prs.slides.add_slide(prs.slide_layouts[6])
        for a in sl['items']:
            kind=a['kind'];x=a['x'];y=a['y']
            if kind=='line':
                s=ps.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x/100),Inches(y/100),Inches(a['x2']/100),Inches(a['y2']/100))
                s.line.color.rgb=RGBColor.from_string(a['color']);s.line.width=Pt(a['width']*.72)
                c.setStrokeColor(HexColor('#'+a['color']));c.setLineWidth(a['width']);c.setDash(6,5) if a.get('dash') else c.setDash();c.line(x,H-y,a['x2'],H-a['y2']);c.setDash()
                if a.get('dash'):s.line.dash_style=MSO_LINE_DASH_STYLE.DASH
                continue
            w,h=a['w'],a['h']
            assert min(x,y,w,h)>=0 and x+w<=W and y+h<=H,(sn,a)
            if kind in ('rect','circle'):
                shape=MSO_SHAPE.OVAL if kind=='circle' else MSO_SHAPE.ROUNDED_RECTANGLE if a.get('radius') else MSO_SHAPE.RECTANGLE
                s=ps.shapes.add_shape(shape,Inches(x/100),Inches(y/100),Inches(w/100),Inches(h/100))
                if kind=='rect' and a.get('radius'):s.adjustments[0]=a['radius']/min(w,h)
                s.fill.solid();s.fill.fore_color.rgb=RGBColor.from_string(a['fill'])
                if a.get('stroke'):s.line.color.rgb=RGBColor.from_string(a['stroke']);s.line.width=Pt(1.2)
                else:s.line.fill.background()
                c.setFillColor(HexColor('#'+a['fill']));c.setLineWidth(1.5)
                if a.get('stroke'):c.setStrokeColor(HexColor('#'+a['stroke']))
                if kind=='circle':c.ellipse(x,H-y-h,x+w,H-y,fill=1,stroke=int(bool(a.get('stroke'))))
                elif a.get('radius'):c.roundRect(x,H-y-h,w,h,a['radius'],fill=1,stroke=int(bool(a.get('stroke'))))
                else:c.rect(x,H-y-h,w,h,fill=1,stroke=int(bool(a.get('stroke'))))
            else:
                name='SCBold' if a['bold'] else 'SCRegular'
                tw=pdfmetrics.stringWidth(a['s'],name,a['size'])
                if tw>w: issues.append(dict(slide=sn,text=a['s'],width=tw,available=w))
                s=ps.shapes.add_textbox(Inches(x/100),Inches(y/100),Inches(w/100),Inches(h/100))
                tf=s.text_frame;tf.word_wrap=False
                tf.margin_top=tf.margin_bottom=tf.margin_left=tf.margin_right=0
                tf.vertical_anchor=MSO_ANCHOR.TOP
                p=tf.paragraphs[0];p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[a['align']]
                p.space_before=p.space_after=Pt(0)
                run=p.add_run();run.text=a['s'];font(run,a['size'],a['color'],a['bold'])
                c.setFont(name,a['size']);c.setFillColor(HexColor('#'+a['color']))
                tx=x if a['align']=='left' else x+(w-tw)/2 if a['align']=='center' else x+w-tw
                c.drawString(tx,H-y-a['size']*1.04,a['s'])
        ps.notes_slide.notes_text_frame.text=sl['notes']
        for p in ps.notes_slide.notes_text_frame.paragraphs:
            for r in p.runs:font(r,20,INK,False)
        c.showPage()
    c.save()
    assert not issues, issues
    target=OUT/'RP1_研究背景_三页_图示重设计版_微软雅黑.pptx'
    buf=io.BytesIO();prs.save(buf)
    with zipfile.ZipFile(buf) as z: entries={n:z.read(n) for n in z.namelist()}
    for name,data in list(entries.items()):
        if name.startswith('ppt/') and name.endswith('.xml'):
            tree=etree.fromstring(data)
            for el in tree.iter():
                if 'typeface' in el.attrib:el.set('typeface',FONT)
            entries[name]=etree.tostring(tree,xml_declaration=True,encoding='UTF-8',standalone=True)
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in entries.items():z.writestr(name,data)
    check=Presentation(target)
    assert len(check.slides)==3
    assert all(s.notes_slide.notes_text_frame.text for s in check.slides)
    assert not any(n.startswith('ppt/media/') for n in entries)
    typefaces=set()
    for n,b in entries.items():
        if n.startswith('ppt/') and n.endswith('.xml'):
            typefaces.update(el.attrib['typeface'] for el in etree.fromstring(b).iter() if 'typeface' in el.attrib)
    assert typefaces=={FONT},typefaces
    doc=pymupdf.open(pdf);thumbs=[]
    for i,page in enumerate(doc):
        p=page.get_pixmap(matrix=pymupdf.Matrix(.8,.8));p.save(OUT/f'预览_{i+1:02}.png')
        im=Image.open(OUT/f'预览_{i+1:02}.png').convert('RGB');im.thumbnail((800,450));thumbs.append(im)
    montage=Image.new('RGB',(800,1350),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,(0,i*450))
    montage.save(OUT/'总览_替代字体.png')

    evidence=dict(slides=3,font=FONT,font_embedded=False,editable=True,case_original_event=before,case_watermarked_event=after,key_date=point,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [event_src,timeline_src]},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 研究背景：三页_图示重设计版PPT','',
            '16:9；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '本轮仅复用现有结果制作PPT，没有重新运行实验；原有版本保留。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_visual_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=3,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
