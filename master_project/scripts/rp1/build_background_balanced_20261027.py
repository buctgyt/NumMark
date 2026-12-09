"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_balanced_20261027.py
"""
from pathlib import Path
import csv, hashlib, io, json, zipfile
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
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
OUT=ROOT/'reports/rp1_background_balanced_20261027'
OUT.mkdir(parents=True,exist_ok=True)
STYLE_PATH=ROOT/'configs/ppt_style.json'
STYLE=json.loads(STYLE_PATH.read_text())
FONT=STYLE['font_family']
W,H=1600,900
PAGE_W=round(STYLE['slide_width_cm']*360000)
PAGE_H=round(STYLE['slide_height_cm']*360000)
PAGE_W_PT=PAGE_W/12700
PAGE_H_PT=PAGE_H/12700
PT_PER_UNIT=PAGE_H_PT/H
def X(v):return Emu(round(v*PAGE_W/W))
def Y(v):return Emu(round(v*PAGE_H/H))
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
    # Assign roles consistently across the existing editable diagram layout.
    role={17:'caption',19:'caption',20:'caption',21:'caption',23:'diagram',24:'diagram',25:'body',27:'diagram',28:'body',29:'body',30:'body',31:'heading',35:'heading',47:'title',62:'identifier'}[size]
    if y==90:role='title'
    elif y==160:role='subtitle'
    elif y>=850:role='footer'
    elif s=='研究背景':role='caption'
    elif s=='0101':role='body'
    elif s=='本项目采用零水印' or s in [desc for rows in (globals().get('left',[]),globals().get('right',[])) for _,desc in rows]:role='body'
    if role in ('title','heading'):color=STYLE.get('title_color','000000')
    font_pt=STYLE['font_sizes_pt'][role]
    logical_size=font_pt/PT_PER_UNIT
    slides[-1]['items'].append(dict(kind='text',s=s,x=x,y=y,w=w,h=h or max(size*1.45,logical_size*1.35),size=logical_size,font_pt=font_pt,role=role,color=color,bold=bold,align=align))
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
    if STYLE.get('show_footer',False):txt('数值型数据水印',66,853,900,17,MUTED)
    if STYLE.get('show_slide_numbers',False):txt(f'{n:02} / 02',1390,850,146,20,MUTED,align='right')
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

start(1,'水印保护共享数据','失真水印将可识别信息嵌入数据，支持数据溯源与泄露追踪。',
      notes[1]+'\n当前图示使用数据源D与接收方A/B/C的组合标识。泄露副本提取D·B后，对应来源D和接收方B。0101为嵌入标识的二进制原理示意，不表示三份副本使用同一串码字；实际按不同接收方分配不同标识。表格中的数字仅为数据结构示意。')
# The data source uses individual centered numeric cells, not a space-aligned string.
rect(81,340,225,172,SOFT,GRID,10);rect(74,333,225,172,WHITE,GRID,10)
txt('数据源 D',90,345,193,24,TEAL,True)
for row,vals in enumerate([['12.6','0.38','105'],['13.1','0.41','108']]):
    for j,value in enumerate(vals):
        x=90+j*(193/3);y=390+row*37;cw=193/3-5
        rect(x,y,cw,31,PALE)
        txt(value,x,y,cw,20,TEAL,align='center',h=31)
        slides[-1]['items'][-1]['valign']='middle'
        slides[-1]['items'][-1]['numeric_cell']=True
        slides[-1]['items'][-1]['cell_bounds']=[x,y,cw,31]
txt('原始数值数据',80,530,220,25,MUTED,align='center')
arrow(314,419,372,419,TEAL)
rect(385,383,112,73,PALE,None,12)
txt('0101',390,397,102,35,TEAL,True,align='center')
txt('嵌入标识',363,482,150,28,INK,True,align='center')
line(499,419,531,419,TEAL,3);line(531,287,531,555,GRID,3)
for y,name,active in [(225,'A',False),(359,'B',True),(493,'C',False)]:
    arrow(531,y+62,574,y+62,TEAL if active else GRID)
    sheet(590,y,222,116,'接收方 '+name,'标识 D·'+name,col=TEAL if active else MUTED,muted=not active)
arrow(834,419,914,419,ORANGE,4)
txt('泄露副本',824,365,104,23,ORANGE,True,align='center')
sheet(937,333,230,172,'待核验数据','标识待提取',col=ORANGE)
lens(1202,378,55,ORANGE)
arrow(1180,419,1288,419,ORANGE,3)
txt('提取',1193,454,78,23,MUTED,align='center')
txt('D·B',1322,316,210,62,ORANGE,True)
txt('来源：D',1326,411,205,30,INK,True)
txt('接收方：B',1326,464,205,30,INK,True)
txt('共享前：为不同接收方嵌入不同标识。',74,641,715,25,INK)
txt('核验时：提取标识，关联来源和接收方。',842,641,692,25,INK)
line(67,699,1533,699,GRID,1.5)
txt('无失真水印',74,726,250,31,TEAL,True)
txt('本项目采用零水印',74,774,280,24,MUTED)
for x,label,kind in [(395,'数据特征','table'),(785,'登记凭据','certificate'),(1170,'重新计算并核验','lens')]:
    if kind=='table':
        for i in range(3):
            for j in range(3):rect(x+j*19,733+i*17,13,11,TEAL)
    elif kind=='certificate':
        rect(x,726,47,60,WHITE,TEAL,4);line(x+9,742,x+37,742,TEAL,2);line(x+9,754,x+30,754,TEAL,2);circle(x+27,767,17,PALE,TEAL)
    else:lens(x,730,52,TEAL)
    txt(label,x+73,741,320,27,INK)
arrow(650,757,741,757,GRID,3);arrow(1043,757,1127,757,GRID,3)
txt('原始数值保持不变；通过登记凭据核验，具体功能取决于方法。',395,806,1137,21,MUTED)

start(2,'水印保护与数据用途的需求','共享同一份数值数据，既要支持水印核验，也要支持后续分析与计算。',
      notes[2].replace('矛盾','评价关系')+'\n本页按数据保护端与数据使用端对称排版。左侧0101表示水印标识，不使用盾牌。两侧列举需求，不表示所有方法实现全部功能；泄露追踪仍以接收方专属标识和相应协议为前提。无失真水印不修改原值，其功能与登记条件另行评价。')
# Equal-sized side panels and identical row baselines give a balanced structure.
for x,col,fill,title in [(74,TEAL,PALE,'数据保护端'),(1006,ORANGE,WARM,'数据使用端')]:
    rect(x,247,520,432,WHITE,GRID,14)
    circle(x+25,272,78,fill)
    txt(title,x+126,286,364,35,col,True)
    line(x+25,369,x+495,369,GRID,1.5)
txt('0101',103,295,70,24,TEAL,True,align='center')
chart(1047,288,44,41,ORANGE)
left=[('可靠核验','从共享副本中提取并验证水印。'),('数据溯源','将数据关联到已登记的来源。'),('泄露追踪','通过专属标识区分不同接收方。')]
right=[('统计分析','关注均值、方差与数据分布。'),('机器学习','关注模型预测与任务表现。'),('科学计算','关注事件识别与信号特征。')]
for x,col,rows in [(74,TEAL,left),(1006,ORANGE,right)]:
    for i,(title,desc) in enumerate(rows):
        y=391+i*88
        circle(x+28,y+12,7,col)
        txt(title,x+51,y,438,29,INK,True)
        txt(desc,x+51,y+43,438,23,MUTED)
# Shared numerical data centered exactly between the two symmetric panels.
sheet(702,402,196,164,'数值数据','含水印',TEAL)
arrow(687,486,610,486,TEAL,3);arrow(913,486,990,486,ORANGE,3)
txt('数值表',688,599,224,23,MUTED,align='center')
txt('时间序列',688,635,224,23,MUTED,align='center')
txt('科学数值网格',670,671,260,23,MUTED,align='center')
# Explanation stays in ordinary text instead of banners.
txt('嵌入水印可能修改数值，对不同用途产生不同影响。',74,749,1452,30,INK)
txt('因此，需要同时评价水印核验效果与具体任务结果。',74,797,1452,28,MUTED)
assert len(slides)==2
assert not any('？' in a.get('s','') or '?' in a.get('s','') for sl in slides for a in sl['items'])
assert not any(a['kind']=='rect' and a['w']>1200 and 25<a['h']<300 for sl in slides for a in sl['items'])
# Numeric cell boxes share exact table-cell centers in both axes.
numeric=[a for a in slides[0]['items'] if a.get('numeric_cell')]
assert len(numeric)==6 and all(a['align']=='center' and a['valign']=='middle' for a in numeric)
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='两页_对称修订版研究背景；文字和图形可编辑'
    pdf=OUT/'版式预览_替代字体.pdf'
    c=canvas.Canvas(str(pdf),pagesize=(PAGE_W_PT,PAGE_H_PT))
    issues=[]
    for sn,sl in enumerate(slides,1):
        ps=prs.slides.add_slide(prs.slide_layouts[6])
        c.scale(PAGE_W_PT/W,PAGE_H_PT/H)
        for a in sl['items']:
            kind=a['kind'];x=a['x'];y=a['y']
            if kind=='line':
                s=ps.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,X(x),Y(y),X(a['x2']),Y(a['y2']))
                s.line.color.rgb=RGBColor.from_string(a['color']);s.line.width=Pt(a['width']*PT_PER_UNIT)
                c.setStrokeColor(HexColor('#'+a['color']));c.setLineWidth(a['width']);c.setDash(6,5) if a.get('dash') else c.setDash();c.line(x,H-y,a['x2'],H-a['y2']);c.setDash()
                if a.get('dash'):s.line.dash_style=MSO_LINE_DASH_STYLE.DASH
                continue
            w,h=a['w'],a['h']
            assert min(x,y,w,h)>=0 and x+w<=W and y+h<=H,(sn,a)
            if kind in ('rect','circle'):
                shape=MSO_SHAPE.OVAL if kind=='circle' else MSO_SHAPE.ROUNDED_RECTANGLE if a.get('radius') else MSO_SHAPE.RECTANGLE
                s=ps.shapes.add_shape(shape,X(x),Y(y),X(w),Y(h))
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
                s=ps.shapes.add_textbox(X(x),Y(y),X(w),Y(h))
                tf=s.text_frame;tf.word_wrap=False
                tf.margin_top=tf.margin_bottom=tf.margin_left=tf.margin_right=0
                tf.vertical_anchor=MSO_ANCHOR.MIDDLE if a.get('valign')=='middle' else MSO_ANCHOR.TOP
                p=tf.paragraphs[0];p.alignment={'left':PP_ALIGN.LEFT,'right':PP_ALIGN.RIGHT,'center':PP_ALIGN.CENTER}[a['align']]
                p.space_before=p.space_after=Pt(0)
                if a.get('valign')=='middle':p.line_spacing=Pt(a['font_pt'])
                run=p.add_run();run.text=a['s'];font(run,a['font_pt'],a['color'],a['bold'])
                c.setFont(name,a['size']);c.setFillColor(HexColor('#'+a['color']))
                tx=x if a['align']=='left' else x+(w-tw)/2 if a['align']=='center' else x+w-tw
                baseline=H-y-a['size']*1.04
                if a.get('valign')=='middle':
                    ascent=pdfmetrics.getAscent(name,a['size']);descent=pdfmetrics.getDescent(name,a['size'])
                    baseline=H-y-h/2-(ascent+descent)/2
                c.drawString(tx,baseline,a['s'])
        ps.notes_slide.notes_text_frame.text=sl['notes']
        for p in ps.notes_slide.notes_text_frame.paragraphs:
            for r in p.runs:font(r,STYLE['notes_font_pt'],INK,False)
        c.showPage()
    c.save()
    assert not issues, issues
    target=OUT/'RP1_研究背景_两页_对称修订版_微软雅黑.pptx'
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
    assert len(check.slides)==2
    assert check.slide_width==PAGE_W and check.slide_height==PAGE_H
    role_sizes={}
    for sl in slides:
        for a in sl['items']:
            if a['kind']=='text':
                assert isinstance(a['font_pt'],int)
                role_sizes.setdefault(a['role'],set()).add(a['font_pt'])
    assert all(len(sizes)==1 for sizes in role_sizes.values())
    for slide in check.slides:
        for sh in slide.shapes:
            if sh.has_text_frame:
                for para in sh.text_frame.paragraphs:
                    for r in para.runs:assert r.font.size.pt.is_integer()
    for name,data in entries.items():
        if name.startswith('ppt/') and name.endswith('.xml'):
            for el in etree.fromstring(data).iter():
                if el.tag.endswith('rPr') or el.tag.endswith('RPr'):
                    if 'sz' in el.attrib:assert int(el.attrib['sz'])%100==0,(name,el.attrib['sz'])
    assert all(s.notes_slide.notes_text_frame.text for s in check.slides)
    assert not any(n.startswith('ppt/media/') for n in entries)
    typefaces=set()
    for n,b in entries.items():
        if n.startswith('ppt/') and n.endswith('.xml'):
            typefaces.update(el.attrib['typeface'] for el in etree.fromstring(b).iter() if 'typeface' in el.attrib)
    assert typefaces=={FONT},typefaces
    doc=pymupdf.open(pdf);thumbs=[]
    for i,page in enumerate(doc):
        p=page.get_pixmap(matrix=pymupdf.Matrix(1280/PAGE_W_PT,1280/PAGE_W_PT));p.save(OUT/f'预览_{i+1:02}.png')
        im=Image.open(OUT/f'预览_{i+1:02}.png').convert('RGB');im.thumbnail((800,450));thumbs.append(im)
    montage=Image.new('RGB',(800,900),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,(0,i*450))
    montage.save(OUT/'总览_替代字体.png')

    evidence=dict(slides=2,font=FONT,font_embedded=False,editable=True,removed_case_slide=True,source_letter="D",numeric_cells_centered=True,page_cm=[STYLE["slide_width_cm"],STYLE["slide_height_cm"]],font_template=STYLE["font_sizes_pt"],font_roles_verified={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [old,STYLE_PATH]},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 研究背景：两页_对称修订版PPT','',
            '页面33.867 × 19.05厘米；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '整数pt模板：标题28、副标题18、分区标题20、正文16、图内标签14、图注及数字12、页脚10、突出标识32。两页同类文字字号一致。',
            '后续PPT规范见 docs/PPT_Style_Guide.md 与 configs/ppt_style.json。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '两页研究背景；移除海洋热浪案例页，旧版案例保留在 rp1_background_visual_20261027 中，可用于后续结论。本轮未运行实验。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_balanced_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=2,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
