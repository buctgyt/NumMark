"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_related_work_ppt_20261027.py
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
OUT=ROOT/'reports/rp1_related_work_ppt_20261027'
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
def txt(s,x,y,w,role='body',color=INK,bold=False,align='left',h=None):
    pt=STYLE['font_sizes_pt'][role]
    if role in ('title','heading') or bold:color='000000'
    size=pt/PT_PER_UNIT
    slides[-1]['items'].append(dict(kind='text',s=s,x=x,y=y,w=w,h=h or size*1.45,size=size,font_pt=pt,role=role,color=color,bold=bold,align=align))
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
    txt('国内外研究现状',88,34,650,'caption',TEAL)
    txt(title,64,90,1472,'title',bold=True)
    txt(subtitle,66,160,1468,'subtitle',MUTED)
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


SOURCES=[
 ('AK2002','Watermarking Relational Databases.pdf','Agrawal & Kiernan. Watermarking Relational Databases. VLDB, 2002. 原文第1页。'),
 ('HGW2019','HGW2019 - numerical database watermarking.pdf','Li et al. A reversible database watermarking method with low distortion. MBE 16(5), 2019. DOI:10.3934/mbe.2019200。原文第1页。'),
 ('DCTZero2018','A fragile zero watermarking schema to check integrity of relational databases based on discrete cosines transform.pdf','Şahin, Ulutaş & İmamoğlu. A fragile zero watermarking schema to check integrity of relational databases based on discrete cosines transform. 2018. DOI:10.5505/pajes.2018.22120。原文第1页。'),
 ('Cui2020','Research on Copyright Protection Method of Material Genome Engineering Data Based on Zero-Watermarking.pdf','Cui & Xu. Research on Copyright Protection Method of Material Genome Engineering Data Based on Zero-Watermarking. Journal on Big Data, 2020. DOI:10.32604/jbd.2020.010590。原文第1页。'),
 ('Rani2022','【2022】Comparative Analysis of Relational Database.pdf','Rani & Halder. Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study. IEEE Access 10, 2022. DOI:10.1109/ACCESS.2022.3157866。PDF第9—14页，正文III—IV节。'),
 ('SCPW2024','【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf','Ren et al. A Robust Database Watermarking Scheme That Preserves Statistical Characteristics. IEEE TKDE 36(6), 2024. DOI:10.1109/TKDE.2023.3324932。PDF第7—11页，正文IV节。2023年在线发表、2024年卷期。'),
 ('TabularMark2024','TabularMark - A Watermarking Technique for Tabular Datasets.pdf','Zheng et al. TabularMark: Watermarking Tabular Datasets for Machine Learning. ACM CCS 2024. DOI:10.1145/3658644.3690373。PDF第7—14页，正文4.1—4.5及结论。')]
source_paths=[ROOT/'baselines_paper'/name for _,name,_ in SOURCES]
assert all(p.exists() for p in source_paths)
refs='\n'.join(f'[{key}] {citation}\n本地: baselines_paper/{name}' for key,name,citation in SOURCES)
survey='Kamran & Farooq. A Comprehensive Survey of Watermarking Relational Databases Research. arXiv:1801.08271, 2018（综述预印本）. https://arxiv.org/abs/1801.08271。摘要核实其按嵌入方式及位置分类，分析优缺点与后续方向。'

start(1,'数值型水印方法与综述研究概况','已有方法形成失真与无失真两条路线，综述研究进一步整理机制和适用条件。',
 '讲述顺序：方法只作概览，重点为后两页评价研究铺垫。失真类以AK和HGW为代表，前者通过密钥控制的数值位修改嵌入标记，后者以直方图空隙降低修改并支持可逆恢复。无失真类展示DCT零水印的完整性核验和材料数据零水印的版权核验。分类依据是发布数值是否被修改；可逆不等于嵌入时无失真。材料数据是一种研究对象，不与失真/无失真并列成第三类。\n国内外工作共同按技术路线呈现，包含IBM、境内及国际合作机构的方法和比较研究，不按作者姓名推定国籍。展示的是代表性文献，不是截至2026年的穷尽检索。\n下方强调综述与实证比较不同：2018综述整理方法与优缺点，2022论文既分类又开展实验。二者不自动等于可运行benchmark发布。\n'+survey+'\n'+refs)
for x,title,subtitle,col in [(70,'失真水印','数值修改与失真控制',TEAL),(830,'无失真水印','数据特征与外部登记',ORANGE)]:
    rect(x,240,700,355,WHITE,GRID,14)
    circle(x+25,268,14,col)
    txt(title,x+56,252,595,'heading',bold=True)
    txt(subtitle,x+27,309,645,'diagram',MUTED)
    line(x+26,351,x+674,351,GRID,1.5)
for x,y,name,desc in [(96,373,'AK · 2002','密钥控制数值位修改，验证数据标记。'),
                       (96,478,'HGW · 2019','利用直方图空隙，降低可逆嵌入失真。'),
                       (856,373,'DCT 零水印 · 2018','分组变换提取特征，检查数据完整性。'),
                       (856,478,'材料数据零水印 · 2020','提取材料数据特征，登记版权凭据。')]:
    txt(name,x,y,642,'body',bold=True)
    txt(desc,x,y+44,642,'body',MUTED)
txt('综述与比较研究',73,632,1455,'heading',bold=True)
for x,title,caption,line1,line2 in [(70,'Kamran & Farooq · 2018','综述预印本','按嵌入方式与位置整理方法，','分析特性及研究方向。'),
                                (830,'Rani & Halder · 2022','IEEE Access · 综述＋实证比较','归纳失真与无失真方法，','进一步比较成本、统计量与鲁棒性。')]:
    line(x,696,x,813,TEAL,3)
    txt(title,x+24,689,648,'body',bold=True)
    txt(caption,x+24,728,648,'caption',TEAL)
    txt(line1,x+24,761,648,'body',MUTED)
    txt(line2,x+24,800,648,'body',MUTED)

start(2,'已有评测研究覆盖成本、统计量与学习任务','以跨方法实证比较为重点，结合算法论文中的评价设计。',
 '本页按研究类型、数据范围、评价内容和条件比较，不把三个论文都称为benchmark。\nRani2022：原文PDF第9页明确选择8个失真算法进行实验，另在IV节评估无失真算法；使用Forest CoverType修改/扩容得到不同规模，Java及同一服务器环境。失真部分对均值与方差、生成/检测时间、删除/更新/插入/置零及复合攻击进行比较。文献讨论了可逆算法，但将其进一步研究留作未来，不能把综述覆盖数当成实际运行方法数。此PPT不需要展示方法总数。\nSCPW：PDF第7页指出使用SOCR-HW的25000条身高体重记录，默认实验n=1500，水印100bit，各基线统一消息长度。用途指标MAE及均值、方差、协方差变化率；攻击看BER，另评容量及复杂度/时间，包含参数分析。不能从统计量保持推出全部科学用途保持。\nTabularMark：PDF第8页包括合成数据与Forest CoverType、HOG数值特征、Boston Housing。模型XGBoost、Random Forest和Linear Regression覆盖分类回归；不是直接对图像嵌入水印。本文表格按表格/数值特征概括，并未把图像水印纳入研究。还包含Adult/Hospital的数据清洗扩展，这不是主学习任务表的完整列表。检测采用z-score，原文第11页指出指标不一致造成直接比较困难；第14页明确检测需要原数据。不能把其原论文的非盲条件替换为项目适配身份。\n'+refs)
cols=[(70,306),(376,284),(660,548),(1208,322)]
for (x,w),title in zip(cols,['代表研究','数据范围','主要评价内容','比较条件']):
    txt(title,x+16,244,w-32,'body',bold=True)
line(70,288,1530,288,TEAL,2)
rows=[
 (308,['Rani & Halder','2022 · IEEE Access','综述＋实证比较'],['Forest CoverType','修改与扩容版本'],['生成／检测时间','均值、方差保持','删除、更新等攻击'],['覆盖两类方法','统一数据与运行环境']),
 (477,['SCPW','2024 · IEEE TKDE','算法论文中的比较'],['SOCR-HW','身高、体重数值表'],['均值、方差、协方差及MAE','误码率、容量与计算成本'],['消息统一为100 bit','参数敏感性分析']),
 (646,['TabularMark','2024 · ACM CCS','算法论文中的比较'],['表格与数值特征','分类、回归任务'],['水印检测、攻击与参数权衡','分类准确率、回归MSE'],['检测需要原始数据','与部分方法分组比较'])]
for y,name,data,metrics,conditions in rows:
    rect(70,y-7,1460,155,SOFT if y==477 else WHITE)
    txt(name[0],86,y,274,'body',bold=True)
    txt(name[1],86,y+41,274,'caption',TEAL)
    txt(name[2],86,y+78,274,'diagram',MUTED)
    for (x,w),strings in zip(cols[1:],[data,metrics,conditions]):
        for j,t in enumerate(strings):txt(t,x+16,y+j*42,w-32,'body',INK)
    line(70,y+152,1530,y+152,GRID,1)
txt('已有研究已开展用途评价；跨研究比较仍需核对数据、指标和检测条件。',75,829,1450,'body',MUTED)

start(3,'现有评价的覆盖范围与比较边界','从代表文献的验证范围出发，明确结论可以支持到哪里。',
 '本页是针对前述代表文献的综合分析，不是对整个领域的缺失证明，也不声称首次进行下游任务评价。\n数据结构：Rani2022采用Forest CoverType统一实验，扩容提高输入规模但不等同于新增不同数据结构。这些结果对关系型表有依据，不能直接推广到连续时序或科学网格。领域中已有时间序列和科学对象水印研究，因此用“不能直接推广”而非“无人研究”。\n用途覆盖：SCPW侧重统计量与数值误差，TabularMark显式包含分类、回归学习任务；科学事件计算等需要对应指标和评价证据，不能以统计量/某模型的保持替代。\n比较协议：SCPW使用100bit消息及BER；TabularMark采用统计检验且需要原始数据，原文4.4明确指出不同检测指标不能直接比较。综合推论是应明确消息、检测方式和辅助信息之后再作比较，而不是声称所有论文没有控制条件。\n页面末尾只引出评价研究空间；具体数据集、方法数量、三类核心实验、创新点以及阶段成果留到后续各部分。\n'+refs)
for x,title,num,col,lit,boundary in [
 (70,'数据结构','01',TEAL,['2022年比较研究采用','Forest CoverType','及其扩容版本。'],['表格实验结论不能直接','推广到连续时间序列和','科学数值网格。']),
 (570,'用途覆盖','02',ORANGE,['SCPW侧重统计量；','TabularMark评价','分类与回归表现。'],['不同用途评价不能替代；','科学任务需要对应的','指标与实验依据。']),
 (1070,'比较协议','03',TEAL,['SCPW使用误码率；','TabularMark采用统计检验，','且检测依赖原始数据。'],['消息量、检测方式和','辅助信息不同，需要','明确条件后再作比较。'])]:
    rect(x,245,460,463,WHITE,GRID,14)
    circle(x+25,271,48,PALE if col==TEAL else WARM)
    txt(num,x+25,280,48,'diagram',col,align='center')
    txt(title,x+94,273,339,'heading',bold=True)
    txt('文献证据',x+27,349,406,'diagram',TEAL)
    for j,t in enumerate(lit):txt(t,x+27,390+j*40,406,'body',INK)
    line(x+27,522,x+433,522,GRID,1.5)
    txt('比较边界',x+27,544,406,'diagram',ORANGE)
    for j,t in enumerate(boundary):txt(t,x+27,585+j*40,406,'body',INK)
txt('进一步研究的空间',74,756,1450,'heading',bold=True)
txt('在更广的数据与用途范围内，开展比较条件明确、结果可复核的评测。',74,807,1450,'body',MUTED)
assert len(slides)==3
assert not any('？' in a.get('s','') for sl in slides for a in sl['items'])
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1国内外研究现状：水印方法与评价研究'
    prs.core_properties.subject='三页国内外研究现状；文字与表格可编辑'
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
    target=OUT/'RP1_国内外研究现状_微软雅黑.pptx'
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
    montage=Image.new('RGB',(800,1350),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,(0,i*450))
    montage.save(OUT/'总览_替代字体.png')


    evidence=dict(slides=3,font=FONT,font_embedded=False,editable=True,
                  page_cm=[STYLE['slide_width_cm'],STYLE['slide_height_cm']],font_template=STYLE['font_sizes_pt'],
                  role_sizes={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths+[STYLE_PATH]},
                  additional_source={'url':'https://arxiv.org/abs/1801.08271','scope':'abstract and metadata'},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    for i,sl in enumerate(slides,1):
        for a in sl['items']:
            if a['kind']=='text' and (a['role'] in ('title','heading') or a['bold']):assert a['color']=='000000'
    assert not any(a.get('role')=='footer' for sl in slides for a in sl['items'])
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 国内外研究现状PPT','',
      '3页：方法与综述概况 → 已有评价研究 → 覆盖范围与比较边界。',
      '页面33.867×19.05厘米。微软雅黑，整数字号；标题与分区标题纯黑；不显示页码或底部尾注。图文可编辑。',
      '沿用 configs/ppt_style.json：标题28pt、副标题18pt、分区标题20pt、正文16pt、图内标签14pt、文献出处标签12pt。',
      '当前环境未安装微软雅黑，字体未嵌入。预览使用Noto Sans SC替代字体，是版式证明，不是PowerPoint实际渲染。',
      '本轮复用本地原论文并核对2018综述摘要；未运行实验，没有把算法论文当成benchmark，也没有声称文献覆盖穷尽。','',
      '## 引用与证据',refs,'',survey]
    for i,sl in enumerate(slides,1):readme+=['',f'## 第{i}页：{sl["title"]}',sl['notes']]
    readme+=['','## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_related_work_ppt_20261027.py`']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=3,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
