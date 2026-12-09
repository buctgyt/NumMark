"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_research_plan_ppt_20261028.py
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
OUT=ROOT/'reports/rp1_research_plan_ppt_20261028'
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
source_paths=[ROOT/'docs/RP1_Three_Core_Experiments_Hierarchy.md',ROOT/'docs/Watermark_System_Design_v2.0.md',ROOT/'docs/Watermark_System_Implementation_v0.2.md']
refs='依据：docs/RP1_Three_Core_Experiments_Hierarchy.md；系统历史设计与实施文档。当前范围以数值数据、直接嵌入和零水印为准；不沿用旧系统方案中的生成数据分支。'
survey='本稿为已确认研究规划的PPT表达，不表示系统全部实现，也不宣称拟创新点已获新颖性验证。'

def start_section(section,title,subtitle,notes):
    start(len(slides)+1,title,subtitle,notes+'\n'+refs)
    # Replace the shared small section label, retaining its font role.
    slides[-1]['items'][2]['s']=section

def lines(strings,x,y,w,role='body',color=INK,step=42):
    for j,t in enumerate(strings):txt(t,x,y+j*step,w,role,color)

def content_block(x,y,w,num,title,body,col=TEAL):
    circle(x,y+5,45,PALE if col==TEAL else WARM)
    txt(num,x,y+10,45,'diagram',col,align='center')
    txt(title,x+65,y,w-65,'heading',bold=True)
    lines(body,x+65,y+58,w-65,step=41)

start_section('研究内容','研究内容：benchmark与水印系统',
 'benchmark建立评价依据，水印系统将方法操作与评价流程集成为可运行工具。',
 '本页回答做什么。两条主线共享数据适配、方法接口和评价模块。benchmark的三类核心实验名称以当前实验层级文档为准。系统定位为研究原型，先覆盖已接入方法，不承诺任意输入或所有方法自动兼容。零水印登记不伪装为数据嵌入。实验规模与已完成状态放入阶段成果部分，不在本页混入。')
for x,title,col in [(70,'研究一：数值型水印benchmark',TEAL),(835,'研究二：数值型数据水印系统',ORANGE)]:
    txt(title,x,244,695,'heading',bold=True)
    line(x,296,x+695,296,col,3)
content_block(73,330,690,'01','数据与方法接入',[
 '选取数值表、时间序列和数值网格，',
 '适配代表水印方法，明确精度与字段约束。'])
content_block(73,493,690,'02','三个核心实验',[
 '评价水印兼容性与成本、数据用途影响，',
 '以及一般水印的鲁棒性与参数权衡。'])
content_block(73,656,690,'03','比较与适用条件分析',[
 '联合观察检测、任务变化和运行成本，',
 '分析不同方法的适用范围与失败情况。'])
content_block(838,330,690,'01','数据与方法管理',[
 '管理输入数据、方法能力与参数，',
 '检查所选方法是否满足数据的输入条件。'],ORANGE)
content_block(838,493,690,'02','水印操作与独立核验',[
 '提供嵌入与检测、零水印登记与核验，',
 '并保存水印数据或相应的登记信息。'],ORANGE)
content_block(838,656,690,'03','评价联动与结果管理',[
 '复用benchmark模块生成对比报告，',
 '关联数据版本、方法配置和运行记录。'],ORANGE)

start_section('研究目标','研究目标：形成评价依据与可运行系统',
 '分别形成可复用的评价基准与可运行的系统原型。',
 '本页明确分为benchmark目标和系统目标两栏，每栏按用户给定旧版内容展开两项目标，benchmark为评价基准与适用条件，系统为可运行原型与复核扩展。适用性判断限定在实际验证的数据、任务与参数范围；没有用途阈值时报告变化和不确定性，不创设无依据的统一可用/不可用门槛。新数据与新方法通过接口扩展仍需要预检和对应验证。')
goals=[
 (70,'benchmark目标',TEAL,
  '建立可复用的数值型水印评价基准',
  ['在明确比较条件下，评价代表方法在不同',
   '数值数据上的水印有效性、数据用途影响',
   '和计算成本，为方法与参数选择提供',
   '实验依据。'],
  '形成有证据支持的适用条件总结',
  ['识别能够有效检测且用途影响较小的配置，',
   '以及检测失败或任务性能下降的配置；',
   '说明结论适用的数据、任务和参数范围。']),
 (835,'系统目标',ORANGE,
  '实现可运行的水印系统原型',
  ['将方法适配与评价流程集成为系统，',
   '支持数据接入、水印嵌入或登记、',
   '检测或核验，以及评价报告导出。'],
  '支持实验复核与后续扩展',
  ['保存数据、方法、参数和结果之间的',
   '对应关系，使已有实验可以复核，',
   '新数据或新方法可以通过接口接入。'])]
for x,title,col,first,body1,second,body2 in goals:
    txt(title,x,244,695,'heading',bold=True)
    line(x,296,x+695,296,col,3)
    txt(first,x+6,335,683,'heading',bold=True)
    lines(body1,x+6,400,683,step=44)
    txt(second,x+6,620,683,'heading',bold=True)
    lines(body2,x+6,685,683,step=44)

def innovation(x,title,body,col=TEAL):
    line(x,237,x,354,col,4)
    txt(title,x+24,231,672,'heading',bold=True)
    lines(body,x+24,287,672,step=40)

def node(x,y,w,h,title,details=(),fill=WHITE,terminal=False):
    rect(x,y,w,h,fill,GRID,15 if terminal else 3)
    title_y=y+15 if details else y+(h-34)/2
    txt(title,x+10,title_y,w-20,'diagram',bold=True,align='center')
    for j,t in enumerate(details):txt(t,x+10,y+54+j*30,w-20,'caption',MUTED,align='center')

def route(points,color=TEAL):
    # Orthogonal dataflow: the arrowhead only appears at the receiving node.
    assert all(x==xx or y==yy for (x,y),(xx,yy) in zip(points,points[1:]))
    path(points[:-1],color,2.6)
    arrow(*points[-2],*points[-1],color,2.6)

start_section('创新点及技术路线','benchmark：拟创新点与技术路线',
 '以数据结构和具体用途组织评价，在明确条件下形成跨方法比较证据。',
 '拟创新点1：跨数据类型的水印兼容性评价，覆盖数值表、时间序列与数值网格，检验不同输入条件下嵌入/登记及检测/核验的有效性。拟创新点2：水印有效性与数据用途影响的联合评价，同时考察水印效果与机器学习、科学计算的变化。消息量、辅助信息、原始数据访问要求与扰动预算等比较条件作为技术路线支撑，不单独作为拟创新点。创新性有待与已有工作和实验结果共同支撑，不以数量多或界面开发作为独立学术创新。\n图为研究流程图，实线箭头表示数据/结果进入后续环节；输入和输出使用圆角框，处理使用直角框。三个实验是并行评价模块，并非顺序运行。零水印不进入实验三；原始数据不变时复用原任务结果。三种对照为原始、适配后未水印及水印数据，分离适配与水印的影响。方法兼容性失败、检测失败和接口不支持均保留状态，不通过静默过滤制造全成功结果。')
innovation(72,'一、跨数据类型的水印兼容性评价',[
 '覆盖数值表、时间序列与数值网格，',
 '检验方法能否有效嵌入或登记、检测或核验。'])
innovation(837,'二、水印有效性与用途影响的联合评价',[
 '同时考察水印效果与任务、科学计算的变化，',
 '分析有效检测与用途保持能否同时满足。'])
txt('技术路线',74,393,300,'heading',bold=True)
txt('实线箭头：数据与结果的流转',1110,403,420,'caption',MUTED,align='right')
# Input layer: two independent sources, merged before the protocol stage.
node(70,474,210,91,'数值数据',['通用数据／科学数据'],PALE,True)
node(70,618,210,91,'代表水印方法',['方法能力与输入条件'],PALE,True)
node(335,530,220,145,'共同实验协议',['数据预检与适配','固定比较条件'],SOFT)
node(610,530,220,145,'嵌入／零水印登记',['原始／适配后未水印','水印数据的配对对照'],SOFT)
node(890,459,310,91,'实验一：兼容性与成本',['检测／核验、约束与资源'],PALE)
node(890,575,310,91,'实验二：数据用途影响',['统计量、任务与科学计算'],PALE)
node(890,691,310,91,'实验三：鲁棒性与参数',['一般水印的攻击与权衡'],PALE)
node(1260,530,270,175,'分组比较与边界分析',['方法适用条件','用途变化与性能代价','失败案例与证据范围'],WARM,True)
path([(280,519),(307,519),(307,663),(280,663)],TEAL,2.6)
route([(307,602),(335,602)])
route([(555,602),(610,602)])
path([(830,602),(858,602)],TEAL,2.6)
path([(858,504),(858,736)],TEAL,2.6)
for yy in [504,620,736]:route([(858,yy),(890,yy)])
for yy in [504,620,736]:path([(1200,yy),(1229,yy)],TEAL,2.6)
path([(1229,504),(1229,736)],TEAL,2.6)
route([(1229,617),(1260,617)])
txt('零水印不进入鲁棒性实验；原始数值未变时，复用原始任务结果。',74,823,1456,'body',MUTED)

start_section('创新点及技术路线','水印系统：拟创新点与技术路线',
 '复用benchmark的方法与评价模块，连接数据处理、独立核验和结果复核。',
 '本页是系统规划，并非当前实现状态。拟创新点以工程集成贡献表述：能力驱动的统一方法接入，以及同成品水印结果与用途评价的关联。界面、上传或一般调度本身不作为独立学术创新。\n流程图有两个入口。主流程先检查输入与能力条件，满足时分为嵌入式水印或零水印登记，再对同一保存成品进行检测/核验及适用的用途与成本评价，形成报告。条件不满足返回原因，不执行相应方法。独立核验入口接收待检数据与凭据，只执行方法支持的检测或核验；无原始数据/参考任务时不强行计算用途指标。检测器仅接收该方法允许的信息，评测器拥有原始数据不意味着检测器可以访问。\n右侧统一报告与归档关联数据版本、方法参数、辅助信息与输出记录。密钥以引用方式管理，不把密钥明文导出到报告。支持能力按实际接入范围显示；新输入需适配预检。')
line(72,237,72,354,ORANGE,4)
txt('拟创新点：水印操作与用途评价一体化',96,231,1434,'heading',bold=True)
lines(['通过统一方法接口，连接嵌入或登记、检测或核验与用途评价；',
       '关联同一份数据的水印效果、任务变化和运行配置，使结果能够复核。'],
      96,287,1434,step=40)
txt('技术路线',74,393,300,'heading',bold=True)
txt('实线箭头：数据与结果的流转',1110,403,420,'caption',MUTED,align='right')
node(70,467,250,121,'数据与配置入口',['导入数据、选择用途','选择方法与参数'],PALE,True)
node(380,467,250,121,'兼容性与能力检查',['数据结构、精度与约束','可执行操作及辅助信息'],SOFT)
node(700,450,250,91,'失真水印嵌入',['保存水印数据'],PALE)
node(700,579,250,91,'零水印登记',['保留原值、保存登记信息'],PALE)
node(1010,508,250,121,'调用评价模块',['检测／核验、用途与成本','按能力复用benchmark'],SOFT)
node(1320,508,210,303,'报告与结果归档',['核验结果','用途变化与成本','数据与方法版本','参数和运行记录'],WARM,True)
node(380,623,250,67,'返回不兼容原因',fill=WARM)
node(70,744,250,91,'独立核验入口',['待检数据与所需凭据'],PALE,True)
node(380,744,250,91,'执行检测／核验',['按方法能力调用接口'],SOFT)
route([(320,527),(380,527)])
route([(630,527),(665,527),(665,495),(700,495)])
route([(665,527),(665,624),(700,624)])
txt('通过',636,464,62,'caption',TEAL)
route([(505,588),(505,618)],ORANGE)
path([(950,495),(980,495),(980,624),(950,624)],TEAL,2.6)
route([(980,568),(1010,568)])
route([(1260,568),(1320,568)])
route([(320,789),(380,789)])
route([(630,789),(1320,789)])
txt('独立核验不强制调用用途评价',763,744,475,'caption',MUTED,align='center')

assert len(slides)==4

def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1研究内容、研究目标、拟创新点与技术路线'
    prs.core_properties.subject='四页：研究内容、研究目标、benchmark及系统的拟创新点与技术路线'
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
            elif kind=='image':
                ps.shapes.add_picture(a['file'],X(x),Y(y),width=X(w),height=Y(h))
                c.drawImage(a['file'],x,H-y-h,width=w,height=h,mask='auto')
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
    target=OUT/'RP1_研究内容_研究目标_创新点及技术路线_微软雅黑.pptx'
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
    assert len(check.slides)==4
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
    assert len([n for n in entries if n.startswith('ppt/media/')])==0
    typefaces=set()
    for n,b in entries.items():
        if n.startswith('ppt/') and n.endswith('.xml'):
            typefaces.update(el.attrib['typeface'] for el in etree.fromstring(b).iter() if 'typeface' in el.attrib)
    assert typefaces=={FONT},typefaces
    doc=pymupdf.open(pdf);thumbs=[]
    for i,page in enumerate(doc):
        p=page.get_pixmap(matrix=pymupdf.Matrix(1280/PAGE_W_PT,1280/PAGE_W_PT));p.save(OUT/f'预览_{i+1:02}.png')
        im=Image.open(OUT/f'预览_{i+1:02}.png').convert('RGB');im.thumbnail((800,450));thumbs.append(im)
    montage=Image.new('RGB',(1600,900),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,((i%2)*800,(i//2)*450))
    montage.save(OUT/'总览_替代字体.png')


    evidence=dict(slides=4,font=FONT,font_embedded=False,editable=True,
                  page_cm=[STYLE['slide_width_cm'],STYLE['slide_height_cm']],font_template=STYLE['font_sizes_pt'],
                  role_sizes={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths+[STYLE_PATH]},
                  diagram_style='native editable shapes; orthogonal left-to-right dataflow; explicit operation branches',
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    for i,sl in enumerate(slides,1):
        for a in sl['items']:
            if a['kind']=='text' and (a['role'] in ('title','heading') or a['bold']):assert a['color']=='000000'
    assert not any(a.get('role')=='footer' for sl in slides for a in sl['items'])
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# RP1研究规划PPT','',
      '四页：研究内容；研究目标；benchmark拟创新点与技术路线；水印系统拟创新点与技术路线。',
      '页面33.867×19.05厘米；微软雅黑；标题28pt、分区标题20pt、正文16pt、图内14pt、图注12pt，均为整数。同层级跨页一致，标题纯黑，无页码及底部尾注。',
      '技术路线采用原生可编辑形状与连接线，按输入、处理、评价、输出从左到右排列，分支使用直角走线。圆角为输入/输出，直角为处理模块；实线箭头为数据/结果流转，不用箭头混示模块依赖。',
      'benchmark三实验并列；失真水印与零水印按目标区分。系统独立核验无需强行执行用途评价，兼容检查失败返回原因。',
      '使用既有文档作为范围依据，旧系统方案中已退出的生成分支未沿用。拟创新点为研究主张，不代表已完成新颖性验证；系统图为规划，不代表全部能力已实现。',
      '当前环境未安装微软雅黑，PPT指定字体但不嵌入；PDF/PNG为Noto Sans SC替代字体版式预览，不是PowerPoint实际渲染。',
      '',refs,survey]
    for i,sl in enumerate(slides,1):readme+=['',f'## 第{i}页：{sl["title"]}',sl['notes']]
    readme+=['','## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_research_plan_ppt_20261028.py`']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=4,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
