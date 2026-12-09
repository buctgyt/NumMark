"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_two_slides_20261027.py
"""
from pathlib import Path
import csv, hashlib, io, json, zipfile
from lxml import etree
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_background_two_slides_20261027'
OUT.mkdir(parents=True, exist_ok=True)
FONT = 'Microsoft YaHei'
W, H = 1600, 900
INK, TEAL, ORANGE = '15334A', '087F8C', 'C56631'
MUTED, BG, GRID, WHITE = '5C7281', 'F4F7FA', 'DCE5EB', 'FFFFFF'
PALE, WARM = 'E8F4F3', 'FCF0E7'
for weight in ['Regular', 'Bold']:
    pdfmetrics.registerFont(TTFont('SC'+weight, str(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')))

slides=[]
def rect(x,y,w,h,fill=WHITE,stroke=None):
    slides[-1]['items'].append(dict(kind='rect',x=x,y=y,w=w,h=h,fill=fill,stroke=stroke))
def txt(s,x,y,w,size=28,color=INK,bold=False,align='left',h=None):
    slides[-1]['items'].append(dict(kind='text',s=s,x=x,y=y,w=w,h=h or size*1.5,size=size,color=color,bold=bold,align=align))
def line(x,y,x2,y2,color=GRID,width=2):
    slides[-1]['items'].append(dict(kind='line',x=x,y=y,x2=x2,y2=y2,color=color,width=width))
def arrow(x,y,x2,y2):
    line(x,y,x2,y2,MUTED,3); line(x2-13,y2-9,x2,y2,MUTED,3); line(x2-13,y2+9,x2,y2,MUTED,3)
def start(n,title,sub,notes):
    slides.append(dict(title=title,notes=notes,items=[]))
    rect(0,0,W,H,BG);rect(0,0,14,H,TEAL)
    txt('研究背景  /  数值型数据水印 BENCHMARK',68,34,1380,19,TEAL,True)
    txt(title,68,92,1470,45,INK,True)
    txt(sub,70,162,1455,25,MUTED)
    line(70,832,1530,832)
    txt('RP1  ·  研究背景',70,853,800,17,MUTED)
    txt(f'{n:02}',1450,848,80,23,MUTED,align='right')
def takeaway(s):
    rect(70,720,1460,83,INK)
    txt(s,94,738,1412,31,WHITE,True,align='center')


# Read the existing evidence; no embedding or task experiments are run.
stat_src=ROOT/'reports/rp1_statistics_core_v1/statistics_by_method_field.csv'
task_src=ROOT/'reports/rp1_statistics_core_v1/experiment2_main.csv'
stats=next(r for r in csv.DictReader(stat_src.open(encoding='utf-8-sig')) if r['dataset']=='D04' and r['method']=='QIM' and r['scope']=='full_validation_numeric')
task=next(r for r in csv.DictReader(task_src.open(encoding='utf-8-sig')) if r['dataset']=='D04' and r['method']=='QIM' and r['module']=='primary')
assert stats['repeats']==task['repeats']=='3'
assert '5564' in task['affected'] and '5627' in task['affected']
mean=json.loads(stats['watermark_mean_delta_range'])
var=json.loads(stats['watermark_variance_relative_delta_range'])
mean_label=f'{mean[0]:.6f}—{mean[1]:.6f} ℃'
var_label=f'{var[0]*100:.4f}%—{var[1]*100:.4f}%'

start(1,'数值数据共享：既要可核验，也要支持后续分析',
      '研究对象：通用数值数据与科学数值数据，覆盖数值表、时间序列和数值网格。',
      '讲述建议：我们关注的是数值数据。数值表、时间序列和科学网格被共享、复制后，还会继续用于统计分析、机器学习和科学计算。数据提供者希望核验数据的来源、所有权标识或完整性；不同水印方法承担不同核验目标，并非每种方法同时实现所有功能。使用者则关心数据处理后任务结果受到什么影响。嵌入型水印通常会修改数据，因此需要同时评价水印功能与用途影响。零水印从数据提取特征用于登记和核验，不修改原始数值，需独立分组。\n背景参考：Rani & Halder, Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study, IEEE Access 2022, DOI 10.1109/ACCESS.2022.3157866。研究对象与分组依据：docs/RP1_Three_Core_Experiments_Hierarchy.md。此页为概念图，不表示水印能独立完成法律权属认定。')
# Three forms of numerical data, drawn as editable vector elements.
for x,title in [(70,'通用数值表'),(570,'时间序列'),(1070,'科学数值网格')]:
    rect(x,225,460,177,WHITE)
    txt(title,x+24,244,412,28,INK,True)
for i,s in enumerate(['12.6    0.38    105','13.1    0.41    108']):
    rect(94,296+i*44,412,35,PALE);txt(s,112,299+i*44,376,23,TEAL)
points=[(600,351),(641,337),(682,349),(723,312),(764,328),(805,303),(846,335),(887,319),(928,326),(977,300)]
line(600,369,996,369,GRID,2)
for (x,y),(x2,y2) in zip(points,points[1:]):line(x,y,x2,y2,TEAL,4)
for i in range(3):
    for j in range(7):
        rect(1096+j*57,296+i*28,51,22,['DCEFEA','AFD6D2','70AFB0','358A94'][(i+j)%4])
# Data lifecycle.
for x,w,title,detail in [(70,340,'数据提供','所有权 / 来源 / 完整性'),(482,380,'水印处理与共享','嵌入或登记 → 共享、复制'),(934,596,'共享后的分析与计算','统计分析 · 机器学习 · 科学计算')]:
    rect(x,435,w,105,INK if x==482 else WHITE)
    txt(title,x+20,448,w-40,29,WHITE if x==482 else INK,True,align='center')
    txt(detail,x+18,493,w-36,22,'CBE7E6' if x==482 else MUTED,align='center')
arrow(422,486,468,486);arrow(875,486,920,486)
rect(70,576,710,112,PALE);rect(820,576,710,112,WARM)
txt('核验需求',94,590,650,22,TEAL,True)
txt('水印能否可靠检出或核验？',94,628,650,31,INK,True)
txt('用途需求',844,590,650,22,ORANGE,True)
txt('数值修改会怎样影响任务结果？',844,628,650,31,INK,True)
takeaway('核心矛盾：嵌入水印可能改变数据，核验成功仍需结合用途评价。')
txt('注：零水印不修改原数值，其核验目标与辅助信息单独登记。',76,806,1440,17,MUTED)

start(2,'为什么需要面向具体用途的 Benchmark？',
      '数值误差、统计量和模型预测各反映部分性质，不能相互替代。',
      '讲述建议：以项目已有OISST海温数据的QIM适配为例。同一配置的3次嵌入中，平均海温仅增加约0.000022至0.000146℃，方差相对增加约0.0047%至0.0084%。但同批成品的海洋热浪MHW事件成员变化率约1.64%，对应5564至5627个网格点日的事件归属发生变化。这不是事件数量，也不代表1.64%的独立事件改变，更不直接表示数据不可用。统计量使用全部432448个海温数值；事件变化率使用相应任务评分范围，二者聚合方式与分母不同，不能直接比较百分比大小。\n本例只是已有单一输入及配置下的实测结果。QIM参数strength=10.0、64 bit消息、3次重复；本页不据此推断其他方法或其他区域。均值变化不是RMSE或单点误差上限。也没有以该案例证明某个机器学习模型预测不变。\n由此引出本课题：在明确输入、消息量、参数、辅助信息与用途条件下，对多种数值型水印方法进行分组比较，同时报告核验效果和用途变化，形成可复核的方法选择依据。已有工作也有统计量或机器学习效用评价，本课题不声称首次考虑数据用途。\n证据：reports/rp1_statistics_core_v1/statistics_by_method_field.csv，D04/QIM/full_validation_numeric/sst；reports/rp1_statistics_core_v1/experiment2_main.csv，D04/QIM/primary。精确行与文件哈希见同目录evidence.json。')
rect(70,222,1460,53,INK)
txt('现有案例  |  OISST 海温数据 × QIM 适配 × 海洋热浪（MHW）识别',92,232,1416,27,WHITE,True)
rect(70,294,710,244,WHITE);rect(820,294,710,244,WHITE)
txt('整体统计量变化较小',96,311,654,28,TEAL,True)
txt('平均海温变化',96,363,654,21,MUTED)
txt(mean_label,96,395,654,39,TEAL,True)
txt('方差相对变化：'+var_label,96,472,654,25,MUTED)
txt('具体事件识别结果仍有变化',846,311,654,28,ORANGE,True)
txt('约 1.64%',846,365,654,55,ORANGE,True)
txt('网格点日的事件归属发生变化',846,434,654,27,INK)
txt('对应 5,564—5,627 个网格点日',846,478,654,25,MUTED)
txt('同一输入与配置，3 次已有嵌入；统计量与事件指标的计算范围不同，变化不直接等于“不可用”。',76,549,1450,20,MUTED)
rect(70,596,1460,101,PALE)
txt('需要统一比较什么？',96,612,360,26,TEAL,True)
txt('不同数据 × 不同方法 × 具体用途',495,610,995,31,INK,True)
txt('登记可比较条件，同时呈现水印效果与用途代价',495,655,995,24,MUTED)
takeaway('本课题：构建数值型数据水印 Benchmark，为具体用途下的方法选择提供依据。')
txt('来源：本项目已有 OISST/QIM 统计量与 MHW 评价；详细口径与源文件见本页备注。',76,806,1450,17,MUTED)
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='两页研究背景；文字和图形可编辑'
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
                c.setStrokeColor(HexColor('#'+a['color']));c.setLineWidth(a['width']);c.line(x,H-y,a['x2'],H-a['y2'])
                continue
            w,h=a['w'],a['h']
            assert min(x,y,w,h)>=0 and x+w<=W and y+h<=H,(sn,a)
            if kind=='rect':
                s=ps.shapes.add_shape(MSO_SHAPE.RECTANGLE,Inches(x/100),Inches(y/100),Inches(w/100),Inches(h/100))
                s.fill.solid();s.fill.fore_color.rgb=RGBColor.from_string(a['fill']);s.line.fill.background()
                c.setFillColor(HexColor('#'+a['fill']));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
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
    target=OUT/'RP1_研究背景_两页_微软雅黑.pptx'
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
    montage=Image.new('RGB',(1600,450),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,((i%2)*800,(i//2)*450))
    montage.save(OUT/'总览_替代字体.png')

    evidence=dict(slides=2,font=FONT,font_embedded=False,editable=True,case_statistics=stats,case_task=task,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [stat_src,task_src]},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 研究背景：两页PPT','',
            '16:9；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '本轮仅复用现有结果制作PPT，没有重新运行实验；原有五页版本不变。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_two_slides_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=2,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
