"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_three_slides_20261027.py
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
OUT = ROOT / 'reports/rp1_background_three_slides_20261027'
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


start(1,'数据提供方：共享之后，如何核验数据？',
      '通用数值表、时间序列与科学数值网格，都可能被共享、复制和再次分发。',
      '讲述建议：先从数据提供方的需求出发。数据发布之后容易被复制和再次分发，提供方希望保留可核验的所有权标识、检查来源，或发现内容被修改。所有权、来源与完整性是不同目标，分别由相应机制支持，不能把所有功能归给每一种水印方法。水印提供技术核验线索，不独立完成法律权属判定。嵌入型方法将标识写入数据，零水印通过数据特征登记后核验，二者分组评价。\n背景参考：Rani & Halder, Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study, IEEE Access 2022, DOI 10.1109/ACCESS.2022.3157866；项目范围：docs/RP1_Three_Core_Experiments_Hierarchy.md。')
rect(70,242,430,420,INK)
txt('数据提供方',104,274,362,38,WHITE,True)
txt('发布',104,361,362,30,'CBE7E6')
line(116,410,116,452,'CBE7E6',3)
txt('共享与复制',104,473,362,30,WHITE,True)
txt('希望保留可核验的标识',104,585,362,25,'CBE7E6')
for y,num,title,desc in [(252,'01','所有权标识','能否验证预先登记的水印标识？'),
                         (393,'02','来源核验','能否关联到登记的数据来源？'),
                         (534,'03','完整性检查','能否发现目标范围内的数据修改？')]:
    txt(num,558,y+5,90,32,TEAL,True)
    txt(title,662,y,836,34,INK,True)
    txt(desc,662,y+56,836,29,MUTED)
    if num!='03':line(662,y+116,1510,y+116)
takeaway('提供方关心：共享后的数据，能否完成预定的水印核验？')
txt('不同方法支持不同核验目标；嵌入型水印与零水印分别评价。',76,807,1450,17,MUTED)

start(2,'数据使用方：加入水印后，任务会受到什么影响？',
      '嵌入型水印可能修改数值；数据使用者仍需完成原有的分析与计算。',
      '讲述建议：换到数据使用者的角度。同一份数值数据可能用于统计分析、模型预测和科学计算。使用方关心的是水印处理是否影响这些用途：统计分布变多少、预测和模型误差变多少、事件识别或累计计算变多少。每类用途需要对应指标。统计量接近或一个模型预测不变，只能说明被检查的性质，不能代替其他用途评价。不能把任何变化自动判定为不可用；有明确用途条件时才做条件判定。本页三类内容是用途例子，不是新增实验分类。\n依据：docs/RP1_Three_Core_Experiments_Hierarchy.md，实验二的数据统计量保持、机器学习任务、科学计算与信号指标。零水印不修改原数值，其核验效果单独评价。')
rect(70,242,430,420,INK)
txt('数据使用方',104,274,362,38,WHITE,True)
txt('接收水印数据',104,361,362,30,'CBE7E6')
line(116,410,116,452,'CBE7E6',3)
txt('分析与计算',104,473,362,30,WHITE,True)
txt('希望保留任务所需的信息',104,585,362,25,'CBE7E6')
for y,num,title,desc in [(252,'01','统计分析','均值、方差与数据分布如何变化？'),
                         (393,'02','机器学习','预测结果与任务误差如何变化？'),
                         (534,'03','科学计算','事件识别、累计量与信号特征如何变化？')]:
    txt(num,558,y+5,90,32,ORANGE,True)
    txt(title,662,y,836,34,INK,True)
    txt(desc,662,y+56,836,29,MUTED)
    if num!='03':line(662,y+116,1510,y+116)
takeaway('使用方关心：在具体用途下，水印带来了多大的任务代价？')

start(3,'本课题：把水印核验与数据用途放在一起比较',
      '现有案例：OISST 海温数据 × QIM 适配 × 海洋热浪（MHW）识别',
      '讲述建议：前两页分别说明两端需求，第三页解释为什么需要benchmark。项目已有OISST/QIM案例中，同一配置的3次嵌入，平均海温变化范围为0.000021921710327887922至0.00014554350718043452℃，展示时概括为小于0.00015℃。但海洋热浪MHW事件成员变化率为0.01635605至0.01654124，即约1.64%，对应5564至5627个网格点日的事件归属改变。均值变化不是每个数值的误差上限，也不是RMSE。事件归属改变不是独立事件数量变化。\n统计量使用432448个海温数值，事件变化使用任务评分范围，两者分母和聚合方式不同。结果仅限已测试输入与QIM strength=10.0配置、64 bit消息、3次重复，不据此判定普遍不可用。本例没有检测结果卡，也不推断未展示的检测性能。\n该案例说明统计量不能代替事件输出评价。同理，某个模型的预测保持只支持该模型和任务的结论。本课题在明确输入、消息量、参数和辅助信息的条件下，比较多种方法的核验效果与用途代价，为方法和配置选择提供依据。已有研究也做统计量和机器学习效用评价，不主张首次考虑数据用途。\n证据：reports/rp1_statistics_core_v1/statistics_by_method_field.csv，D04/QIM/full_validation_numeric/sst；reports/rp1_statistics_core_v1/experiment2_main.csv，D04/QIM/primary。精确行与哈希见evidence.json。')
for x,col,label,number,desc in [(70,TEAL,'平均海温变化','< 0.00015 ℃','整体均值变化很小'),
                               (820,ORANGE,'事件归属改变比例','约 1.64%','部分网格点日的识别结果改变')]:
    rect(x,242,710,255,WHITE)
    rect(x,242,710,6,col)
    txt(label,x+30,271,650,30,INK,True)
    txt(number,x+30,329,650,59,col,True)
    txt(desc,x+30,426,650,28,MUTED)
txt('统计量接近，不能替代具体用途的结果评价。',82,540,1436,37,INK,True,align='center')
# Two ends converge into the benchmark, with no additional experiment taxonomy.
rect(70,622,400,57,PALE);txt('提供方：水印可核验',90,632,360,27,TEAL,True,align='center')
arrow(488,651,556,651)
rect(580,612,440,77,INK);txt('统一条件下的分组比较',597,632,406,29,WHITE,True,align='center')
line(1044,651,1112,651,MUTED,3);line(1044,651,1057,642,MUTED,3);line(1044,651,1057,660,MUTED,3)
rect(1130,622,400,57,WARM);txt('使用方：用途影响明确',1147,632,366,27,ORANGE,True,align='center')
takeaway('构建数值型数据水印 Benchmark，为具体用途下的方法与配置选择提供依据。')
txt('案例为既有 3 次嵌入结果；指标计算范围不同，变化不直接等于不可用。详细来源与口径见备注。',76,807,1450,17,MUTED)
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='三页研究背景；文字和图形可编辑'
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
    target=OUT/'RP1_研究背景_三页_微软雅黑.pptx'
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

    evidence=dict(slides=3,font=FONT,font_embedded=False,editable=True,case_statistics=stats,case_task=task,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [stat_src,task_src]},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 研究背景：三页PPT','',
            '16:9；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '本轮仅复用现有结果制作PPT，没有重新运行实验；原有两页和五页版本保留。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_three_slides_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=3,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
