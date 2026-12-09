"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_revised_20261027.py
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
OUT = ROOT / 'reports/rp1_background_revised_20261027'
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
    txt('研究背景  /  数值型数据水印',68,34,1380,19,TEAL,True)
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



assert max(mean)<0.00015
start(1,'数值数据共享中的保护与使用需求',
      '数值数据被共享、复制和再次分发，同时持续用于分析与计算。',
      '本页讲稿：本课题关注通用数值数据与科学数值数据。数据提供方将数据共享出去之后，希望保留所有权标识，并按需求进行来源核验或完整性检查；数据使用方拿到数据之后，还需要开展统计分析、机器学习和科学计算。因此，共享既包含保护需求，也包含使用需求。水印通过嵌入标识或登记数据特征，为相应的核验目标提供技术支持。不同方法支持的目标不同，不要求每种方法同时实现所有功能；水印核验也不等同于独立完成法律权属认定。\n本页只说明应用背景，不展开研究内容、实验类别或创新点。零水印采用登记特征的方式，不修改原始数值。\n背景参考：Rani & Halder, Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study, IEEE Access 2022, DOI 10.1109/ACCESS.2022.3157866。项目范围：docs/RP1_Three_Core_Experiments_Hierarchy.md。')
# One readable flow: provider -> shared numerical data -> user.
for x,title,col,fill in [(70,'数据提供方',TEAL,PALE),(590,'共享的数值数据',INK,WHITE),(1110,'数据使用方',ORANGE,WARM)]:
    rect(x,252,420,330,fill)
    txt(title,x+28,278,364,34,col,True)
    line(x+28,335,x+392,335,col,2)
for i,(left,middle,right) in enumerate([
    ('所有权标识','通用数值表','统计分析'),
    ('来源核验','时间序列','机器学习'),
    ('完整性检查','科学数值网格','科学计算')]):
    y=365+i*62
    txt(left,98,y,364,30,INK)
    txt(middle,618,y,364,30,INK)
    txt(right,1138,y,364,30,INK)
arrow(505,416,571,416);arrow(1025,416,1091,416)
rect(70,616,1460,73,WHITE)
txt('水印的作用',94,634,255,29,TEAL,True)
txt('嵌入标识或登记数据特征，为相应核验目标提供技术支持。',350,635,1144,28,INK)
takeaway('数值数据共享需要兼顾数据保护与后续使用。')
txt('不同方法支持不同核验目标；本图展示双方需求，不表示单一方法实现全部功能。',76,807,1450,17,MUTED)

start(2,'数值水印的有效性与数据用途之间的矛盾',
      '嵌入型水印可能修改数值；水印核验成功，仍需评价修改对具体用途的影响。',
      '本页讲稿：嵌入型水印可能通过修改数值实现核验功能，而相同的数据变化可能对不同用途产生不同影响。数值误差小、统计量接近，或某个模型预测不变，都只支持被评价的那部分性质，不能替代其他用途的结果评价。\n以项目已有的OISST海温数据QIM适配结果为例：同一配置3次嵌入，平均海温变化范围为0.000021921710327887922至0.00014554350718043452℃，所以展示为小于0.00015℃。同批成品的海洋热浪MHW事件成员变化率为0.01635605至0.01654124，概括为约1.64%，对应5564至5627个网格点日的事件归属改变。平均海温变化不是单点误差上限，也不是RMSE；事件归属改变不是独立事件数量改变。\n统计量使用432448个海温数值，事件变化率使用任务评分范围，二者分母和聚合方式不同，不直接比较百分比大小。结果仅限当前输入与QIM strength=10.0配置、64 bit消息、3次既有重复，不代表其他方法或区域，也不直接判定数据不可用。本案例仅展示统计量与事件结果，没有声称验证了某个模型预测不变。\n本页的落点是评价需求：水印有效性与具体用途下的数据变化需要同时考察。具体benchmark方案、研究目标与创新点在后续章节介绍；不声称已有工作未考虑用途评价。\n数据来源：reports/rp1_statistics_core_v1/statistics_by_method_field.csv，D04/QIM/full_validation_numeric/sst；reports/rp1_statistics_core_v1/experiment2_main.csv，D04/QIM/primary。精确记录和文件哈希见evidence.json。')
rect(70,226,1460,61,WHITE)
txt('数值误差较小  /  统计量接近  /  某个模型预测不变',94,239,1412,29,INK,True,align='center')
txt('上述结果各反映部分性质，不能代表所有用途得到保持。',80,303,1440,27,MUTED,align='center')
txt('现有案例：OISST 海温数据 · QIM 适配 · 海洋热浪事件识别',78,370,1442,26,INK,True)
for x,col,label,number,desc in [(70,TEAL,'平均海温变化','< 0.00015 ℃','整体均值变化很小'),
                               (820,ORANGE,'事件归属改变比例','约 1.64%','部分网格点日的识别结果改变')]:
    rect(x,420,710,237,WHITE);rect(x,420,710,6,col)
    txt(label,x+28,440,654,27,INK,True)
    txt(number,x+28,488,654,55,col,True)
    txt(desc,x+28,583,654,28,MUTED)
txt('同一输入与配置的 3 次已有嵌入结果；统计量与事件指标的计算范围不同。',78,675,1442,20,MUTED)
takeaway('评价数值水印，需要同时考察水印有效性与具体用途下的数据变化。')
txt('结果变化不直接等于数据不可用。案例来源与完整计算口径见本页备注。',76,807,1450,17,MUTED)

# Visible slide content must follow the confirmed declarative outline.
assert not any('？' in a.get('s','') or '?' in a.get('s','') for sl in slides for a in sl['items'])
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='两页_大纲修订版研究背景；文字和图形可编辑'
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
    target=OUT/'RP1_研究背景_两页_大纲修订版_微软雅黑.pptx'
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
    montage=Image.new('RGB',(800,900),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,(0,i*450))
    montage.save(OUT/'总览_替代字体.png')

    evidence=dict(slides=2,font=FONT,font_embedded=False,editable=True,case_statistics=stats,case_task=task,
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [stat_src,task_src]},
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 研究背景：两页_大纲修订版PPT','',
            '16:9；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '本轮仅复用现有结果制作PPT，没有重新运行实验；原有版本保留。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_revised_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=2,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
