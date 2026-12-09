"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_explained_20261027.py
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
OUT = ROOT / 'reports/rp1_background_explained_20261027'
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

start(1,'数据水印为共享数据提供可核验的标识',
      '用于数据保护：核验所有权标识与来源；接收方专属标识还可支持泄露副本追踪。',
      '讲述建议：先用一个例子介绍水印。数据提供方把一串代表身份的信息W嵌入原始数值数据，得到含水印的数据。数据共享之后，核验方按对应规则提取W′，与登记标识比对，验证对应标识。图中1011是原理示意，不是实验消息。密钥、必要辅助信息和检测规则在此图中省略，不表示任何人无凭据即可提取。\n所有者标识支持所有权或来源核验；接收方专属标识使不同副本可以被区分，从而支持泄露副本追踪。仅使用同一个所有者标识不自动识别泄露接收方。这里介绍的是技术核验依据，不独立判定法律权属，也不声称可阻止数据复制。\n本课题还包含无失真水印，当前对应零水印实现：从数据提取特征，结合身份/密钥等生成外部凭据并登记；核验时重新计算特征，结合已登记凭据核验，原始数值不变。无失真并非仅能做溯源，也可用于所有权或完整性核验，具体取决于方案。若各接收方数据副本完全相同，单凭数据特征一般无法区分具体泄露接收方。\n参考：Li, Swarup & Jajodia, Fingerprinting relational databases: Schemes and specialities, IEEE TDSC 2005, DOI10.1109/TDSC.2005.12，https://ink.library.smu.edu.sg/sis_research/1071/；Camara et al., Distortion-Free Watermarking Approach for Relational Database Integrity Checking, 2014, DOI10.1155/2014/697165。')
txt('有失真水印：通过修改数据嵌入标识',78,224,1442,27,TEAL,True)
for x,title,main,desc in [(70,'原始数值数据 + 标识','W = 1011','标识由数据提供方设定'),
                          (590,'含水印的数值数据','数据携带标识','共享、复制后进入核验'),
                          (1110,'提取或检测水印','W′ = 1011','与登记标识比对')]:
    rect(x,278,420,214,WHITE)
    txt(title,x+24,297,372,28,INK,True)
    txt(main,x+24,352,372,39,TEAL,True)
    txt(desc,x+24,432,372,24,MUTED)
arrow(505,382,570,382);arrow(1025,382,1090,382)
txt('嵌入',486,328,102,22,MUTED,align='center')
txt('提取',1006,328,102,22,MUTED,align='center')
rect(70,520,1460,51,PALE)
txt('所有者标识 → 来源与所有权核验     接收方专属标识 → 泄露副本追踪',90,531,1420,27,TEAL,True,align='center')
txt('无失真水印：本项目采用零水印，不修改原始数值',78,595,1442,27,INK,True)
txt('数据 → 提取特征 → 生成并登记凭据；核验时重新计算特征并比对',78,643,1442,27,MUTED)
takeaway('水印通过标识嵌入或特征登记，为共享数据提供核验依据。')
txt('流程为原理示意；具体核验需对应的密钥、规则及必要辅助信息。',76,807,1450,17,MUTED)

start(2,'数值水印的有效性与数据用途之间的矛盾',
      '研究对象包括通用数值表、时间序列和科学数值网格。',
      '讲述建议：理解水印之后，再讨论数值数据特有的评价需求。保护端希望水印能可靠提取或核验，使用端希望数据仍能支持统计分析、机器学习和科学计算。有失真水印通过修改数值嵌入标识，这些修改可能改变统计分布、模型输出或科学计算结果。因此核验成功并不同时证明用途保持。无失真水印不改变原数值，其评价重点是核验有效性和登记条件，不将它强行归入数值扰动造成任务变化的矛盾。\n本页提出评价需求，不介绍具体实验内容、研究目标或创新点。也不主张所有水印修改必然损害数据用途。')
rect(70,247,465,320,PALE);rect(1065,247,465,320,WARM)
txt('保护端需求',102,277,401,36,TEAL,True)
txt('水印标识可靠核验',102,354,401,31,INK,True)
txt('来源识别与副本追踪',102,426,401,27,MUTED)
txt('具体功能取决于方法',102,480,401,24,MUTED)
txt('使用端需求',1097,277,401,36,ORANGE,True)
txt('任务所需信息得到保持',1097,354,401,30,INK,True)
txt('统计分析 · 机器学习',1097,426,401,27,MUTED)
txt('科学计算',1097,480,401,27,MUTED)
rect(615,322,370,177,INK)
txt('含水印的',639,347,322,33,WHITE,True,align='center')
txt('数值数据',639,407,322,39,WHITE,True,align='center')
# Shared data connects to both demands.
line(551,410,600,410,MUTED,3);line(551,410,564,401,MUTED,3);line(551,410,564,419,MUTED,3)
arrow(1000,410,1049,410)
txt('有失真水印的数值修改，可能改变数据分布、模型输出或科学计算结果。',78,611,1442,30,INK,True,align='center')
txt('无失真水印保留原始数值，其评价重点是核验有效性及登记条件。',78,663,1442,24,MUTED,align='center')
takeaway('水印核验成功，仍需评价修改对具体数据用途的影响。')

start(3,'具体用途决定水印影响的评价方式',
      '现有案例：OISST 海温数据 · HGW 适配 · 南纬17.625°、东经146.625° · 2024年1月',
      '讲述建议：用一个具体事件解释抽象的评价需求。本项目已有HGW 2024 r000成品中，同一位置的1月2日海温从29.579999338835478℃变为29.58999933861196℃，增加约0.01℃，越过固定的当天阈值29.580805790430354℃。按相同历史气候参考和完整连续事件规则，原始数据的海洋热浪事件为2024-01-03至2024-01-11共9天；水印数据对应事件为2024-01-02至2024-01-11共10天。于是某次海洋热浪事件识别结果发生了变化，开始日提前1天。\n这指该位置的事件计算输出，不能外推为整个区域的灾害时间发生变化。单日超阈值不能单独构成海洋热浪，结果依赖后续连续日期及完整事件规则。事件在2023—2025连续1096日上识别，之后才裁剪展示；两事件均非边界截断。1月2日为机制解释点，同一水印成品也修改了其他数值，不把整个事件的全部变化归因于这一个日期。\n本例是已有结果中选取的解释性个案，不是随机抽样，不用于估计发生概率；结果变化不直接等于数据不可用。与旧版QIM总体均值案例不同，本页只使用HGW这一实例，没有把不同方法的统计量与事件结果拼接。\n数值误差较小、统计量接近或某个模型预测不变，各自只评价部分性质，因此需要结合具体用途评价水印影响。此处仅提出评价必要性，benchmark具体设计留到后续研究章节。\n来源：reports/rp1_paper_evidence_v18/cases/full_context_events.json；同目录full_context_timelines.csv，cell598；底层成品results/rp1_grouped_budget_v13/runs/daily_2024/hgw_0/r000。讲稿中保留完整数值和条件，页面只展示关键结果。')
rect(70,230,1460,70,INK)
txt('某次海洋热浪事件识别结果发生了变化',94,245,1412,36,WHITE,True,align='center')
# One concrete input change plus the paired event dates.
rect(70,330,430,279,WHITE)
txt('1月2日海温变化',98,352,374,28,INK,True)
txt('约 +0.01 ℃',98,416,374,50,TEAL,True)
txt('越过当天识别阈值',98,512,374,29,MUTED)
txt('结合完整连续事件规则',98,558,374,24,MUTED)
rect(540,330,990,279,WHITE)
txt('同一位置的事件识别结果',566,351,938,29,INK,True)
for y,label,start_day,col,days in [(419,'水印前',3,TEAL,9),(505,'水印后',2,ORANGE,10)]:
    txt(label,566,y,145,29,col,True)
    # Native editable timeline: January 2 through 11.
    for day in range(2,12):
        xx=737+(day-2)*52
        rect(xx,y+4,46,39,col if day>=start_day else BG)
        txt(str(day),xx,y+8,46,22,WHITE if day>=start_day else MUTED,align='center')
    txt(f'{days} 天',1294,y,207,34,col,True,align='center')
    txt(f'2024年1月{start_day}—11日',737,y+49,540,23,MUTED)
txt('开始日期提前 1 天，持续时间由 9 天变为 10 天。',78,638,1442,34,INK,True,align='center')
takeaway('数值变化较小，仍可能改变具体任务结果；评价需要结合数据用途。')
txt('已有单个案例；水印前后使用相同阈值和事件规则。识别结果变化不直接等于数据不可用。',76,807,1450,17,MUTED)
assert not any('？' in a.get('s','') or '?' in a.get('s','') for sl in slides for a in sl['items'])
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='三页_原理与事件案例版研究背景；文字和图形可编辑'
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
    target=OUT/'RP1_研究背景_三页_原理与事件案例版_微软雅黑.pptx'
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
    readme=['# 研究背景：三页_原理与事件案例版PPT','',
            '16:9；原生可编辑文字与矢量图形。PPT所有文字、主题与备注均指定微软雅黑（Microsoft YaHei）。',
            '字体未嵌入，打开电脑需安装微软雅黑。当前环境无该字体或PowerPoint渲染器，PDF/PNG为Noto Sans SC替代字体版式预览。',
            '本轮仅复用现有结果制作PPT，没有重新运行实验；原有版本保留。','',
            '## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_explained_20261027.py`']
    for i,s in enumerate(slides,1):readme += ['',f'## 第{i}页：{s["title"]}','',s['notes']]
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=3,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
