"""Editable background slides; preview is a layout proof using Noto Sans SC.
Run: PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_ppt_20261027.py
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
OUT = ROOT / 'reports/rp1_background_ppt_20261027'
OUT.mkdir(parents=True, exist_ok=True)
FONT = 'Microsoft YaHei'
W, H = 1600, 900
INK, TEAL, ORANGE = '15334A', '087F8C', 'C56631'
MUTED, BG, GRID, WHITE = '5C7281', 'F4F7FA', 'DCE5EB', 'FFFFFF'
PALE, WARM = 'E8F4F3', 'FCF0E7'
for weight in ['Regular', 'Bold']:
    pdfmetrics.registerFont(TTFont('SC'+weight, str(ROOT / f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')))

src = ROOT / 'reports/rp1_parameter_anomaly_v1/parameter_details.csv'
rows = list(csv.DictReader(src.open(encoding='utf-8-sig')))
case = [r for r in rows if r['method']=='QIM' and r['value'] in ['2','10']]
assert len(case)==6
for repeat in range(3):
    low = next(r for r in case if r['value']=='2' and r['repeat']==str(repeat))
    high = next(r for r in case if r['value']=='10' and r['repeat']==str(repeat))
    for key in ['input_indices_sha256','input_ticks_sha256','key_sha256','payload_sha256']:
        assert low[key]==high[key], key
    for r in [low, high]:
        assert r['support_cycles']=='169' and r['information_bits']=='64'
        assert all(r[k]=='True' for k in ['detection_pass','field_pass','budget_pass','full_message'])
        assert r['negative_false']=='0'
        assert abs(float(r['classifier_accuracy'])-float(r['classifier_accuracy_delta_pp'])/100-1)<1e-10
        p=ROOT/r['source_record']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['source_sha256']
    assert low['classifier_flips']=='0'
    assert int(high['classifier_flips'])==6+repeat*2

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

start(1,'数值数据共享，需要同时考虑来源与用途',
      '水印可提供来源核验线索；共享后的数据仍要用于分析、建模和科学计算。',
      '讲述建议：数值数据被共享以后，数据提供者希望能核验来源，使用者希望原有分析和计算仍然可靠。水印嵌入可能修改数值，因此不能只检查水印是否存在，还要检查数据用途受到什么影响。\n本页为概念示意，不是实测数据或法律权属保证。零水印不修改数据，以登记特征核验，后续应单独分组。参考：Rani & Halder, IEEE Access 2022, DOI 10.1109/ACCESS.2022.3157866；Zheng et al., TabularMark, CCS 2024, DOI 10.1145/3658644.3690373。')
for x,title,sub in [(70,'数值数据','通用数据 + 科学数据'),(590,'水印处理与共享','嵌入标识 / 登记特征'),(1110,'继续使用数据','模型推理 / 统计 / 科学计算')]:
    rect(x,265,420,316,WHITE)
    txt(title,x+28,292,364,33,INK,True)
    txt(sub,x+28,344,364,23,MUTED)
arrow(505,420,568,420);arrow(1025,420,1088,420)
# Simple editable numeric-table illustration.
for i,nums in enumerate(['12.6    0.38    105','13.1    0.41    108','12.9    0.39    107']):
    rect(98,400+i*44,364,37,BG);txt(nums,116,404+i*44,328,23,TEAL)
rect(620,413,360,106,PALE)
txt('水印信息 + 数据',632,427,336,29,TEAL,True,align='center')
txt('随数据发布，后续核验',632,471,336,21,MUTED,align='center')
for i,s in enumerate(['设备状态分类','未来数值预测','事件与信号计算']):
    txt(s,1140,401+i*45,350,26,TEAL)
txt('提供者关心：能否核验来源？',85,624,660,30,INK,True)
txt('使用者关心：数据还能完成任务吗？',794,624,725,30,INK,True)
takeaway('需要联合评价：水印功能是否实现，以及数据用途受到怎样的影响。')

start(2,'同样检出水印，任务结果却不同',
      '项目实测案例：Hydraulic 设备状态分类 · 同一组 169 条测试记录 · 同一个固定分类模型',
      '讲述建议：原始数据在这169条测试记录上全部分类正确。对同一输入使用QIM，低扰动配置的3次嵌入仍全部正确；较高扰动配置同样能检测并完整恢复水印，但分别新增6、8、10条分类错误。说明只看水印结果无法区分用途代价不同的配置。\n这是本项目适配实现的条件性结果，不是原论文结果，不代表QIM在其他输入或模型下必然退化。3次是配对的密钥/消息重复，不是3个独立数据集；没有据此宣布数据不可用。参数上限2/10同时设置QIM强度，检测阈值按配置校准。来源：reports/rp1_parameter_anomaly_v1/parameter_details.csv；configs/rp1/parameter_anomaly_v1/protocol.json。精确数据见备份页。')
rect(70,226,1460,67,WHITE)
txt('原始数据',94,240,300,27,INK,True)
txt('169 / 169 条分类正确',520,240,650,28,TEAL,True)
txt('准确率 100%',1190,241,310,27,MUTED,align='right')
for x,title,col,fill,acc,count,err in [
    (70,'QIM：低扰动配置',TEAL,PALE,'100%','169 / 169 条分类正确','0 条新增错误'),
    (820,'QIM：较高扰动配置',ORANGE,WARM,'94.1%—96.4%','159—163 / 169 条分类正确','6—10 条新增错误')]:
    rect(x,319,710,343,WHITE);rect(x,319,710,7,col)
    txt(title,x+28,347,654,31,col,True)
    rect(x+28,405,654,47,fill)
    txt('水印检出：3 / 3 次通过',x+45,412,620,24,col,True)
    txt(acc,x+28,472,654,52,col,True)
    txt(count,x+30,548,650,26,INK)
    txt(err,x+30,600,650,29,col,True)
txt('条件：64 bit 消息，3 组配对密钥与消息；字段约束、预算检查和登记的负例检查均通过。',76,679,1450,20,MUTED)
takeaway('能检出水印，不等于任务结果保持；方法选择必须同时看用途代价。')

start(3,'已有评价提供基础，跨场景选择仍需统一比较',
      '从“某个方法是否有效”，进一步回答“同一用途下，不同方法与配置如何选择”。',
      '讲述建议：2022年的比较研究已经包含计算时间、统计量保持和攻击实验；TabularMark也已评价机器学习效用。我们的动机不是声称过去没有任务评价，而是建立覆盖通用与科学数值数据、条件明确、用途分组的统一比较。不同表示、消息量、辅助信息和任务指标不能直接混成一个总排名。\n文献：[1] Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study, IEEE Access, 2022, DOI 10.1109/ACCESS.2022.3157866；本地原文 baselines_paper/【2022】Comparative Analysis of Relational Database.pdf，实验章节。 [2] TabularMark: Watermarking Tabular Datasets for Machine Learning, CCS 2024, DOI 10.1145/3658644.3690373，§4–5。')
rect(70,230,1460,112,WHITE)
txt('已有研究基础',96,250,300,29,TEAL,True)
txt('关系型水印比较 [1]：时间、统计量、攻击',410,247,1080,26,INK)
txt('TabularMark [2]：水印检测、鲁棒性、机器学习效用',410,291,1080,26,INK)
for x,num,title,items in [
    (70,'01','数据条件不相同',['数值表 / 时间序列 / 网格','表示精度、字段与结构约束','需要明确适配边界']),
    (570,'02','方法条件不相同',['消息量、修改范围与强度','是否依赖原始数据或辅助信息','需要登记比较前提']),
    (1070,'03','用途要求不相同',['分类、回归、聚类、异常检测','事件计算、信号与物理量','需要对应的任务指标'])]:
    rect(x,378,460,293,WHITE)
    txt(num,x+24,398,70,32,TEAL,True)
    txt(title,x+100,400,340,29,INK,True)
    for j,s in enumerate(items): txt(s,x+25,469+j*57,410,23,TEAL if j==2 else MUTED,bold=j==2)
takeaway('Benchmark 的价值：在可比较条件下，把水印效果与用途代价放在一起。')
txt('[1] Rani & Halder, IEEE Access, 2022.    [2] Zheng et al., TabularMark, CCS, 2024.',76,808,1450,16,MUTED)

start(4,'本课题：面向多类型数值数据的水印基准评测',
      '研究目标：为给定数据、用途和约束下的水印方法选择提供可复核的实验依据。',
      '讲述建议：把前面的问题落实为三个核心实验。实验一回答水印功能是否实现、成本多少；实验二回答数值和任务结果如何变化；实验三回答处理或攻击后还能否核验、参数改变有哪些代价。最终输出分组比较和适用条件，不承诺一个方法适合所有数据。\n范围：数值型数据，包含通用与科学数据；不纳入图像、音频、视频、模型水印或生成数据对象。图像作为消息载荷可纳入。零水印独立评价核验功能，不安排一般嵌入型水印的鲁棒攻击主实验。方法需保留原论文身份与适配边界。来源：docs/RP1_Three_Core_Experiments_Hierarchy.md。')
rect(70,236,1460,100,INK)
txt('在什么条件下，水印可核验，且数据用途的变化可以接受？',99,260,1402,37,WHITE,True,align='center')
for x,num,title,body1,body2 in [
    (70,'实验一','水印有效性与计算成本','核验是否成功？','耗时与输入规模如何变化？'),
    (570,'实验二','数据用途影响','统计量、信号与任务变了多少？','哪些变化影响具体计算结果？'),
    (1070,'实验三','鲁棒性与参数权衡','数据处理后还能否核验？','强度、代价与任务如何权衡？')]:
    rect(x,377,460,275,WHITE)
    txt(num,x+25,398,410,22,TEAL,True)
    txt(title,x+25,447,410,28,INK,True)
    txt(body1,x+25,517,410,23,MUTED)
    txt(body2,x+25,564,410,23,MUTED)
txt('共同比较条件：输入范围 · 参数与消息量 · 辅助信息 · 校准与测试划分 · 适配边界',80,679,1440,23,MUTED,align='center')
takeaway('形成分组结果与适用条件，让“选哪种方法、采用什么配置”有据可依。')

start(5,'备份：案例数据与比较条件',
      '本页供答疑使用；正文案例来自项目已有结果，本轮未重新运行实验。',
      '低扰动配置为common_budget_and_derived_strength=2，较高扰动配置=10。上限采用工程定点刻度，不是传感器真实测量分辨率。三次重复均信息位64、编码位240，输入169个完整周期、10140数值行、40560数值单元。各次配对的输入索引、定点值、密钥与消息SHA256一致。固定分类器，三类别为冷却器效率3/20/100；169条范围内原始基线100%。\n高配置三次准确率163/169、161/169、159/169。原数据正确，所以预测变化6/8/10等于新增错误6/8/10。各配置均通过3/3水印检测与完整消息恢复。199个错误凭据族观察到0误接受，不表示真实误接受概率为0。低配置阈值0.6875000000000001，高配置阈值0.7187500000000001，按已登记协议校准。没有用本例推断鲁棒性改善或总体不可用。\n所有原记录路径和SHA256保存在同目录evidence.json；讲稿及完整引用见README.md。')
xs=[70,450,810,1170]; widths=[380,360,360,360]
headers=['配对重复','低扰动：正确条数','较高扰动：正确条数','较高扰动：新增错误']
for x,w,s in zip(xs,widths,headers):
    rect(x,238,w,60,INK);txt(s,x+14,252,w-28,24,WHITE,True)
for i in range(3):
    for x,w,s in zip(xs,widths,[f'第 {i+1} 次','169 / 169',f'{163-i*2} / 169',str(6+i*2)]):
        rect(x,299+i*69,w,68,WHITE if i%2==0 else 'EBF1F5');txt(s,x+14,316+i*69,w-28,27,ORANGE if x==1170 else INK)
for y,s in [(541,'共同条件：相同输入、固定模型、64 bit 消息；3 组密钥与消息逐次配对。'),
            (589,'变化条件：预算上限与 QIM 强度联动；各配置按既定协议校准检测阈值。'),
            (637,'结论范围：这是特定测试子集与模型下的结果，不直接判定数据“不可用”。')]:
    txt(s,84,y,1430,26,INK)
rect(70,708,1460,96,WHITE)
txt('可复核来源',90,720,1370,22,TEAL,True)
txt('reports/rp1_parameter_anomaly_v1/parameter_details.csv',90,754,1370,22,MUTED)

def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size*.72);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Inches(16);prs.slide_height=Inches(9)
    prs.core_properties.title='RP1研究背景：为什么需要数值数据水印benchmark'
    prs.core_properties.subject='四页研究背景及一页案例备份；文字和图形可编辑'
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
    target=OUT/'RP1_研究背景_微软雅黑.pptx'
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
    assert len(check.slides)==5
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
    montage=Image.new('RGB',(1600,1350),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,((i%2)*800,(i//2)*450))
    montage.save(OUT/'总览_替代字体.png')
    paths=[src,ROOT/'configs/rp1/parameter_anomaly_v1/protocol.json',ROOT/'docs/RP1_Three_Core_Experiments_Hierarchy.md']
    evidence=dict(case=case,sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  slides=5,main_slides=4,backup_slides=1,font=FONT,font_embedded=False,
                  font_typefaces=sorted(typefaces),raster_images=0,width_overflow=issues,
                  preview='Noto Sans SC layout proof; not a PowerPoint rendering',pptx_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# RP1研究背景PPT','', '4页正文 + 1页案例备份；16:9；文字、表格单元和图形均可编辑。',
            '', 'PPT字体统一指定为 Microsoft YaHei（微软雅黑），包含主题、中文字符与备注。字体文件未嵌入；打开电脑需有微软雅黑。',
            '当前环境没有微软雅黑或PowerPoint渲染器。PDF与PNG为Noto Sans SC替代字体版式预览，不是PowerPoint实际渲染。',
            '', '## 案例口径',
            'Hydraulic/QIM，同一169条测试记录及固定分类模型，64 bit消息，3组配对密钥与消息。低配置上限2，较高配置上限10；预算上限与QIM强度联动。',
            '低配置准确率100%；较高配置三次准确率96.4497%、95.2663%、94.0828%，新增错误6、8、10条。两个配置均3/3检出并完整恢复消息。',
            '原始测试子集基线100%；不等于所有测试样本均100%。两档之外的上限5也保持100%，本页只选两档说明用途代价不同。',
            '检测阈值按配置校准；3次配对不是3个独立数据集。此例不支持“数据普遍不可用”或“更强参数更鲁棒”的结论。',
            '', '## 讲稿与引用']
    for i,s in enumerate(slides,1):readme += ['',f'### 第{i}页：{s["title"]}','',s['notes']]
    readme += ['', '## 重建', '', '`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_background_ppt_20261027.py`',
               '', '源记录及SHA256见evidence.json。没有修改历史实验或研究主文档。']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=5,font=FONT,editable=True,preview_font='Noto Sans SC',checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
