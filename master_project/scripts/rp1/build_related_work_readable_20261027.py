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
OUT=ROOT/'reports/rp1_related_work_readable_20261027'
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
 ('HGW','HGW2019 - numerical database watermarking.pdf','Li et al. A reversible database watermarking method with low distortion. MBE 16(5), 2019. DOI:10.3934/mbe.2019200.'),
 ('SCPW','【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf','Ren et al. A Robust Database Watermarking Scheme That Preserves Statistical Characteristics. IEEE TKDE 36(6), 2024. DOI:10.1109/TKDE.2023.3324932.'),
 ('RCV','A statistical characteristics preserving watermarking scheme for time series databases.pdf','Yu et al. A statistical characteristics preserving watermarking scheme for time series databases. JUSTC 54(4), 2024. DOI:10.52396/JUSTC-2023-0091.'),
 ('TabularMark','TabularMark - A Watermarking Technique for Tabular Datasets.pdf','Zheng et al. TabularMark: Watermarking Tabular Datasets for Machine Learning. ACM CCS, 2024. DOI:10.1145/3658644.3690373.'),
 ('DCT2018','A fragile zero watermarking schema to check integrity of relational databases based on discrete cosines transform.pdf','Şahin, Ulutaş & İmamoğlu. A fragile zero watermarking schema to check integrity of relational databases based on discrete cosines transform. PAJES 24(5), 2018. DOI:10.5505/pajes.2018.22120.'),
 ('CuiXu2020','Research on Copyright Protection Method of Material Genome Engineering Data Based on Zero-Watermarking.pdf','Cui & Xu. Research on Copyright Protection Method of Material Genome Engineering Data Based on Zero-Watermarking. Journal on Big Data, 2020. DOI:10.32604/jbd.2020.010590.')]
source_paths=[ROOT/'baselines_paper'/name for _,name,_ in SOURCES]
refs='\n'.join(f'[{key}] {citation}\n本地: baselines_paper/{name}' for key,name,citation in SOURCES)
survey='辅助比较依据：Rani & Halder. Comparative Analysis of Relational Database Watermarking Techniques: An Empirical Study. IEEE Access 10, 2022. DOI:10.1109/ACCESS.2022.3157866。其统计量、时间与攻击实验作为已有评价基础，不把它作为新增水印方法。'

def picture(name,x,y,w,h):
    file=OUT/'assets'/name
    im=Image.open(file); iw,ih=im.size
    factor=min(w/iw,h/ih);rw,rh=iw*factor,ih*factor
    slides[-1]['items'].append(dict(kind='image',file=str(file),x=x+(w-rw)/2,y=y+(h-rh)/2,w=rw,h=rh))

def lines(strings,x,y,w,role='body',color=INK,step=43):
    for j,t in enumerate(strings):txt(t,x,y+j*step,w,role,color)

def method_page(title,citation,notes,idea,evaluation,gaps,fig=None,figsource=None):
    start(len(slides)+1,title,citation,notes+'\n\n'+refs)
    # A spacious figure region and a compact evidence column.
    txt('方法流程',70,231,800,'heading',bold=True)
    line(900,235,900,843,GRID,2)
    txt('基本思路',930,231,610,'heading',bold=True)
    lines(idea,930,282,610,step=39)
    txt('原文已评价',930,411,610,'heading',bold=True)
    lines(evaluation,930,462,610,step=39)
    txt('仍需补充的评价',930,636,610,'heading',bold=True)
    lines(gaps,930,687,610,step=39)
    if fig:picture(fig,72,292,795,485)
    if figsource:txt(figsource,78,800,800,'caption',MUTED)

method_page('HGW：利用直方图空隙降低嵌入失真',
 '失真水印 · Li 等，2019 · Mathematical Biosciences and Engineering',
 '原论文身份：Histogram-Gaps based Watermarking（HGW），可逆嵌入。图为原文PDF第3页Figure 1，裁切图像区域，未改变算法内容。方法先选择整数列、排序与定义语义失真范围，再分组并构建预测误差直方图，选择空隙、移动方向与距离，减少被修改的数据。可逆性表示恢复能力，不表示发布的水印数据与原始数据相同。\n原文第3节（PDF第9—13页）：Forest CoverType的10个整数列；实验比较失真比例、移位产生的扰动及删除/修改攻击下的BER，包含不同消息长度。兼容性边界是对连续高精度字段的直接适用性与转换代价尚未由这些实验验证，不宣称方法无法适配浮点数。原文未报告学习任务和科学计算的配对用途评价。',
 ['先按组构建预测误差的直方图，', '再利用空隙调整部分数值，', '用更少的数据修改来嵌入水印。'],
 ['使用Forest CoverType的10个整数列。', '比较修改了多少数据、修改幅度，', '以及攻击后提取水印的错误比例。', '同时改变消息长度，观察性能变化。'],
 ['仍需验证连续小数数据能否适配，', '以及精度转换是否引入额外误差。', '还需比较水印前后的任务结果，', '判断低失真能否保持具体用途。'],
 'HGW_original.png','原论文 Figure 1 · HGW嵌入、提取与恢复流程')

method_page('SCPW：在统计保持条件下嵌入水印',
 '失真水印 · Ren 等，2024 · IEEE Transactions on Knowledge and Data Engineering',
 '图为原文PDF第5页Figure 1。SCPW先从数据的密钥定位二进制位读取潜在水印；匹配者保留，不匹配者按构造的扰动反复修改、验证，结合遗传算法选择密钥以控制统计量变化。不可将图中的遗传算法等同于任意参数全局优化。\n原文IV节（PDF第7—11页）：SOCR-HW的身高体重浮点表，构造虚拟主键；默认1500条记录、100bit消息，所有对照方法统一消息长度。报告均值、方差、协方差变化率和MAE，以及BER、容量、时间与参数分析。图及实验支持统计保持设计，但并非针对预测、事件识别等具体用途的全面验证。\n待补评价是对不同精度/约束/结构的实验覆盖，以及统计保持与任务保持的关系；不能把原论文已支持浮点输入误写成仅支持整数。',
 ['先检查数值是否已表示目标水印位；', '不匹配时调整数值，再优化密钥，', '以减少均值、方差等统计量的变化。'],
 ['使用SOCR-HW身高、体重浮点数据。', '比较平均绝对误差，以及均值、', '方差和协方差的变化；同时评价', '提取错误比例、容量和计算时间。'],
 ['仍需验证不同精度、取值范围等', '条件下，水印能否正确嵌入与提取。', '还需检验统计量保持时，预测等', '具体任务的结果是否同样保持。'],
 'SCPW_original.png','原论文 Figure 1 · 密钥优化、嵌入与提取')

method_page('RCV：保持时间分组内的统计特征',
 '失真水印 · Yu 等，2024 · JUSTC',
 '身份核对：本论文正式名称RCV（Regression, Compensation, Verification），不是ST-Mark。项目configs/rp1/numerical_scope_v9/method_scope.json分别登记RCV和ST-Mark；不混用。图为原文PDF第1页Graphical abstract，原图内容未修改。\n原文2.2节：按时间分组，建立待修改变量与辅助变量间的线性回归，通过误差补偿产生保持目标统计量的候选数据，再验证其携带的水印位；不匹配则继续补偿/验证。检测时按相同规则分组并多数投票。\n第3节（PDF第7—10页）：Singapore Circuit Load Data，电价/负荷、半小时间隔、340080条观测，48点/组，70bit水印。评价分组及全局均值、方差、协方差保持与插入、删除、修改下的水印提取准确性。回归首先是算法内部步骤，原文还讨论保持充分统计量对回归分析的意义；这不等于完成预测任务的训练/测试验证。\n本页待补实验：不同采样/分组条件下的适配验证；预测与事件识别用途。并非声称论文没有时间序列数据实验。',
 ['将数据按时间分组，利用线性回归', '和误差补偿调整数值，使其表示', '目标水印位，并保持组内统计量。'],
 ['使用新加坡的电价与负荷数据。', '比较各时间分组及整个数据集的', '均值、方差和协方差；同时测试', '插入、删除、修改后的水印提取。'],
 ['仍需改变采样间隔、分组大小，', '检验水印嵌入与提取是否有效。', '还需比较预测误差、事件识别结果，', '而非仅以统计量保持推断用途保持。'],
 'RCV_original.png','原论文 Graphical abstract · RCV三步机制')

method_page('TabularMark：面向机器学习的表格水印',
 '失真水印 · Zheng 等，2024 · ACM Conference on Computer and Communications Security',
 '图为原文PDF第3页Figure 1。随机选取关键单元，使用密钥控制的红绿扰动区间，从绿区选扰动修改数据。检测依赖原始数据的偏差计算、关键单元匹配及z-score检验。这是水印存在性统计检验，不等于完整消息恢复。\n原文4节（PDF第8—14页）：合成表格、Forest CoverType、HOG数值特征及Boston Housing，模型XGBoost/Random Forest/Linear Regression，包含分类准确率、回归MSE、z-score、ROC/AUC、攻击、参数和时间等实验。还包括Adult/Hospital的清洗扩展。本页用“等”避免把示例当成完整数据清单。HOG是图像导出的数值特征，原文被保护对象是表格；本课题并未因此纳入图像水印。\n原文明确包含机器学习用途评价，不得写成没有下游任务。原文主要学习设置还允许修改目标标签/目标数值，与项目冻结标签、仅修改特征的条件不同；正式比较需另核此条件。第4.4节指出不同检测输出不便直接比较，结论明确非盲检测需要原始数据。\n本页兼容性边界为在时序/网格约束适配后的验证范围；用途边界为分类回归以外的任务和科学计算，而不是否认原论文已有学习实验。',
 ['选取少量单元，加入密钥指定范围', '内的扰动；检测时与原始数据比较，', '判断这些扰动是否具有水印特征。'],
 ['使用森林覆盖类型、房价等数据。', '比较分类准确率和回归预测误差，', '并评价水印检出及错误接受情况；', '还包含攻击、参数和时间实验。'],
 ['仍需验证时序、网格等结构的适配，', '以及分类回归以外的任务影响。', '比较时须保留其检测条件：', '核验水印需要访问原始数据。'],
 'TabularMark_original.png','原论文 Figure 1 · 关键单元扰动与统计检测')

def box(x,y,w,h,label,detail=None,fill=PALE):
    rect(x,y,w,h,fill,GRID,10)
    txt(label,x+9,y+(17 if detail else 24),w-18,'diagram',INK,bold=True,align='center')
    if detail:txt(detail,x+9,y+53,w-18,'caption',MUTED,align='center')

method_page('DCT2018：基于变换特征的完整性核验',
 '无失真水印 · Sahin 等，2018 · Pamukkale University Journal of Engineering Sciences',
 '该方法是现有baseline DCT2018-adapted对应的原论文，不将项目适配结果替换为原文实验。图根据原文第3节、3.1—3.4算法步骤重绘，为流程概括，不是原论文图。原文图1是通用数据库水印框架、图2是分类、图3是攻击概念，均不是该方法的专用架构，故未误用。\n原文按密钥/主键等进行分组，在子矩阵上做DCT并按系数正负编码成0/1串，组合为外部登记的特征；对待核验数据重算并比对，以检测/定位变化。系数变化未必引起符号翻转，原文4.1节本身说明检测取决于符号变化；不得宣称任意修改必然检出。\n原文4节（PDF第7—10页）：CoverType整数列，选6、7、10列进行测试；包括随机值小矩阵试验，比较变化检出/定位、时间和存储。结论对数据来源有随机表描述，本页保留两者而不宣称所有实验均在完整CoverType上运行。\n跨输入精度与符号特征区分能力需另核。数值不改，所以不重复评价由嵌入扰动造成的任务影响；但零修改不自动保证核验有效。',
 ['对分组数据做离散余弦变换，', '将系数的正负转换为0／1特征串。', '核验时重算特征，与登记值比较。'],
 ['使用CoverType整数列和随机矩阵。', '测试能否发现修改、定位变化分组，', '并比较计算时间和登记信息大小。'],
 ['仍需验证小数数据、不同列数和', '分组方式下的核验效果。数值改变', '不一定使系数正负改变，因此还需', '检查哪些修改可能未被发现。'],
 figsource='依据原文第3节重绘 · 项目baseline：DCT2018-adapted')
for x,label,detail in [(90,'数值表 D','原值不修改'),(360,'密钥分组','构建子矩阵'),(630,'DCT变换','获得变换系数')]:box(x,310,225,100,label,detail)
arrow(317,360,355,360);arrow(587,360,625,360)
arrow(742,414,742,467)
box(630,475,225,100,'符号编码','正／负 → 1／0')
arrow(626,525,588,525)
box(360,475,225,100,'登记特征 F','外部凭据',WARM)
txt('登记',93,483,180,'heading',bold=True)
txt('0101…',99,538,180,'identifier',TEAL)
for x,label,detail in [(90,'待核验数据 D′','相同数据结构'),(360,'重算特征 F′','同一提取规则'),(630,'比较 F 与 F′','定位差异分组')]:box(x,664,225,100,label,detail,SOFT)
arrow(317,714,355,714);arrow(587,714,625,714)
path([(472,578),(472,612),(742,612)],ORANGE,3);arrow(742,612,742,659,ORANGE)

method_page('CuiXu2020：面向材料数据的零水印',
 '无失真水印 · Cui 与 Xu，2020 · Journal on Big Data',
 '该方法是现有baseline CuiXu2020-adapted对应的原论文；用途为版权/来源核验，不与DCT脆弱完整性核验混排。图根据第3节属性选取/标记及第4节算法重绘。原文没有专用架构图，算法正文以表格和伪代码呈现。\n采用化学成分字段；哈希标记结合密钥、主键、字段名和字段值。按版权消息长度分组/排序，基于数值与组均值比较生成二值特征，结合投票、版权消息异或构造登记信息；到第三方登记。核验重新提取特征并恢复版权消息。原文算法伪代码与叙述的多组聚合细节存在表达差异，此图只呈现二者共同的机制，不伪造完整实现。\n第5节（PDF第7—9页）：材料科学数据共享网的镍基高温合金化学成分表，11352条记录、112668属性值；与既有零水印算法比较子集选择/增加/修改下的归一化相关系数NC。原论文确有鲁棒核验实验；展示文献事实不等于本项目新增零水印鲁棒性任务。\n兼容性与核验问题：字段/主键条件迁移、组规模及特征区分能力，不以“不修改数据”替代核验有效性。原论文不是对所有材料/科学数据的普遍保证。',
 ['根据数值与组内均值的大小关系，', '提取0／1特征，与版权消息异或', '并登记；核验时重新提取和恢复。'],
 ['使用11,352条合金化学成分记录。', '选取部分记录，或增加、修改数据，', '比较恢复消息与原版权消息的', '相似程度（归一化相关系数NC）。'],
 ['仍需验证更换字段、主键或分组', '条件后，是否还能正确核验来源。', '还需检查不同数据或错误凭据，', '是否可能得到相似的核验结果。'],
 figsource='依据原文第3—4节重绘 · baseline：CuiXu2020-adapted')
for x,label,detail in [(90,'成分数值表 D','保留原始数值'),(360,'哈希标记与分组','密钥／主键／字段'),(630,'比较均值与投票','形成二值特征 F')]:box(x,310,225,100,label,detail)
arrow(317,360,355,360);arrow(587,360,625,360)
box(90,475,225,100,'版权消息 W','0101…',WARM)
box(360,475,225,100,'特征与消息异或','Z = F XOR W')
box(630,475,225,100,'第三方登记','保存 Z',WARM)
arrow(317,525,355,525);arrow(587,525,625,525)
path([(742,414),(742,443),(472,443)],TEAL,3);arrow(472,443,472,470)
box(90,664,225,100,'待核验数据','重新提取特征 F′',SOFT)
box(360,664,225,100,'读取登记信息 Z','恢复版权消息 W′',SOFT)
box(630,664,225,100,'核验版权消息','比较 W 与 W′',SOFT)
arrow(317,714,355,714);arrow(587,714,625,714)
path([(742,579),(742,612),(472,612)],ORANGE,3);arrow(472,612,472,659,ORANGE)

start(7,'失真水印：兼容性与下游用途的评价覆盖',
 '兼容性：不同结构、精度和字段约束下，能否完成嵌入与有效提取。',
 '本表综合前四页原论文实验章节。兼容性指不同数据结构、数值精度、字段约束和辅助信息条件下，能否嵌入并有效提取/检测；不等于鲁棒性。下游用途包括机器学习任务和科学计算。\nHGW：整数列及扰动/BER；SCPW：浮点表及统计量；RCV：时间分组及统计量，算法内部回归不是独立预测任务；TabularMark：明确已有分类回归学习任务。\n“待补”表示本文所列实验尚不足以直接支持扩展结论，不表示方法必然不能适配，也不是全领域空白声明。\n'+refs+'\n'+survey)
cols=[(70,205),(275,400),(675,400),(1075,455)]
for (x,w),label in zip(cols,['代表方法','原文评价范围','兼容性待补评价','下游用途待补评价']):txt(label,x+15,252,w-30,'body',bold=True)
line(70,299,1530,299,TEAL,2)
rows=[('HGW', ['使用整数列，比较', '数据修改幅度与', '水印提取错误比例。'], ['扩展到小数数据，', '验证精度转换代价', '和水印提取效果。'], ['比较水印前后的任务结果，', '检验低失真能否保持', '分类、预测等用途。']), ('SCPW', ['使用浮点表，比较', '统计量、数值误差、', '容量与攻击表现。'], ['改变精度与取值范围，', '检验是否满足约束，', '并能正确提取水印。'], ['在统计量保持的情况下，', '继续检验预测等任务', '是否仍有明显变化。']), ('RCV', ['使用电力时序，比较', '分组统计量及攻击后', '水印的提取效果。'], ['改变采样间隔、', '分组大小和辅助变量，', '验证嵌入与提取。'], ['直接比较预测误差和', '事件识别结果，补充', '统计量之外的用途证据。']), ('TabularMark', ['已评价分类与回归，', '以及水印检出、', '攻击和参数影响。'], ['适配时序、网格数据，', '检验结构与数值约束；', '检测需要原始数据。'], ['扩展分类、回归之外的', '任务与科学计算评价，', '不否认已有学习任务实验。'])]
for i,(name,a,b,c) in enumerate(rows):
    y=317+i*123
    rect(70,y-8,1460,116,SOFT if i%2 else WHITE)
    txt(name,85,y+34,177,'body',bold=True)
    for (x,w),ls in zip(cols[1:],[a,b,c]):lines(ls,x+15,y,w-30,step=37)
    line(70,y+112,1530,y+112,GRID,1)
txt('共同需要的证据：在明确比较条件下，同时检验水印有效性与具体任务结果。',75,830,1450,'body')

start(8,'无失真水印：输入兼容性与核验目标的评价覆盖',
 '兼容性关注不同输入上的有效登记与核验；两项方法的核验目标不同。',
 '本表仅总结已纳入项目的DCT2018-adapted与CuiXu2020-adapted所对应的原论文。正文介绍原论文机制/实验，不暗示项目适配是逐字复现。\nDCT2018的目标是发现/定位数据变化；CuiXu2020的目标是版权消息核验，允许部分数据处理后仍核验来源。两者不可将某一种攻击后的检出/接受率直接作为同一方向指标排序。\n兼容性涵盖分组、字段、主键、精度、辅助登记等；核验有效性须考虑正确凭据和错误凭据/不同内容等反例。原始数值与输入结构不变时，数据修改引起的下游性能变化不适用，无需重复进行。\n本页只衔接后续研究内容，不宣布新增零水印鲁棒性任务；CuiXu原文有攻击实验应如实承认。\n'+refs)
cols=[(70,230),(300,260),(560,455),(1015,515)]
for (x,w),label in zip(cols,['代表方法','核验目标','原文评价范围','兼容性与核验待补评价']):txt(label,x+15,252,w-30,'body',bold=True)
line(70,299,1530,299,TEAL,2)
for i,(name,target,scope,gaps) in enumerate([
 ('DCT2018',['发现数据修改，','并定位变化分组。'],['使用整数列和随机矩阵，','比较修改检出、计算时间','与登记信息大小。'],['改变精度、列数与分组方式，','检查核验效果；还需检验数值','已改变、系数符号却未改变时，','是否会漏掉数据修改。']),
 ('CuiXu2020',['恢复版权消息，','核验数据来源。'],['使用材料化学成分表，','在选取、增加、修改数据后，','比较恢复消息与原消息','的相似程度。'],['改变字段、主键和组规模，','检验能否正确核验；还需检查','不同数据或错误凭据是否可能','得到相似的核验结果。'])]):
    y=318+i*183
    rect(70,y-10,1460,174,SOFT if i else WHITE)
    txt(name,85,y+30,200,'body',bold=True)
    for (x,w),ls in zip(cols[1:],[target,scope,gaps]):lines(ls,x+15,y+10,w-30,step=39)
    line(70,y+167,1530,y+167,GRID,1)
txt('后续评价的重点',75,709,500,'heading',bold=True)
lines(['按核验目标分组，检查不同输入条件下能否有效登记与核验。',
       '原始数据不变时，不重复评价由嵌入扰动造成的任务影响。'],75,766,1455,step=44)

assert len(slides)==8

def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1国内外研究现状：水印方法与评价研究'
    prs.core_properties.subject='八页国内外研究现状：六项代表方法及两张评价覆盖总结表'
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
    target=OUT/'RP1_国内外研究现状_正文说明修订版_微软雅黑.pptx'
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
    assert len(check.slides)==8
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
    assert len([n for n in entries if n.startswith('ppt/media/')])==4
    typefaces=set()
    for n,b in entries.items():
        if n.startswith('ppt/') and n.endswith('.xml'):
            typefaces.update(el.attrib['typeface'] for el in etree.fromstring(b).iter() if 'typeface' in el.attrib)
    assert typefaces=={FONT},typefaces
    doc=pymupdf.open(pdf);thumbs=[]
    for i,page in enumerate(doc):
        p=page.get_pixmap(matrix=pymupdf.Matrix(1280/PAGE_W_PT,1280/PAGE_W_PT));p.save(OUT/f'预览_{i+1:02}.png')
        im=Image.open(OUT/f'预览_{i+1:02}.png').convert('RGB');im.thumbnail((800,450));thumbs.append(im)
    montage=Image.new('RGB',(1600,1800),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,((i%2)*800,(i//2)*450))
    montage.save(OUT/'总览_替代字体.png')


    evidence=dict(slides=8,font=FONT,font_embedded=False,editable=True,
                  page_cm=[STYLE['slide_width_cm'],STYLE['slide_height_cm']],font_template=STYLE['font_sizes_pt'],
                  role_sizes={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths+[STYLE_PATH]},
                  source_figures='HGW Figure1; SCPW Figure1; RCV Graphical abstract; TabularMark Figure1',
                  redrawn_figures='DCT2018 section3; CuiXu2020 sections3-4',
                  typefaces=sorted(typefaces),overflow=issues,raster_images=4,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    for i,sl in enumerate(slides,1):
        for a in sl['items']:
            if a['kind']=='text' and (a['role'] in ('title','heading') or a['bold']):assert a['color']=='000000'
    assert not any(a.get('role')=='footer' for sl in slides for a in sl['items'])
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# 国内外研究现状PPT','',
      '8页：HGW、SCPW、RCV、TabularMark、DCT2018、CuiXu2020各1页；失真/无失真水印分别1张总结表。',
      '本版按用户反馈展开正文：用完整短句说明机制、评价对象与证据范围；解释误码率、数值误差、消息相关性等术语，不增加新的研究结论。',
      '页面33.867×19.05厘米。微软雅黑，整数字号；标题与分区标题纯黑；不显示页码或底部尾注。图文可编辑。',
      '沿用 configs/ppt_style.json：标题28pt、副标题18pt、分区标题20pt、正文16pt、图内标签14pt、文献出处标签12pt。',
      '当前环境未安装微软雅黑，字体未嵌入。预览使用Noto Sans SC替代字体，是版式证明，不是PowerPoint实际渲染。',
      '原论文图保留图内原字体；所有新增正文及重绘图采用微软雅黑。本轮逐篇核查本地全文，六篇PDF结构预检均PASS，记录位于sources/。未运行实验。',
      '四张原图按图像边界提取，注明图号及文献；两张零水印流程图为根据原文的可编辑概括重绘。RCV与ST-Mark是不同方法，本稿使用RCV。','',
      '## 引用与证据',refs,'',survey]
    for i,sl in enumerate(slides,1):readme+=['',f'## 第{i}页：{sl["title"]}',sl['notes']]
    readme+=['','## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_related_work_readable_20261027.py`']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=8,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
