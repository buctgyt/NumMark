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
OUT=ROOT/'reports/rp1_stage_results_tables_20261028'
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
    txt(title,64,47,1472,'title',bold=True)
    txt(subtitle,66,125,1468,'diagram',MUTED)

import re
DATA=ROOT/'reports/rp1_three_experiments_report_v1'
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
datasets=readcsv(DATA/'datasets.csv'); baselines=readcsv(DATA/'baselines.csv')
curves=readcsv(DATA/'robustness_ber_curves.csv')
cost=readcsv(ROOT/'reports/rp1_key_findings_analysis_v1/cost_all_scales.csv')
source_paths=[ROOT/'docs/RP1_Three_Core_Experiments_Report.md',ROOT/'docs/RP1_Key_Experimental_Findings.md',DATA/'datasets.csv',DATA/'baselines.csv',DATA/'robustness_ber_curves.csv',ROOT/'reports/rp1_key_findings_analysis_v1/cost_all_scales.csv',ROOT/'data/raw/uci_credit_default_350/README.md']
refs='依据：RP1_Three_Core_Experiments_Report.md、RP1_Key_Experimental_Findings.md及原CSV。复用既有实验。'
survey='所有结果限于已登记实现、数据输入和参数，不把未接入当作已验证的检测失败。'
BLUE='4379B5'; RED='C46C57'; GOLD='D7AD56'; GREY='CBD5DB'
COLORS=[TEAL,ORANGE,BLUE,'7855A4','A37828','C15D91','4C8B53','5365A8','86776C','983D50','449BAB','697640','AC763D']
def page(title,sub,notes):start(len(slides)+1,title,sub,notes+'\n'+refs+'\n'+survey)
def lines(ss,x,y,w,role='body',color=INK,step=42):
    for i,s in enumerate(ss):txt(s,x,y+i*step,w,role,color)
def legend(items,x,y,gap):
    for i,(s,col) in enumerate(items):
        line(x+i*gap,y+14,x+22+i*gap,y+14,col,3);circle(x+7+i*gap,y+10,8,col)
        txt(s,x+31+i*gap,y,gap-32,'caption',MUTED)
def note(s,y=824):txt(s,72,y,1456,'diagram',MUTED)
def heading(s,x,y,w):txt(s,x,y,w,'heading',bold=True)

def wrap_cell(s,width,pt=12,bold=False):
    # Wrap only when needed, keeping explicit breaks. All text remains editable.
    out=[];name='SCBold' if bold else 'SCRegular';fs=pt/PT_PER_UNIT
    for part in str(s).split('\n'):
        if not part:out.append('');continue
        row=''
        for ch in part:
            if row and pdfmetrics.stringWidth(row+ch,name,fs)>width:
                out.append(row);row=ch
            else:row+=ch
        out.append(row)
    return out

def native_table(headers,rows,widths,x=65,y=202,heights=None,aligns=None,links=None):
    allrows=[headers]+rows
    if heights is None:heights=[52]+[60]*len(rows)
    assert len(heights)==len(allrows)
    packed=[]
    for i,row in enumerate(allrows):
        cells=[]
        for j,(s,w) in enumerate(zip(row,widths)):
            ls=wrap_cell(s,w-18,bold=i==0)
            assert len(ls)*25+10<=heights[i],(len(slides),i,j,s,ls,heights[i])
            cells.append(dict(lines=ls,align=('center' if i==0 else (aligns[j] if aligns else 'left')),
                              link=links.get((i,j)) if links else None))
        packed.append(cells)
    slides[-1]['items'].append(dict(kind='table',x=x,y=y,w=sum(widths),h=sum(heights),widths=widths,heights=heights,rows=packed,font_pt=12))

# 1. Complete dataset table, only original distributed format (not processed NPZ).
source_short={'D04':'NOAA NCEI','D07':'DaRUS /\nPDEBench','D18':'ECMWF ERA5 /\nWeatherBench2','D19':'CAMELS-US /\nZenodo','D20':'PhysioNet','D25':'Mapzen / Tilezen\nAWS开放数据'}
tasks={
'D01':'客户违约分类','D03':'租借量回归','D04':'MHW事件识别；DHW累计量',
'D07':'固定POD重建；空间派生量','D08':'质量评分回归',
'D09':'下一小时功率预测；\n采样分钟分表外电量','D10':'下一小时PM2.5预测；\n日均值、峰值与峰时间',
'D11':'购买行为分类','D12':'状态分类；补充模型','D13':'抗压强度回归；水灰比、水胶比',
'D14':'活动分类；合向量、窗口频谱','D15':'冷却器状态分类；异常检测',
'D16':'下一10分钟能耗预测','D17':'临界温度回归','D18':'下一6小时温度预测；\n时间增量、相邻网格差',
'D19':'下一日流量预测；\n流量统计与连续事件','D20':'多标签分类；波形与导联关系；\n时间差分、固定QRS输出与间隔',
'D21':'癌症类型分类；聚类；\nTop-20与秩相关','D22':'气体分类；响应排序；\n同气体批次差异',
'D23':'粒子事件分类','D24':'植被类型分类','D25':'坡度、坡向计算；独立区域验证'}
formats={d['id']:d['format'].split('→')[0].strip() for d in datasets}
formats.update({'D12':'空格分隔文本\n（.trn / .tst）','D20':'WFDB（.hea/.dat）\n＋CSV元数据','D25':'HGT二进制高程\n（.hgt.gz）','D13':'Excel（.xls）/ CSV'})
for part in range(2):
    ds=datasets[part*11:(part+1)*11]
    page(f'数据集表（{part+1}/2）','22个数据集：19个科学数据集、3个通用数据集；格式列为接入前的原始分发文件。',
         '完整22数据；科学与通用按项目研究对象分类，不按UCI来源分类。文件列去除处理后的NPZ，CSV可为官方CSV分发，而不声称所有原论文只提供CSV。Credit本地README确认UCI官方CSV。来源单元格含可点击原始数据链接。主要任务简写不增加实验。\n'+'\n'.join(d['id']+' '+d['source'] for d in ds))
    rows=[];links={}
    for i,d in enumerate(ds):
        name=d['name'] if d['id']!='D25' else 'DEM Terrain Tiles'
        rows.append([d['no'],name+'\n'+d['chinese'],d['category'],formats[d['id']],source_short.get(d['id'],'UCI'),tasks[d['id']]])
        match=re.search(r'\]\(([^)]+)\)',d['source'])
        if match:links[(i+1,4)]=match.group(1)
    native_table(['序号','数据集（中文名称）','类别','文件原始格式','数据来源','主要任务'],rows,
                 [65,390,115,250,190,460],y=180,heights=[44]+[60]*11,
                 aligns=['center','left','center','left','left','left'],links=links)

# 2. Baselines split by embedding policy; distortion table flows into right column.
direct=[b for b in baselines if b['category']=='有失真']
zero=[b for b in baselines if b['category']!='有失真']
assert len(direct)==34 and len(zero)==6
headers=['序号','Baseline','已评价\n数据集数量','未兼容\n数据集数量*']
page('Baselines：有失真水印（34项实现）','已评价包含检测失败；“未兼容”指当前实现尚未接入，不等于原算法已被证明不适用。',
     '基于baselines.csv。左表1～17，右表18～34，为同一有失真表续排。已评价+未覆盖=22。未兼容按当前实现未覆盖数列示，共109，其中74表示适配候选、35机制前提待核查。不能将233正例0/3再次加进未兼容列。保留完整adapted身份。')
for part in range(2):
    rows=[]
    for j,b in enumerate(direct[part*17:(part+1)*17],1+part*17):
        assert int(b['evaluated'])+int(b['uncovered'])==22
        rows.append([j,b['method'],b['evaluated'],b['uncovered']])
    native_table(headers,rows,[60,383,136,146],x=65+part*750,y=211,heights=[62]+[35]*17,aligns=['center','left','center','center'])
page('Baselines：无失真水印（6项零水印实现）','输入数据不修改，生成外部登记信息；已评价不等于所有核验条件均通过。',
     '基于baselines.csv。零水印已评价124，编码退化8，共132。BC2009固定int64适配8数据的编码退化列于未兼容，属于当前编码而非原算法永远不适用。其余运行后的内容或凭据区分失败仍在已评价数内，第三部分另列。')
rows=[]
for i,b in enumerate(zero,1):
    pending=int(b['uncovered'])+int(b['degenerate']);assert int(b['evaluated'])+pending==22
    rows.append([i,b['method'],b['evaluated'],f'{pending}（编码退化）' if pending else '0'])
native_table(headers,rows,[90,720,300,360],y=230,heights=[70]+[74]*6,aligns=['center','left','center','center'])
lines(['* 未兼容：当前实现尚未完成适配，或当前数值编码退化。',
       'BC2009的8项为编码退化；其余方法的核验失败不重复计入此列。'],75,780,1450,'diagram',step=38)

# 3. Failure causes only with explicit evidence limits.
page('实验一：有失真水印的典型兼容性失败','区分嵌入目标未满足、正负例无法区分，以及当前输入条件不满足。',
     '报告2.2和Key Findings6.1.3。每行针对现有实现和配置，非通用算法不适用结论。NSHGW同64位配置在N39W106通过；Shehab两位条件校准负例最高1使阈值nextafter(1,+inf)。Ontology未做迭代或预算消融。ECG只定位不同内容区分失败，未完成频率/辅助信息因素分解。SensorStream未运行而非0/3。')
rows=[
['NSHGW','DEM：N40W105','正例0/3；有效分组\n22～26个，目标64个','38～42组找不到满足空位置及范围限制的编码位置，产生同数量擦除位。'],
['Shehab','Concrete、RNA-Seq\n（2位消息配置）','正例0/3；Concrete两次\n消息全恢复仍未通过','校准负例达到最高分1；当前评分无法区分正负例。失败限于短消息与校准条件。'],
['Ontology-guided','Hydraulic','正例0/3；字段与\n预算检查通过','256个字段分组中111～117个未达到目标；当前有界迭代未实现全部编码目标。'],
['ECGMetadata','Appliances','正例3/3；不同内容\n误接受2/3','当前特征与阈值未稳定区分不同内容；尚未确定具体由哪项特征或辅助信息造成。'],
['SensorStream','PDEBench、ERA5\n（当前时间窗口）','输入条件不满足；\n未纳入运行','8点窗口不足以提供当前实现所需的10个历史极值，因此未运行检测。']]
native_table(['Baseline','失败或未适配数据集','观察结果','原因分析'],rows,[255,315,330,570],y=218,heights=[54]+[116]*5)
note('原因仅解释对应配置；其余失败保留状态，不统一归因为“数据分布不同”。',860)
page('实验一：无失真水印的典型核验失败','自身核验通过，只说明能够重复提取特征；还需要区分不同内容和错误凭据。',
     '报告2.3与Key Findings6.2。DEM不同内容9/9是三组凭据×三种内容对照。CuiXu当前没有空组，不归因为空组填充。六种零水印HAR指定不同内容对照各拒绝9/9，是输入依赖的反例，不意味着所有篡改都能检出。')
rows=[['BC2009-int64-adapted','正值DEM','自身3/3；不同内容\n误接受9/9','使用整数符号位：正值幅度改变时，符号位不变，特征退化。'],
['DCT2018-adapted','单字段正值DEM','自身3/3；不同内容\n误接受9/9','分块退化为1×1；正数DCT系数符号恒定，无法区分幅度变化。'],
['CuiXu2020-adapted','Credit Default','错误凭据误接受\n63/177','32组特征中1的比例仅0、1/32、1/32；特征严重偏向0。此次没有空组。']]
native_table(['Baseline','数据集','观察结果','原因分析'],rows,[355,255,300,560],y=235,heights=[56]+[130]*3)
lines(['对照结果：在HAR指定对照中，6项零水印均拒绝了9/9个不同内容输入。',
       '因此，这些失败反映当前输入与特征机制的限制，不能直接扩大到所有数据集。'],75,745,1450,'body',step=48)

# 4. Scale/time curves separate distortion and zero watermark operations.
def scaleplot(x,y,w,h,methods,key,title,max_power=4):
    txt(title,x-30,y-55,w+80,'heading',bold=True)
    for power in range(max_power+1):
        v=10**power;yy=y+h-h*power/max_power;line(x,yy,x+w,yy,GRID,1)
        txt(str(v),x-78,yy-14,68,'caption',MUTED,align='right')
    for j,n in enumerate([1024,2048,4096,8192,16384,32768,65536]):
        xx=x+w*j/6;txt(str(n//1024)+'k',xx-28,y+h+15,56,'caption',MUTED,align='center')
    for i,m in enumerate(methods):
        rr=sorted([r for r in cost if r['method']==m],key=lambda r:int(r['rows']))
        assert len(rr)==7
        pts=[(x+w*math.log2(int(r['rows'])/1024)/6,y+h-h*math.log10(float(r[key]))/max_power) for r in rr]
        path(pts,COLORS[i],3)
        for xx,yy in pts:circle(xx-4,yy-4,8,COLORS[i])
short=lambda m:m.replace('-adapted','')
page('实验一：有失真方法的输入规模与时间成本','Forest CoverType，10个数值字段，1,024～65,536行；同配置计时3次，取中位数。',
     '报告3节及Key Findings6.3。同CPU单线程固定核串行，核心函数ms，不含读取初始化及约束修正。选NSHGW、Gort、Huang、SDHSW、GAHSW对应原因分析；加AK遍历对照。前五方法64位，AK存在性检测0位，功能不同，不做无条件排名。Huang最大规模描述性正例未通过，其余所选通过；计时诊断不等于新规模负例校准。3次计时不是3独立水印有效性重复。')
methods=['NSHGW','Gort2017-adapted','Huang2009-cluster-adapted','SDHSW','GAHSW','AK']
legend([(short(m),COLORS[i]) for i,m in enumerate(methods)],75,195,245)
scaleplot(145,325,585,340,methods,'embedding_median_ms','核心嵌入耗时（ms，对数轴）')
scaleplot(920,325,585,340,methods,'detection_median_ms','核心检测耗时（ms，对数轴）')
txt('输入记录数（k＝1024）',595,727,450,'diagram',MUTED)
lines(['33项方法的231个规模配置中230个完成；Shehab在1,024行时容量不足。',
       '图为代表方法；只计核心操作，初始化等另列。AK为存在性检测，不与64位方法直接排名。'],75,796,1450,'diagram',step=37)
page('实验一：无失真方法的输入规模与时间成本','相同Forest CoverType计时条件；无失真方法分别计量登记和核验时间。',
     '全部6项零水印规模曲线，cost_all_scales.csv的registration_median_ms和verification_median_ms。无失真输入不变，不计嵌入。功能、特征量、证书大小不同，不能只凭时间排名。Camara块行列式精确运算；Khan十进制字符统计。')
methods=[b['method'] for b in zero]
legend([(short(m),COLORS[i]) for i,m in enumerate(methods)],75,195,245)
scaleplot(145,325,585,340,methods,'registration_median_ms','核心登记耗时（ms，对数轴）')
scaleplot(920,325,585,340,methods,'verification_median_ms','核心核验耗时（ms，对数轴）')
txt('输入记录数（k＝1024）',595,727,450,'diagram',MUTED)
lines(['Camara2014、KhanHusain2013两阶段耗时接近：核验时也要重新计算相应特征。',
       '数据量最大约5.24 MB；这些结果尚不能支持GB级输入的成本结论。'],75,796,1450,'diagram',step=37)
page('实验一：成本增长明显的原因分析','输入由1,024行增至65,536行（64倍）；时间单位ms，均为核心函数中位数。',
     '报告3.3与Key Findings6.3，表内端点从CSV原值计算并四舍五入。增长明显是描述，不是显著性检验。原因是代码机制与保存记录对应，非函数级占比证明。HGW/TabularMark处理量上限不能作公平扩展性优势。方法名前缀简写仅为排版；具体adapted身份见Baseline表。')
reasonrows=[]
reasons=[('NSHGW','逐组搜索残差频数中的可用相邻位置，并检查修改范围；嵌入比检测多搜索步骤。'),
('Gort2017-adapted','两阶段都需按ID与数值高位重建位置；逐记录哈希和字段选择随记录数增加。'),
('Huang2009-cluster-adapted','记录数增加，聚类也需迭代；端点迭代由18增至41次，检测时重新聚类。'),
('SDHSW','检测重复位位置由124增至3,326；逐项重复计算子表残差，工作量共同增加。'),
('Camara2014-adapted','逐个小矩阵计算行列式与对角余子式，使用精确有理数；增加的是小块数量。'),
('KhanHusain2013-adapted','数值转为规范十进制字符串后逐字符统计；核验也要重新扫描全部数值。')]
for m,why in reasons:
    rows={int(r['rows']):r for r in cost if r['method']==m};z=m in [b['method'] for b in zero]
    vals=[]
    for phase in (['registration','verification'] if z else ['embedding','detection']):
        a=float(rows[1024][phase+'_median_ms']);b=float(rows[65536][phase+'_median_ms'])
        vals.append(f'{a:.2f} → {b:.2f}\n约{b/a:.2f}倍')
    reasonrows.append([short(m),*vals,why])
native_table(['方法','嵌入／登记时间','检测／核验时间','增长原因'],reasonrows,[345,260,260,605],y=211,heights=[54]+[90]*6)
lines(['对照：HGW、TabularMark的处理位置设有上限，曲线较平不代表同等条件下扩展性更好。',
       '原因来自实现与运行记录；未测各函数耗时占比，也不据7档规模推断渐近复杂度。'],75,818,1450,'caption',step=28)

# 5. All raw-point robustness curves (same decoder/attack scope as source).
ms=list(dict.fromkeys(r['method'] for r in curves))
names={m:m.replace('-adapted','').replace('-numeric','').replace('-BCH-core','-BCH') for m in ms}
lookup={(r['method'],r['attack'],int(r['level'])):r for r in curves}
attacks=[('delete','删除'),('update','更新'),('replace','记录替换'),('zero','置零'),('multifaceted','组合')]
ops={'delete':'删除整条记录，保留剩余记录ID；删行接收接口不支持的配置不绘制攻击点。',
'update':'选中记录的10个数值字段改为开发集记录值，保留原ID与类别标签。',
'replace':'替换为真实开发集记录，同时替换ID与标签；记录总数不变。',
'zero':'选中记录的10个可编辑数值字段置0，保留ID；不做数值修正。',
'multifaceted':'互不相交记录分别删除、更新、替换；90%强度为30%＋30%＋30%。'}
for attack,cn in attacks:
    page(f'实验三：{cn}攻击下的鲁棒性曲线','Forest CoverType：512条记录、10个数值字段、64位信息；13项消息型方法。',
         '报告6与robustness_ber_curves.csv。14基线合格方法中AK仅存在性无BER；展示13消息方法33凭据21150攻击记录，0%为真实无攻击点。K为合格凭据数，各攻击强度K×30固定种子均值；0%只有K个观测。BER=(错误位+擦除位)/64，不为数据可用率。使用真实点连接不平滑。两面板只是排版。'+ops[attack]+'组合10/30/50/70/90分别为3/3/4、10/10/10、16/16/18、20/20/30、30/30/30。')
    txt(ops[attack],75,177,1450,'diagram',MUTED)
    for group in range(2):
        subset=ms[group*7:(group+1)*7];px=145+group*775;py=279;pw=580;ph=290
        txt('含擦除BER（%）',px-40,225,560,'diagram',MUTED)
        for v in [0,25,50,75,100]:
            yy=py+ph-v*ph/100;line(px,yy,px+pw,yy,GRID,1);txt(str(v),px-55,yy-14,45,'caption',MUTED,align='right')
        for v in [0,10,30,50,70,90]:
            xx=px+v/90*pw;txt(str(v),xx-25,py+ph+12,50,'caption',MUTED,align='center')
        for k,m in enumerate(subset):
            idx=ms.index(m);rs=[lookup[(m,attack,v)] for v in [0,10,30,50,70,90]]
            pts=[(px+int(r['level'])/90*pw,py+ph-float(r['ber_mean'])*ph) for r in rs if r['ber_mean']]
            path(pts,COLORS[idx],3)
            for xx,yy in pts:circle(xx-4,yy-4,8,COLORS[idx])
            ly=645+k*26;line(px-45,ly+12,px-20,ly+12,COLORS[idx],3)
            lab=f'{names[m]}  K={rs[0]["credentials"]}'
            if len(pts)==1:lab+='（删行接口不支持）'
            txt(lab,px-10,ly,650,'caption')
    txt('攻击选中记录占原512条记录的比例（%）',520,606,890,'caption',MUTED)
    txt('BER＝（错误位＋擦除位）/64；K为合格凭据数，攻击点为K×30次均值；0%保留真实误码。',75,846,1450,'caption',MUTED)
assert len(slides)==14
(OUT/'chart_data.json').write_text(json.dumps(dict(datasets=datasets,baselines=baselines,cost=cost,robustness=curves,counts_definition='未兼容=当前未覆盖+编码退化，不包含已评价后的检测失败'),ensure_ascii=False,indent=2))
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1已取得的阶段性成果'
    prs.core_properties.subject='五部分：数据集、Baselines、兼容性失败、时间成本、鲁棒性曲线'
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
            if kind=='table':
                tab=ps.shapes.add_table(len(a['rows']),len(a['widths']),X(x),Y(y),X(w),Y(h)).table
                tab.first_row=False;tab.horz_banding=False
                for j,cw in enumerate(a['widths']):tab.columns[j].width=X(cw)
                yy=y
                for i,row in enumerate(a['rows']):
                    rh=a['heights'][i];tab.rows[i].height=Y(rh);xx=x
                    for j,cell in enumerate(row):
                        cw=a['widths'][j];tc=tab.cell(i,j)
                        tc.margin_left=tc.margin_right=X(9);tc.margin_top=tc.margin_bottom=Y(4)
                        tc.vertical_anchor=MSO_ANCHOR.MIDDLE
                        tc.fill.solid();tc.fill.fore_color.rgb=RGBColor.from_string('F0F0F0' if i==0 else WHITE)
                        prop=tc._tc.get_or_add_tcPr()
                        for side in ['lnL','lnR','lnT','lnB']:
                            for old in list(prop.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}'+side)):prop.remove(old)
                            edge=OxmlElement('a:'+side);edge.set('w','6350')
                            fill=OxmlElement('a:solidFill');cc=OxmlElement('a:srgbClr');cc.set('val','B5B5B5');fill.append(cc);edge.append(fill);prop.append(edge)
                        tf=tc.text_frame;tf.clear();tf.word_wrap=False
                        name='SCBold' if i==0 else 'SCRegular';sz=a['font_pt']/PT_PER_UNIT
                        for k,t in enumerate(cell['lines']):
                            p=tf.paragraphs[0] if k==0 else tf.add_paragraph()
                            p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[cell['align']]
                            p.space_before=p.space_after=Pt(0);p.line_spacing=Pt(15)
                            r=p.add_run();r.text=t;font(r,a['font_pt'],'000000',i==0)
                            if cell['link']:r.hyperlink.address=cell['link']
                            if pdfmetrics.stringWidth(t,name,sz)>cw-18:issues.append(dict(slide=sn,table_cell=[i,j],text=t))
                        c.setFillColor(HexColor('#F0F0F0' if i==0 else '#FFFFFF'))
                        c.setStrokeColor(HexColor('#B5B5B5'));c.setLineWidth(.7);c.rect(xx,H-yy-rh,cw,rh,fill=1,stroke=1)
                        ty=yy+(rh-len(cell['lines'])*25)/2
                        c.setFont(name,sz);c.setFillColor(HexColor('#000000'))
                        for k,t in enumerate(cell['lines']):
                            tw=pdfmetrics.stringWidth(t,name,sz)
                            tx=xx+9 if cell['align']=='left' else xx+(cw-tw)/2 if cell['align']=='center' else xx+cw-9-tw
                            c.drawString(tx,H-ty-k*25-sz*1.04,t)
                        if cell['link']:c.linkURL(cell['link'],(xx,H-yy-rh,xx+cw,H-yy),relative=1,thickness=0)
                        xx+=cw
                    yy+=rh
            elif kind in ('rect','circle'):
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
    target=OUT/'RP1_阶段性成果_五部分表格版_微软雅黑.pptx'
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
    assert len(check.slides)==14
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
    montage=Image.new('RGB',(1600,450*math.ceil(len(slides)/2)),'#DCE5EB')
    for i,im in enumerate(thumbs):montage.paste(im,((i%2)*800,(i//2)*450))
    montage.save(OUT/'总览_替代字体.png')


    evidence=dict(slides=14,font=FONT,font_embedded=False,editable=True,
                  page_cm=[STYLE['slide_width_cm'],STYLE['slide_height_cm']],font_template=STYLE['font_sizes_pt'],
                  role_sizes={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths+[STYLE_PATH]},
                  diagram_style='PowerPoint native tables and editable raw-point curves',
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    for i,sl in enumerate(slides,1):
        for a in sl['items']:
            if a['kind']=='text' and (a['role'] in ('title','heading') or a['bold']):assert a['color']=='000000'
    assert not any(a.get('role')=='footer' for sl in slides for a in sl['items'])
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# RP1阶段性成果：五部分表格版','',
      '按用户指定的五部分重做，共14页：数据集2页；Baselines2页；兼容性失败2页；成本3页；鲁棒性曲线5页。',
      '全部表格为PowerPoint原生表格；曲线为可编辑线段和数据点。白底、灰表头、细网格，无复杂装饰。',
      '22个数据集完整列示；表中数据来源可点击。文件格式仅列原始分发，不把处理后的NPZ写为原始格式。',
      '34项有失真方法在一页按左右续表排版；6项零水印单列。完整保留adapted后缀。',
      '未兼容=当前未覆盖或编码退化。该数不包括已评价后的检测失败，也不等于原算法已被证明不适用。BC2009为14已评价+8编码退化。',
      '时间曲线按有失真和无失真分别呈现；原因分析表直接使用CSV端点和已核查机制。',
      '鲁棒性曲线覆盖13项消息型方法；AK为存在性检测，BER不适用；曲线使用真实点不平滑。',
      '页面33.867×19.05厘米；微软雅黑；全部整数字号；标题黑色；无页码、无底部尾注。',
      'PPT指定微软雅黑但不嵌入；PDF/PNG以Noto Sans SC预览版式，不是PowerPoint实际渲染。',
      '',refs,survey]
    for i,sl in enumerate(slides,1):readme+=['',f'## 第{i}页：{sl["title"]}',sl['notes']]
    readme+=['','## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_stage_results_tables_20261028.py`']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=14,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
