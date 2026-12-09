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
OUT=ROOT/'reports/rp1_stage_results_ppt_20261028'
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

DATA=ROOT/'reports/rp1_three_experiments_report_v1'
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
curves=readcsv(DATA/'robustness_ber_curves.csv')
cost=readcsv(ROOT/'reports/rp1_key_findings_analysis_v1/cost_all_scales.csv')
source_paths=[ROOT/'docs/RP1_Three_Core_Experiments_Report.md',ROOT/'docs/RP1_Key_Experimental_Findings.md',DATA/'compatibility_by_dataset.md',DATA/'robustness_ber_curves.csv',DATA/'datasets.csv',DATA/'baselines.csv',DATA/'downstream_task_summary.csv',ROOT/'reports/rp1_key_findings_analysis_v1/cost_all_scales.csv']
refs='来源：RP1_Three_Core_Experiments_Report.md及其结果CSV。全部为已有实验结果，不包含新运行。方法名中的adapted表示项目适配实现。'
survey='正确凭据3/3为三组固定凭据的正例结果，不等于负例全部合格或对未来输入的成功概率。图中范围为已有成品范围，不是置信区间。'
BLUE='4379B5'; RED='C46C57'; GOLD='D7AD56'; GREY='CBD5DB'
COLORS=[TEAL,ORANGE,BLUE,'7855A4','A37828','C15D91','4C8B53','5365A8','86776C','983D50','449BAB','697640','AC763D']
def page(title,sub,notes):
    start(len(slides)+1,title,sub,notes+'\n'+refs+'\n'+survey)
    slides[-1]['items'][2]['s']='已取得的阶段性成果' if len(slides)<=10 else '阶段性成果 · 攻击曲线附录'
def lines(ss,x,y,w,role='body',color=INK,step=42):
    for i,s in enumerate(ss):txt(s,x,y+i*step,w,role,color)
def legend(items,x,y,gap):
    for i,(s,col) in enumerate(items):
        rect(x+i*gap,y+10,20,14,col);txt(s,x+30+i*gap,y,gap-32,'caption',MUTED)
def note(s,y=818):txt(s,72,y,1456,'diagram',MUTED)
def heading(s,x,y,w):txt(s,x,y,w,'heading',bold=True)
def table(headers,rows,widths,x=72,y=270,rowh=53):
    for i,row in enumerate([headers]+rows):
        xx=x
        for j,(s,w) in enumerate(zip(row,widths)):
            rect(xx,y+i*rowh,w,rowh,PALE if i==0 else WHITE if i%2==0 else SOFT)
            txt(str(s),xx+12,y+i*rowh+10,w-24,'caption',INK,bold=i==0)
            xx+=w
        line(x,y+(i+1)*rowh,xx,y+(i+1)*rowh,GRID,1)
def metric(value,label,x,y,w,col=TEAL):
    txt(value,x,y,w,'identifier',col)
    txt(label,x,y+70,w,'body',INK)

# 1: honest completion matrix
page('已建立跨数据类型的统一实验基准','22个数据集、40项实现，按三个核心实验组织结果。',
 '报告第1节。40为34个有失真实现和6个零水印实现，不声明40个机制互不重复。22数据按项目用途分类为19科学、3通用。639+124=763个已评价组合，8个零水印编码退化和109个有失真待覆盖组合单列。未全量处理每个数据集。')
for x,v,l in [(75,'22','数据集：19科学＋3通用'),(590,'40','实现：34有失真＋6零水印'),(1100,'880','登记的方法—数据集组合')]:metric(v,l,x,244,470)
heading('实验一',75,400,400);heading('实验二',590,400,400);heading('实验三',1100,400,420)
for x,v,l,b in [(75,'639','有失真组合已评价',['另有124个零水印组合已评价','成本：33项方法、7档输入规模']), (590,'22','数据集均有用途指标',['科学计算：12个数据集','358个方法—数据集组合']), (1100,'21,900','条正式攻击评价记录',['Forest CoverType单数据集','14种基线合格方法进入攻击'])]:
    line(x,453,x+425,453,TEAL,3);metric(v,l,x,479,465);lines(b,x,615,460,'diagram',step=44)
# status bar sums 880
x=75;y=727;ww=1450
for n,c in [(763,TEAL),(8,GOLD),(109,GREY)]:rect(x,y,ww*n/880,26,c);x+=ww*n/880
legend([('已评价 763',TEAL),('编码退化 8',GOLD),('待覆盖 109',GREY)],75,766,440)
note('已评价表示流程有结果，不代表水印检测成功或数据用途满足要求。',833)

# 2: 22 dataset native stacked bars
page('实验一：水印检测结果具有明显的数据依赖','同一套34项有失真实现，在不同输入上的正例结果并不一致。',
 '报告2.1和compatibility_by_dataset.md。每个条形共34项；绿色3/3、黄色1/3或2/3、红色0/3，灰色未覆盖。仅汇总已登记配置，不构成统一预算下的方法排名。')
legend([('正例3/3',TEAL),('正例1/3或2/3',GOLD),('正例0/3',RED),('未覆盖',GREY)],72,224,350)
comp=[]
for l in (DATA/'compatibility_by_dataset.md').read_text().splitlines():
    if l.startswith('| D'):
        a=[v.strip() for v in l.strip('|').split('|')];comp.append((a[0].split(' ',1)[1],*[int(v) for v in a[1:]]))
assert len(comp)==22
for i,(name,e,p,part,fail,uncov) in enumerate(comp):
    group=i//11;j=i%11;x=72+group*770;y=284+j*44
    name={'DEM Terrain Tiles N40W106':'DEM','Superconductivity':'Superconductivity'}.get(name,name)
    txt(name,x,y,257,'caption');xx=x+265
    for n,c in [(p,TEAL),(part,GOLD),(fail,RED),(uncov,GREY)]:
        w=420*n/34
        if w:rect(xx,y+4,w,25,c)
        if n>=4:txt(str(n),xx,y+2,w,'caption',WHITE,align='center',h=30)
        xx+=w
note('639个已评价组合：369个正例3/3，37个部分通过，233个0/3；另有109个待覆盖。')

# 3 independent input and negatives
page('实验一：更换输入与核验负例揭示适用边界','正例能够通过，并不意味着换一份数据仍有效，也不意味着负例能够被拒绝。',
 '报告2.2、2.3。DEM独立区域64×64、1m上限，同方法的消息与阈值保持。DEM-DCT为16bit并需原始参考，QIM及NSHGW为64bit，不据此建立跨方法公平排名。N39W106有效组64；N40W105有效组24、22、26，不能承载64bit。BC2009-int64与DCT2018单字段适配的DEM其他内容误接受各9/9；不能外推到所有数据集。')
heading('独立区域验证：DEM',72,243,690)
table(['方法','N39W106','N40W105'],[['DEM-DCT','3/3','3/3'],['QIM','3/3','3/3'],['NSHGW','3/3','0/3']],[310,185,185],72,307,61)
lines(['NSHGW：所需有效分组为64个，','失败区域仅有22～26个。','原因：当前数据不满足嵌入条件。'],82,589,685,'body',step=45)
heading('零水印核验：DEM',840,243,690)
table(['实现','正确内容','其他内容误接受'],[['BC2009-int64','3/3','9/9'],['DCT2018单字段','3/3','9/9']],[300,150,240],840,307,61)
lines(['数值编码或变换结果退化，','使不同输入产生相同的核验特征。','说明：必须同时检查负例。'],850,589,675,'body',step=45)
note('DEM-DCT为16位，QIM与NSHGW为64位；本页比较同方法换输入后的变化。')

# 4 native log axes cost curves
page('实验一：输入规模增加带来不同的计算成本','33项方法 × 7档规模；231个配置中230个完成，1个因容量不足未完成。',
 '报告3节与cost_all_scales.csv。Forest CoverType10字段、单CPU线程、每阶段同输入凭据重复计时3次，取中位数；不是3次独立嵌入验证。选QIM、NSHGW、Gort、SCPW、HGW表示不同成本趋势，均64信息位。只画核心嵌入/检测时间，不含读取初始化等。对数纵轴。HGW最多处理16384位置，平坦不等于全量扩展更快；65536行HGW正例未通过。')
methods=['QIM','NSHGW','Gort2017-adapted','SCPW','HGW']
short={'Gort2017-adapted':'Gort2017'}
legend([(short.get(m,m),COLORS[i]) for i,m in enumerate(methods)],75,229,285)
def costplot(x,y,w,h,key,title):
    txt(title,x,y-50,w,'heading',bold=True)
    for v in [1,10,100,1000,10000]:
        yy=y+h-h*math.log10(v)/4;line(x,yy,x+w,yy,GRID,1);txt(str(v),x-72,yy-14,62,'caption',MUTED,align='right')
    for j,n in enumerate([1024,2048,4096,8192,16384,32768,65536]):
        xx=x+w*j/6;txt(str(n//1024)+'k',xx-26,y+h+15,52,'caption',MUTED,align='center')
    for i,m in enumerate(methods):
        rr=sorted([r for r in cost if r['method']==m],key=lambda r:int(r['rows']))
        pts=[(x+w*math.log2(int(r['rows'])/1024)/6,y+h-h*math.log10(float(r[key]))/4) for r in rr]
        assert len(pts)==7
        path(pts,COLORS[i],3)
        for xx,yy in pts:circle(xx-4,yy-4,8,COLORS[i])
costplot(142,347,585,338,'embedding_median_ms','核心嵌入耗时（ms，对数轴）')
costplot(916,347,585,338,'detection_median_ms','核心检测耗时（ms，对数轴）')
txt('输入记录数（k＝1024）',495,742,380,'caption',MUTED)
lines(['HGW的曲线较平，是因为存在处理量上限；不能据此判定其扩展性能最好。',
 '各方法均展示64位消息；辅助信息与内部处理量仍有差异，不做全方法速度排名。'],75,790,1450,'diagram',step=36)

# 5 hydraulic range
page('实验二：检测成功仍可能伴随任务性能下降','Hydraulic固定分类器，同一169条评分记录；原始与表示对照macro-F1均为1。',
 '报告4.3。展示三组凭据结果的最小最大范围，非置信区间。MomentCorr仅嵌入64记录，其余条件不视为等预算。Ontology差分标准差0.03331变为0.10502～0.10712，影响分类器时间特征及类别分数。')
xx=400;ww=650;top=320
for v in [.6,.7,.8,.9,1.0]:
    xp=xx+(v-.6)/.4*ww;line(xp,top-35,xp,top+405,GRID,1);txt(f'{v:.1f}',xp-30,top+425,60,'caption',MUTED,align='center')
txt('macro-F1',620,800,250,'diagram',MUTED)
txt('正例检测',1110,256,160,'diagram',bold=True);txt('改变标签',1330,256,180,'diagram',bold=True)
for i,(m,lo,hi,d,n) in enumerate([('Ontology-guided',.65943,.68676,'0/3','44～47'),('QIM',.94128,.965,'3/3','6～10'),('Shehab',.94128,.95319,'0/3','8～10'),('MomentCorr',.97087,.97087,'0/3','5'),('AK',1,1,'3/3','0'),('HGW',1,1,'3/3','0')]):
    y=top+i*73;txt(m,75,y-18,310,'diagram');a=xx+(lo-.6)/.4*ww;b=xx+(hi-.6)/.4*ww
    line(a,y,b,y,TEAL if d=='3/3' else RED,8);circle(a-5,y-5,10,TEAL if d=='3/3' else RED);circle(b-5,y-5,10,TEAL if d=='3/3' else RED)
    txt(f'{lo:.3f}～{hi:.3f}' if lo!=hi else f'{lo:.3f}',a-78,y+12,220,'caption',MUTED)
    txt(d,1130,y-17,110,'diagram',TEAL if d=='3/3' else RED);txt(n+'/169',1310,y-17,210,'diagram')
note('保留了成功对照：AK、HGW在当前配置下既通过检测，也保持分类结果。',845)

# 6 small multiple task insights
page('实验二：补充任务揭示单一指标看不到的变化','异常检测、重新聚类与重新训练，回答三种不同的数据使用方式。',
 '报告4.4。异常检测与分类不一定相同输入，不能沿用169分母。RNA单份QIM成品16/120，固定中心保持；ARI/NMI变化不一致。训练用途13个方法数据集配置，F1退化量负为改善正为下降；范围不是置信区间。不外推所有40实现。')
for x,title in [(75,'异常检测 · Hydraulic'),(590,'重新聚类 · RNA-Seq'),(1105,'重新训练 · HIGGS')]:heading(title,x,246,470);line(x,304,x+425,304,TEAL,3)
metric('1.00','Ontology的AUROC与AP',75,340,465)
metric('13～16','新增正常记录误报',75,492,465,ORANGE)
lines(['排序指标保持，','固定阈值的结果仍可能变化。','QIM此批无新增误报。'],75,670,465,'diagram',step=44)
metric('16 / 120','QIM一份成品的分组改变',590,340,470)
metric('0','同一成品固定中心分组改变',590,492,470)
lines(['重新计算聚类中心后，','输入变化可能影响最终分组。','不等于所有聚类指标都下降。'],590,670,470,'diagram',step=44)
# diverging range for training deterioration
x0=1290; y0=465
line(1130,y0,1490,y0,GRID,3);line(x0,410,x0,500,MUTED,2)
a=x0-.461/0.5*160;b=x0+.180/.5*160;line(a,y0,b,y0,BLUE,7);circle(a-5,y0-5,10,BLUE);circle(b-5,y0-5,10,BLUE)
txt('−0.461',1105,510,155,'diagram',BLUE);txt('+0.180',1365,510,155,'diagram',BLUE)
txt('QIM：F1退化量（百分点）',1105,356,450,'diagram')
lines(['水印训练数据 → 重新训练', '→ 干净测试集', '结果有改善，也有下降。'],1105,670,460,'diagram',step=44)

# 7 12 scientific coverage, two columns
page('实验二：科学计算评价已覆盖12个数据集','共358个方法—数据集组合；对信号、派生量、排序和事件分别评价。',
 '报告5.1。两侧表按评价对象组织，12数据方法数合计358；其余科学数据缺少同类定义，不强行补造计算任务。表内数量为已评价方法数，不表示全部检测通过或数据用途合格。')
scient=[('OISST',32,'MHW事件、DHW累计量'),('PDEBench',31,'速度、散度、旋度'),('ERA5',31,'温度增量、相邻网格差'),('CAMELS-US',31,'流量统计、连续事件'),('PTB-XL',31,'波形、导联、峰序列'),('DEM',28,'坡度、坡向'),('RNA-Seq',27,'表达排序、Top-20集合'),('HAR',32,'合向量、频率与谱形'),('Household Power',31,'采样分钟分表外电量'),('Concrete',26,'水灰比、水胶比'),('Gas Sensor Drift',27,'响应、通道排序'),('Beijing Air',31,'日均值、峰值与峰时间')]
assert sum(s[1] for s in scient)==358
for j in range(2):
    rows=[[m,str(n),t] for m,n,t in scient[j*6:j*6+6]]
    table(['数据集','方法数','评价内容'],rows,[270,95,350],72+j*760,270,66)
note('评价目标是量化水印前后的结果变化；没有用途容差时，不直接判定“可用／不可用”。')

# 8 stats and discrete results; clearly units no misleading synthetic plot
page('实验二：统计量接近，科学计算结果仍可能改变','QIM作为共同展示案例；各数据集的指标、分母和单位分别保留。',
 '报告4.5与5.1。QIM基础配置正例均3/3，不代表补充独立输入也3/3。OISST方差和事件成员不同量纲，不能相除构造放大倍数。PTB峰算法一致性不代表人工峰标注准确率。Air最早峰变化部分来自并列峰，完整峰集合32～36日、共同唯一峰子集0～2日。')
heading('OISST：连续统计量与事件结果',75,248,1050)
metric('0.0047%～0.0084%','方差相对变化',75,322,690)
arrow(725,385,850,385,TEAL,4)
metric('5,564～5,627','MHW事件成员改变的位置—日',925,322,610,ORANGE)
txt('评分范围：932个位置 × 365日＝340,180个位置—日',925,460,610,'caption',MUTED)
line(75,531,1525,531,GRID,2)
for x,title,val,desc in [(75,'PTB-XL','62～69 / 256','II导联峰序列改变'),(590,'RNA-Seq','11～14 / 64','Top-20表达集合改变'),(1105,'Beijing Air','16～21 / 492','最早峰小时改变的天数')]:
    heading(title,x,565,440);metric(val,desc,x,635,465,ORANGE)
note('全部639个有失真组合已评价均值与方差；科学结果的变化不能由统计量保持替代。',832)

# 9 complete summary heatmap
page('实验三：不同攻击下的消息恢复能力存在差异','Forest CoverType：512条记录、10个数值字段、64位信息；下表为90%强度。',
 '报告6节。13消息型方法、33合格凭据；每点K×30攻击种子，均值。14个一般方法包含AK存在性检测，其BER不适用不进入表。——表示删行接收接口不支持。0%是真实未攻击BER，不强制归零。90%为原记录的选中比例，组合为删除30+更新30+替换30。BER含擦除。不由颜色设可用阈值。')
ms=list(dict.fromkeys(r['method'] for r in curves));assert len(ms)==13
names={m:m.replace('-adapted','').replace('-numeric','').replace('-BCH-core','-BCH') for m in ms}
attacks=[('delete','删除'),('update','更新'),('replace','替换'),('zero','置零'),('multifaceted','组合')]
lookup={(r['method'],r['attack'],int(r['level'])):r for r in curves}
x=75;y=259;rh=35; widths=[390,80,155,155,155,155,155,155]
headers=['消息型方法','K','未攻击','删除90%','更新90%','替换90%','置零90%','组合90%']
xx=x
for s,w in zip(headers,widths):rect(xx,y,w,42,PALE);txt(s,xx+10,y+7,w-20,'caption',bold=True);xx+=w
for i,m in enumerate(ms):
    yy=y+42+i*rh;vals=[lookup[(m,'delete',0)]]+[lookup[(m,a,90)] for a,_ in attacks]
    txt(names[m],x+10,yy+5,370,'caption');txt(vals[0]['credentials'],x+400,yy+5,60,'caption')
    for j,r in enumerate(vals):
        v=float(r['ber_mean'])*100 if r['ber_mean'] else None;xx=x+470+j*155
        if v is None:c=SOFT;s='—'
        else:
            t=v/100;c=''.join(f'{round(a+(b-a)*t):02X}' for a,b in zip((242,247,247),(205,118,77)));s=f'{v:.2f}%'
        rect(xx,yy,153,rh-2,c);txt(s,xx+10,yy+5,132,'caption',INK,align='center')
txt('K：基线合格凭据数；每点K×30次攻击。—：接口不支持。适配方法名省略adapted后缀。',75,766,1450,'caption',MUTED)
lines(['BER＝（错误位＋擦除位）/64，越低表示恢复更完整；不等同于数据可用率。',
 'Gort2017在90%删除下BER为18.73%，更新下为37.41%；不能用一种攻击代表全部鲁棒性。'],75,798,1450,'diagram',step=35)

# 10 parameter results from report-linked evidence, not a joint attack study
page('实验三：参数增加未必带来额外收益','Hydraulic已有12个参数配置；以下展示QIM三档强度与预算联合配置。',
 '主报告6.5与RP1_Key_Experimental_Findings.md E11。QIM强度2/5/10，同时变化预算，非纯强度消融。169周期、64信息位、240编码位。纵向线段为3份成品最小最大，不是置信区间；端点真实，不用中点伪称均值。三档原联合检测条件均3/3，不是只统计正例。准确率变化非macro-F1，不能与第5页混用。参数实验在Hydraulic，正式攻击在Forest，未形成联合鲁棒性权衡。')
legend([('三份成品的最小～最大范围',TEAL)],75,232,650)
params=[2,5,10]
nrmse=[(.00121886,.00122279),(.00291017,.00292575),(.00578326,.00579231)]
acc=[(0,0),(0,0),(-5.91716,-3.5503)]
for group,(title,vals,lo,hi,ticks) in enumerate([
 ('归一化RMSE',nrmse,0,.006,[0,.002,.004,.006]),
 ('分类准确率变化（百分点）',acc,-6,0,[-6,-4,-2,0])]):
    x=160+group*775;y=357;w=540;h=315
    heading(title,x-70,288,680)
    for v in ticks:
        yy=y+h-(v-lo)/(hi-lo)*h
        line(x,yy,x+w,yy,GRID,1)
        label=f'{v:.3f}' if group==0 else str(v)
        txt(label,x-84,yy-15,73,'caption',MUTED,align='right')
    for j,(l,u) in enumerate(vals):
        xx=x+75+j*195;yy1=y+h-(l-lo)/(hi-lo)*h;yy2=y+h-(u-lo)/(hi-lo)*h
        line(xx,yy1,xx,yy2,TEAL,6)
        for yy in [yy1,yy2]:line(xx-12,yy,xx+12,yy,TEAL,3)
        txt(str(params[j]),xx-35,y+h+14,70,'diagram',align='center')
    txt('强度与预算联合配置',x+130,735,430,'caption',MUTED)
lines(['三档检测条件均3/3；配置从2增至10，扰动约增至4.7倍，准确率从保持变为下降。',
       '尚未与Forest CoverType正式攻击共同验证，因此不能据此认定用途—鲁棒性的最优参数。'],75,797,1450,'diagram',step=36)

# appendix: raw curves for all methods; 7+6 panels same palette
for attack,cn in attacks:
    page(f'鲁棒性曲线：{cn}攻击','真实强度点连接；所有消息型方法均保留，未支持的接口单独说明。',
      f'报告6节，robustness_ber_curves.csv。攻击{attack}，0%取真实未攻击均值，10/30/50/70/90%取K×30种子均值。两面板只是排版分组，不构成方法分类。不平滑、不强制单调。删除与组合有6方法接收接口不支持，保留0%点并在图例标注。所有方法均为64信息位，纵轴固定0～100。')
    for group in range(2):
        subset=ms[group*7:(group+1)*7];px=145+group*775;py=289;pw=580;ph=298
        txt('含擦除BER（%）',px-40,230,560,'diagram',MUTED)
        for v in [0,25,50,75,100]:
            yy=py+ph-v*ph/100;line(px,yy,px+pw,yy,GRID,1);txt(str(v),px-55,yy-14,45,'caption',MUTED,align='right')
        for v in [0,10,30,50,70,90]:
            xx=px+v/90*pw;txt(str(v),xx-25,py+ph+12,50,'caption',MUTED,align='center')
        for k,m in enumerate(subset):
            idx=ms.index(m);rs=[lookup[(m,attack,v)] for v in [0,10,30,50,70,90]]
            pts=[(px+int(r['level'])/90*pw,py+ph-float(r['ber_mean'])*ph) for r in rs if r['ber_mean']]
            path(pts,COLORS[idx],3)
            for xx,yy in pts:circle(xx-4,yy-4,8,COLORS[idx])
            ly=661+k*25;line(px-45,ly+12,px-20,ly+12,COLORS[idx],3)
            lab=f'{names[m]}  K={rs[0]["credentials"]}'
            if len(pts)==1:lab+='（删行接口不支持）'
            txt(lab,px-10,ly,650,'caption')
    txt('攻击选中记录占原512条记录的比例（%）',520,621,890,'caption',MUTED)
# machine-readable inputs and exact per-slide narrative mapping
(OUT/'chart_data.json').write_text(json.dumps(dict(compatibility=comp,science_coverage=scient,cost=cost,robustness=curves,parameters=dict(QIM=params,nRMSE=nrmse,accuracy_change_pp=acc)),ensure_ascii=False,indent=2))
def font(run,size,color,bold):
    run.font.name=FONT;run.font.size=Pt(size);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
    rp=run._r.get_or_add_rPr()
    for tag in ['a:ea','a:cs']:
        node=OxmlElement(tag);node.set('typeface',FONT);rp.append(node)

def build():
    prs=Presentation();prs.slide_width=Emu(PAGE_W);prs.slide_height=Emu(PAGE_H)
    prs.core_properties.title='RP1已取得的阶段性成果'
    prs.core_properties.subject='10页成果与5页完整攻击曲线'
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
    target=OUT/'RP1_已取得的阶段性成果_微软雅黑.pptx'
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
    assert len(check.slides)==15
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


    evidence=dict(slides=15,font=FONT,font_embedded=False,editable=True,
                  page_cm=[STYLE['slide_width_cm'],STYLE['slide_height_cm']],font_template=STYLE['font_sizes_pt'],
                  role_sizes={k:list(v) for k,v in role_sizes.items()},
                  sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths+[STYLE_PATH]},
                  diagram_style='native editable bars, tables, range plots and raw-point curves',
                  typefaces=sorted(typefaces),overflow=issues,raster_images=0,
                  preview='Noto Sans SC layout proof, not PowerPoint rendering')
    for i,sl in enumerate(slides,1):
        for a in sl['items']:
            if a['kind']=='text' and (a['role'] in ('title','heading') or a['bold']):assert a['color']=='000000'
    assert not any(a.get('role')=='footer' for sl in slides for a in sl['items'])
    (OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    (OUT/'layout.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
    readme=['# RP1已取得的阶段性成果','',
      '10页主体（含参数权衡结果）＋5页完整攻击曲线附录。全部图表为原生可编辑形状、文字与线段；不是图片截图。',
      '页面33.867×19.05厘米；微软雅黑；整数字号；标题黑色；无页码、无底部尾注。',
      '图表采用真实结果，不平滑攻击曲线，不将未执行当作0，不将3/3理解为普遍有效。',
      '成本选取代表趋势，不构成全方法统一排名；图中仅核心操作时间。范围是已有成品范围而非置信区间。',
      'PPT指定微软雅黑但不嵌入；环境无此字体，PDF与PNG使用Noto Sans SC做版式预览，非PowerPoint实际渲染。',
      'chart_data.json保留图表数据；evidence.json保存来源SHA256；每页备注记录条件和解释。',
      '',refs,survey]
    for i,sl in enumerate(slides,1):readme+=['',f'## 第{i}页：{sl["title"]}',sl['notes']]
    readme+=['','## 重建','`PYTHONPATH=/tmp/oisst_background_deps python3 scripts/rp1/build_stage_results_ppt_20261028.py`']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n')
    print(json.dumps(dict(pptx=str(target),slides=15,font=FONT,checks='passed'),ensure_ascii=False))

if __name__=='__main__':build()
