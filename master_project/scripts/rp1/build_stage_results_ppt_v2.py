"""Build editable results slides on the user's collection-slide template.
Reuses frozen results; scenario thresholds are explicitly illustrative.
"""
from pathlib import Path
from copy import deepcopy
import csv,json,math,hashlib
from zipfile import ZipFile
import numpy as np
from pptx import Presentation
from pptx.util import Cm,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE,MSO_CONNECTOR
from pptx.oxml.xmlchemy import OxmlElement
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
import pymupdf
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_stage_results_ppt_v2';O.mkdir(exist_ok=True)
STYLE=json.loads((R/'configs/ppt_style.json').read_text());FONT=STYLE['font_family']
SOURCE=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_收集表修订_BC核验完成.pptx'
REFERENCE=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_收集表修订.pptx'
DEST=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_方法与用途比较.pptx'
prs=Presentation(SOURCE);W=prs.slide_width/360000;H=prs.slide_height/360000;K=72/2.54
GRAY='F0F0F0';BLUE='5B9BD5';INK='000000';GREEN='247052';RED='AD4848';PASS='EAF4EF';FAIL='F9EDED';MUTED='586471';PALE='EDF3F8';WHITE='FFFFFF'
for weight in ['Regular','Bold']:pdfmetrics.registerFont(TTFont('SC'+weight,str(R/f'artifacts/ppt_background/assets/NotoSansSC-{weight}.ttf')))
C=canvas.Canvas(str(O/'新增结果页_版式预览（替代字体）.pdf'),pagesize=(W*K,H*K))
sources={};checks=[];slides=[];traces={};issues=[]
def read(path):
 p=R/path;sources[str(path)]=hashlib.sha256(p.read_bytes()).hexdigest();return list(csv.DictReader(p.open(encoding='utf-8-sig')))
allr=read('reports/rp1_common_protection_comparison_v4/全部条件与用途.csv')
coverage=read('reports/rp1_common_attacks_v1/当前逐配置清单.csv')
qim=read('reports/rp1_qim_midpoint_joint_v1/QIM四参数联合结果.csv')
she=read('reports/rp1_stage_presentation_v1/tables/Shehab参数联合结果.csv')
def query(name,attack='update',level=50,group=None,qall=False):
 rs=[r for r in allr if r['名称']==name and r['功能']=='message' and r['攻击代码']==attack and r['强度百分比']==str(level) and (group is None or r['比较组']==group)]
 if not qall:rs=[r for r in rs if r['方法']!='QIM' or r['参数'].startswith('strength=1.0')]
 return rs
def val(r,k):return float(r[k])
def ber(r):return val(r,'BER均值')*100
def valid(r):return int(r['解码异常次数'])==0 and int(r['BER有效次数'])==int(r['观测数']) and int(r['观测数'])>0
def clean(r):return float(r['无攻击BER最大'])==0
def passes(r,limit=0):return valid(r) and clean(r) and ber(r)<=limit and (limit>0 or float(r['BER最大'])==0)
def sci(r,path):return next(x['mean'] for x in json.loads(r['科学指标']) if x['path']==path)
def order(r):return ({'HGW':0,'QIM':1,'SDHSW':2,'WATERMILL':3}.get(r['方法'],10),float(r['参数'].split('=')[1].split('（')[0]) if r['方法']=='QIM' else 0)
def name(r):
 m=r['方法'];return 'QIM（'+r['参数'].split('=')[1].split('（')[0].replace('.0','')+'）' if m=='QIM' else m.replace('-numeric-adapted','').replace('-cluster-adapted','').replace('-BCH-core-adapted','-BCH').replace('-adapted','')
def font(run,pt,bold=False,color=INK):
 run.font.name=FONT;run.font.size=Pt(pt);run.font.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
 rp=run._r.get_or_add_rPr()
 for tag in ['a:ea','a:cs']:
  for old in list(rp.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}'+tag.split(':')[1])):rp.remove(old)
  n=OxmlElement(tag);n.set('typeface',FONT);rp.append(n)
def rect(x,y,w,h,fill=WHITE,stroke=None,ellipse=False):
 sh=S.shapes.add_shape(MSO_SHAPE.OVAL if ellipse else MSO_SHAPE.RECTANGLE,Cm(x),Cm(y),Cm(w),Cm(h));sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(fill)
 if stroke:sh.line.color.rgb=RGBColor.from_string(stroke);sh.line.width=Pt(.8)
 else:sh.line.fill.background()
 C.setFillColor(HexColor('#'+fill));C.setStrokeColor(HexColor('#'+(stroke or fill)));C.setLineWidth(.8)
 if ellipse:C.ellipse(x*K,(H-y-h)*K,(x+w)*K,(H-y)*K,fill=1,stroke=bool(stroke))
 else:C.rect(x*K,(H-y-h)*K,w*K,h*K,fill=1,stroke=bool(stroke))
 return sh
def text(s,x,y,w,h=.65,size=14,bold=False,color=INK,align='left',target=None):
 # Explicit lines only; fail on overflow rather than silently shrinking text.
 lines=str(s).split('\n');fn='SCBold' if bold else 'SCRegular';lh=size*1.25
 for line in lines:
  if pdfmetrics.stringWidth(line,fn,size)>w*K-2:issues.append({'slide':len(slides)+4,'text':line,'available_pt':w*K,'actual_pt':pdfmetrics.stringWidth(line,fn,size)})
 if len(lines)*lh>h*K+2:issues.append({'slide':len(slides)+4,'text':s,'height_pt':h*K,'needed_pt':len(lines)*lh})
 tb=target if target is not None else S.shapes.add_textbox(Cm(x),Cm(y),Cm(w),Cm(h));tf=tb.text_frame;tf.clear();tf.word_wrap=False;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.vertical_anchor=MSO_ANCHOR.MIDDLE
 for i,line in enumerate(lines):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.alignment={'left':PP_ALIGN.LEFT,'center':PP_ALIGN.CENTER,'right':PP_ALIGN.RIGHT}[align];p.space_before=p.space_after=Pt(0);p.line_spacing=Pt(lh);run=p.add_run();run.text=line;font(run,size,bold,color)
 start=y*K+(h*K-len(lines)*lh)/2
 C.setFillColor(HexColor('#'+color));C.setFont(fn,size)
 for i,line in enumerate(lines):
  tw=pdfmetrics.stringWidth(line,fn,size);xx=x*K if align=='left' else (x+w)*K-tw if align=='right' else x*K+(w*K-tw)/2
  C.drawString(xx,H*K-start-i*lh-size*.97,line)
 return tb
def line(x,y,xx,yy,color='CCCCCC',width=.7):
 a=S.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Cm(x),Cm(y),Cm(xx),Cm(yy));a.line.color.rgb=RGBColor.from_string(color);a.line.width=Pt(width)
 C.setStrokeColor(HexColor('#'+color));C.setLineWidth(width);C.line(x*K,(H-y)*K,xx*K,(H-yy)*K)
def table(headers,rows,widths,y=5.1,rh=.73,hh=.95,cell_states=None,heat=False):
 x=1.38;w=sum(widths);ht=hh+len(rows)*rh
 t=S.shapes.add_table(len(rows)+1,len(headers),Cm(x),Cm(y),Cm(w),Cm(ht)).table;t.first_row=False;t.horz_banding=False
 for j,cw in enumerate(widths):t.columns[j].width=Cm(cw)
 cy=y
 for i,row in enumerate([headers]+rows):
  th=hh if i==0 else rh;t.rows[i].height=Cm(th);cx=x
  for j,v in enumerate(row):
   st=None if i==0 or cell_states is None else cell_states[i-1][j];bg=GRAY if i==0 else PASS if st is True else FAIL if st is False else 'F4F4F4' if str(v)=='不支持' else WHITE
   col=INK if i==0 or st is None else GREEN if st else RED
   c=t.cell(i,j);c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string(bg);c.margin_left=c.margin_right=Cm(.12);c.margin_top=c.margin_bottom=0;c.vertical_anchor=MSO_ANCHOR.MIDDLE
   pr=c._tc.get_or_add_tcPr()
   for side in ['lnL','lnR','lnT','lnB']:
    e=OxmlElement('a:'+side);e.set('w','6350');fill=OxmlElement('a:solidFill');cl=OxmlElement('a:srgbClr');cl.set('val','D0D0D0');fill.append(cl);e.append(fill);pr.append(e)
   tf=c.text_frame;tf.clear();tf.word_wrap=False;parts=str(v).split('\n');lh=15
   for k,txt in enumerate(parts):
    p=tf.paragraphs[0] if k==0 else tf.add_paragraph();p.alignment=PP_ALIGN.LEFT if j==0 and i>0 else PP_ALIGN.CENTER;p.space_before=p.space_after=Pt(0);p.line_spacing=Pt(lh);rr=p.add_run();rr.text=txt;font(rr,12,i==0,col)
    if pdfmetrics.stringWidth(txt,'SCBold' if i==0 else 'SCRegular',12)>(widths[j]-.24)*K:issues.append({'slide':len(slides)+4,'cell':(i,j),'text':txt,'column_cm':widths[j]})
   if len(parts)*lh>th*K:issues.append({'slide':len(slides)+4,'cell_height':(i,j),'text':v})
   C.setFillColor(HexColor('#'+bg));C.setStrokeColor(HexColor('#D0D0D0'));C.setLineWidth(.5);C.rect(cx*K,(H-cy-th)*K,widths[j]*K,th*K,fill=1,stroke=1)
   C.setFont('SCBold' if i==0 else 'SCRegular',12);C.setFillColor(HexColor('#'+col));ty=cy*K+(th*K-len(parts)*lh)/2
   for k,txt in enumerate(parts):
    tw=pdfmetrics.stringWidth(txt,'SCBold' if i==0 else 'SCRegular',12);tx=(cx+.12)*K if j==0 and i>0 else cx*K+(widths[j]*K-tw)/2
    C.drawString(tx,H*K-ty-k*lh-11.6,txt)
   cx+=widths[j]
  cy+=th
 return t
S=None
header_shapes=[deepcopy(x._element) for x in prs.slides[0].shapes if x.has_text_frame]
def start(title,sub,notes,trace):
 global S
 if slides:C.showPage()
 S=prs.slides.add_slide(prs.slide_layouts[1])
 for sh in list(S.shapes):S.shapes._spTree.remove(sh._element)
 for e in header_shapes:S.shapes._spTree.insert_element_before(deepcopy(e),'p:extLst')
 title_shape=next(s for s in S.shapes if s.has_text_frame and '已取得' in s.text)
 title_shape.width=Cm(29.3)
 # Retain the template's 24pt two-line title and section circle; only substitute subtitle text.
 for p in title_shape.text_frame.paragraphs:
  for r in p.runs:font(r,24,True)
 ps=title_shape.text_frame.paragraphs
 for r in list(ps[1].runs)[1:]:ps[1]._p.remove(r._r)
 ps[1].runs[0].text='——'+title
 S.notes_slide.notes_text_frame.text=notes+'\n本页用途阈值为基于既有结果的假设场景，不是领域标准或独立验证的应用容差。数值均为现有观测。方法名称使用简称，对应当前复现或适配实现。完整参数、配置ID和来源见配套数据表。\n'+json.dumps(trace,ensure_ascii=False)
 slides.append({'slide':len(prs.slides),'title':title,'subtitle':sub,'notes':notes,'trace_rows':len(trace)})
 traces[f'{len(prs.slides):02d}_{title}']=trace
 # Preview uses the requested template's geometry with a substitute font.
 C.setFillColor(HexColor('#FFFFFF'));C.rect(0,0,W*K,H*K,fill=1,stroke=0)
 C.setStrokeColor(HexColor('#5B9BD5'));C.setLineWidth(2);C.ellipse(.86*K,(H-.95-1.9)*K,2.76*K,(H-.95)*K,fill=0,stroke=1)
 C.setFillColor(HexColor('#000000'));C.setFont('SCBold',22);C.drawCentredString(1.81*K,(H-2.1)*K,'02')
 # Preview header directly; PPT header remains cloned from reference.
 C.setFont('SCBold',24);C.drawString(3.10*K,(H-1.62)*K,'已取得的阶段性成果');C.drawString(3.10*K,(H-2.67)*K,'——'+title)
 text(sub,1.38,3.36,31.1,.62,12,color=MUTED)
 return S
def requirement(items,y=4.15):
 gap=.25;cw=(31.1-gap*(len(items)-1))/len(items)
 for i,t in enumerate(items):
  x=1.38+i*(cw+gap);rect(x,y,cw,1.3,PALE);text(t,x+.15,y+.08,cw-.3,1.14,12,align='center')
def finding(s,y=16.45,color=INK):
 rect(1.38,y,31.1,1.25,GRAY);text(s,1.65,y+.15,30.5,.95,18,bold=True,color=color)
def fmt(v,n=4):return f'{v:.{n}f}'
# 1. Twelve method profiles on an exactly matched Forest input; do not merge larger-input methods.
forest=query('Forest CoverType',group='C2-c51a5161b01e')
forest=[r for r in forest if r['方法']!='SCPW' or r['参数'].startswith('residual_fraction=0.00075')]
assert len(forest)==12 and all(clean(r) for r in forest)
ats=[('delete','删除'),('update','更新'),('replace','替换'),('zero','置零'),('multifaceted','混合')]
rows=[];st=[];ft=[]
for r in forest:
 vals=[];flags=[]
 for a,cn in ats:
  ss=[z for z in allr if z['配置ID']==r['配置ID'] and z['攻击代码']==a and z['强度百分比']=='50'];assert len(ss)<=1
  if not ss:
   cov=[z for z in coverage if z['配置ID']==r['配置ID'] and z['攻击代码']==a];assert len(cov)==1 and cov[0]['当前状态']=='不支持'
  vals.append(fmt(ber(ss[0])) if ss else '不支持');flags.append(passes(ss[0],10) if ss else None)
  ft.extend(ss)
 passed=passes(r,10);rows.append([name(r),*vals,'保留' if passed else '排除']);st.append([None,*flags,passed])
kept=[name(r) for r in forest if passes(r,10)];assert len(kept)==6
start('方法选择：12种方法的攻击对比','Forest｜相同512×10输入、64位消息；每种方法固定一组已测参数；表内为平均BER（%）。',
 '所有配置输入哈希、消息位数及比较组相同。SCPW固定0.00075；QIM固定1；未根据攻击结果改变参数。表内平均BER阈值是10%，不是完整恢复。SCPW不支持删除及混合接口。保留方法：'+','.join(kept),ft)
text('示例要求：50%更新后平均BER≤10%　　绿色：不超过10%；红色：超过10%；灰色：不支持。',1.38,4.12,31.1,.65,12)
table(['方法','50%删除','50%更新','50%替换','50%置零','50%混合','更新要求'],rows,[8,3.7,3.7,3.7,3.7,3.7,4.6],y=5.02,rh=.74,cell_states=st)
finding('50%更新：完整恢复时无候选；平均BER允许10%时保留6种方法。')
# 2. Cross-dataset matched comparisons, independent per dataset, no pooled ranking.
ds=['OISST','Wine Quality','HAR','ERA5','PTB-XL'];methods=['HGW','QIM','SDHSW','WATERMILL'];rows=[];st=[];trace=[]
for d in ds:
 rs=query(d,'zero');assert len(rs)==4 and len({r['比较组'] for r in rs})==1
 rr=[next(r for r in rs if r['方法']==m) for m in methods];trace+=rr
 rows.append([d,*[fmt(ber(r)) for r in rr], '、'.join(r['方法'] for r in rr if passes(r,0)) or '无']);st.append([None,*[passes(r,0) for r in rr],None])
start('方法选择：同一要求下的跨数据集比较','每个数据集内部固定输入与64位消息；QIM量化步长为1；其余方法沿用已测参数。','每列数据集独立比较，不能跨数据集合并为排名。对比组完整输入与辅助信息均匹配。阈值BER=0需有效记录齐全且最大BER=0。',trace)
requirement(['保护要求：50%置零后BER=0','绿色：本批完整恢复；红色：存在误码'])
table(['数据集','HGW','QIM','SDHSW','WATERMILL','保留方法'],rows,[6.2,4.3,4.3,4.3,4.3,7.7],y=6.05,rh=1.37,hh=1.16,cell_states=st)
finding('同一置零要求：ERA5保留QIM与SDHSW，其余四个数据集仅保留QIM。')
# 3. Downstream classification, with excluded results kept visible.
rows=[];st=[];trace=[]
for r in forest:
 a=passes(r,10);b=val(r,'输入总NRMSE')<=.01;c=val(r,'模型变化均值')<=.005
 f=val(r,'模型变化均值');fs='<0.000001' if 0<f<1e-6 else fmt(f,6)
 why='保留' if a and b and c else '排除：保护' if not a else '排除：数值、模型' if not b and not c else '排除：数值' if not b else '排除：模型'
 rows.append([name(r),fmt(ber(r)),fmt(val(r,'输入总NRMSE'),6),fs,why]);st.append([None,a,b,c,a and b and c]);trace.append(dict(r,示例保护满足=a,示例数值满足=b,示例模型满足=c,筛选结论=why))
assert sum(x[-1] for x in st)==5
start('用途比较：加入下游分类任务要求','Forest固定分类模型；完整验证集87,151行，其中512行替换为水印数据。','固定多类逻辑回归模型，macro-F1原值约0.538642。原始输入到水印数据总影响。完整验证评分可能稀释局部影响，不代表单独512行评分。负下降值表示本批分数微增，未作显著性主张。',trace)
requirement(['示例保护要求\n50%更新平均BER≤10%','示例数值要求\n总NRMSE≤0.01','示例模型要求\n宏F1下降≤0.005个百分点'])
table(['方法','更新BER（%）','总NRMSE','宏F1下降（百分点）','筛选结果'],rows,[8,4.8,5.0,6.4,6.9],y=5.7,rh=.72,hh=.85,cell_states=st)
finding('6种方法满足保护要求；Farfoura因数值与分类影响被排除，保留5种。',y=16.55)
# 4. Three utility dimensions on a scientific forecasting dataset.
era=sorted(query('ERA5','zero',qall=True),key=order);assert len(era)==7
rows=[];st=[];trace=[]
for r in era:
 v=[ber(r),val(r,'输入总NRMSE'),val(r,'模型变化均值'),sci(r,'science.temperature_increment.rmse')]
 flags=[passes(r,0),v[1]<=.001,v[2]<=.05,v[3]<=.005];bad=[n for n,b in zip(['保护','数值','预测','科学'],flags) if not b]
 why='保留' if not bad else '排除：'+'、'.join(bad)
 rows.append([name(r),fmt(v[0]),fmt(v[1],6),fmt(v[2],5),fmt(v[3],6),why]);st.append([None,*flags,not bad]);trace.append(dict(r,筛选结论=why))
assert [r[0] for r,b in zip(rows,st) if b[-1]]==['SDHSW']
start('用途比较：数值、预测与科学计算联合筛选','ERA5｜同一162×16×8×5输入、64位消息；用途指标比较原始数据与攻击前水印数据。','科学计算指标为相邻时刻温度增量变化的RMSE，不是预测模型RMSE。模型指标为下一6小时温度预测RMSE相对增长百分数。阈值为基于已测结果的假设演示，不声称温度误差0.005K具有通用应用意义。',trace)
requirement(['示例保护要求\n50%置零BER=0','示例数值要求\n总NRMSE≤0.001','示例模型要求\n预测RMSE增长≤0.05%','示例科学要求\n温度增量变化RMSE≤0.005K'])
table(['方法（QIM强度）','置零BER\n（%）','总NRMSE','预测RMSE增长\n（%）','温度增量变化RMSE\n（K）','筛选结果'],rows,[5.8,3.6,4.0,5.2,5.4,7.1],y=5.95,rh=1.08,hh=1.16,cell_states=st)
finding('本例仅保留SDHSW；QIM低参数满足保护，但未满足科学计算要求。')
# 5. Empty feasible set is retained as an explicit finding.
oce=sorted(query('OISST'),key=order);rows=[];st=[];trace=[]
for r in oce:
 v=[ber(r),val(r,'输入总NRMSE'),100*sci(r,'task.marked_metrics.mhw_membership_changed_fraction'),sci(r,'task.marked_metrics.dhw_change_rmse_C_weeks')]
 flags=[passes(r,0),v[1]<=.002,v[2]<=.1,v[3]<=.05];bad=[n for n,b in zip(['保护','数值','MHW','DHW'],flags) if not b];why='保留' if not bad else '排除：'+'、'.join(bad)
 rows.append([name(r),fmt(v[0]),fmt(v[1],6),fmt(v[2]),fmt(v[3],6),why]);st.append([None,*flags,not bad]);trace.append(dict(r,筛选结论=why))
assert not any(v[-1] for v in st)
start('用途比较：保护与科学要求可能无法同时满足','OISST｜同一932×464×1输入、64位消息；科学主任务为海洋热浪识别和累积热应力计算。','MHW改变比例=海洋热浪成员识别改变的比例，百分数展示。DHW误差为累积热应力变化RMSE，单位℃·周。QIM固定strength=1。OISST采用科学主任务，没有独立模型评价，不能填为模型指标不变。所有门槛为示例。',trace)
requirement(['示例保护要求\n50%更新BER=0','示例数值要求\n总NRMSE≤0.002','示例科学要求\nMHW改变比例≤0.1%','示例科学要求\nDHW变化RMSE≤0.05℃·周'])
table(['方法','更新BER\n（%）','总NRMSE','MHW改变比例\n（%）','DHW变化RMSE\n（℃·周）','筛选结果'],rows,[5.8,3.6,4,5.2,5.4,7.1],y=6.1,rh=1.6,hh=1.16,cell_states=st)
finding('本例无候选：QIM未满足MHW要求，其余三种方法未满足保护要求。')
# 6. Explicit classification + expression-analysis utility, including all rejected parameter points.
rna=sorted(query('RNA-Seq',qall=True),key=order);rows=[];st=[];trace=[]
for r in rna:
 v=[ber(r),val(r,'输入总NRMSE'),val(r,'模型变化均值'),100*sci(r,'science.top20_overlap.mean')]
 flags=[passes(r,0),v[1]<=.001,v[2]<=.1,v[3]>=99.9];bad=[n for n,b in zip(['保护','数值','分类','Top20'],flags) if not b];why='保留' if not bad else '排除：'+'、'.join(bad)
 rows.append([name(r),fmt(v[0]),fmt(v[1],6),fmt(v[2],4),fmt(v[3]),why]);st.append([None,*flags,not bad]);trace.append(dict(r,筛选结论=why))
assert [r[0] for r,b in zip(rows,st) if b[-1]]==['QIM（1）']
start('用途比较：分类结果与基因表达分析分别检查','RNA-Seq｜同一64×512输入、64位消息；完整验证集120行，其中64行替换为水印数据。','表达分析属于科学计算用途，不是与科学计算并列的额外评价维度。固定分类模型宏F1原值约0.992924。Top20为样本表达特征前20项集合的平均重合率。当前阈值为事后演示，微小差异不表示显著应用效应。',trace)
requirement(['示例保护要求\n50%更新BER=0','示例数值要求\n总NRMSE≤0.001','示例模型要求\n宏F1下降≤0.1个百分点','示例科学要求\nTop20平均重合率≥99.9%'])
table(['方法（QIM强度）','更新BER\n（%）','总NRMSE','宏F1下降\n（百分点）','Top20平均重合率\n（%）','筛选结果'],rows,[5.8,3.6,4.0,5.2,5.4,7.1],y=6.05,rh=1.36,hh=1.16,cell_states=st)
finding('分类指标均不变；加入表达分析要求后，本例仅保留QIM强度1。')
# Native, editable line charts. Points and axes retain actual numeric coordinates.
def chart(x,y,w,h,title,xs,series,ymax,yticks,ylab,xlab,xtlabels=None):
 text(title,x,y,w,.8,16,bold=True,align='center');px=x+1.15;py=y+1.5;pw=w-1.45;ph=h-3
 for t in yticks:
  yy=py+ph*(1-t/ymax);line(px,yy,px+pw,yy,'E0E0E0');text(f'{t:g}',x-.15,yy-.25,1.15,.5,12,align='right')
 line(px,py,px,py+ph,'777777');line(px,py+ph,px+pw,py+ph,'777777')
 for xx,label in zip(xs,xtlabels or [str(v) for v in xs]):
  u=px+(xx-min(xs))/(max(xs)-min(xs))*pw;text(label,u-.48,py+ph+.15,.96,.6,12,align='center')
 text(xlab,x+.5,py+ph+1.0,w-1,.7,14,align='center');text(ylab,x+.6,y+.83,w-1.2,.6,12,align='center')
 for si,(lab,values,col) in enumerate(series):
  pts=[(px+(xx-min(xs))/(max(xs)-min(xs))*pw,py+ph*(1-v/ymax)) for xx,v in zip(xs,values)]
  for (u,v),(uu,vv) in zip(pts,pts[1:]):line(u,v,uu,vv,col,1.7)
  for u,v in pts:rect(u-.075,v-.075,.15,.15,col,ellipse=True)
  if len(series)>1:
   ly=py+1.2+si*.8;line(px+pw*.46,ly,px+pw*.55,ly,col,1.7);text(lab,px+pw*.59,ly-.3,pw*.38,.6,12)
  if len(series)==1:
   for ix in [0,len(xs)-1]:
    u,v=pts[ix];lab=f'{values[ix]:.4f}';text(lab,max(x,min(u-.6,x+w-1.5)),max(py-.05,v-.7),1.5,.55,12,color=col,align='center')
q=[r for r in qim if r['数据集']=='ERA5' and r['攻击代码']=='update' and r['强度百分比']=='90'];q.sort(key=lambda r:float(r['strength']));xs=[float(r['strength']) for r in q]
start('参数选择：中间参数降低用途代价','QIM，ERA5｜90%更新；同一输入、64位消息；比较四个已测量化步长。','量化步长为编码数值单位，不直接等于温度改变K。5和10均观测最大BER=0且无解码异常。参数5不是连续空间最优值；结论不能推广到删除与混合攻击。',q)
yvals=[[float(r['BER均值百分比']) for r in q],[float(r['总NRMSE']) for r in q],[next(z['mean'] for z in json.loads(r['科学指标']) if z['path']=='science.temperature_increment.rmse') for r in q]]
for i,(ys,ti,ma,yt,un) in enumerate(zip(yvals,['保护效果','数值影响','科学计算影响'],[.35,.0065,.065],[[0,.1,.2,.3],[0,.002,.004,.006],[0,.02,.04,.06]],['90%更新平均BER（%）','总NRMSE','温度增量变化RMSE（K）'])):
 chart(1.38+i*10.48,4.6,10.1,10.6,ti,xs,[('',ys,'376FA4')],ma,yt,un,'量化步长（编码单位）',['1','2','5','10'])
finding('强度5与10均满足本批恢复要求；强度5的总NRMSE低49.42%。')
# Shehab physical parameter, no code identifier on the slide.
sp=R/'results/rp1_shehab_parameter_extension_v2/protocol.json';sources[str(sp.relative_to(R))]=hashlib.sha256(sp.read_bytes()).hexdigest();spec=json.loads(sp.read_text());sd=float(spec['training_sd'])
xs=[float(r['预算系数'])*sd for r in she]
start('参数选择：增加修改幅度并非对所有攻击有利','Shehab，Forest｜同一8192×10输入、64位消息；仅修改到道路的水平距离。','横轴是整数舍入前单值允许修改上限，原budget_training_sd_fraction乘以训练标准差1560.8252448米。受字段上下界约束，整数导出最多另增0.5米。不是实际修改量。保留低预算无攻击失败的历史记录。',she)
chart(1.38,4.6,10.1,10.6,'保护效果',xs,[('50%删除',[float(r['delete_BER百分比']) for r in she],'376FA4'),('50%置零',[float(r['zero_BER百分比']) for r in she],RED)],100,[0,25,50,75,100],'攻击后平均BER（%）','允许修改幅度（米）',[f'{x:.0f}' for x in xs])
chart(11.86,4.6,10.1,10.6,'数值影响',xs,[('',[float(r['总NRMSE']) for r in she],'376FA4')],.15,[0,.05,.1,.15],'总NRMSE','允许修改幅度（米）',[f'{x:.0f}' for x in xs])
chart(22.34,4.6,10.1,10.6,'下游分类影响',xs,[('',[float(r['宏F1下降百分点']) for r in she],'376FA4')],.65,[0,.2,.4,.6],'宏F1下降（百分点）','允许修改幅度（米）',[f'{x:.0f}' for x in xs])
finding('删除BER：10.26%→3.18%；置零BER：72.24%→86.98%；用途代价增加。')
C.save();assert len(prs.slides)==12
# Save editable deck and full, unrounded trace tables.
prs.core_properties.title='已取得的阶段性成果：方法选择、用途比较与参数选择'
prs.save(DEST)
for title,rs in traces.items():
 keys=list(dict.fromkeys(k for r in rs for k in r))
 with (O/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rs)
(O/'slides.json').write_text(json.dumps(slides,ensure_ascii=False,indent=2))
(O/'source_manifest.json').write_text(json.dumps({'sources_sha256':sources,'reference_ppt':str(REFERENCE),'base_ppt':str(SOURCE),'output':str(DEST),'new_experiments':False,'added_slides':8,'comparable_forest_methods':12,'unique_methods_in_added_slides':14,'thresholds':'illustrative, not external standards','style':'template 24pt titles, Microsoft YaHei, editable tables and chart shapes','preview':'Noto Sans SC substitute, not native PowerPoint rendering','issues':issues},ensure_ascii=False,indent=2))
pdf=pymupdf.open(O/'新增结果页_版式预览（替代字体）.pdf')
for i,p in enumerate(pdf):p.get_pixmap(matrix=pymupdf.Matrix(1.4,1.4)).save(O/f'preview_{i+5:02d}.png')
print('PPT',DEST,'slides',len(prs.slides),'new',len(slides),'layout issues',len(issues));print(json.dumps(issues,ensure_ascii=False,indent=2))
