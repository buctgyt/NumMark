from pathlib import Path
import json
from pptx import Presentation
from pptx.util import Cm
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pymupdf
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_shehab_five_attacks_ppt'
src=R/'ppt/已取得的阶段性成果/已取得的阶段性成果_汇报精简版_五类攻击对比.pptx'
dst=src.with_name('已取得的阶段性成果_汇报精简版_参数轴修订.pptx')
p=Presentation(src);original=[s._element.xml for s in p.slides];s=p.slides[-1]
changes=[];ticks={'390':'0.25','488':'0.3125','585':'0.375','683':'0.4375','780':'0.5'}
for sh in s.shapes:
 if not sh.has_text_frame:continue
 t=sh.text
 if t in ticks and 13.7<sh.top/360000<14.5:
  new=ticks[t];center=sh.left+sh.width/2;sh.width=Cm(1.65);sh.left=int(center-sh.width/2)
 elif t=='允许修改幅度（米）':new='扰动预算系数 β'
 elif t.startswith('Shehab，Forest｜'):new='Shehab，Forest｜同一8192×10输入、64位消息；β表示允许扰动上限占字段训练标准差的比例。'
 else:continue
 sh.text_frame.paragraphs[0].runs[0].text=new
 changes.append((new,sh.left/360000,sh.top/360000,sh.width/360000,sh.height/360000,sh.text_frame.paragraphs[0].runs[0].font.size.pt))
assert len(changes)==19
s.notes_slide.notes_text_frame.text+='\n横轴修订：使用原始无量纲参数β=budget_training_sd_fraction，取值0.25、0.3125、0.375、0.4375、0.5。优化提议满足|x_proposal−x_original|≤β×σ_train，并与字段边界相交。导出整数舍入可能额外增加至多0.5原单位。此前以米展示的是βσ_train，不是β本身。横轴线性换算，所有结果与曲线几何位置不变。'
p.save(dst);q=Presentation(dst);assert len(q.slides)==10;assert all(q.slides[i]._element.xml==original[i] for i in range(9))
K=72/2.54;W=p.slide_width/360000;H=p.slide_height/360000
pdfmetrics.registerFont(TTFont('SC',str(R/'artifacts/ppt_background/assets/NotoSansSC-Regular.ttf')))
c=canvas.Canvas(str(O/'axis_overlay.pdf'),pagesize=(W*K,H*K))
for t,x,y,w,h,size in changes:
 c.setFillColorRGB(1,1,1);c.rect(x*K,(H-y-h)*K,w*K,h*K,fill=1,stroke=0)
 assert pdfmetrics.stringWidth(t,'SC',size)<w*K,(t,w)
 c.setFillColorRGB(0,0,0);c.setFont('SC',size)
 tx=x*K if t.startswith('Shehab') else x*K+(w*K-pdfmetrics.stringWidth(t,'SC',size))/2
 c.drawString(tx,(H-y-h/2)*K-size*.35,t)
c.save();base=pymupdf.open(O/'最后一页_五类攻击预览.pdf');over=pymupdf.open(O/'axis_overlay.pdf');base[0].show_pdf_page(base[0].rect,over,0);base.save(O/'最后一页_参数轴修订预览.pdf');base[0].get_pixmap(matrix=pymupdf.Matrix(1.4,1.4)).save(O/'最后一页_参数轴修订预览.png')
(O/'axis_verification.json').write_text(json.dumps({'output':str(dst),'first_nine_slides_unchanged':True,'changed_labels':len(changes),'parameter':'budget_training_sd_fraction','unit':'dimensionless','values':[.25,.3125,.375,.4375,.5],'experimental_values_unchanged':True},ensure_ascii=False,indent=2))
print(dst)
