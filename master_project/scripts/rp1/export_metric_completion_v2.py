from pathlib import Path
import csv,re,math
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_metric_completion_20261123_v2'
sheets=[('完成情况','指标完成情况.csv'),('用途保护联合表','补齐指标后的用途保护联合表.csv'),('输入指标','输入指标_全部正式配置.csv'),('分类NFR','分类NFR_全部正式评分.csv'),('多攻击平均BER','多攻击平均误码率.csv'),('分类型BER','各类攻击平均误码率.csv'),('最小保留比例','最小可恢复数据保留比例.csv'),('无失真水印','无失真水印_已有数值不变结果.csv'),('接口缺口','接口缺口汇总.csv'),('容量实验安排','容量实验候选配置清单.csv'),('接口工作安排','接口补齐工作清单.csv')]
w=Workbook();w.remove(w.active)
for name,file in sheets:
 ws=w.create_sheet(name);rr=list(csv.reader((O/file).open(encoding='utf-8-sig')))
 for i,row in enumerate(rr):
  out=[]
  for value in row:
   if i>0 and re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?',value):out.append(float(value) if '.' in value or 'e' in value.lower() else int(value))
   else:out.append(value if value else None)
  ws.append(out)
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions;ws.row_dimensions[1].height=36
 for cell in ws[1]:cell.font=Font(name='微软雅黑',bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='244860');cell.alignment=Alignment(wrap_text=True,vertical='center')
 for col in range(1,ws.max_column+1):
  header=str(ws.cell(1,col).value);ws.column_dimensions[get_column_letter(col)].width=38 if any(s in header for s in ['来源','source','carrier','说明','状态','定义','下一步','验收','原因','范围','实现']) else 23
 for row in ws.iter_rows(min_row=2):
  for cell in row:
   cell.font=Font(name='微软雅黑',size=10);cell.alignment=Alignment(vertical='top',wrap_text=True)
   if isinstance(cell.value,float):cell.number_format='0.00000000'
  ws.row_dimensions[row[0].row].height=32 if len(row)>12 else 48
p=O/'已有结果补算与后续安排.xlsx';w.save(p)
r=load_workbook(p,read_only=True,data_only=True)
for (name,file) in sheets:
 expected=list(csv.reader((O/file).open(encoding='utf-8-sig')));assert r[name].max_row==len(expected);assert r[name].max_column==len(expected[0])
print(p)
