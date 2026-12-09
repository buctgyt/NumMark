from pathlib import Path
import json
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_tourism_ets_utility_20261119_v1'
rows=json.loads((O/'用途结果.json').read_text())
# Workbook accompanies the plot; source rows retain all numeric precision.
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
import csv
wb=Workbook();ws=wb.active;ws.title='用途对照';ws.append(list(rows[0]))
for row in rows:ws.append(list(row.values()))
ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
for cell in ws[1]:cell.font=Font(bold=True);cell.fill=PatternFill('solid',fgColor='EAF1F8')
for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(55,max(16,len(str(col[0].value))*2))
ws=wb.create_sheet('逐序列结果')
with (O/'逐序列结果.csv').open(encoding='utf-8-sig',newline='') as f:
 reader=csv.reader(f);ws.append(next(reader))
 for row in reader:ws.append(row[:4]+[float(x) for x in row[4:]])
ws.freeze_panes='E2';ws.auto_filter.ref=ws.dimensions
wb.save(O/'Tourism_ETS两种用途结果.xlsx')
