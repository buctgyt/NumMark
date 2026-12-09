"""Localize presentation labels only; retain machine records and frozen experiments."""
from pathlib import Path
import hashlib,json
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_k4_mhw_20261115_v1'
LABELS={'no_attack_BER_nonzero':'无攻击仍有误码','carrier_constraints_not_passed':'载体约束未通过','missing_or_inconsistent_no_attack_BER':'BER记录缺失或不一致'}
def replace(s):
 for old,new in LABELS.items():s=s.replace(old,new)
 return s
def main():
 assert json.loads((OUT/'pipeline_completed.json').read_text())['status']=='completed'
 changed=[]
 for name in ['海洋热浪识别_原始结果与水印用途.html','display_summary.json']:
  p=OUT/name;old=p.read_text();new=replace(old)
  if old!=new:p.write_text(new);changed.append(name)
 p=OUT/'海洋热浪识别_原始结果与水印用途.xlsx';wb=load_workbook(p);count=0
 for ws in wb:
  for row in ws:
   for c in row:
    if isinstance(c.value,str) and replace(c.value)!=c.value:c.value=replace(c.value);count+=1
 if count:wb.save(p);changed.append(p.name)
 (OUT/'presentation_localization.json').write_text(json.dumps({'changes':LABELS,'changed_files':changed,'changed_workbook_cells':count,'scientific_values_changed':False,'raw_records_changed':False},ensure_ascii=False,indent=2)+'\n')
 print('Presentation labels localized',count)
if __name__=='__main__':main()
