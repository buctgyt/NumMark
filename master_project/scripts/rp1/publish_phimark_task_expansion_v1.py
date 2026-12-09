"""Read-only aggregation of completed zero registrations; preserves previous tables."""
from pathlib import Path
import json,html,copy,shutil
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_phimark_task_expansion_20261117_v1'
OLD=R/'reports/rp1_three_tables_20261117_v20';NEW=R/'reports/rp1_three_tables_20261117_v21'
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def tr(row):return '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>'
def main():
 summary=read(O/'run_summary.json');assert read(O/'verification.json')['status']=='PASS'
 assert summary['total']==9 and summary['completed']==9
 old=read(OLD/'三表内容与汇总.json');x=copy.deepcopy(old);s=x['sheets'];x['version']='v21'
 new=[]
 for r in summary['conditions']:
  new.append({'算法':'PhiMark','数据集':r['dataset'],'用途':{'S1':'模型输入用途','S2':'训练用途','S3':'领域计算用途'}[r['stage']],'无攻击BER':r['recovery']['ber'],'修改单元':r['modified_cells'],'候选单元':r['candidate_cells'],'登记码字节':r['auxiliary']['net_code_bytes'],'证书文件字节':r['auxiliary']['certificate_bytes'],'空分区':r['empty_partitions'],'用途证据':'原输入逐位不变；复用原始结果','来源':str((O/'conditions'/r['condition']/'result.json').relative_to(R))})
 s['零水印新增9项']=new
 for row in s['零水印原证据']:
  if row['算法']=='PhiMark':row['注册条件']=13;row['用途结果']='六套数据共13条件；数值不变，复用原始分类、预测、重建与热浪结果。'
 for row in s['研究结果']:
  if row['评价部分']=='零水印用途':row['已有结果']='3种方法、6套数据，共21个注册条件。PhiMark覆盖六套，另两种覆盖两套分类数据。';row['结论']='无攻击BER均为0且数据不变；复用原始用途证据，不增加训练或修改型评分。'
 for row in s['任务覆盖总览']:
  n={'时间序列预测':4,'海温场重建':1,'海洋热浪识别':4}.get(row['任务'])
  if n:row['算法覆盖']+='；另PhiMark零水印';row['完成结果']+=f' 另{n}个零水印注册条件。'
 for row in s['任务安排']:
  if row['数据集'] not in ['Dry Bean','HTRU2']:row['状态']+=' PhiMark零水印注册通过；复用原始用途结果。'
 NEW.mkdir(exist_ok=True);dump(NEW/'三表内容与汇总.json',x)
 wb=Workbook();wb.remove(wb.active)
 for name,rows in s.items():
  ws=wb.create_sheet(name[:31]);cols=list(rows[0]);ws.append(cols)
  for row in rows:ws.append([row.get(k) for k in cols])
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for cell in ws[1]:cell.font=Font(bold=True);cell.fill=PatternFill('solid',fgColor='E7EEF7')
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
 wb.save(NEW/'三张表_统一工作簿.xlsx')
 appendix='<h2>零水印新增覆盖</h2><p>PhiMark新增9个注册条件，BER全部为0，数据逐位不变。零水印仍为3种，PhiMark已覆盖全部六套任务数据；新增训练和预测均为0。</p><p><a href="../rp1_phimark_task_expansion_20261117_v1/零水印四数据集扩展结果.html">查看逐条件结果与辅助信息</a></p>'
 for f in OLD.glob('*.html'):
  text=f.read_text()
  for key in ['研究结果','任务覆盖总览','任务安排','零水印原证据']:
   for before,after in zip(old['sheets'][key],s[key]):
    if before!=after:text=text.replace(tr(before),tr(after))
  text=text.replace('rp1_three_tables_20261117_v20','rp1_three_tables_20261117_v21').replace('</body>',appendix+'</body>')
  (NEW/f.name).write_text(text)
 cfg=read(R/'configs/rp1/research_three_tables_v20.json');cfg.update(version='v21',output=str(NEW.relative_to(R)),zero_expansion=str((O/'run_summary.json').relative_to(R)));dump(R/'configs/rp1/research_three_tables_v21.json',cfg)
 ptr=R/'configs/rp1/research_tables_current.json';shutil.copy2(ptr,O/'before/research_tables_current.json')
 v=json.loads(json.dumps(read(ptr),ensure_ascii=False).replace('rp1_three_tables_20261117_v20','rp1_three_tables_20261117_v21'));v.update(version='v21',content='configs/rp1/research_three_tables_v21.json',builder=str(Path(__file__).relative_to(R)),zero_registration_conditions=21,zero_watermark_families=3,zero_covered_datasets=6,zero_task_expansion='configs/rp1/zero_task_expansion_current.json');dump(ptr,v)
 assert s['588项分类判定']==old['sheets']['588项分类判定']
 for key in ['预测全部144条件','重建全部36条件','热浪完整用途判定','HTRU2删除十档BER']:assert s[key]==old['sheets'][key]
 dump(NEW/'verification.json',{'status':'PASS','new_zero_registrations':9,'total_zero_registrations':21,'unchanged_modified_algorithm_results':True,'new_fits':0,'new_predictions':0});print('Published v21')
if __name__=='__main__':main()
