"""Verify saved carriers and predictions; no embedding, extraction or task execution."""
from pathlib import Path
import json,csv,hashlib,math,html
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font
import run_task_supplement_v1 as runner
R=runner.R;O=runner.O;C=runner.config();S=runner.load(O/'run_summary.json');assert S['status']=='completed' and len(S['conditions'])==18
checks=[]
for c in C['conditions']:
 p=R/c['output'];r=runner.load(p/'result.json');x,sd,mask=runner.inp(c['task'],c['region']);y=np.load(p/'watermarked.npy');v=np.load(p/'conversion.npy');delta=(y-x)/sd[:,None]
 nrmse=float(np.sqrt(np.mean(delta**2)));assert math.isclose(nrmse,r['input_checks']['nrmse'],rel_tol=1e-11,abs_tol=1e-14);assert np.array_equal(x[~mask],y[~mask]);assert np.max(abs(delta))<=.01+1e-10
 if c['method']=='Dataset-DWT':
  assert np.array_equal(v,x);tail=(x.shape[1]//8)*8;assert np.array_equal(x[:,tail:],y[:,tail:])
 if c['method']=='WATERMILL':assert np.allclose(y.sum(1),v.sum(1),rtol=0,atol=1e-7)
 rec=r['recovery'];assert len(rec['extracted_bits'])==64;expected=np.unpackbits(np.frombuffer(bytes.fromhex(C['message_hex']),np.uint8));assert int(np.count_nonzero(np.asarray(rec['extracted_bits'])!=expected))==rec['errors'];assert rec['ber']==rec['errors']/64
 checks.append({'condition':c['condition'],'saved_carrier_verified':True,'nrmse':nrmse,'modified_cells':int(np.count_nonzero(x!=y)),'actual_modified_fraction':float(np.mean(x!=y))})
# Preserve the previous registry rows exactly; only new concrete task implementations were added.
before=runner.load(O/'before/benchmark_registry_v1.json');after=runner.load(runner.REG);byid={x['id']:x for x in after['methods']}
assert all(byid[x['id']]==x for x in before['methods'])
runner.validate()
allrows=[]
for task,root in runner.OLD.items():
 for r in runner.load(root/'run_summary.json')['conditions']:
  if r['alpha']!=.01:continue
  u=r['utility'];allrows.append({'任务':task,'区域':r.get('region') or '不适用','算法':r['label'],'来源批次':'已有','强度α':.01,'BER':r['recovery']['ber'],'实际NRMSE':r['input_checks']['nrmse'],'用途结果（%）':u.get('change_percent',u.get('rmse_relative_increase_percent')) if u else '未纳入','指标':'热浪成员格点日改变率' if task=='mhw' else 'RMSE相对增加','来源':str((root/'run_summary.json').relative_to(R))})
for r in S['conditions']:
 u=r['utility'];allrows.append({'任务':r['task'],'区域':r['region'] or '不适用','算法':r['label'],'来源批次':'新增','强度α':.01,'BER':r['recovery']['ber'],'实际NRMSE':r['input_checks']['nrmse'],'用途结果（%）':u.get('change_percent',u.get('rmse_relative_increase_percent')) if u else '未纳入','指标':'热浪成员格点日改变率' if r['task']=='mhw' else 'RMSE相对增加','来源':str((O/'run_summary.json').relative_to(R))})
assert len(allrows)==66
allrows.sort(key=lambda r:(r['任务'],r['区域'],r['来源批次'],r['算法']))
with (O/'11种方法_同预算并列对照.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,list(allrows[0]));w.writeheader();w.writerows(allrows)
wb=Workbook();ws=wb.active;ws.title='同预算66条件';ws.append(list(allrows[0]))
for r in allrows:ws.append(list(r.values()))
ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
for col in ws.columns:
 ws.column_dimensions[col[0].column_letter].width=26
 for cell in col:cell.alignment=Alignment(wrap_text=True,vertical='top');cell.font=Font(name='微软雅黑',size=11,bold=cell.row==1)
wb.save(O/'11种方法_同预算并列对照.xlsx')
def table(rr):
 keys=list(rr[0]);return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r[k]:.6f}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in rr)+'</table>'
new=[{k:r[k] for k in ['任务','区域','算法','BER','实际NRMSE','用途结果（%）']} for r in allrows if r['来源批次']=='新增']
report='''<meta charset="utf-8"><title>预测与热浪算法补充结果</title><style>body{font:16px/1.7 sans-serif;max-width:1250px;margin:30px auto;color:#263442}h1,h2{color:#111}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d6dde4;padding:8px;text-align:left}th{background:#edf2f6}section,details{margin:20px 0;padding:18px;border:1px solid #d6dde4;border-radius:6px}.scroll{overflow:auto}</style><h1>预测与热浪算法补充结果</h1><p>9个任务—算法组合全部执行；热浪保留原4区域，共18个单次条件。WATERMILL、NSHGW、Dataset-DWT均使用α=0.01；新增模型训练0次。预测与热浪的修改型方法由原8种扩展到11种。</p>'''
report+='<section><h2>新增结果</h2><p>预测列为RMSE相对增加；热浪列为成员格点日改变率，分母和含义不同，不能相互排名。BER=0及约束通过后才计算用途分数。</p>'+table(new)+'</section>'
report+='<section><h2>如何理解</h2><p>同一α仅表示相同预算上限。各方法实际NRMSE、修改覆盖和辅助信息不同，不据用途变化小直接作总体排名。负值表示本次固定推理的误差降低，不是稳定收益。转换对照详见逐条件JSON。</p><p>WATERMILL按实体配对，保留转换后整数和；NSHGW采用固定原候选位置分组；Dataset-DWT是连续8点、一级Haar的固定窗口数值适配，不包含Barker同步。三者均不标为作者原文完整复现。</p></section>'
report+='<details><summary>原8种与新增3种：同预算66项完整对照</summary><div class="scroll">'+table(allrows)+'</div></details><p><a href="11种方法_同预算并列对照.xlsx">Excel对照</a> · <a href="run_summary.json">新增逐条件与转换结果</a> · <a href="delivery_verification.json">独立核验</a> · <a href="执行说明.md">执行说明</a></p>'
(O/'预测与热浪算法补充结果.html').write_text(report)
runner.dump(O/'delivery_verification.json',{'status':'PASS','conditions_checked':18,'comparison_conditions':66,'new_training':0,'rerun_extraction':False,'saved_carrier_checks':checks,'old_registry_rows_unchanged':len(before['methods']),'frozen_sources_unchanged':True})
p=R/'configs/rp1/task_supplement_current.json';current=runner.load(p);current.update(status='completed',report=str((O/'预测与热浪算法补充结果.html').relative_to(R)),verification=str((O/'delivery_verification.json').relative_to(R)),protection_completed=18,utility_completed=S['utility_completed']);runner.dump(p,current)
# Add a supplemental reading link; do not recast historical results or regenerate old tables.
p=R/'configs/rp1/research_tables_current.json';old=p.read_bytes();(O/'before/research_tables_current.json').write_bytes(old);d=json.loads(old);d['algorithm_supplement']=str((O/'预测与热浪算法补充结果.html').relative_to(R));d['algorithm_supplement_current']='configs/rp1/task_supplement_current.json';runner.dump(p,d)
runner.dump(O/'delivery_manifest.json',{'files':{str(p.relative_to(R)):runner.sha(p) for p in O.rglob('*') if p.is_file() and p.suffix not in ['.log','.tmp'] and p.name!='delivery_manifest.json'},'verifier_sha256':runner.sha(Path(__file__))})
print('DELIVERY PASS',len(new),'new,',len(allrows),'comparison')
