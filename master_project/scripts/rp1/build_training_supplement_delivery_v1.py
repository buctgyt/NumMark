"""Read-only verification and delivery from saved S2 outputs; never fit or extract."""
from pathlib import Path
import json,csv,html
import numpy as np
from tourism_s2_runtime_v1 import load,dump,sha,verify_hashes,completed_job
from tourism_s2_watermark_adapter_v1 import checks,credentials
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_training_supplement_20261116_v1'
def main():
 summary=load(O/'run_summary.json');assert summary['status']=='completed'
 rows=[];verified=0;all_jobs=set()
 for task in ('electricity','tourism'):
  c=load(R/('configs/rp1/'+task+'_training_supp_v1.json'));out=R/c['output'];verify_hashes(load(out/'run_manifest.json')['files'])
  x=np.load(R/c['train_file']);a=np.load(out/'public_metadata.npz');truth=np.load(R/c['targets_file']);reference=np.load(R/c['clean_prediction']);refmean=float(np.sqrt(np.mean((reference-truth)**2,axis=1)).mean())
  assert len(summary['datasets'][task]['conditions'])==3
  for spec in c['methods']:
   p=out/'conditions'/spec['id']/'a0.01';rec=load(p/'protection.json');verify_hashes(rec['protected_files'])
   actual=checks(x,np.load(p/'train.npy'),a['sd'],a['mask'],.01,a['lengths']);assert actual==rec['input_checks']
   assert score_information_bits(rec['recovery']['extracted_bits'],credentials()[1])==rec['recovery']
   eligible=utility_gate(rec)['eligible'];assert (p/'utility.json').exists()==eligible
   u=load(p/'utility.json') if eligible else None
   if u:
    verify_hashes(u['files']);pred=np.load(R/u['watermark']['path']);conv=np.load(R/u['conversion']['path'])
    mean=float(np.sqrt(np.mean((pred-truth)**2,axis=1)).mean());cm=float(np.sqrt(np.mean((conv-truth)**2,axis=1)).mean())
    assert np.isclose(mean,u['mean_series_rmse'],rtol=1e-13)
    assert np.isclose(cm,u['conversion_mean_rmse'],rtol=1e-13)
    assert np.isclose(100*(mean/refmean-1),u['rmse_relative_increase_percent'],rtol=1e-12,atol=1e-12)
    for role in ('watermark','conversion'):
     if 'job' in u[role]:completed_job(R/u[role]['job']);all_jobs.add(u[role]['job'])
   rows.append({'数据集':task,'算法':spec['label'],'α':.01,'BER':rec['recovery']['ber'],'NRMSE':actual['nrmse'],'用途状态':'完成' if eligible else '门槛未通过','原始RMSE':refmean,'转换RMSE':u['conversion_mean_rmse'] if u else None,'水印RMSE':u['mean_series_rmse'] if u else None,'RMSE相对增加（%）':u['rmse_relative_increase_percent'] if u else None,'来源':str(p.relative_to(R))});verified+=1
 assert verified==6
 fits=list(O.glob('*/jobs/*/fit_completed.json'));assert len(fits)==summary['new_fits']
 with (O/'六个训练用途条件.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 from openpyxl import Workbook
 wb=Workbook();ws=wb.active;ws.title='本轮6条件';ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows]
 # Build same-budget, per-stage ledger; historical unsuccessful conditions stay visible.
 ledger=[]
 for task,old in [('electricity','k2'),('tourism','tourism')]:
  old_paths={'S1':('reports/rp1_k2_watermark_s1_20261115_v2_gpu/run_summary.json' if old=='k2' else 'reports/rp1_tourism_watermark_20261116_v1/run_summary.json'),'S2':'reports/rp1_'+old+'_training_20261116_v1/run_summary.json'}
  for stage,path in old_paths.items():
   data=load(R/path)
   for rec in data['conditions']:
    if rec['alpha']!=.01:continue
    u=rec.get('utility');ledger.append([task,stage,rec['label'],rec['recovery']['ber'],'完成' if u else '门槛未通过',u.get('rmse_relative_increase_percent') if u else None,path])
  for rec in load(R/'reports/rp1_task_supplement_20261116_v1/run_summary.json')['conditions']:
   if rec.get('task')!=task:continue
   u=rec.get('utility');ledger.append([task,'S1',rec['label'],rec['recovery']['ber'],'完成' if u else '门槛未通过',u.get('rmse_relative_increase_percent') if u else None,'reports/rp1_task_supplement_20261116_v1/run_summary.json'])
  for r in rows:
   if r['数据集']==task:ledger.append([task,'S2',r['算法'],r['BER'],r['用途状态'],r['RMSE相对增加（%）'],r['来源']])
 assert len(ledger)==44,('expected44 same-budget rows',len(ledger))
 assert len({tuple(r[:3]) for r in ledger})==44
 ws=wb.create_sheet('11种方法_两任务两用途');ws.append(['数据集','用途','算法','BER','状态','RMSE相对增加（%）','来源']);[ws.append(r) for r in ledger]
 for ws in wb:
  ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(16,max(len(str(c.value or '')) for c in col)+2))
 wb.save(O/'预测训练用途补充结果.xlsx')
 body=''.join('<tr>'+''.join('<td>'+html.escape('—' if v is None else f'{v:.6g}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)
 text='<meta charset="utf-8"><style>body{font-family:sans-serif;max-width:1300px;margin:32px auto;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px;text-align:left}</style><h1>预测训练用途补充结果</h1><p>6个条件全部完成保护检查，'+str(sum(r['用途状态']=='完成' for r in rows))+'个进入用途评价。新增训练'+str(len(fits))+'次（含去重转换对照）；原始模型复用。</p><p>完整训练前缀嵌入，原始目标监督，干净历史评价。每种固定α=0.01；BER和预算通过后才训练。负增加量表示本次RMSE下降。</p><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+body+'</table><p><a href="预测训练用途补充结果.xlsx">下载本轮与44项同预算对照</a> · <a href="执行与后续安排.md">剩余方法及下一轮20条件安排</a></p><p>Tourism原始DeepAR弱于季节参照的限制保留；本轮量化用途影响，不把变化小直接判为满足用途要求。两用途的修改范围不同，不能仅凭并列变化推断阶段因果效应。</p>'
 (O/'预测训练用途补充结果.html').write_text(text)
 dump(O/'delivery_verification.json',{'status':'PASS','saved_carriers_checked':verified,'same_budget_ledger':44,'new_fits':len(fits),'repeated_extraction':0,'repeated_prediction':0,'rows':rows})
 pointer=load(R/'configs/rp1/training_supplement_current.json');pointer.update(status='completed',report=str((O/'预测训练用途补充结果.html').relative_to(R)),verification=str((O/'delivery_verification.json').relative_to(R)));dump(R/'configs/rp1/training_supplement_current.json',pointer)
 current=load(R/'configs/rp1/research_tables_current.json');current['training_supplement_current']='configs/rp1/training_supplement_current.json';dump(R/'configs/rp1/research_tables_current.json',current)
 dump(O/'delivery_manifest.json',{'files':{str(p.relative_to(R)):sha(p) for p in [O/'预测训练用途补充结果.html',O/'预测训练用途补充结果.xlsx',O/'六个训练用途条件.csv',O/'delivery_verification.json',O/'执行与后续安排.md']}})
 print('DELIVERY_PASS',verified,len(fits))
if __name__=='__main__':main()
