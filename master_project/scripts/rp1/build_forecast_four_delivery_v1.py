"""Recompute scores from saved predictions after both purpose stages complete."""
from pathlib import Path
import json,csv,html
import numpy as np
from tourism_s2_runtime_v1 import load,dump,sha,verify_hashes,completed_job
from tourism_s2_watermark_adapter_v1 import checks,credentials
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
from forecast_four_adapter_v1 import message_for
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_forecast_four_20261117_v1'
def main():
 s1=load(O/'S1_summary.json');s2=load(O/'S2_summary.json');assert s1['status']==s2['status']=='completed'
 verify_hashes(load(O/'S1_manifest.json')['files']);rows=[]
 def review(task,stage,p,rec,x,sd,mask,lengths=None):
  verify_hashes(rec['protected_files']);actual=checks(x,np.load(p/('history.npy' if stage=='S1' else 'train.npy')),sd,mask,.01,lengths);assert actual==rec['input_checks']
  assert score_information_bits(rec['recovery']['extracted_bits'],message_for(rec['label'],credentials()[1]))==rec['recovery']
  native=load(p/'native_extraction.json');field='bits' if rec['label']=='SelfID' else 'paper_bits';assert list(native[field])==rec['recovery']['extracted_bits']
  u=rec.get('utility');assert bool(u)==utility_gate(rec)['eligible'];tc=load(R/('configs/rp1/'+task+'_four_s2_v1.json'));truth=np.load(R/tc['targets_file']);ref=np.load(R/tc['clean_prediction']);base=float(np.sqrt(np.mean((ref-truth)**2,axis=1)).mean())
  if u:
   verify_hashes(u['files']);pred=np.load(R/u['watermark']['path']);conv=np.load(R/u['conversion']['path']);score=lambda a:float(np.sqrt(np.mean((a-truth)**2,axis=1)).mean())
   assert np.isclose(score(pred),u['mean_series_rmse'],rtol=1e-13);assert np.isclose(score(conv),u['conversion_mean_rmse'],rtol=1e-13);assert np.isclose(100*(score(pred)/base-1),u['rmse_relative_increase_percent'],rtol=1e-12,atol=1e-12)
   if stage=='S2':
    for role in ['watermark','conversion']:
     if 'job' in u[role]:completed_job(R/u[role]['job'])
  rows.append({'数据集':task,'用途':stage,'算法':rec['label'],'α':.01,'信息位数':rec['recovery']['information_bits'],'BER':rec['recovery']['ber'],'NRMSE':actual['nrmse'],'修改单元':actual['modified_cells'],'用途状态':'完成' if u else '未通过保护门槛','原始RMSE':base,'转换RMSE':u['conversion_mean_rmse'] if u else None,'水印RMSE':u['mean_series_rmse'] if u else None,'RMSE相对增加（%）':u['rmse_relative_increase_percent'] if u else None,'来源':str(p.relative_to(R))})
 from run_forecast_four_s1_v1 import inputs
 for r in s1['conditions']:
  x,sd,mask=inputs(r['task']);p=O/'S1'/r['task']/r['label'];review(r['task'],'S1',p,r,x,sd,mask)
 for task in ['electricity','tourism']:
  tc=load(R/('configs/rp1/'+task+'_four_s2_v1.json'));out=R/tc['output'];verify_hashes(load(out/'run_manifest.json')['files']);x=np.load(R/tc['train_file']);a=np.load(out/'public_metadata.npz')
  for r in s2['datasets'][task]['conditions']:review(task,'S2',out/'conditions'/r['method']/'a0.01',r,x,a['sd'],a['mask'],a['lengths'])
 assert len(rows)==16 and len({(r['数据集'],r['用途'],r['算法']) for r in rows})==16
 fits=list(O.glob('*_S2/jobs/*/fit_completed.json'));passed=sum(r['用途状态']=='完成' for r in rows)
 with (O/'四种算法预测用途结果.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 from openpyxl import Workbook
 wb=Workbook();ws=wb.active;ws.title='16个条件';ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(60,max(16,max(len(str(c.value or '')) for c in col)+2))
 wb.save(O/'四种算法预测用途结果.xlsx')
 header=f'16个条件完成保护检查，{passed}个完成用途评价；{16-passed}个未通过保护门槛，未开展其用途训练或预测。新增拟合{len(fits)}次，含转换对照。'
 table=''.join('<tr>'+''.join('<td>'+html.escape('—' if v is None else f'{v:.6g}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)
 (O/'四种算法预测用途结果.html').write_text('<meta charset="utf-8"><style>body{font:16px/1.6 sans-serif;margin:30px}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:7px}</style><h1>四种算法预测用途结果</h1><p>'+header+'</p><p>S1固定原始模型，修改评价历史；S2修改训练输入、保留原始监督目标，训练后在干净历史评价。α=0.01，单条件一次。</p><table><tr>'+''.join('<th>'+k+'</th>' for k in rows[0])+'</tr>'+table+'</table><p>全部登记候选值作为单属性数值记录。Hu2009、Zhou2007、Sardroudi2010为64信息位，SelfID为32信息位；保留原生恢复及校验。固定预算不代表相同实际失真。</p><p>Tourism保留原始模型弱于季节参照的事实。本轮测量用途变化，不将变化小直接解释为用途合格。</p><a href="四种算法预测用途结果.xlsx">Excel</a> · <a href="执行安排.md">配置与安排</a>')
 dump(O/'run_summary.json',{'status':'completed','protection_completed':16,'utility_completed':passed,'new_fits':len(fits),'rows':rows,'attacks':0,'repeated_conditions':0})
 dump(O/'delivery_verification.json',{'status':'PASS','conditions':16,'scores_verified':passed,'source_hashes_match':True,'repeat_fit':0,'repeat_prediction':0,'repeat_extraction':0})
 ptr=load(R/'configs/rp1/forecast_four_current.json');ptr.update(status='completed',report=str((O/'四种算法预测用途结果.html').relative_to(R)));dump(R/'configs/rp1/forecast_four_current.json',ptr)
 current=load(R/'configs/rp1/research_tables_current.json');current['forecast_four_current']='configs/rp1/forecast_four_current.json';dump(R/'configs/rp1/research_tables_current.json',current)
 print('DELIVERY_PASS',header)
if __name__=='__main__':main()
