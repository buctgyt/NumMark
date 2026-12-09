"""Independent read-only scoring of saved ETS predictions and delivery tables."""
from pathlib import Path
import json,hashlib,csv,html
import numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_tourism_ets_utility_20261119_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
c=read(O/'fixed_config.json');completed=read(O/'completed.json');assert completed['all_successful']
model_audit=read(O/'model_semantics_verification.json');assert model_audit['status']=='PASS'
checks=model_audit['checks']
for k,v in {**c['source_hashes'],**c['implementation_hashes']}.items():assert sha(R/k)==v,k;checks+=1
b=R/c['baseline'];a=np.load(b/'scores_and_predictions.npz');y=a['targets'];p0=a['predictions'];rm0=np.sqrt(np.mean((p0-y)**2,axis=1));base=float(rm0.mean())
rows=[];detail=[];scores={};method_specs={x['method']:x for x in c['methods']}
for rec in read(O/'results.json'):
 spec=method_specs[rec['method']];assert spec['eligible'] and spec['ber']==0
 score={}
 for kind in ('carrier','conversion'):
  m=rec[kind];path=m.get('prediction_file');p=np.load(R/path) if path else p0
  assert path or m.get('reused_original');assert p.shape==y.shape and np.isfinite(p).all()
  rm=np.sqrt(np.mean((p-y)**2,axis=1));out=np.sqrt(np.mean((p-p0)**2,axis=1))
  mean=float(rm.mean());change=100*(mean/base-1)
  assert np.isclose(m['mean_rmse'],mean,rtol=1e-12)
  assert np.isclose(m['relative_increase_percent'],change,rtol=1e-10,atol=1e-10)
  assert np.isclose(m['output_rmse'],out.mean(),rtol=1e-12)
  checks+=5;score[kind]=(mean,change,float(out.mean()))
  for i in range(len(y)):
   detail.append({'method':rec['method'],'stage':rec['stage'],'input':kind,'series':f'T{i+1}','baseline_RMSE':float(rm0[i]),'RMSE':float(rm[i]),'output_RMSE':float(out[i])})
  if path:scores[path]=sha(R/path)
 wm,conv=score['carrier'],score['conversion'];protection=read(R/rec['protection'])
 rows.append({'方法':rec['method'],'用途':{'S1':'模型输入用途','S2':'训练用途'}[rec['stage']], '阶段':rec['stage'],
 'α':c['alpha'],'信息位数':spec['information_bits'],'BER':spec['ber'],'NRMSE':protection['input_checks']['nrmse'],
 '原始RMSE':base,'水印RMSE':wm[0],'RMSE相对增加（%）':wm[1],'预测输出RMSE':wm[2],
 '转换RMSE':conv[0],'转换影响（百分点）':conv[1],'嵌入后增量（百分点）':wm[1]-conv[1],'保护记录':rec['protection']})
assert len(rows)==30 and len({(r['方法'],r['阶段']) for r in rows})==30
for name,data in [('用途结果.csv',rows),('逐序列结果.csv',detail)]:
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
save(O/'用途结果.json',rows)
summary={'status':'completed','methods':15,'conditions':30,'alpha':.01,'baseline_mean_rmse':base,
 'excluded_methods':[x['method'] for x in c['methods'] if not x['eligible']], 'stages':{},'new_embedding':0,'new_extraction':0}
for stage in ['S1','S2']:
 data=[x for x in rows if x['阶段']==stage];lo=min(data,key=lambda x:x['RMSE相对增加（%）']);hi=max(data,key=lambda x:x['RMSE相对增加（%）'])
 summary['stages'][stage]={'min_relative_increase_percent':lo['RMSE相对增加（%）'],'min_method':lo['方法'],
 'max_relative_increase_percent':hi['RMSE相对增加（%）'],'max_method':hi['方法'],
 'increased':sum(x['RMSE相对增加（%）']>0 for x in data),'decreased':sum(x['RMSE相对增加（%）']<0 for x in data)}
top=[]
for r in rows:
 group=[d for d in detail if d['method']==r['方法'] and d['stage']==r['阶段'] and d['input']=='carrier']
 for d in sorted(group,key=lambda v:abs(v['RMSE']-v['baseline_RMSE']),reverse=True)[:5]:
  top.append({**d,'contribution_to_mean_RMSE_change':(d['RMSE']-d['baseline_RMSE'])/366})
save(O/'各条件影响最大的五条序列.json',top)
summary['unique_prediction_arrays']=len(scores)
summary['new_ets_fits']=len(list(O.glob('S2_*/*/trained_model.rds')))
summary['saved_series_results']=len(list(O.glob('S*_*/*/result.json')))
save(O/'summary.json',summary)
save(O/'verification.json',{'status':'PASS','checks':checks,'prediction_sha256':scores,'source_hashes_unchanged':True,'scoring':'independent NumPy recomputation; no refitting/prediction/extraction'})
def table(data,keys):
 return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(format(r[k],'.7g') if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in data)+'</table>'
findings=[]
for stage,title in [('S1','模型输入用途'),('S2','训练用途')]:
 d=summary['stages'][stage];findings.append(f"Tourism、α=0.01下，{title}的平均RMSE相对变化为{d['min_relative_increase_percent']:.6g}%至{d['max_relative_increase_percent']:.6g}%；两端分别对应{d['min_method']}和{d['max_method']}。")
bykey={(r['方法'],r['阶段']):r for r in rows}
for name in ['Li-T','Farfoura']:
 a1=bykey[name,'S1']['RMSE相对增加（%）'];a2=bykey[name,'S2']['RMSE相对增加（%）']
 findings.append(f'同一份{name}水印历史用于模型输入时，平均RMSE变化{a1:+.6g}%；用于训练时变化{a2:+.6g}%。这两个用途必须分别评价。')
report='''<meta charset="utf-8"><title>Tourism ETS水印用途实验</title><style>body{font:17px/1.7 sans-serif;max-width:1400px;margin:30px auto;padding:0 20px;color:#111}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #ccc;padding:8px}th{background:#eef3f7}img{max-width:100%}summary{cursor:pointer}</style><h1>Tourism＋ETS水印用途实验</h1><p><b>15种方法、两种用途共30个条件及转换对照已完成。</b>固定α=0.01，复用已保存的完整训练历史水印数据，无新增嵌入与提取。旧Tourism＋DeepAR结果继续作为补充。</p><p>原始平均RMSE为2542.9621，与论文报告的2542.96一致。每条序列预测最后24个月；先计算逐序列RMSE，再对366条序列等权平均。</p><table><tr><th>用途</th><th>模型处理</th><th>预测输入</th></tr><tr><td>模型输入用途</td><td>固定原始ETS结构、参数和初始状态，不训练</td><td>水印历史更新状态</td></tr><tr><td>训练用途</td><td>水印历史拟合一次，保留原生训练期模型选择</td><td>干净历史更新状态</td></tr></table><h2>实验发现</h2>'''+''.join('<p>'+x+'</p>' for x in findings)+'''<p>正值表示误差增加，负值表示本次误差下降。结果说明固定任务中的用途影响，未设置业务误差容许阈值，不能据变化小判为“满足用途要求”。训练用途涵盖结构选择、参数估计与初始状态估计的共同影响。</p><img src="Tourism_ETS两种用途对照.png"><p>图中保留各指标原单位，无重复试验或误差棒。</p><h2>完整结果</h2>'''+table(rows,['方法','用途','NRMSE','水印RMSE','RMSE相对增加（%）','预测输出RMSE'])+'''<details><summary>转换对照与逐序列明细</summary><p>转换影响＋嵌入后增量＝总变化，是结果分解，不作为独立因果效应。原生信息位数与实际NRMSE保留；相同预算上限不等于实际失真相同。</p>'''+table(rows,['方法','用途','信息位数','转换RMSE','转换影响（百分点）','嵌入后增量（百分点）'])+'''</details><p>Shehab、Sion、Sardroudi2010、Zhou2007、Zhang2011的已保存载体无攻击BER非零，未开展用途评价。SCPW、GAHSW按既定范围不适配，零水印不重复训练。</p><p><a href="Tourism_ETS两种用途结果.xlsx">结果工作簿</a> · <a href="用途结果.csv">全部用途结果CSV</a> · <a href="逐序列结果.csv">逐序列结果CSV</a> · <a href="verification.json">独立核验</a></p>'''
(O/'Tourism_ETS两种水印用途实验.html').write_text(report)
for path in ['configs/rp1/tourism_ets_current.json','configs/rp1/tourism_evidence_status_20261119.json']:
 p=R/path;d=read(p)
 if 'Tourism_ETS' in d:d['Tourism_ETS'].update(status='utility_completed',watermark_experiments_completed=30,utility_report=str((O/'Tourism_ETS两种水印用途实验.html').relative_to(R)))
 else:d.update(status='utility_completed',watermark_experiments=30,utility_report=str((O/'Tourism_ETS两种水印用途实验.html').relative_to(R)),utility_summary=str((O/'summary.json').relative_to(R)),utility_verification=str((O/'verification.json').relative_to(R)),next='Use verified ETS utility results in the main forecast evidence; retain DeepAR as supplementary')
 save(p,d)
for path in ['configs/rp1/research_tables_current.json','configs/rp1/forecast_unified_current.json']:
 p=R/path;d=read(p);d['tourism_ets_utility_report']=str((O/'Tourism_ETS两种水印用途实验.html').relative_to(R));d['tourism_ets_utility_summary']=str((O/'summary.json').relative_to(R));d['tourism_ets_utility_note']='Tourism主预测证据采用已验证ETS；旧DeepAR保持补充，冻结旧表不改写。';save(p,d)
print(json.dumps(summary,ensure_ascii=False,indent=2))
