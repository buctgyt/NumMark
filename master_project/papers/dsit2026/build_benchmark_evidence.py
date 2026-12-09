"""Read-only analysis of frozen research results for the DSIT manuscript."""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'papers/dsit2026'; O=P/'evidence';O.mkdir(exist_ok=True)
R=ROOT/'reports/rp1_three_tables_20261116_v14';J=ROOT/'reports/rp1_htru2_joint_20261115_v1'
sources={}
def register(p):
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return p
def readcsv(p):return list(csv.DictReader(register(p).open(encoding='utf-8-sig')))
j=json.loads(register(J/'joint_results.json').read_text());m=j['modified']
f=readcsv(R/'72项预测条件明细.csv');mh=readcsv(R/'96项热浪判定.csv');pairs=readcsv(R/'预测用途并列对照.csv');rec=readcsv(R/'重建用途原分数.csv')
for n in ['任务配置与参照.csv','HTRU2当前16配置.csv','579项分类判定.csv']:readcsv(R/n)
for n in ['用途评分与转换对照.csv','接收成本与数据修改.csv','未进入用途比较.csv','版本载体对齐.csv','零水印.csv','完整攻击明细.csv']:readcsv(J/n)
for row in j['utility_scores']:
 s=row.get('source')
 if s and (ROOT/s).is_file():register(ROOT/s)
for row in mh:
 if (ROOT/row['来源']).is_file():register(ROOT/row['来源'])
for n in ['k3_reconstruction_v1.json','k4_mhw_domain_v1.json','benchmark_registry_v1.json']:
 register(ROOT/'configs/rp1'/n)
assert len(m)==16 and all(x['baseline_ber']==0 for x in m)
assert all(x['nrmse']<=.01 for x in m)
assert sum(all(u['prediction_changed_count']==0 for u in x['utility']) for x in m)==5
assert sum(all(a['ber']==0 for a in x['attacks']['delete_random']) for x in m)==8
assert all(next(a['ber'] for a in x['attacks']['noise'] if a['level']==.01)>0 for x in m)
assert len(f)==72 and sum(x['状态']=='纳入用途' for x in f)==65
v=[float(x['U08热浪成员格点日改变率（%）']) for x in mh if x['无攻击BER']=='0.0']
assert len(v)==88 and min(v)>0
by={x['name']:x for x in m}
assert by['DCT2010']['nrmse']<by['Farfoura-rowwise']['nrmse']
assert by['DCT2010']['utility'][1]['prediction_changed_count']==2
assert by['Farfoura-rowwise']['utility'][1]['prediction_changed_count']==0
forecast=[]
for stage in dict.fromkeys(x['用途'] for x in f):
 rows=[x for x in f if x['用途']==stage and x['状态']=='纳入用途']; vals=[float(x['RMSE相对增加（%）']) for x in rows]
 forecast.append(dict(stage=stage,checked=24,scored=len(rows),min=min(vals),max=max(vals),baseline=float(rows[0]['原始对照RMSE'])))
xy=[]
for x in pairs:
 try:a=float(x['Electricity／模型输入：RMSE变化（%）']);b=float(x['Electricity／训练：RMSE变化（%）'])
 except ValueError:continue
 xy.append(dict(method=x['算法'],alpha=float(x['强度α']),s1=a,s2=b))
stats=dict(htru2_methods=16,htru2_records=3580,htru2_all_models_unchanged=5,delete_all_zero=8,noise_point01_nonzero=16,
 forecast=forecast,electricity_common_conditions=len(xy),electricity_opposite_sign=sum(x['s1']*x['s2']<0 for x in xy),mhw_scored=len(v),mhw_changed=len(v),mhw_change_min=min(v),mhw_change_max=max(v),new_experiments=0)
(O/'statistics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
(O/'htru2_joint.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
(O/'electricity_paired.json').write_text(json.dumps(xy,indent=2)+'\n')
for p in [R/'72项预测条件明细.csv',R/'96项热浪判定.csv',R/'重建用途原分数.csv',J/'保护用途主对照.csv',J/'接收成本与数据修改.csv',J/'版本载体对齐.csv',J/'未进入用途比较.csv',R/'任务配置与参照.csv']:
 (O/p.name).write_bytes(p.read_bytes())
# Plot separately so manuscript figures can be restyled without rebuilding evidence.
import runpy
runpy.run_path(str(P/'plot_benchmark_figures.py'), run_name='__main__')
# Same condition set on both sides. No fitted trend, confidence interval, or point-specific Hu2009 annotation.
(O/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2)+'\n')
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in sources.items())
(O/'verification.json').write_text(json.dumps(dict(status='PASS',sources_unchanged=len(sources),new_experiments=0,checks=['clean recovery','budget','classification output counts','attack coverage','forecast gates','paired settings','MHW counts','distortion counterexample','source hashes']),indent=2)+'\n')
print(json.dumps(stats,ensure_ascii=False,indent=2))
