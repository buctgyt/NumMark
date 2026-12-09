"""Read-only carrier audit and fixed ETS utility plan; no real fitting or extraction."""
from pathlib import Path
import json,hashlib,html
import numpy as np
R=Path(__file__).resolve().parents[2]
O=R/'reports/rp1_tourism_ets_utility_preparation_20261119_v1';O.mkdir(exist_ok=True)
def read(p):return json.loads((R/p).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
b=R/'reports/rp1_tourism_ets_baseline_20261119_v1'
c=read('configs/rp1/tourism_training_execution_v1.json')
clean=np.load(R/c['train_file']);lengths=np.load(R/c['lengths_file'])
records=json.loads((b/'training_inputs.json').read_text())
assert len(records)==366
for i,row in enumerate(records):
 assert row['id']==f'T{i+1}' and lengths[i]==row['n_train']
 assert np.array_equal(clean[i,:lengths[i]],row['values'])
assert np.array_equal(np.load(R/c['targets_file']),np.load(b/'scores_and_predictions.npz')['targets'])
patterns=['rp1_tourism_training_20261116_v1/conditions/*/a0.01/protection.json',
'rp1_training_supplement_20261116_v1/tourism/conditions/*/a0.01/protection.json',
'rp1_forecast_five_20261116_v1/tourism_S2/conditions/*/a0.01/protection.json',
'rp1_forecast_four_20261117_v1/tourism_S2/conditions/*/a0.01/protection.json']
paths=[p for pattern in patterns for p in (R/'reports').glob(pattern)]
# The four-method output date is taken from the fixed source configuration.
if len(paths)<20:
 paths += [p for p in (R/'reports').glob('rp1_forecast_four_*/tourism_S2/conditions/*/a0.01/protection.json') if p not in paths]
assert len(paths)==20,len(paths)
rows=[];hashes={}
for p in sorted(paths):
 d=json.loads(p.read_text());checks=d['input_checks'];recovery=d['recovery']
 assert recovery['ber']==recovery['errors']/recovery['information_bits']
 gate=recovery['ber']==0 and checks['budget_pass'] and checks['constraints_pass'] and checks.get('per_cell_pass',True)
 assert gate==d['gate']['eligible']
 for name,expected in d['protected_files'].items():
  assert sha(R/name)==expected,name
  hashes[name]=expected
 carrier=p.parent/'train.npy';conversion=p.parent/'conversion.npy'
 assert str(carrier.relative_to(R)) in hashes and str(conversion.relative_to(R)) in hashes
 assert np.load(carrier).shape==clean.shape
 hashes[str(p.relative_to(R))]=sha(p)
 rows.append(dict(method=d['label'],implementation=d['method'],alpha=.01,information_bits=recovery['information_bits'],
 ber=recovery['ber'],eligible=bool(gate),carrier=str(carrier.relative_to(R)),conversion=str(conversion.relative_to(R)),
 protection=str(p.relative_to(R)),stages=['S1','S2'] if gate else [],reason='通过，复用已保存载体' if gate else '无攻击BER非零，跳过两种用途'))
assert len(set(x['method'] for x in rows))==20
for p in [b/'training_inputs.json',b/'scores_and_predictions.npz',R/c['train_file'],R/c['lengths_file']]+list((b/'series').glob('*/model.rds')):
 hashes[str(p.relative_to(R))]=sha(p)
synthetic=json.loads((O/'synthetic_check.json').read_text());assert synthetic['status']=='PASS'
plan=dict(version='1',status='adaptation_verified',execution_authorized=False,baseline=str(b.relative_to(R)),
 alpha=.01,horizon=24,seasonality=12,series=366,source_train=c['train_file'],lengths=c['lengths_file'],
 carrier_scope='完整训练历史；两用途使用同一份已保存S2载体；不沿用旧DeepAR S1的52月载体',
 S1='固定原始ETS结构、平滑参数和初始状态；水印历史更新状态，再预测24个月；不拟合',
 S2='水印历史执行一次原生ETS自动拟合；固定所得结构、参数和初始状态，以干净历史更新状态后预测24个月',
 reference='原始ETS预测；未来24个月真实值不变',
 primary='100*(mean_series_RMSE_watermarked/mean_series_RMSE_original-1)',
 secondary=['逐序列RMSE','逐序列输出RMSE再等权平均','原始单位MeanRMSE'],
 conversion='各阶段用同一规则处理conversion.npy；数值逐值相同的载体按哈希复用结果；不减去转换影响冒充总影响',
 execution='每条件一次；无自动重试；先核验冻结哈希和保护门槛，后预测或拟合；非有限输出保留错误，不回退季节参照',
 cpu_workers=4,gpu_required=False,methods=rows,source_hashes=hashes,
 exclusions=['SCPW、GAHSW按用户要求本轮不适配','零水印数值不变，仅引用原始ETS结果；不重复训练'])
plan['output']='reports/rp1_tourism_ets_utility_20261119_v1'
plan['implementation_hashes']={f'scripts/rp1/{n}':sha(R/'scripts/rp1'/n) for n in ['tourism_ets_utility_adapter_v1.R','tourism_ets_utility_worker_v1.R','run_tourism_ets_utility_v1.py']}
for f in (R/'.env-rp1-tourism-ets-library').rglob('*'):
 if f.is_file():hashes[str(f.relative_to(R))]=sha(f)
save(R/'configs/rp1/tourism_ets_utility_v1.json',plan)
summary=dict(status='PASS',methods_audited=len(rows),eligible_methods=sum(x['eligible'] for x in rows),
 excluded_methods=[x['method'] for x in rows if not x['eligible']],
 planned_utility_conditions=2*sum(x['eligible'] for x in rows),
 real_watermark_experiments=0,source_files_verified=len(hashes),clean_training_equal=True,targets_equal=True,
 synthetic_checks=synthetic['checks'])
save(O/'verification.json',summary)
trs=''.join('<tr>'+''.join('<td>'+html.escape(str(x[k]))+'</td>' for k in ['method','information_bits','ber','reason'])+'</tr>' for x in rows)
text='''<meta charset="utf-8"><title>Tourism ETS水印用途适配</title><style>body{font:17px/1.7 sans-serif;max-width:1100px;margin:35px auto;color:#111}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px}th{background:#edf3f7}</style><h1>Tourism＋ETS：水印用途适配</h1><p>已完成适配及合成检查。复用现有水印数据，比较同一份历史数据在两种用途中的影响；本轮未运行真实水印用途实验。旧DeepAR结果保留为补充。</p><table><tr><th>用途</th><th>修改什么</th><th>模型如何处理</th><th>比较什么</th></tr><tr><td>模型输入用途</td><td>预测读取的历史观测</td><td>固定原始ETS结构、参数和初始状态，只更新状态，不训练</td><td rowspan="2">预测未来24个月；与原始ETS比较RMSE变化，真实值保持不变</td></tr><tr><td>训练用途</td><td>拟合模型的历史观测</td><td>用水印历史拟合一次，再用干净历史更新状态并预测</td></tr></table><p>两种用途均使用完整训练历史，固定α=0.01。训练用途中的水印观测直接参与ETS似然估计；这与DeepAR“水印输入、干净监督目标”的机制不同。</p><p>原始平均RMSE为2542.9621。先逐序列计算RMSE，再对366条序列等权平均；主指标为平均RMSE相对增加量。另保存逐序列误差及预测输出变化。结果用于判断用途影响，尚不据此判定满足业务误差要求。</p><h2>批量名单</h2><p>通过条件将在两个用途分别运行；转换对照独立保留，相同数组复用结果。水印不重新嵌入、不重新提取，不改变原始模型。</p><table><tr><th>方法</th><th>信息位数</th><th>无攻击BER</th><th>安排</th></tr>'''+trs+'''</table><h2>验证与实施</h2><p>已核对完整历史、测试真值、载体及保护记录哈希。合成检查确认：原值输入恢复原预测，水印输入会进入状态更新，固定模型路径不调用优化器，训练路径拟合水印历史、评价读取干净历史。</p><p>建议CPU 4个任务并行，ETS无需GPU。每条件只运行一次，不自动重试；出现错误保留记录，不替换成简单参照。SCPW、GAHSW继续不适配，零水印引用原始结果。</p><p><a href="verification.json">检查结果</a></p>'''
(O/'Tourism_ETS水印用途适配.html').write_text(text)
p=R/'configs/rp1/tourism_ets_current.json';current=json.loads(p.read_text());current.update(status='utility_adaptation_verified',utility_config='configs/rp1/tourism_ets_utility_v1.json',utility_report=str((O/'Tourism_ETS水印用途适配.html').relative_to(R)),next='Run fixed ETS utility batch after execution authorization');save(p,current)
print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':pass
