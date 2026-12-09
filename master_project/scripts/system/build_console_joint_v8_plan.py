"""Prepare a proposed protocol from saved evidence; never run watermark experiments."""
from pathlib import Path
import json,csv,io,hashlib,sqlite3,numpy as np
R=Path(__file__).resolve().parents[2];O=R/'reports/system_maintenance/console_method_audit_v8'
sha=lambda b:hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def table(b):return list(csv.reader(io.StringIO(b.decode('utf-8-sig'),newline='')))
c=sqlite3.connect(f'file:{R}/results/system_console_joint_v5/console.sqlite3?mode=ro',uri=True)
r=json.loads((R/'reports/system_maintenance/console_joint_v5/bike_results.json').read_text());t=r['task'];d=r['plan']['dataset']
raw=c.execute('SELECT raw FROM datasets WHERE id=?',(d['id'],)).fetchone()[0];assert sha(raw)==d['sha256'];h,*rows=table(raw);j=h.index('temp')
mb,mh=c.execute('SELECT data,sha256 FROM utility_artifacts WHERE run_id=? AND name=?',(t['id'],'model.json')).fetchone();assert sha(mb)==mh==t['artifacts'][0]['sha256'];model=json.loads(mb)
sd=float(np.std([float(rows[i][j]) for i in model['training_rows']],ddof=0));assert sd>0
source=R/r['case']['source'];sh,*sr=table(source.read_bytes());assert sh==h and sr[:4096]==rows
ids=[x[h.index('instant')].strip() for x in sr];assert len(ids)==len(set(ids))
buf=io.StringIO(newline='');writer=csv.writer(buf,lineterminator='\n');writer.writerow(h);writer.writerows(sr[4096:]);donor=buf.getvalue().encode();assert all(0<=float(x[j])<=1 for x in sr)
records=[];bindings=[]
for p, in c.execute('SELECT payload FROM executions'):
 e=json.loads(p)
 if e['dataset']['id']!=d['id']:continue
 s=e['parameters']['strength'];bindings.append(dict(execution_id=e['id'],method=e['method'],strength=s,record_sha256=e['record_sha256'],condition=e['condition'],artifacts=e['artifacts']))
 marked=c.execute('SELECT data FROM execution_artifacts WHERE execution_id=? AND name=?',(e['id'],'watermarked.csv')).fetchone()[0];_,*wm=table(marked)
 out=sum(not 0<=float(x[j])<=1 for x in wm)
 records.append(dict(method=e['method'],strength=s,execution_id=e['id'],ber=e['metrics']['recovery']['ber'],values_outside_0_1=out,old_feasible_box_within_0_1=all(0<=float(x[j])-s and float(x[j])+s<=1 for x in rows)))
assert len({x['condition']['message_sha256'] for x in bindings})==1 and len({x['condition']['key_sha256'] for x in bindings})==1
assert [x for x in records if x['method']=='Shehab' and x['strength']==.05][0]['values_outside_0_1']==13
plans=[]
for method in ['QIM','Shehab']:
 for s in [.005,.02,.05]:
  old=next(x for x in records if x['method']==method and x['strength']==s)
  plans.append(dict(id=f'{method}-main-{s}',method=method,profile='scalar-raw-bits-v1' if method=='QIM' else 'planned-shehab-training-sd-alpha-v1',strength=s,role='main_comparison',embed_action='reuse' if method=='QIM' else 'new_after_implementation_gate',source_execution_id=old['execution_id'] if method=='QIM' else None,alpha=None if method=='QIM' else 8/sd,domain=[0,1]))
for s in [.005,.02,.05]:
 old=next(x for x in records if x['method']=='Shehab' and x['strength']==s)
 plans.append(dict(id=f'Shehab-control-{s}',method='Shehab',profile='raw-alpha-8-with-domain-bounds',strength=s,role='solver_diagnostic_only',embed_action='new_after_implementation_gate' if s==.05 else 'reuse_equal_feasible_box',source_execution_id=None if s==.05 else old['execution_id'],alpha=8.,domain=[0,1]))
sourcefiles=['src/watermark/system/console_api/'+n for n in ['codec.py','shehab_codec.py','planning.py','execution.py','measurement.py','schemas.py','attacks.py','robustness.py','utility.py']]+['SciWaterBench/shehab_v083/method.py','src/watermark/benchmark/recovery_foundations_v1.py']
protocol=dict(id='console_joint_v8_bike_plan',status='planned_not_executed',created_date='2026-11-14',objective='在共同字段、预算和保护任务下比较QIM与Shehab；检验Shehab尺度相关求解设置，再观察参数的保护与用途取舍。',study_type='既有Bike场景的探索性后续验证；不是独立确认性测试集',execution_authorized_this_turn=False,
 dataset=d,source=dict(path=r['case']['source'],sha256=sha(source.read_bytes()),row_selection='前4096行；原始顺序；无数值变换'),task=dict(id=t['id'],condition=t['condition'],metrics=t['metrics'],model_sha256=mh,action='reuse_saved_model_no_training',train_rows=2867,evaluation_rows=1229),
 requirements=dict(carrier='temp',protected_fields=[f for f in h if f!='temp'],max_abs_change=.05,output_range=[0,1],range_basis='本次拟采用的明确示例需求；旧实验未登记，不追溯改判旧结果，不推断摄氏度范围',clean_ber_max=0.,task_rmse_increase_max=.1,task_threshold_basis='沿用v5示例需求；不是领域通用标准',payload_bits=64,message_sha256=bindings[0]['condition']['message_sha256'],key_sha256=bindings[0]['condition']['key_sha256'],private_reference='沿用已保存Bike执行记录的private_json；不生成新消息或密钥'),
 solver_change=dict(training_sd=sd,sd_ddof=0,sd_rows='固定模型training_rows，原始temp',alpha_formula='8 / training_sd',alpha=8/sd,c=.75,partitions=128,minimum_partition_rows=10,mesh_initial=.5,mesh_expand=2.,mesh_contract=.5,mesh_cap=1.,max_sweeps=60,mesh_tolerance=.0001,improvement_tolerance=1e-12,box_lower='max(-strength, -x)',box_upper='min(strength, 1-x)',data_scaling=False,alpha_grid_search=False,note='新求解设置，尚未实现或验证；不保证改善BER；逐分组优化日志和写出前后差异必须保存'),
 configurations=plans,controls=dict(preflight_only=[dict(method=m,strength=.1,reason='超过0.05共同预算') for m in ['QIM','Shehab']]+[dict(method='LSB',strength=1,reason='载体非整数；预算也不足以允许1个整数刻度')],historical_unbounded_shehab_strength_0_05='单独保留原0.05记录，不能与新增范围约束混为同一条件'),
 attacks=dict(protocol='csv-record-attacks-v1',seed=20261112,fields=['temp'],levels_percent=[10,50],affected_rows=[409,2048],ber_caps=[.1,.3],types=['zero','update','delete'],each_condition_once=True,from_unattacked_watermarked_data=True,common_positions=True,eligibility='仅主比较配置且无攻击BER=0、字段/预算/范围检查全部通过；失败标为未进入攻击阶段',qim_delete='unsupported; no BER',donor=dict(source=r['case']['source'],source_sha256=sha(source.read_bytes()),rows=len(sr)-4096,row_selection='第4097行至末尾；原始顺序；不参与训练和阈值选择',serialization='csv.writer; UTF-8 without BOM; LF; all original value strings',expected_sha256=sha(donor),id_field='instant',ids_disjoint=True,semantics='同一数据源不重叠记录；不声称来自独立数据分布'),reuse='既有QIM6个置零条件逐项核对原始/水印哈希、变换、采样器、提取器、消息和密钥；一致才复用；拒绝因全局源码哈希变动自动重跑'),
 outputs=dict(main_rows=6,diagnostic_rows=3,metrics=['clean_BER','attack_BER_by_condition','error_bits','erasure_bits','MSE_temp','max_abs_change','changed_rows_total','changed_rows_eval','rmse_original','rmse_watermarked','delta_rmse','prediction_difference_rmse','domain_check','exclusion_reason','execution_status'],utility_input='未攻击水印数据；同一1229条评价记录；不重新训练',ranking='无综合排名；先按要求筛选，再并列展示保护与用途指标',new_work_upper_bound=dict(embedding=4,clean_ber=4,utility_inference=4,attack_ber=24,new_model_training=0),reuse=dict(watermarked_datasets=5,clean_ber=5,utility_results=5,qim_zero_attack_conditions=6),count_explanation='新嵌入=尺度设置3+原设置有界控制1；新攻击最多=QIM更新6+尺度设置Shehab三类攻击18。控制组不新增攻击。'),
 implementation_gate=['实现字段范围登记、可行域限制及输出检查；不得事后裁剪制造恢复效果','版本化Shehab求解设置，保留旧上下文和旧提取器可追溯性','保存每组求解日志、实际分组规模、写出前后统计差异','绑定原消息/密钥、固定模型、供体哈希和冻结后的方法相关源码；仅修改Shehab代码不使QIM既有条件失效','核查旧结果复用兼容性并冻结执行清单；未实现代码的哈希不得伪造'],
 stopping_rules=['任何源码、输入、模型或消息哈希不一致则停止相应条件，不自动换版本或重跑','单配置无攻击BER不为0或约束不通过：保留结果，跳过新增攻击；用途推理只要输入有效仍保留诊断','尺度设置3个Shehab配置均未通过时停止该批扩展，不加预算、不换密钥/消息、不追加alpha或分组网格','中断/失败不自动重试；不支持、未测和BER失败分别记录','结果即使没有两个方法同时满足要求，也作为完整结果报告；不能预先承诺用途筛选会减少候选'],
 frozen_future_execution_source_hashes=None,current_audited_source_hashes={f:sha((R/f).read_bytes()) for f in sourcefiles},existing_execution_bindings=bindings)
dump(R/'configs/system/console_joint_v8_bike_plan.json',protocol)
dump(O/'bike_existing_constraints.json',records)
with (O/'联合实验配置清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(plans[0]));w.writeheader();w.writerows(plans)
print(json.dumps(dict(training_sd=sd,alpha=8/sd,donor_rows=len(sr)-4096,donor_sha256=sha(donor),configurations=len(plans),new_embeddings=sum(x['embed_action']=='new_after_implementation_gate' for x in plans),new_experiments_executed=0),indent=2))
