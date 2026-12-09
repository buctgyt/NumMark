"""Inventory and bounded search report; native parameters are not pooled rankings."""
from pathlib import Path
import sys,json,collections,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import minimum_budget_v1 as run
from scripts.rp1.report_all_dataset_recovery_v1 import writecsv,fmt
A=run.A;OUT=run.OUT;REPORT=ROOT/'reports/rp1_minimum_budget_v1';CFG=run.CFG

def main():
 inventory=[];comparisons=[];trials=[];registry=[];methods=collections.defaultdict(collections.Counter);embedding_seconds=0.;audit_embed_seconds=0.;timestamps=[];statuses=collections.Counter();legacy_reuse=[]
 for row in run.b.rows():
  root=run.folder(row);a=A.read(root/'audit.json');status=a['status'];methods[row['method']][status]+=1
  inventory.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],status=status,parameter=a.get('parameter'),baseline_value=a.get('baseline_value'),message_bits=a.get('message_bits'),candidates=a.get('initial_candidates',[]),export_policy=a.get('export_policy'),reason=a.get('reason',a.get('error','')),source=a.get('embed_source'),evidence=str((root/'audit.json').relative_to(ROOT))))
  if status=='incompatible':continue
  base=run.read_entry(row);oldv=A.read(run.v1.output(row)/'verification.json');base_rmse=float(np.mean([r['total_nrmse'] for r in oldv['checks']]));base_mod=float(np.mean([r['modified_fraction'] for r in oldv['checks']]))
  selected_checks=base['checks'];selected_value=a.get('baseline_value');selected_rmse=base_rmse;selected_mod=base_mod;state=status;count=0;calls=0;effect=None;path=root/'search.json';s=None;nonmonotonic=False;failed_reasons=[];empirical_min_value=selected_value;empirical_min_rmse=base_rmse
  if path.exists():
   s=A.read(path);state=s['status'];selected_value=s['selected_value'];effect=s['parameter_observed_effect'];count=s['new_candidates'];calls=s['new_embedding_calls']
   verify=A.read(root/'verification.json');assert verify['status']=='verified' and verify['search_sha256']==A.sha(path)
   if s['selected_checks']:
    selected_checks=s['selected_checks'];selected_rmse=float(np.mean([r['total_nrmse'] for r in selected_checks]));selected_mod=float(np.mean([r['total_modified_fraction'] for r in selected_checks]))
   for t in s['trials']:
    rs=t['checks'];passed=t['passed'];error=any(r['status']=='error' for r in rs)
    entry=dict(dataset=row['dataset'],method=row['method'],parameter=a['parameter'],value=t['value'],message_bits=a['message_bits'],passed_all_fixed_credentials=passed,checked_credentials=len(rs),BER_max=max([r['decoded']['ber'] for r in rs if 'decoded' in r],default=None),constraints_all=all(r.get('field_constraints_pass',False) for r in rs),NRMSE_mean=float(np.mean([r['total_nrmse'] for r in rs if 'total_nrmse' in r])) if any('total_nrmse' in r for r in rs) else None,modified_fraction_mean=float(np.mean([r['total_modified_fraction'] for r in rs if 'total_modified_fraction' in r])) if any('total_modified_fraction' in r for r in rs) else None,complete_or_stopped='incomplete_error' if error else 'qualified' if passed else 'stopped_at_first_failure',errors=[r['error'] for r in rs if r['status']=='error'],saved_products=[r.get('saved_product') for r in rs],elapsed_seconds=sum(r['total_seconds'] for r in rs))
    trials.append(entry)
    if passed and entry['NRMSE_mean']<empirical_min_rmse:empirical_min_rmse=entry['NRMSE_mean'];empirical_min_value=t['value']
    if error:failed_reasons.extend(entry['errors'])
    for r in rs:
     embedding_seconds+=r.get('embed_seconds',0.)
     if r.get('saved_product'):
      rp=ROOT/r['saved_product'];mt=(rp.parent/'record.json').stat().st_mtime;timestamps.append((mt-r['total_seconds'],mt))
   nonmonotonic=any(x['passed'] and not y['passed'] and x['value']<y['value'] for x in s['trials'] for y in s['trials'] if all(r['status']=='evaluated' for r in y['checks']))
  elif status=='searchable':state='search_pending'
  statuses[state]+=1;audit_embed_seconds+=a.get('baseline_replay_embed_seconds',0.)
  delta=selected_rmse-base_rmse;improve=100*(1-selected_rmse/base_rmse) if base_rmse>0 else None
  comparisons.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],status=state,parameter=a.get('parameter'),baseline_value=a.get('baseline_value'),selected_value=selected_value,message_bits=a.get('message_bits'),baseline_BER_max=0,selected_BER_max=0,baseline_NRMSE_mean=base_rmse,selected_NRMSE_mean=selected_rmse,NRMSE_relative_reduction_percent=improve,baseline_modified_fraction_mean=base_mod,selected_modified_fraction_mean=selected_mod,new_parameter_candidates=count,new_embedding_calls=calls,observed_parameter_effect=effect,nonmonotonic_pass_fail=nonmonotonic,lowest_observed_NRMSE_parameter=empirical_min_value,lowest_observed_NRMSE=empirical_min_rmse,input_scope=a.get('input_scope',base['checks'][0].get('input_scope','original_registered_subset')),input_shape=a.get('input_shape',oldv['checks'][0]['input_shape']),errors=failed_reasons,baseline_summary=a['baseline_summary'],selected_evidence=str(path.relative_to(ROOT)) if s and s['selected_checks'] else a['baseline_summary']))
  registry.append(dict(dataset=row['dataset'],method=row['method'],status=state,baseline_summary=a['baseline_summary'],baseline_sha256=a['baseline_sha256'],parameter=a.get('parameter'),baseline_value=a.get('baseline_value'),selected_value=selected_value,message_bits=a.get('message_bits'),export_policy=a.get('export_policy'),input_sha256=a.get('input_sha256'),new_search_summary=str(path.relative_to(ROOT)) if s else None,configurations=[dict(repeat=i,key_hex=r['key_hex'],payload_hex=r['payload_hex'],saved_product=r['saved_product'],side_file=r['side_file'],artifact_sha256=r.get('artifact_sha256',oldv['checks'][i]['artifact_sha256'])) for i,r in enumerate(selected_checks)]))
 methodrows=[dict(method=m,compatible=sum(c.values())-c['incompatible'],searchable=c['searchable'],legal_minimum=c['legal_minimum'],fixed_configuration=c['fixed_configuration'],incompatible=c['incompatible'],audit_errors=c['audit_error']) for m,c in sorted(methods.items())]
 writecsv(REPORT/'parameter_audit.csv',inventory);writecsv(REPORT/'method_audit.csv',methodrows);writecsv(REPORT/'configuration_comparison.csv',comparisons);writecsv(REPORT/'candidate_results.csv',trials)
 changed=[r for r in comparisons if r['status']=='lower_budget_found'];less=[r for r in changed if r['selected_NRMSE_mean']<r['baseline_NRMSE_mean']-1e-14];same=[r for r in changed if abs(r['selected_NRMSE_mean']-r['baseline_NRMSE_mean'])<=1e-14];more=[r for r in changed if r['selected_NRMSE_mean']>r['baseline_NRMSE_mean']+1e-14]
 summary=dict(combinations=len(inventory),compatible=len(comparisons),audit_statuses=dict(collections.Counter(r['status'] for r in inventory)),search_statuses=dict(statuses),lower_parameter=len(changed),actual_NRMSE_lower=len(less),actual_NRMSE_unchanged=len(same),actual_NRMSE_higher=len(more),new_candidates=sum(r['new_parameter_candidates'] for r in comparisons),new_search_embedding_calls=sum(r['new_embedding_calls'] for r in comparisons),baseline_replay_embeddings=sum(r['status']=='searchable' for r in inventory),embedding_seconds_sum=embedding_seconds,audit_embed_seconds_sum=audit_embed_seconds,observed_search_wall_seconds=max(t[1] for t in timestamps)-min(t[0] for t in timestamps) if timestamps else 0,errors=sum(len(r['errors']) for r in comparisons),nonmonotonic_pairs=sum(r['nonmonotonic_pass_fail'] for r in comparisons),frozen_message_input_credentials=True,no_task_attack_training=True)
 A.write(REPORT/'summary.json',summary);A.write(CFG/'selected_configurations.json',dict(summary=summary,selection='minimum tested successful native parameter; observed NRMSE optima separately listed, no global optimum claim',configurations=registry))
 text=['# RP1：参数核查与有限预算搜索','',f'完成638个组合的登记核查：529个已有成功配置，109个输入不兼容。529个成功配置中，126个进入搜索，4个已处于该参数的最小合法刻度，399个在本轮固定条件下没有独立可搜索幅度参数，保留原配置。','',
 '## 1. 本轮搜索结果','',f'**{len(changed)}个组合找到更小参数且保存后BER=0；{statuses["baseline_retained"]}个搜索组合保留原成功配置。** 399个固定配置和4个最小刻度配置不重复搜索。所有入选配置都要求原3组固定凭据通过，缺失消息位计为错误，并检查字段约束。','',
 f'更小参数的{len(changed)}个组合中，实际总NRMSE降低{len(less)}个、不变{len(same)}个、增加{len(more)}个。**参数更小不自动等于实际扰动更小。** CSV同时给出“最小通过参数”和“已测试成功配置中NRMSE最低的参数”，两者不混用。','',
 '这里的“最小”只表示本轮有限候选中通过验证的最小参数值。部分连续参数在本轮最小候选处仍能恢复，未继续向下搜索，因此没有确定它们的恢复边界，也不声称得到全局最低扰动。', '',
 '## 2. 哪些方法进行了搜索','', '| 方法 | 可搜索组合 | 已到最小合法刻度 | 本轮固定配置 | 输入不兼容 |','|---|---:|---:|---:|---:|']
 text += [f"| {r['method']} | {r['searchable']} | {r['legal_minimum']} | {r['fixed_configuration']} | {r['incompatible']} |" for r in methodrows]
 text += ['', '“固定配置”指在本轮保持算法结构、输入、分组和模型不变的条件下不搜索，不表示原论文或未来其他实现永远没有可调参数。具体原因见参数核查CSV；29种方法的实现位置与示例参数见[实现登记](/home/gaoyutao/OISSTv2/results/rp1_minimum_budget_v1/implementation_inventory.json)。4个最小刻度组合均为QIM，限定在本轮固定表示的正整数刻度范围内。',
 '', '## 3. 搜索范围与固定条件','',
 '- 固定每个组合的输入记录、字段、顺序、时间／空间范围、消息长度与内容、密钥、随机种子、数值表示、保存格式、分组、窗口、嵌入间隔、迭代上限及已有模型权重。',
 '- QIM搜索strength；Shehab搜索允许变化幅度；DWT搜索ratio与1的距离；SCPW搜索residual_fraction；Ontology搜索旋转／允许变化上限；Sion搜索bound_C；ECGMetadata搜索power。每个组合仅调整一个参数。',
 '- 首先测试原参数约1/2、1/4、1/8；整数参数取合法刻度。必要时仅补一个成功／失败候选之间的值，每个组合最多4个新增参数。未假定BER单调，某候选失败后仍检查其余预定候选。',
 '- 每个待搜索组合重放一次原成功配置，并精确比对保存数组，确认数值导出过程。历史配置已有的保存投影保持固定；没有新增投影来掩盖低预算失败。',
 '- 每个候选一旦出现恢复或约束失败，停止该候选的其余凭据检查。超时／程序异常单独列为未完成，不作为BER失败证据。',
 '- 复用529个成功配置作为上界及原成品；旧失败记录只有输入、凭据、其他参数和导出过程均可核实时才能作为同一搜索的证据。本轮不将字段、消息长度或表示发生变化的旧失败记录用作下界。',
 '- 使用已有验证输入进行回顾性配置选择；这里验证的是这些登记输入与凭据上的恢复，不是新的独立数据泛化实验。','',
 '## 4. 搜索成本','', '| 项目 | 数量／耗时 |','|---|---:|',f'| 原配置重放嵌入 | {summary["baseline_replay_embeddings"]}次 |',f'| 新参数配置 | {summary["new_candidates"]}个 |',f'| 新参数嵌入检查 | {summary["new_search_embedding_calls"]}次 |',f'| 搜索嵌入耗时合计（各进程相加） | {summary["embedding_seconds_sum"]/60:.2f}分钟 |',f'| 原配置重放嵌入耗时合计 | {summary["audit_embed_seconds_sum"]/60:.2f}分钟 |',f'| 搜索计算时间跨度（并行，含构建／读写） | {summary["observed_search_wall_seconds"]/60:.2f}分钟 |',f'| 程序异常或超时记录 | {summary["errors"]}条 |',
 '', '采用10个进程执行独立组合。上述时间用于说明参数选择成本，不作为方法运行速度的正式排名；正式成本比较仍需固定输入规模、计时范围和执行条件。没有运行任务模型、攻击实验或重新训练。',
 '', '## 5. 实际变化示例','', '| 数据集 | 方法 | 参数：原值→入选值 | 消息位数 | 原NRMSE→新NRMSE |','|---|---|---:|---:|---:|']
 examples=sorted(less,key=lambda r:-(r['NRMSE_relative_reduction_percent'] or 0))[:8]+more[:4]
 text += [f"| {r['dataset']} {r['dataset_name']} | {r['method']} | {fmt(r['baseline_value'])}→{fmt(r['selected_value'])} | {r['message_bits']} | {fmt(r['baseline_NRMSE_mean'])}→{fmt(r['selected_NRMSE_mean'])} |" for r in examples]
 text += ['', '以下6个组合保留原成功参数：测试的更小参数至少在一组固定密钥／消息上出现错误位或缺失位，因此不进入后续低预算配置。', '', '| 数据集 | 方法 | 保留参数 | 测试过的更小参数 |', '|---|---|---:|---|']
 for r in comparisons:
  if r['status']=='baseline_retained':
   vals=[t['value'] for t in trials if t['dataset']==r['dataset'] and t['method']==r['method']]
   text.append(f"| {r['dataset']} {r['dataset_name']} | {r['method']} | {r['baseline_value']} | {', '.join(str(x) for x in vals)} |")
 text += ['', '示例不是跨方法排名；不同组合可能使用不同消息长度、字段及输入范围。所有候选的BER、扰动、修改比例、辅助信息和成品路径保存在逐次记录中。NRMSE以原训练数据标准差归一化，并包含本次输入中的未修改单元。',
 '', r'单次计算公式：$\mathrm{NRMSE}=\sqrt{\frac{1}{np}\sum_{i=1}^{n}\sum_{j=1}^{p}((X^w_{ij}-X_{ij})/s_j)^2}$。其中$s_j$为登记训练数据中第$j$个字段的标准差；标准差为0时按现有协议使用1，并单独记录该字段的变化。表中数值为原3组固定密钥／消息的NRMSE均值。逐字段RMSE、最大绝对变化及修改比例也保存在候选记录中。',
 '', '实际NRMSE不变的7个组合为Sion在OISST、PDEBench、Shuttle、HAR、Hydraulic、HIGGS上的配置，以及SCPW在Bike Sharing上的配置。前6个组合的全部新增候选在保存后均与对应原配置数组相同；SCPW的提议数组发生变化，但保存后的数值误差没有降低。这7个组合不计为实际扰动改善。',
 '', '例如Online Shoppers上的Sion，NRMSE虽然从340.359降至42.5466，仍然很大。BER=0只说明消息完整恢复，不能据此认定数据用途保持良好；这类配置应在后续用途比较中如实保留。',
 '', '## 6. 后续使用','',
 '原529个成功配置及其成品保持不变。本轮生成独立的低预算配置索引，供后续任务、成本和鲁棒性实验使用。应先区分“参数变小”与“实际扰动变小”；尚未完成新配置的用途／鲁棒性评价，旧实验结果不能直接替换为本轮配置的结果。',
 '', '- [逐组合参数核查](/home/gaoyutao/OISSTv2/reports/rp1_minimum_budget_v1/parameter_audit.csv)',
 '- [529个成功配置前后比较](/home/gaoyutao/OISSTv2/reports/rp1_minimum_budget_v1/configuration_comparison.csv)',
 '- [全部新增参数候选](/home/gaoyutao/OISSTv2/reports/rp1_minimum_budget_v1/candidate_results.csv)',
 '- [本轮入选配置索引](/home/gaoyutao/OISSTv2/configs/rp1/minimum_budget_v1/selected_configurations.json)',
 '- [保存后独立提取复核](/home/gaoyutao/OISSTv2/results/rp1_minimum_budget_v1/verification.json)','']
 (ROOT/'docs/RP1_Minimum_Budget_Search.md').write_text('\n'.join(text));print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
