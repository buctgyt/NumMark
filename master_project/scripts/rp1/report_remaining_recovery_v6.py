"""Generate explicit message-length groups and per-pair repair evidence."""
from pathlib import Path
import sys,json,csv,collections
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import remaining_recovery_v6 as v
from scripts.rp1.report_all_dataset_recovery_v1 import writecsv,fmt
A=v.audit;REPORT=ROOT/'reports/rp1_remaining_recovery_v6'
NOTES={
 'Sion':'保留分组内统计量搜索；缩短消息增加每位支持的分组数量。',
 'Shehab':'保留分区优化和统计阈值提取；调整分区数、幅度及消息长度。',
 'WATERMILL':'保留同约束组内配对；缩短消息，补足各位支持。',
 'HGW':'启用原算法B配置记录零误差碰撞辅助信息；字段边界内选择真实记录。',
 'SDHSW':'保留平方预测和直方图移动；选择可修改字段／真实二维高程排列，调整分组与消息长度。',
 'RCV':'保留回归及正交高斯补偿；候选接受时检查原数据类型保存后的提取，必要时改选真实参考／目标字段。',
 'SCPW':'保留相关高斯构造与分组；字段范围在候选接受时检查，修复消息长度传递。',
 'Ontology-guided':'保留符号状态约束和圆周均值编码；限制为训练四分位范围内的真实记录，增加搜索上限。',
 'ST-Mark':'真实经纬度转换为局部米制坐标；按实际空间点可覆盖的消息位置设置位数。',
 'Energy-frequency-NN':'原FFT和编码／解码网络重新训练；训练中使用显式幅度和数值边界，短消息配置保留16个网络位置、其余输入固定0。',
 'Dataset-DWT':'保留Haar变换和几何级数量化；选定真实字段，调整量化比例与消息长度，连续字段按原浮点类型保存。',
 'Medical-CP':'保留训练集IG／PSO与比例修改；提取阈值按允许修改量设置，Shuttle显式放宽训练统计约束至1个整数刻度。',
 'SelfID':'保留高位数值分片与低3位编码；参数化消息位数，选择满足字段范围的真实记录。',
 'SensorStream':'保留真实序列的极值、局部标签和多哈希；调整粗分箱宽度，Hydraulic使用更多真实完整周期。',
 'Huang2009-cluster-adapted':'保留聚类、按簇分配消息和奇偶编码；缩短消息。检测仍重新聚类，不传递原始簇标签。',
 'DCT2010-relational-adapted':'保留8×8 DCT系数符号编码；参数化消息长度并实际应用分组大小。',
}

def main():
 baseline=A.read(v.OUT/'starting_matrix.json');lookup={(r['dataset'],r['method']):r for r in v.b.rows()};details=[];groups=collections.defaultdict(list)
 for e in baseline:
  row=lookup[e['dataset'],e['method']];folder=v.v1.output(row);s=A.read(folder/'summary.json')
  if s['status']=='zero_ber':
   verification=A.read(folder/'verification.json');assert verification['status']=='verified' and verification['summary_sha256']==A.sha(folder/'summary.json')
   lengths=set(r['message_bits'] for r in verification['checks']);assert len(lengths)==1;length=next(iter(lengths));groups[length].append((row,verification,s))
  if e['status']!='unresolved':continue
  old=int(row['information_bits']) if row['information_bits'] else None
  if s['status']=='zero_ber':
   vv=verification['checks'];new=length
   details.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],status='verified_zero_ber',original_registered_bits=old,new_bits=new,length_changed=(new!=old),ber_max=0,erased_bits=0,wrong_bits=0,NRMSE_min=min(r['total_nrmse'] for r in vv),NRMSE_max=max(r['total_nrmse'] for r in vv),modified_fraction_min=min(r['modified_fraction'] for r in vv),modified_fraction_max=max(r['modified_fraction'] for r in vv),input_scope=vv[0]['input_scope'],input_shape=vv[0]['input_shape'],selected_spec=s['selected_spec'],max_abs_change_by_field=[r['max_abs_change_by_field'] for r in vv],field_names=vv[0]['field_names'],auxiliary_bytes=[r.get('side_bytes') for r in s['checks']],repair=NOTES.get(row['method'],''),evidence=str((folder/'verification.json').relative_to(ROOT))))
  else:
   files=list((v.OUT/'pairs'/row['dataset']/row['method']).glob('*/summary.json'));latest=max(files,key=lambda f:f.stat().st_mtime_ns) if files else folder/'summary.json'
   details.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],status='unresolved',original_registered_bits=old,new_bits=None,length_changed=None,ber_max=None,erased_bits=None,wrong_bits=None,NRMSE_min=None,NRMSE_max=None,modified_fraction_min=None,modified_fraction_max=None,input_scope=None,input_shape=None,selected_spec=None,max_abs_change_by_field=[],field_names=[],auxiliary_bytes=[],repair='尚未找到所有固定凭据均通过的配置；保留失败结果。',evidence=str(latest.relative_to(ROOT))))
 details.sort(key=lambda r:(r['dataset'],r['method']));writecsv(REPORT/'repaired_pairs.csv',details)
 grouped=[]
 for length,items in sorted(groups.items()):
  grouped.append(dict(message_bits=length,combinations=len(items),methods=len(set(r['method'] for r,_,_ in items)),datasets=len(set(r['dataset'] for r,_,_ in items)),saved_ber_max=max(c['ber'] for _,vv,_ in items for c in vv['checks']),comparison_condition='same bit length is necessary, not sufficient; match input, field/record scope, side information, physical budget before ranking'))
 writecsv(REPORT/'message_length_groups.csv',grouped)
 success=sum(r['status']=='verified_zero_ber' for r in details);same=sum(r['status']=='verified_zero_ber' and not r['length_changed'] for r in details);short=sum(r['status']=='verified_zero_ber' and r['new_bits']<r['original_registered_bits'] for r in details);total=sum(len(x) for x in groups.values())
 summary=dict(original_unresolved=44,newly_verified=success,remaining_unresolved=44-success,total_verified=total,incompatible_unchanged=109,original_artifacts_unchanged=1455,same_registered_message_length=same,shortened_message_length=short,message_length_groups=grouped)
 A.write(REPORT/'summary.json',summary)
 text=['# RP1：剩余44个组合的恢复修复结果','',f'本轮针对原有44个未通过组合，已独立复核 **{success}个**，剩余 **{44-success}个**。完整矩阵现为 **{total}个通过、{44-success}个未完成、109个输入不兼容**。109项不兼容范围保持原样。','',
 '## 1. 本轮结论','',
 f'- 新通过配置中，**{same}个保持原登记消息长度，{short}个缩短消息**。短消息没有替代或删除原消息量的失败记录。',
 '- 每个通过配置都保存数值文件和辅助文件，再由单独程序重新读取与提取；3组固定密钥／消息的完整BER均为0，缺失位计为错误，并通过字段类型、有限数值和上下界检查。',
 '- 新程序还核对：改变用于评分的期望消息，不会改变已提取的消息位。原有1,455份成功成品与109个不兼容项通过哈希核对，未被改写。',
 '- 这里证明的是“登记配置在选定真实输入上的保存后恢复正确性”。使用同一输入反复检查参数，不能据此声称在所有未来输入或所有消息上均正确。',
 '', '## 2. 按消息长度分组','',
 '| 完整消息长度（位） | 通过组合数 | 涉及方法数 | 涉及数据集数 | 保存后BER最大值 |','|---:|---:|---:|---:|---:|']
 text += [f"| {r['message_bits']} | {r['combinations']} | {r['methods']} | {r['datasets']} | 0 |" for r in grouped]
 text += ['', '**分组用于防止不等容量比较，不构成排名。** 即使消息同为16位，输入记录数、实际修改字段、辅助信息、原数据访问和扰动预算仍可能不同。4位或8位恢复成功不能表述为64位恢复成功，也不能默认满足实际身份标识所需的消息长度。',
 '', '## 3. 逐组合结果','', '| 数据集 | 方法 | 原登记→本轮消息位数 | 保存后BER | 总NRMSE范围 | 实际修改比例范围 |','|---|---|---:|---:|---:|---:|']
 for r in details:
  text.append(f"| {r['dataset']} {r['dataset_name']} | {r['method']} | {r['original_registered_bits']}→{r['new_bits'] if r['new_bits'] is not None else '未通过'} | {0 if r['status']=='verified_zero_ber' else '—'} | {fmt(r['NRMSE_min'])}—{fmt(r['NRMSE_max'])} | {fmt(r['modified_fraction_min'])}—{fmt(r['modified_fraction_max'])} |")
 text += ['', 'NRMSE使用原训练数据逐字段标准差归一化，包含此次输入中的未修改单元；修改比例在0—1之间。这些配置没有共同扰动上限，因此不能按本表直接评出“最好方法”。逐字段最大变化、字段名、输入形状、实际辅助文件字节数和完整参数见CSV。',
 '', '## 4. 修改原因与实现边界','', '| 方法 | 处理及边界 |','|---|---|']
 text += [f'| {method} | {NOTES[method]} |' for method in sorted({r['method'] for r in details})]
 text += ['', '以下条件必须保留在后续比较中：','',
 '- **输入范围变化。** 部分基础配置使用更多现有记录、选定字段或满足数值边界的记录；Ontology还选取训练数据四分位范围内的真实记录。它们没有覆盖该数据集的全部记录，配置CSV逐项注明。',
 '- **辅助信息。** HGW的B配置使用额外碰撞信息；Medical-CP保留等价于原值的辅助参数。BER相同不表示辅助信息成本相同。',
 '- **数值表示。** RCV的均值／方差／协方差保持首先成立于连续候选；转回原数据类型后必须重新测量，不能宣称保存后严格相等。',
 '- **神经网络训练。** 使用原FFT、编码器和解码器；新训练只读取训练划分。ERA5最终配置使用全部324条现有训练记录训练，并固定选择真实风速字段；其4位消息配置的其余12个网络输入位置固定为0。',
 '- **任务结果。** 当前只补恢复正确性与扰动证据，没有重跑下游任务、鲁棒性或成本实验。旧实验结果仍对应旧参数，不能直接用来评价本轮配置。',
 '', '## 5. 文件与复核','',
 '- [44个组合明细](/home/gaoyutao/OISSTv2/reports/rp1_remaining_recovery_v6/repaired_pairs.csv)',
 '- [按消息长度分组](/home/gaoyutao/OISSTv2/reports/rp1_remaining_recovery_v6/message_length_groups.csv)',
 '- [全部638个组合](/home/gaoyutao/OISSTv2/reports/rp1_all_dataset_recovery_v1/full_matrix.csv)',
 '- [成功配置与成品索引](/home/gaoyutao/OISSTv2/configs/rp1/all_dataset_recovery_v1/configurations.json)',
 '- [本轮独立提取与文件核对](/home/gaoyutao/OISSTv2/results/rp1_remaining_recovery_v6/verification.json)',
 '', '重新检查本轮成品，不执行嵌入：','', '```bash','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/verify_remaining_recovery_v6.py','```','',
 '下一步应先冻结这些基础配置，再依据实际消息量与修改范围安排共同条件下的用途评价。不要把“成功恢复配置”直接替换进旧排名。','']
 (ROOT/'docs/RP1_Remaining_Recovery_Repair_Report.md').write_text('\n'.join(text))
 print(summary)
if __name__=='__main__':main()
