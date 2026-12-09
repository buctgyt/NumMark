from pathlib import Path
from collections import Counter
import csv,hashlib,json,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
source=ROOT/'results/rp1_legacy_uniform_v4/current_main_table.json'
rows=json.loads(source.read_text());scope_path=ROOT/'configs/rp1/numerical_scope_v1/method_scope.json';scope=json.loads(scope_path.read_text())
inv=json.loads((ROOT/'results/rp1_scientific_expansion_v3/reports/dataset_inventory.json').read_text());inv={r['dataset']:r for r in inv}
info={
'D01':('信用卡违约','金融','表格','违约分类'),
'D03':('Bike Sharing','交通','表格','租赁量预测（滞后特征表）'),
'D04':('OISST','海洋','时空网格','MHW/DHW与事件目录'),
'D07':('PDEBench','流体仿真','时空网格','固定POD重建'),
'D08':('Wine Quality','理化与质量','表格','质量回归'),
'D09':('Household Power','电力','时序','用电预测'),
'D10':('Beijing Air','大气环境','时序','PM2.5预测'),
'D11':('Online Shoppers','电商','表格','购买分类'),
'D12':('Statlog Shuttle','航天遥测','表格','状态分类'),
'D13':('Concrete','土木材料','表格','抗压强度回归'),
'D14':('HAR','运动传感','时序','活动分类'),
'D15':('Hydraulic','工业监测','时序','冷却状态分类'),
'D16':('Appliances','建筑能耗','时序','用电预测'),
'D17':('Superconductivity','材料','表格','临界温度回归'),
'D18':('ERA5','气象','时空网格','下一6小时温度预测'),
'D19':('CAMELS-US','水文','时序','下一日流量预测'),
'D20':('PTB-XL','生理信号','时序','五类多标签分类'),
}
limits={'D03':'派生表；同一原始小时的不同副本可能独立修改','D04':'准备932格点×4年度；验证932个格点年度窗口，每窗口464天、365天评分；非全球SST','D07':'16轨迹×8帧，固定采样64×64网格；非全512×512','D09':'原始精确整点采样，非全部分钟数据','D10':'2015年12站完整数值记录','D12':'验证14500行评分，其中2048行允许嵌入；时间字段受保护','D16':'验证2961输入行对应2955评分目标','D17':'验证3200行评分，其中2048行允许嵌入；元素数量字段受保护','D18':'欧洲4×4区域、2014—2018；非全球','D19':'18预选流域，验证实际17流域','D20':'21799准备记录，21388可评分；验证仅256/2158条允许嵌入'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def shape(p):
 with zipfile.ZipFile(p) as z:
  with z.open('values.npy') as f:
   version=np.lib.format.read_magic(f)
   return list((np.lib.format.read_array_header_1_0(f) if version==(1,0) else np.lib.format.read_array_header_2_0(f))[0])
v2=json.loads((ROOT/'configs/rp1/numerical_methods_v2/protocol.json').read_text());v2={d['id']:d for d in v2['datasets']}
items=[];methods=sorted({r['method'] for r in rows})
assert len(methods)==18 and len(rows)==306 and len(info)==17
for did in sorted(info):
 group=[r for r in rows if r['dataset']==did];assert len(group)==18 and len({r['method'] for r in group})==18
 if did in ('D01','D03','D04','D07','D08','D09','D10'):
  folder=ROOT/'data/derived/legacy_uniform_v4'/did
 else:folder=(ROOT/inv[did]['data_or_protocol']).parent
 dims=shape(folder/'prepared.npz');first=group[0]
 if did in v2 and did in ('D11','D12','D13','D17'):
  phase=v2[did]['phases']['validation'];support=phase.get('support_samples',len(phase['support_indices']))
  expose=next(r for r in group if r['status']=='complete').get('review_exposure',[{}])[0];scoring=int(expose['full_task_samples'])
 else:
  cfg=json.loads((ROOT/first['protocol_path']).read_text());phase=cfg['phases']['validation'];support=phase['support_samples'];scoring=phase['phase_eligible_samples']
 name,domain,structure,task=info[did]
 items.append(dict(dataset=did,name=name,domain=domain,structure=structure,prepared_shape=dims,prepared_scale='×'.join(map(str,dims)),task=task,
 complete_methods=sum(r['status']=='complete' for r in group),incompatible_methods=sum(r['status']=='incompatible' for r in group),
 validation_records=sum(r.get('validation_records',0) for r in group),validation_support_leading_units=support,validation_eligible_task_units=scoring,
 support_note='允许嵌入范围不等于实际修改量；ERA5每时间块评分16个位置',scope_note=limits.get(did,'仅列数值输入；受保护字段、标签与目标变量不参与嵌入'),
 prepared_file=str((folder/'prepared.npz').relative_to(ROOT)),protocols=sorted({r.get('protocol','') for r in group})))
summary=dict(date='2026-10-23',literature_registry=33,in_scope_entries=31,paper_entries=30,mechanism_references=1,common_panel_methods=18,
 sources=17,registered_pairs=306,status_counts=dict(Counter(r['status'] for r in rows)),complete_pair_coverage=284/306,
 calibration_records=sum(r.get('calibration_records',0) for r in rows),validation_records=sum(r.get('validation_records',0) for r in rows),
 current_table_referenced_execution_records=sum(r.get('records',0) for r in rows),detection_pass_records=sum(r.get('detection_pass',0) for r in rows),
 all_three_detection_combinations=sum(r.get('detection_pass')==3 and r['status']=='complete' for r in rows),structure_counts=dict(Counter(r['structure'] for r in items)),
 complete_pair_repeat_policy=dict(development=1,calibration=3,validation=3),source_table=str(source.relative_to(ROOT)),source_sha256=sha(source),scope_registry_sha256=sha(scope_path))
assert summary['status_counts']=={'complete':284,'incompatible':22} and summary['validation_records']==852 and summary['calibration_records']==852
for name,obj in [('summary',summary),('datasets',items),('methods',methods)]: (OUT/f'{name}.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
with (OUT/'datasets.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
lines=['# RP1 实验规模总览','', '统计日期：2026-10-23。只统计当前306组合主表；不累计历史版本、被替代适配、重复密钥为新数据源。旧封存文件保持不变。','',
'## 规模汇总','', '| 项目 | 当前规模 | 口径 |','|---|---:|---|',
'| 原文献/机制登记 | 33 | 含已排除条目，不是已完成baseline数 |',
'| 当前范围内登记 | 31 | 30项论文条目＋1项QIM通用机制参照 |',
'| 当前统一接口方法 | 18 | 适配实现，包含QIM；不声称逐论文完整复现 |',
'| 独立数据源 | 17 | 不按红白酒、年份、站点、密钥或版本重复计数 |',
'| 数据结构 | 表格7、时序7、规则时空网格3 | 领域、结构、用途分别登记 |',
'| 方法—数据源组合 | 306 | 18×17，完整登记 |',
'| 完整执行组合 | 284（92.8%） | 每组合1次开发＋3次校准＋3次验证 |',
'| 当前条件不兼容组合 | 22 | 输入结构或容量限制；不当成完成实验 |',
'| 校准 / 正式验证 | 852 / 852 | 当前主表全局口径，345仅是最近一批验证 |',
'| 完整配置阶段执行数 | 1988 | 284×7，不含不兼容终止尝试 |',
'| 当前主表关联记录 | 2011 | 含不兼容的阶段记录，非2011个独立实验配置 |',
'| 检测检查通过 | 383/852 | 119个组合三次均通过；不等于用途适用数 |','',
'## 数据集规模','', '准备规模为数值输入数组形状，包含训练、开发、校准、验证；不等于每次全量嵌入。连续时序与独立窗口均归时序，网格保持物理坐标。','',
'| ID | 数据 | 领域 | 结构 | 已准备数值输入 | 任务 | 完整方法/18 | 正式验证 |','|---|---|---|---|---|---|---:|---:|']
for r in items:lines.append(f"| {r['dataset']} | {r['name']} | {r['domain']} | {r['structure']} | {r['prepared_scale']} | {r['task']} | {r['complete_methods']}/18 | {r['validation_records']} |")
lines += ['', '## 允许嵌入范围与评分范围','', '| ID | 验证允许范围（第一维单位） | 验证可评分单位 | 范围说明 |','|---|---:|---:|---|']
for r in items:lines.append(f"| {r['dataset']} | {r['validation_support_leading_units']} | {r['validation_eligible_task_units']} | {r['scope_note']} |")
lines+=['', 'ERA5第一维是时间块，每块16个位置预测，验证实际2592个位置评分。D04单位为格点年度窗口，每窗口365评分日。PDEBench单位为轨迹，在固定未观测位置评分。表中允许范围与实际改变记录/数值数不同；实际修改量见原主表。','',
'## 当前方法','', '、'.join(methods)+'。','',
'范围内未进入本共同主表的13项：8项数据修改方法（GADEW、HGW、ST-Mark、Physics-aware、Energy-frequency-NN、Biomedical-SVDD、Medical-CP、DEM-DCT），4项生成/选择类（TabWak、MUSE、TableMark、TimeWak），1项登记类（TIN-DEM-zero）。这些项有历史实现/局部结果不等于当前统一比较完成，且需要按操作协议分别接入。','',
'## 是否达到要求','',
'数量判断：按此前16—20个独立数据源的工程规划，17个已达到；306组合均已有终态，284个完整流程构成当前基础比较矩阵。16—20不是导师给定硬门槛，也不是会议统一学术标准。','',
'范围判断：当前主表18项尚未覆盖范围内31项全部登记；不能对外称33项baseline已统一完成。数据修改、生成、登记三类按操作协议分别设计，不要求强行填成完全相同的31×17矩阵。','',
'深度判断：当前主表主要是固定任务和单档预算，v2/v3/v4/v4b存在表示、支持范围、任务适配差异。历史局部参数与处理实验应另列；尚不能把它们视为306组合均完成参数扫描和攻击评估。Shuttle和CAMELS等任务基线存在已登记局限，区域/流域/年份/采样范围也限制推广。','',
'结论：基础规模目标已达到，已经可以组织跨数据集主结果；完整方法覆盖和论文配套实证仍需补齐。优先扩展剩余数据修改方法，并对代表配置安排参数权衡和常见数据处理验证；新增数据源由明确结构或用途缺口决定。','',
'## 依据与复算','',
'[当前306组合主表](../results/rp1_legacy_uniform_v4/current_main_table.csv) · [当前研究入口](RP1_Current_Research_Status_v4.md) · [规模机器可读表](../results/rp1_experiment_scale_20261023/datasets.csv)。','',
'复算：`.venv/bin/python results/rp1_experiment_scale_20261023/build.py`。本表读取当前主表、纳入范围登记、冻结配置与prepared数组头信息，不重新运行嵌入或任务模型。']
(ROOT/'docs/RP1_Experiment_Scale_Snapshot_2026-10-23.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
