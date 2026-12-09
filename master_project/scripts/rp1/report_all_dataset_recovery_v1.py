"""Build complete 29x22 recovery report from independently verified artifacts."""
from pathlib import Path
import sys,csv,json,collections,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import all_dataset_recovery_v1 as run
A=run.audit;REPORT=ROOT/'reports/rp1_all_dataset_recovery_v1';CONFIG=ROOT/'configs/rp1/all_dataset_recovery_v1'

def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['dataset','dataset_name','method','reason']);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(A.clean(v),ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})

def link(p,label):return f'[{label}]({ROOT/p})'
def fmt(x):return f'{x:.6g}' if x is not None else '—'
def latest(folder):
    new=ROOT/'results/rp1_remaining_recovery_v6/pairs'/folder.parent.name/folder.name
    files=list(new.glob('*/summary.json'))
    if files:
        f=max(files,key=lambda p:p.stat().st_mtime_ns);return A.read(f),f
    for name in ['capacity_v5/summary.json','spatial_v4/summary.json','precision_v3/summary.json','refinement_v2/summary.json','search.json']:
        if (folder/name).exists():return A.read(folder/name),folder/name
    return A.read(folder/'summary.json'),folder/'summary.json'

def reason(row,record,observations):
    name=row['method'];did=row['dataset']
    if name=='ST-Mark':return '坐标单位修复后仍有消息位置未被真实空间点覆盖；ERA5空间点少，OISST验证子集仍有空消息组。'
    if name=='Energy-frequency-NN':return '已检查原训练模型、放大残差上限和原生浮点输出；当前模型仍有消息错误，尚未证明是单一预算问题。'
    if name=='SensorStream':return '极值历史、消息位置覆盖或有限候选搜索不足；Hydraulic当前输入没有足够可嵌入极值。'
    if any(x.get('decoded',{}).get('ber')==0 and not x.get('field_constraints_pass',False) for x in observations):return '已有BER=0候选，但部分字段越界；不计入有效基础配置。'
    if record.get('checks') and any(x.get('decoded',{}).get('ber',1)>0 for x in record['checks']):return '开发输入曾完整恢复，但验证输入或其他固定密钥仍有错误／缺失位；配置尚未稳定。'
    if name in ('SelfID','SDHSW','HGW','DCT2010-relational-adapted'):return '已扩大真实记录范围或调整分组；当前数值分布、有效分组或消息位置覆盖仍不能保证完整恢复。'
    if name in ('RCV','SCPW','Dataset-DWT'):return '已核查数值表示与保存精度；仍有恢复错误或字段约束冲突，具体剩余原因需继续定位。'
    if name=='Medical-CP':return '保留训练集IG/PSO结果与真实标签；有效修改位置或幅度不足，仍有错误／缺失位。'
    if name=='Huang2009-cluster-adapted':return '聚类与消息分配在验证输入上未保持稳定，恢复失败；需核查聚类分配变化。'
    return '已完成本轮参数候选检查，尚无同时满足完整恢复和字段约束的稳定配置。'

def main():
    rows=run.b.rows();assert len(rows)==638 and len({(r['dataset'],r['method']) for r in rows})==638
    matrix=[];repeats=[];registry=[];method=collections.defaultdict(collections.Counter);datasets=collections.defaultdict(collections.Counter);pending=[];incompat=[]
    for row in rows:
        folder=run.output(row);s=A.read(folder/'summary.json');verified=None;checks=[];source=s.get('configuration_source','');diagnosis='';evidence=folder/'summary.json';single=False
        if s['status']=='zero_ber':
            verified=A.read(folder/'verification.json');assert verified['status']=='verified' and verified['summary_sha256']==A.sha(folder/'summary.json')
            assert len(verified['checks'])==3 and all(c['ber']==0 and c['field_constraints_pass'] for c in verified['checks']);status='verified_zero_ber';checks=verified['checks']
            registry.append(dict(dataset=row['dataset'],method=row['method'],summary_path=str((folder/'summary.json').relative_to(ROOT)),summary_sha256=A.sha(folder/'summary.json'),verification_path=str((folder/'verification.json').relative_to(ROOT)),verification_sha256=A.sha(folder/'verification.json'),configuration_source=source,selected_spec=s.get('selected_spec'),configurations=[dict(repeat=i,key_hex=c['key_hex'],payload_hex=c['payload_hex'],parameters=c.get('parameters',{}),saved_product=c['saved_product'],side_file=c['side_file'],artifact_sha256=checks[i]['artifact_sha256']) for i,c in enumerate(s['checks'])]))
            for i,(r,c) in enumerate(zip(s['checks'],checks)):
                repeats.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],repeat=i,ber=0,message_bits=c['message_bits'],input_scope=c['input_scope'],input_shape=c['input_shape'],total_nrmse=c['total_nrmse'],modified_fraction=c['modified_fraction'],max_abs_change_by_field=c['max_abs_change_by_field'],field_names=c['field_names'],parameters=r.get('parameters',{}),side_bytes=r.get('side_bytes'),saved_product=c['saved_product'],side_file=c['side_file']))
        elif s['status']=='requires_input_adaptation':
            status='incompatible_registered_input';diagnosis=s['reason'];incompat.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],reason=diagnosis,evidence=str(evidence.relative_to(ROOT))))
        else:
            status='unresolved';last,evidence=latest(folder);obs=[A.read(f) for f in folder.rglob('record.json')]
            single=any(x.get('phase')=='validation' and run.qualified(x) for x in obs)
            diagnosis=reason(row,last,obs)
            available=[x for x in last.get('checks',[]) if x.get('decoded',{}).get('ber') is not None]
            values=[x['decoded']['ber'] for x in available] or [x['ber'] for x in last.get('development',[]) if x.get('ber') is not None]
            pending.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],reason=diagnosis,last_ber_min=min(values) if values else None,last_ber_max=max(values) if values else None,ber_scope='validation' if available else 'development',has_single_saved_validation_zero=single,evidence=str(evidence.relative_to(ROOT))))
        method[row['method']][status]+=1;datasets[row['dataset']][status]+=1
        matrix.append(dict(dataset=row['dataset'],dataset_name=row['dataset_name'],method=row['method'],status=status,historical_ber_max=row['ber_max'],saved_ber_max=0 if checks else None,message_bits=sorted({c['message_bits'] for c in checks}),input_shapes=[c['input_shape'] for c in checks[:1]],input_scopes=sorted({c['input_scope'] for c in checks}),total_nrmse_min=min([c['total_nrmse'] for c in checks],default=None),total_nrmse_max=max([c['total_nrmse'] for c in checks],default=None),modified_fraction_min=min([c['modified_fraction'] for c in checks],default=None),modified_fraction_max=max([c['modified_fraction'] for c in checks],default=None),has_single_validation_zero_if_unresolved=single,reason=diagnosis,configuration_source=source,evidence=str(evidence.relative_to(ROOT))))
    counts=collections.Counter(r['status'] for r in matrix);assert sum(counts.values())==638
    writecsv(REPORT/'full_matrix.csv',matrix);writecsv(REPORT/'per_repeat_distortion.csv',repeats);writecsv(REPORT/'unresolved.csv',pending);writecsv(REPORT/'incompatible_inputs.csv',incompat)
    mrows=[dict(method=n,zero_ber=c['verified_zero_ber'],incompatible=c['incompatible_registered_input'],unresolved=c['unresolved']) for n,c in sorted(method.items())];writecsv(REPORT/'method_coverage.csv',mrows)
    drows=[dict(dataset=n,dataset_name=next(r['dataset_name'] for r in rows if r['dataset']==n),zero_ber=c['verified_zero_ber'],incompatible=c['incompatible_registered_input'],unresolved=c['unresolved']) for n,c in sorted(datasets.items())];writecsv(REPORT/'dataset_coverage.csv',drows)
    wide=[dict(method=n,**{d:next(r['status'] for r in matrix if r['method']==n and r['dataset']==d) for d in sorted(datasets)}) for n in sorted(method)];writecsv(REPORT/'matrix_wide.csv',wide)
    paths=set()
    for directory in ['src/watermark','SciWaterBench','scripts/rp1']:
        paths.update((ROOT/directory).rglob('*.py'))
    code={str(p.relative_to(ROOT)):A.sha(p) for p in sorted(paths)}
    A.write(CONFIG/'configurations.json',dict(target_pairs=638,verified_pairs=len(registry),saved_checks=len(repeats),scope='29 message/fingerprint methods x22 datasets; preserves registered input mechanisms',verification_script='scripts/rp1/verify_all_dataset_recovery_v1.py',methods=registry))
    A.write(CONFIG/'protocol.json',dict(counts=dict(counts),methods=29,datasets=22,message_length_policy='user authorized variable information length, explicitly grouped, no equal-capacity ranking across lengths',user_boundary='keep original mechanisms; list incompatible inputs; do not fabricate time, coordinates, physical fields or labels',qualification='all3 fixed validation credentials: saved full-message BER0, erasures counted as errors, CRC when present, field constraints',search='exploratory retrospective repairs and repeated data, not unbiased generalization assessment; first development-qualifying profile; capacity_v5 uses3 development credentials',distortion='raw input to saved native dtype, per-field physical changes and training-SD-normalized RMSE; budgets differ; no optimality claim',input_scope='some capacity profiles use full existing real data including original training/test partitions; no independent test claim; never duplicate rows',old_results='historical task/cost/robustness results remain unchanged and do not apply automatically to new configurations',code_sha256=code))
    n=counts['verified_zero_ber'];bad=counts['unresolved'];inc=counts['incompatible_registered_input'];complete=[r['method'] for r in mrows if r['zero_ber']==22]
    text=['# RP1：29种方法×22个数据集的保存后恢复配置','',f'本次按完整 **638个组合** 核查，而非每种方法只选择一个数据集。结果：**{n}个组合通过，{bad}个可运行组合尚未完成，{inc}个组合与当前登记输入不兼容。** 是否已覆盖全部兼容组合，以本表剩余数为准；通过仅限登记配置和实际输入。','',
       '按用户最新确认，保留方法机制，缺少真实时间序列、空间坐标、物理字段或分类标签的组合明确列出；不构造这些信息，也不以另一算法替代。这里的“不兼容”针对当前已登记输入，不等于该数据集的所有原始版本永远不能使用该方法。','',
       '## 1. 结果如何判定','',
       '- 每个通过组合包含一套确定的算法参数与输入范围，使用3组预先确定的密钥／消息。重新读取保存文件和辅助文件后，完整消息BER均为0；未恢复位计为错误，有CRC时同时要求CRC通过。',
       '- 同时重新检查数值有限、字段上下界和整数类型约束。BER为0但字段越界的配置不计入通过数。',
       '- 保存后检查指实际NPZ数值文件与JSON辅助文件的读写；没有把其他文件格式的数值截断或舍入视为已经验证。',
       '- 本轮复用既有结果、修复参数传递和数值表示、扩大必要的真实输入范围。参数有回顾性调整，结果是基础恢复正确性检查，不是未见数据上的泛化结论。',
       ('- 未完成组合中的单次成功不计为整组通过；完整记录见未完成表。' if bad else '- 当前兼容组合均有通过配置；各配置此前失败的检查记录仍保留，没有挑选成功密钥替代整组结果。'),
       '- 没有新增数据集，没有复制记录凑容量，没有将真实行顺序冒充时间，没有重新训练下游任务模型。',
       '',f'独立读取并提取成功成品共 **{len(repeats)}份**，文件哈希、输入哈希（记录可用时）、恢复结果和字段约束均复核。',
       '', '## 2. 按方法汇总','', '| 方法 | 已取得保存后BER=0配置的数据集数 | 当前输入不兼容 | 尚未完成 |','|---|---:|---:|---:|']
    text += [f"| {r['method']} | {r['zero_ber']} | {r['incompatible']} | {r['unresolved']} |" for r in mrows]
    text += ['',f'其中 **{len(complete)}种方法覆盖全部22个数据集**：'+ '、'.join(complete)+'。', '', '## 3. 按数据集汇总','', '| 数据集 | 通过方法数 | 输入不兼容 | 尚未完成 |','|---|---:|---:|---:|']
    text += [f"| {r['dataset']} {r['dataset_name']} | {r['zero_ber']} | {r['incompatible']} | {r['unresolved']} |" for r in drows]
    text += ['', '## 4. 本轮已修复的具体问题','',
       '| 问题 | 本轮处理 | 结果边界 |','|---|---|---|',
       '| 输入子集不足以覆盖消息位置 | 对必要组合使用更多现有真实记录；小数据集可使用完整现有输入作容量检查 | 未增加、复制观测；完整数据模式不再称为独立测试 |',
       '| 未修改字段也被重新量化 | 新适配仅导出实际改变的单元，其余值保留原数据 | 保存后仍重新提取并检查字段约束 |',
       '| Sion的数值边界未传入内部搜索 | 向每字段的候选搜索传递上下界，调整分组和搜索参数 | 结果见本轮修复报告，按实际消息量分组 |',
       '| Ontology每次只改一个整数刻度，但最多64轮 | 显式增加迭代上限并记录允许变化范围 | 保留状态约束与圆周均值检测；本轮允许缩短消息并明确输入范围 |',
       '| DCT2010的组大小参数没有作用 | 使配置的组大小实际控制分组，补足可用记录 | D13、D21已取得16位配置；不与64位直接比较 |',
       '| DWT、RCV等连续计算被整数转换破坏 | 对适用字段测试原生浮点保存，整数属性仍按整数导出 | 连续输出并不自动解决所有字段约束和恢复问题 |',
       '| ST-Mark经纬度取两位小数造成坐标合并 | 用真实经纬度计算局部米制坐标，再采用原有两位小数几何编码 | OISST采用32位、ERA5采用4位通过；原64位失败仍保留 |',
       '', '## 5. 基础恢复配置的实际代价','',
       '这些配置的目标是检查完整恢复，**不是最小扰动配置，也不是统一预算排名**。新配置可能改变选取字段、记录数、分组、迭代上限、允许变化量、数值表示或消息量。每个组合的完整参数都保存在配置文件中，消息量按实际值记录；既有短消息适配未被冒称为64位消息。',
       '', '报告以原始数据X和保存后数据Y计算总变化：',
       '', r'$$\mathrm{BER}=\frac{1}{L}\sum_{k=1}^{L}\mathbf1[\hat w_k\ne w_k],\qquad \mathrm{NRMSE}_{total}=\sqrt{\frac{1}{nd}\sum_{i,j}\left(\frac{Y_{ij}-X_{ij}}{\sigma_j}\right)^2}$$',
       '', r'$$f_{modify}=\frac{\#\{(i,j):Y_{ij}\ne X_{ij}\}}{nd},\qquad\Delta_{max,j}=\max_i|Y_{ij}-X_{ij}|.$$','',
       'σ为原训练数据的逐字段标准差。零方差字段的分母取1，仅用于数值计算，不是用途容差。NRMSE包含本次完整输入的未修改字段；最大变化量逐字段保存，不能把不同物理单位的最大值直接排名。不同来源历史记录的nrmse定义可能不同，统一表已重新按原始数据计算total_nrmse。',
       '', '例如，DEM上的ST-Mark新配置保存后BER为0，但最大高程变化达到20米，不能据此宣称满足原来的1米预算。恢复正确与扰动合适是两个不同问题。', '',
       '部分容量配置使用原有完整数据，包括原训练／测试划分；这仅证明给定真实输入上可以正确恢复。用于后续任务或鲁棒性比较时，必须重新确定共同输入、消息量与预算，不能直接把这些配置接到旧任务结果上。','',
       '## 6. 尚未完成的组合','', '| 数据集 | 方法 | 最新检查BER范围 | 检查输入 | 已观察到的问题 |','|---|---|---:|---|---|']
    for r in pending:text.append(f"| {r['dataset']} | {r['method']} | {fmt(r['last_ber_min'])}—{fmt(r['last_ber_max'])} | {'验证' if r['ber_scope']=='validation' else '开发'} | {r['reason']} |")
    text += ['', ('表中范围来自最近一组候选检查，包含失败；不是攻击后BER，也不是最优参数的误码率。' if bad else '本轮没有剩余未完成的兼容组合。109个当前输入不兼容项单独登记，未将其计为恢复成功。'),
       '', '## 7. 后续处理顺序','',
       '1. 本轮新增修复、消息长度分组、实际扰动和实现边界，见 [剩余组合修复报告](/home/gaoyutao/OISSTv2/docs/RP1_Remaining_Recovery_Repair_Report.md)。',
       '2. 将基础配置用于正式比较前，按消息量、输入范围、辅助信息和扰动预算分组；旧任务与鲁棒性结果不自动迁移到新配置。',
       '3. 不再为通过项重复搜索参数。若仍有未完成项，单独保留实现、数值表示或容量限制的证据。',
       '4. 保留109个不兼容项的输入依据，不构造虚假的时间、坐标、字段或标签。',
       '', '## 8. 文件与复算','',
       '- '+link('reports/rp1_all_dataset_recovery_v1/full_matrix.csv','完整638组合结果与参数来源')+'。',
       '- '+link('reports/rp1_all_dataset_recovery_v1/matrix_wide.csv','29行×22列状态矩阵')+'。',
       '- '+link('configs/rp1/all_dataset_recovery_v1/configurations.json','成功配置：参数、密钥、消息、成品、辅助文件与校验值')+'。',
       '- '+link('reports/rp1_all_dataset_recovery_v1/per_repeat_distortion.csv','逐份成品：BER、原始输入总NRMSE、修改比例、逐字段最大变化')+'。',
       '- '+link('reports/rp1_all_dataset_recovery_v1/unresolved.csv',f'{len(pending)}个未完成组合及证据')+'。',
       '- '+link('reports/rp1_all_dataset_recovery_v1/incompatible_inputs.csv','109个输入不兼容组合与依据')+'。',
       '- '+link('results/rp1_all_dataset_recovery_v1/verification.json','独立提取复核结果')+'。',
       '- '+link('configs/rp1/all_dataset_recovery_v1/protocol.json','检查规则与代码校验值')+'。',
       '', '重新读取成功配置并提取，不重新嵌入：','', '```bash','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/rp1/verify_all_dataset_recovery_v1.py','```','',
       '历史结果未被删除或改成新结果。前一份逐方法基础配置文档仍表示“每方法一个成功输入”；本文件才对应本轮全数据集范围。','']
    (ROOT/'docs/RP1_All_Datasets_Recovery_Configurations.md').write_text('\n'.join(text))
    A.write(REPORT/'summary.json',dict(counts=dict(counts),saved_checks=len(repeats),all22_methods=complete,unresolved_with_at_least_one_saved_validation_zero=sum(r['has_single_saved_validation_zero'] for r in pending)))
    print(dict(counts),len(repeats),'saved checks','complete methods',len(complete))
if __name__=='__main__':main()
