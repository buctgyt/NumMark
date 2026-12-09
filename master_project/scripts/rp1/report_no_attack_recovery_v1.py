"""Generate the recovery audit, full configuration table and admission manifest."""
from pathlib import Path
import csv,json,sys,collections,hashlib,shutil
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import no_attack_recovery_v1 as run

REPORT=ROOT/'reports/rp1_no_attack_recovery_v1'
DOC=ROOT/'docs/RP1_No_Attack_Recovery_Audit.md'
LABELS={'zero_ber_original_budget':'原预算内BER=0','zero_ber_wider_budget':'扩大预算后BER=0',
        'paired_recovery_failure':'换回历史密钥／消息后仍失败','paired_budget_failure':'历史密钥／消息下超预算',
        'development_success_validation_failure':'开发成功、验证失败','no_qualified_development_configuration':'尚未找到合格配置'}

def csvwrite(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,keys);w.writeheader()
        w.writerows({k:json.dumps(run.clean(v),ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)

def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    inventory=list(csv.DictReader(run.INVENTORY.open(encoding='utf-8-sig')))
    catalog=list(csv.DictReader((ROOT/'reports/rp1_empirical_figures_v1/01a_overall_ber_data.csv').open(encoding='utf-8-sig')))
    names={r['dataset']:r['dataset_name'] for r in catalog};entries=[];admissions=[];stage_counts=collections.Counter();verified=0
    for row in inventory:
        did,name=row['dataset'],row['method'];folder=run.OUT/'execution'/did/name;first=run.read(folder/'summary.json');chosen=first;selected_folder=folder
        audit=first['audit'];fp=run.OUT/'refinement'/did/name/'summary.json'
        if fp.exists():
            ref=run.read(fp)
            if 'repaired_replay' in ref:audit=ref['repaired_replay']
            if ref['status']=='zero_ber_original_budget' or (ref['status']=='zero_ber_wider_budget' and not chosen['status'].startswith('zero_ber')):
                chosen=ref;selected_folder=fp.parent
        capacity=run.OUT/'refinement'/did/name/'capacity2048_replay/record.json'
        if capacity.exists():audit=run.read(capacity)
        paired_path=run.OUT/'paired_confirmation'/did/name/'verification.json'
        paired=run.read(paired_path) if paired_path.exists() else None
        status=paired['status'] if paired else first['status']
        if status.startswith('zero_ber'):
            assert paired and len(paired['paired'])==3 and len(paired['independent_saved_checks'])==3
            assert all(v['independent_saved_decode_matches'] for v in paired['independent_saved_checks'])
        stages=audit.get('stages',{});before=stages.get('rounded',{}).get('ber');after=stages.get('projected',{}).get('ber')
        if not audit.get('replay_valid'):cause='历史复算未完全一致，不能归因'
        elif after==0:cause='本次复算的历史第一个密钥无误码，其他重复有误码'
        elif before==0 and after>0:cause='整数表示后可恢复，后续约束处理引入误码'
        elif stages.get('native',{}).get('ber')==0 and before and before>0:cause='取整引入误码'
        else:cause='约束处理前已误码，需区分实现、参数、容量和数值表示'
        verified+=bool(audit.get('replay_valid'));stage_counts[cause]+=1
        vals=(paired['paired']+chosen.get('validation',[])) if paired else chosen.get('validation',[])
        bers=[v.get('stages',{}).get('saved_unclipped',{}).get('ber') for v in vals];bers=[v for v in bers if v is not None]
        nr=[v['nrmse'] for v in vals if 'nrmse' in v]
        selected=chosen.get('selected_spec',chosen.get('selected_profile'))
        entry=dict(dataset=did,dataset_name=names.get(did,did),method=name,historical_ber_mean=float(row['ber_mean']),historical_ber_max=float(row['ber_max']),
            replay_exact=audit.get('replay_valid',False),replay_cause=cause,replay_native_ber=stages.get('native',{}).get('ber'),
            replay_rounded_ber=before,replay_projected_ber=after,status=status,status_zh=LABELS.get(status,status),
            selected_configuration=selected,new_ber_min=min(bers) if bers else None,new_ber_max=max(bers) if bers else None,
            new_nrmse_min=min(nr) if nr else None,new_nrmse_max=max(nr) if nr else None,
            original_message_bits=int(row['information_bits']),selection_folder=str(selected_folder.relative_to(ROOT)),
            verification=str(paired_path.relative_to(ROOT)) if paired else '',source_records=json.loads(row['source_records']))
        entries.append(entry)
        if status.startswith('zero_ber'):
            rec=paired['paired'][0]
            assert rec['information_bits']==int(row['information_bits'])
            admissions.append(dict(**entry,actual_parameters=rec['parameters'],original_budget_ticks=rec['original_budget_ticks'],
                wider_budget_ticks=rec['wider_budget_ticks'],max_tick_change=max(max(v['max_change_ticks_by_field']) for v in vals),
                changed_fraction_min=min(v['changed_fraction'] for v in vals),changed_fraction_max=max(v['changed_fraction'] for v in vals),
                full_input_shape=rec['input_shape'],selected_columns=rec.get('selected_columns') or rec['parameters'].get('selected_original_columns'),side_bytes=rec['side_bytes'],
                input_sha256=rec['input_sha256'],new_product_path=str(paired_path.parent.relative_to(ROOT)),
                task_evaluation='not_yet_evaluated_for_this_configuration',robustness='not_yet_evaluated_for_this_configuration'))
    csvwrite(REPORT/'all_combinations.csv',entries);csvwrite(REPORT/'qualified_configurations.csv',admissions)
    method_rows=[]
    for name in sorted({r['method'] for r in catalog}):
        previous=[r for r in catalog if r['method']==name and r['ber_max']!=''];old_zero=sum(float(r['ber_max'])==0 for r in previous)
        subset=[r for r in entries if r['method']==name];ok=[r for r in admissions if r['method']==name]
        method_rows.append(dict(method=name,historical_evaluated_with_ber=len(previous),historical_zero_ber_combinations=old_zero,
            historical_nonzero_combinations=len(subset),new_zero_original_budget=sum(r['status']=='zero_ber_original_budget' for r in ok),
            new_zero_wider_budget=sum(r['status']=='zero_ber_wider_budget' for r in ok),not_resolved=len(subset)-len(ok),
            existing_zero_scope='historical records reused, not re-certified in this run'))
    csvwrite(REPORT/'method_coverage.csv',method_rows)
    counts=collections.Counter(r['status'] for r in entries)
    record_paths=list((run.OUT/'execution').glob('*/*/*/record.json'))+list((run.OUT/'execution').glob('*/*/*/*/record.json'))
    record_paths+=list((run.OUT/'refinement').glob('*/*/*/*/record.json'))+list((run.OUT/'paired_confirmation').glob('*/*/r*/record.json'))
    record_paths=list(set(record_paths));all_records=[run.read(p) for p in record_paths]
    stats=dict(target_combinations=len(entries),datasets=len({r['dataset'] for r in entries}),affected_methods=len({r['method'] for r in entries}),
        exact_historical_replays=verified,status_counts=counts,stage_counts=stage_counts,qualified_methods=len({r['method'] for r in admissions}),
        evaluated_record_files=len(record_paths),successful_embedding_record_files=sum(r.get('status')=='evaluated' for r in all_records),
        independent_saved_decodes=sum(len(run.read(p)['independent_saved_checks']) for p in (run.OUT/'paired_confirmation').glob('*/*/verification.json')),
        limits=['exploratory candidate selection; historical validation inputs already observed','no global guarantee of BER0','new task/attack results required for changed configurations'])
    run.write(REPORT/'summary.json',stats)
    cfg=ROOT/'configs/rp1/no_attack_recovery_v1/qualified_configurations.json'
    run.write(cfg,dict(scope='no-attack recovery-qualified candidates; not replacements for task/attack ranking yet',configurations=admissions))
    snap=run.OUT/'code_snapshots';snap.mkdir(exist_ok=True)
    scripts=['no_attack_recovery_v1.py','no_attack_recovery_refinement_v1.py','verify_no_attack_recovery_v1.py','no_attack_rcv_precision_diagnostic_v1.py',Path(__file__).name]
    for fn in scripts:shutil.copy2(ROOT/'scripts/rp1'/fn,snap/fn)
    run.write(REPORT/'artifact_manifest.json',dict(files={str(p.relative_to(ROOT)):run.sha(p) for p in list(REPORT.glob('*.csv'))+list(snap.glob('*.py'))+[cfg]},
        code_amendment='Refinement added the already-registered Shehab capacity2048 context after its initial setup failure; no baseline source or historical result changed.'))
    good=counts['zero_ber_original_budget'];wide=counts['zero_ber_wider_budget']
    text=f'''# RP1 无攻击恢复正确性核查与可恢复配置

## 1. 本轮结果

核查范围：**{len(entries)}个历史上至少一次BER非零的方法—数据集组合，涉及22个数据集、27种消息／指纹方法。** 不是251种方法。零水印和仅给出检测统计量的方法不强行计算消息BER。

| 结果 | 组合数 | 含义 |
|---|---:|---|
| 原预算内达到BER=0 | {good} | 固定新参数，新的预设密钥／消息和历史密钥／消息均可恢复；字段约束通过 |
| 扩大预算后达到BER=0 | {wide} | 单独登记预算，不能与原预算结果混为同条件比较 |
| 尚未获得通过上述核查的配置 | {len(entries)-good-wide} | 包括容量、优化、数值表示、约束或参数问题；不是已证明算法不适用 |

本轮新增合格配置涉及**{stats['qualified_methods']}种方法**。历史主表另有278个组合记录中的最大BER为0，本轮只复用其登记，未重新认证其全部实现。不能把新配置直接与历史配置相加后宣称正式主表已更新。

历史第一个密钥的逐阶段复算中，**{verified}个组合的最终数组和BER与历史记录完全一致**。其余组合不作严格的历史因果归因。只复算第一个历史密钥来定位阶段，并不表示其余密钥的失败原因已经全部定位。

## 2. 怎样寻找配置

1. 保留原输入记录、原消息长度和原数据类型；不挑选有利密钥，不缩短消息，不使用任务标签选参数。
2. 比较直接嵌入、整数表示、原有约束处理、保存读取后的BER。新增候选不在嵌入后强制裁剪来伪装满足预算；超预算或违反字段约束直接不通过。
3. 优先降低原有嵌入强度或可修改位数、选择允许修改且有边界余量的字段、增加优化搜索。字段选择只使用训练统计量和开发输入；同一配置在验证时保持字段不变。
4. 参数只在开发输入上选择，先优先满足原预算，再比较实际NRMSE。配置固定后检查预先确定的新密钥／消息，随后换回三个历史密钥／消息作配对验证。
5. 从保存文件重新构建检测器并解码，检查文件哈希、恢复位串和CRC（若方法包含CRC）。共完成{stats['independent_saved_decodes']}次独立的保存成品解码核对。

最初70个候选在新密钥／消息下通过，但其中8个换回历史密钥／消息后仍失败，已从合格表移出，未继续针对这些验证失败调参。本文数字采用最终结果。

预算定义：原预算仍为逐字段 `min(10, floor(0.01×训练标准差/量化单位))`，DEM为1米。较大预算单独定义为非恒定字段最多50个量化单位、按5%训练标准差取整且至少1个单位，DEM为5米。**至少1个单位可能超过5%标准差，因此这是含最小量化步长例外的实验预算，不是领域容差。** 不同方法的实际修改范围仍需同时呈现。

## 3. 代表配置与配对结果

下面旧BER是三个历史记录的均值；新BER同时覆盖三个历史消息和三个新的预设消息。方法名称相同不表示参数和修改字段相同。

| 数据集 | 方法 | 旧BER均值 | 新BER最大值 | 新配置的主要变化 | 预算 |
|---|---|---:|---:|---|---|
'''
    examples=[('D12','QIM','量化强度1；只使用允许修改的第5个字段'),('D24','QIM','量化强度1；固定使用第6个字段'),
              ('D24','HGW','只在开发阶段确定的第6个字段嵌入'),('D12','ATBaM-adapted','epsilon从3改为1，只修改最低位'),
              ('D08','SCPW','固定可修改字段；残差修改比例0.001'),('D20','Ontology-guided','固定第8个字段；算法预算16个量化单位')]
    for did,name,change in examples:
        r=next(x for x in admissions if x['dataset']==did and x['method']==name)
        text+=f"| {r['dataset_name']} | {name} | {100*r['historical_ber_mean']:.4f}% | {100*r['new_ber_max']:.4f}% | {change} | {'原预算' if r['status']=='zero_ber_original_budget' else '扩大预算'} |\n"
    text+='''
量化单位按每个字段单独定义，表中的强度1不能解释为所有数据统一改变1个物理单位。新配置的逐字段最大改变量、NRMSE、修改比例、消息长度和辅助信息见完整CSV。

## 4. 当前能够确认什么

**一部分无攻击误码来自适配处理，而不是原算法的恢复能力。** QIM的原嵌入可正确恢复，旧的逐字段裁剪撤销了修改；限制到允许修改的字段并减小强度后，Shuttle和Forest CoverType均在原预算内达到BER=0。

**不能把“增加迭代”当成Shehab的全部修复。** 多个配置从两轮上限改为64／256轮上限后，优化达到网格停止条件，但消息仍恢复错误。还要核查连续优化目标、实际解码统计量、定点表示和分区容量之间的关系。达到优化停止条件不等于正确嵌入消息。

**部分方法仍受消息位置覆盖或输入分组影响。** ATBaM、Li2005部分候选在新消息下正确，却在历史消息下残留误码；Huang的两个配置还出现较大误码。它们没有进入本轮合格配置表。不能据此宣称所有数据上都可恢复，也不能通过挑选密钥消除这些失败。

'''
    rp=run.OUT/'rcv_precision_diagnostic/summary.json'
    if rp.exists():
        rcv=run.read(rp);zero=sum(r['native_continuous_ber']==0 for r in rcv);floatzero=sum(r['native_dtype_float_export_ber']==0 for r in rcv)
        csvwrite(REPORT/'rcv_precision_diagnostic.csv',rcv)
        text+=f'''**RCV需要单独修正数值表示适配。** 对10个现有输入的阶段诊断中，{zero}个连续嵌入结果可正确恢复；强制取整后10个均有误码。保留原数据类型的浮点输出后，{floatzero}个输入恢复为BER=0。这些结果均未满足原预算，只是定位证据，**未计入上述合格配置**；也尚未完成多消息确认。不能把强制整数化导致的错误作为RCV原方法无效的证据。

'''
    text+='| 历史第一个密钥的阶段定位 | 组合数 |\n|---|---:|\n'
    for cause,n in stage_counts.items():text+=f'| {cause} | {n} |\n'
    text+='''
## 5. 如何使用这些结果

- 本轮合格只表示：在登记的输入、消息、字段、预算、数值表示下，无攻击恢复通过。不是用途可用性结论，也不是鲁棒性结论。
- 新配置的输出已保存，可继续进行实验二评价。但**旧配置的下游任务分数、成本和攻击结果不能复制给新配置**。改变修改字段或数值表示后，需重算相应指标。
- 预算扩大和修改字段变化必须在比较表中可见。同一输入、消息长度不意味着实际修改范围相同。
- 本轮参数探索沿用已观察过的验证数据；新密钥验证和历史消息配对能排除部分偶然性，不能称为未见数据集上的泛化验证。
- 剩余组合保留“未定位／未找到配置”的状态，不从主表中删除，也不当作已经证明的方法失效边界。

## 6. 下一步顺序

1. 优先修正**RCV的整数化适配、Shehab的优化与解码配合**；这是目前仍缺少合格可恢复配置的方法级问题。对有限记录中的消息覆盖不足单独检查容量，不靠换密钥获得成功。
2. 对本轮通过的配置直接读取新成品，更新实验二用途影响和实际扰动；按原预算／较大预算、全字段／指定字段分组比较。
3. 实验三只更新Forest CoverType上最终采用的新配置；其他数据集不扩展攻击实验。新的恢复检查未通过之前，不继续做该配置的用途排名或攻击排名。

## 7. 文件

- [全部251个组合及定位结果](../reports/rp1_no_attack_recovery_v1/all_combinations.csv)
- [通过核查的新配置与关键数值](../reports/rp1_no_attack_recovery_v1/qualified_configurations.csv)
- [按方法汇总的覆盖情况](../reports/rp1_no_attack_recovery_v1/method_coverage.csv)
- [可复算配置登记](../configs/rp1/no_attack_recovery_v1/qualified_configurations.json)
- [本轮统计](../reports/rp1_no_attack_recovery_v1/summary.json)
- [逐阶段结果和新成品](../results/rp1_no_attack_recovery_v1/)

历史结果和原始数据均保留；未覆盖或替换原有正式主表。运行中遇到的环境依赖问题、CPU核查以及容量2048输入恢复记录均保留，不把执行错误计为方法失败。
'''
    DOC.write_text(text)
    manifest=REPORT/'artifact_manifest.json';registered=run.read(manifest)
    registered['files'].update({str(p.relative_to(ROOT)):run.sha(p) for p in list(REPORT.glob('*.csv'))+[DOC]})
    run.write(manifest,registered)
    print(json.dumps(run.clean(stats),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
