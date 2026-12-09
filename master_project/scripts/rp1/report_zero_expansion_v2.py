import csv,json,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import zero_expansion_v2 as z
OUT=ROOT/'reports/rp1_zero_expansion_v2'
NAMES={'D08':'Wine','D10':'Beijing Air','D17':'Superconductivity','D19':'CAMELS'}
def dump(path,rs):
 keys=list(dict.fromkeys(k for r in rs for k in r));path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:json.dumps(z.old.clean(v),ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rs)
def run():
 cfg=z.check();rs=[z.read(z.folder(j)/'record.json') for j in cfg['jobs']];assert len(rs)==120
 cases=[];regs=[];groups=defaultdict(list);source={}
 for r in rs:
  path=z.folder(r)/'record.json';source[z.rel(path)]=z.sha(path)
  group='reference' if r['method']=='CanonicalHash' else ('robust_source_verification' if r['method']==z.new.CX else 'fragile_integrity')
  common={k:r[k] for k in ['dataset','method','size','phase','repeat']};common['group']=group
  regs.append(dict(**common,reused=r['reused'],original_unchanged=r['original_unchanged'],registration_seconds=r['registration_seconds'],certificate_bytes=r['certificate_bytes'],
    external_identifier_bits=r['information_bits'],embedded_bits=0,source=z.rel(path),original_required_at_verify=False,receiver_information='certificate, frozen registry hash, key; Cui also stable IDs/column names/candidate payload',
    original_registration=r['source'],original_task_recomputed=False))
  for c in r['outcomes']:
   row=dict(**common,**c,threshold=r['threshold'],certificate_bytes=r['certificate_bytes'],record=z.rel(path));cases.append(row)
   if r['phase']=='validation':groups[r['dataset'],r['method'],r['size'],c['case']].append(row)
 main=[]
 for (d,name,size,case),a in sorted(groups.items()):
  effective=sum(x['effective'] for x in a);r=dict(dataset=d,dataset_name=NAMES[d],method=name,size=size,group=a[0]['group'],case=case,
    repeats=3,effective=effective,accepted=sum(x['accepted'] for x in a),requirement_pass=sum(x['passed'] is True for x in a),
    expected_accept=a[0]['expected_accept'],detection_checks_pass=sum(x.get('detection_checks_pass',False) for x in a) if name==z.new.CX and case in z.CORE else None,
    payload_recovered=sum(x.get('payload_match') is True for x in a) if name==z.new.CX else None,
    threshold=a[0]['threshold'],score_min=min(x['score'] for x in a if x['score'] is not None) if any(x['score'] is not None for x in a) else None,
    score_max=max(x['score'] for x in a if x['score'] is not None) if any(x['score'] is not None for x in a) else None,
    certificate_bytes=[x['certificate_bytes'] for x in a],verify_seconds=[x['seconds'] for x in a],
    original_task='unchanged input, original results reused',processed_task='shared_tasks task_index.json for precision; subset task unsupported',
    limit='3 keys/samples on exposed data; no global FPR or universal-use claim',sources=[x['record'] for x in a])
  if name==z.new.CX:r['interpretation']='通过匹配不等于完整消息恢复；仅CORE含校准后负例检查'
  else:r['interpretation']='精度/抽样导致拒绝是完整性校验预期；内容碰撞接受为失败'
  main.append(r)
 dump(OUT/'registration_table.csv',regs);dump(OUT/'case_results.csv',cases);dump(OUT/'grouped_main_table.csv',main)
 coverage=[]
 existing=list(csv.DictReader((ROOT/'reports/rp1_evidence_completion_v10/main_table.csv').open(encoding='utf-8-sig')))
 for d in sorted({r['dataset'] for r in existing}):
  for m in [z.METHODS[0],z.new.KH,z.new.CX]:
   coverage.append(dict(dataset=d,method=m,status='evaluated_including_failures' if d in z.DATASETS else 'not_evaluated',
    group='robust_source_verification' if m==z.new.CX else 'fragile_integrity',
    support_profiles=[64,512] if m==z.new.CX and d in z.DATASETS else ([64] if d in z.DATASETS else []),
    note='未评价不等于不兼容；Cui主配置512、诊断64',report='reports/rp1_zero_expansion_v2/report.md'))
 dump(OUT/'coverage.csv',coverage);dump(ROOT/'docs/RP1_Zero_Method_Dataset_Coverage_Current.csv',coverage)
 tasks=z.read(z.OUT/'task_index.json');taskrows=[]
 for item in tasks['records']:
  task=z.read(ROOT/item['record']);taskrows.append(dict(**item,processed_metrics=task['processed_metrics'],original_metrics=task['original_metrics'],processing_change_full=task['processing_change_full'],
    processing_change_affected=task['processing_change_affected'],watermark_added_task_change=0.,affected=task['affected'],total=task['total']))
 dump(OUT/'shared_task_results.csv',taskrows)
 audit=z.read(z.OUT/'mechanism_audit.json');dump(OUT/'cui_feature_audit.csv',audit)
 summary=dict(literature_methods=3,new_literature_methods=2,reference_methods=1,datasets=4,literature_dataset_combinations=12,reference_dataset_combinations=4,
  registration_evaluations=120,new_registrations=sum(not r['reused'] for r in rs),reused_registrations=sum(r['reused'] for r in rs),
  challenge_evaluations=len(cases),new_challenge_evaluations=sum(not r['reused'] for r in cases),reused_challenges=sum(r['reused'] for r in cases),
  validation_challenges=sum(r['phase']=='validation' for r in cases),cui_wrong_credential_scores=sum(len(v['trials']) for r in rs if r['nulls'] for v in r['nulls'].values()),
  new_integrity_wrong_key_checks=sum(r['wrong_key']['wrong_keys'] for r in rs if r['wrong_key'] and not r['reused']),
  reused_integrity_wrong_key_checks=sum(r['wrong_key']['wrong_keys'] for r in rs if r['wrong_key'] and r['reused']),
  shared_processing_tasks=tasks['unique_task_evaluations'],task_references=tasks['references'],new_training=0,unmodified_task_recomputations=0,
  direct_embedding_methods_unchanged=25,direct_datasets_unchanged=20,direct_completed_combinations_unchanged=383,
  verification=z.read(z.OUT/'verification.json'))
 z.write(OUT/'summary.json',summary);z.write(OUT/'source_manifest.json',source)
 lines=['# 数值零水印扩展与首轮分组比较（v2）','',
 '## Material Passport','',
 '2026-10-23；本地数值实验。文献核查、两项批量适配、正式分组比较与覆盖更新已完成。两项均为声明适配；没有图像、音频、视频、模型或生成数据水印。实验数据此前已用于benchmark，不称新数据盲测。','',
 '## 当前规模与入口','',
 '**零水印正式文献方法从1项扩为3项，另有1个精确哈希参照，覆盖4个现有数据集。** 直接嵌入仍是25项、20数据源、383已评价组合，零水印不并入383计数。','',
 '| 方法 | 目标 | 本轮状态 |','|---|---|---|',
 '| Camara2014-adapted | 脆弱完整性 | 复用旧3数据源；新增Superconductivity及未做挑战 |',
 '| KhanHusain2013-adapted | 数字/长度/区间统计的完整性校验 | 新增4数据源；没有用全表hash修补特征碰撞 |',
 '| CuiXu2020-adapted | 余数分组/投票/XOR的鲁棒来源核验 | 新增4数据源；512行主配置＋64行诊断配置分开报告 |',
 '| CanonicalHash | 精确内容匹配参照 | 不计文献方法；复用旧结果并补同条件对照 |','',
 '[文献与机制核查](literature_audit.md) · [分组主表](grouped_main_table.csv) · [逐例结果](case_results.csv) · [登记与成本](registration_table.csv) · [覆盖登记](coverage.csv) · [共享任务结果](shared_task_results.csv)。','',
 f"本轮新增{summary['new_registrations']}份登记、复用{summary['reused_registrations']}份；共{len(cases)}次挑战，其中{summary['new_challenge_evaluations']}次新增、{summary['reused_challenges']}次复用。Cui另有{summary['cui_wrong_credential_scores']}个错误凭据/标识分数，完整性方法新增{summary['new_integrity_wrong_key_checks']}次错误密钥核验并复用{summary['reused_integrity_wrong_key_checks']}次。这些是工作量，不是独立样本量。",'',
 '## 完整性组结果','',
 '| 方法（64行） | 原始数据接受 | 同值行重排接受 | 不同数据拒绝 | 列内置换拒绝 | 转置碰撞拒绝 |','|---|---:|---:|---:|---:|---:|']
 for name in [z.METHODS[0],z.new.KH,'CanonicalHash']:
  vals=[]
  for case,accept in [('self',True),('row_reorder',True),('other_data_same_ids',False),('within_column_permutation',False),('transpose_whitebox',False)]:
   a=[r for r in cases if r['phase']=='validation' and r['method']==name and r['case']==case and r['effective']];vals.append(f"{sum(r['accepted']==accept for r in a)}/{len(a)}")
  lines.append('| '+name+' | '+' | '.join(vals)+' |')
 lines+=['',
 'Khan的全局数字/长度/区间统计不记录每个值所在的行：保持数值集合不变的列内置换仍被接受。这是已执行的特征碰撞，不是随机失败。Camara保留矩阵转置特征碰撞。哈希参照能发现这些内容变化，但不能据此声称它能容忍精度处理；三者都要求原值完整。完整性组拒绝有效舍入/抽样属于预期行为。','',
 'Khan本批用HMAC认证统计证书，未复现原文未指定的加密算法，不声称保密。错误密钥拒绝验证认证条件，不能当统计特征足够独特的证据。参考方法CanonicalHash无密钥，其错误密钥项不适用。','',
 '## 鲁棒来源核验组结果','',
 'Cui采用32位外部标识。表内检测通过要求正确匹配、其他数据拒绝及59个错误凭据/标识族的条件上界≤0.05；匹配分数和消息完整恢复另列。阈值只由3份校准登记及5类处理条件的负例决定。','',
 '| 数据集 | 行数 | 冻结阈值 | 原始数据检测 | 2q检测 | 4q检测 | 保留75%检测 | 保留50%检测 | 原始消息恢复 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for d in z.DATASETS:
  for size in [512,64]:
   a=[r for r in main if (r['dataset'],r['method'],r['size'])==(d,z.new.CX,size)];get=lambda c:next(r for r in a if r['case']==c)
   lines.append(f"| {NAMES[d]} | {size} | {get('self')['threshold']:.17g} | "+' | '.join(f"{get(c)['detection_checks_pass']}/3" for c in z.CORE)+f" | {get('self')['payload_recovered']}/3 |")
 lines+=['',
 '**512行主配置在四个数据集均未通过。** 校准负例能取得1.0满分，因此按预登记规则阈值为nextafter(1,+∞)，即略高于1；这表示此条件下没有能分离正负例的阈值，不是程序溢出。正确数据可恢复原始消息，但这不足以支持可靠核验。','',
 '机制证据见[cui_feature_audit.csv](cui_feature_audit.csv)：报告组大小、空组数、特征1比例、其他数据与错误密钥分数。分组内与均值比较再投票可能形成偏向相同比特的特征；相同特征会使外部XOR证书在错误输入/凭据下也恢复相同消息。这里是当前适配与数据上的观察，不是原论文所有配置失效的证明。','',
 '64行配置为预先登记的小样本诊断。其原始数据多数通过，但2q/4q均失败，保留75%仅部分通过。它有较多空组/小组，不能因表现较好就替代512行主配置，更不能由高NC直接宣称鲁棒。阈值不因失败降低，负例未删。','',
 '## 科学任务与避免重复计算','',
 '登记前后原始数组保持不变，所以原始任务直接复用。对1q/2q/4q及float32实际处理，96处引用共享64份固定模型任务输出；水印额外任务变化为0，处理本身的变化另表报告。Wine、Air、Superconductivity、CAMELS使用既有任务定义与冻结模型，没有重新训练。CAMELS输入按原始窗口明确映射到数值记录，不把打散后的行当独立时间序列。','',
 '抽样核验已执行；现有固定预测任务没有登记删除输入后的补值/重新构造规则，因此抽样任务评价标为不支持，不使用不合法的短窗口补出成绩。这不妨碍报告方法的抽样核验失败或通过。无行业容差时只给处理变化，不能宣布科学用途可用。','',
 '## 适用条件与覆盖','',
 '| 需求 | 当前证据支持什么 | 仍不能支持什么 |','|---|---|---|',
 '| 原始数值严格不变 | 三项零水印与哈希参照均不修改输入 | 不自动证明登记可信或所有权成立 |',
 '| 检查任意单元位置变化 | 哈希可作为精确内容参照；Khan和Camara存在已验证碰撞 | 将统计相同视为内容完整 |',
 '| 允许舍入/抽样后的来源核验 | Cui实现与负例协议已运行，适用失败边界已记录 | 本轮尚未得到稳定满足这些条件的鲁棒配置 |',
 '| 跨领域适用 | 四个数据源的声明适配结果 | 原论文全复现、全规模数据或全部20数据集覆盖 |','',
 '当前零水印覆盖表为3文献方法×20已登记数据源：12组合已评价，48组合尚未评价；未评价不等于不兼容。Cui的两个支持范围是配置，不是两种方法。其余候选保持材料缺口或范围排除状态，不虚增计数。','',
 '## 核验、异常和复算','',
 '[核验回执](../../results/rp1_zero_expansion_v2/verification.json)：新增登记/挑战全部重放，旧证书与来源核对；每个Cui配置/处理的最强负例重放，全部已保存负例用于重算判定；64份任务输出核对并选定32份重放。5项单元测试包括原文表2示例、统计碰撞、证书绑定和输入不变。属于本地共享实现复核，不是外部独立审查。','',
 '初次运行因结果记录中的original_unchanged重复字段在校准记录写入时中断，尚未生成阈值或启动验证。已保存原协议和错误日志；执行修订仅修复序列化，不修改适配算法、数据、参数与处理条件。已生成证书复用并保留原协议哈希。','',
 '执行：`scripts/rp1/zero_expansion_v2.py run --workers 4`；核验：`scripts/rp1/verify_zero_expansion_v2.py`；报告：`scripts/rp1/report_zero_expansion_v2.py`。配置位于`configs/rp1/zero_expansion_v2/`。主实验脚本按登记缓存跳过完成项。',
 '本轮适配合同与冻结协议未修改历史allowlist；当前增量登记见同目录method_contracts.json及coverage.csv。','',
 '## 后续缺口','',
 '优先处理鲁棒组的特征区分能力与完整机制候选，先用已有碰撞样例核对机制，再决定是否形成新适配版本；不要直接扩20数据集重复同类失败，也不要为获得成功更改验证阈值。PhiMark完整机制仍待取得。完整性组若扩数据可批量复用接口，但不能把它替代鲁棒组覆盖。','']
 (OUT/'report.md').write_text('\n'.join(lines))
 print(summary,flush=True)
if __name__=='__main__':run()
