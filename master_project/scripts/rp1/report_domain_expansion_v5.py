"""Consolidate frozen prior306 rows and174 incremental comparisons, without reruns."""
from pathlib import Path
from collections import Counter
import sys,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import domain_expansion_v5 as run
from scripts.rp1.report_legacy_uniform_v4 import csvwrite,numeric
OUT=run.OUT

def build():
    current=list(run.PRIOR);increment=[];taskrows=[];bydataset=[]
    for did in run.IDS:
        cfg=run.read(run.CONFIG/f'{did}.json')
        for name in cfg['methods']:
            paths=sorted((OUT/'execution'/did/name).glob('*/r*/record.json'));rr=[run.read(p) for p in paths];val=[r for r in rr if r['phase']=='validation' and r['status']=='validation_complete_including_failures'];cal=[r for r in rr if r['phase']=='calibration' and r['status']=='completed'];fail=[r for r in rr if r['status'] in ('incompatible','execution_error')]
            status=fail[0]['status'] if fail else 'complete' if len(rr)==7 and len(val)==3 and len(cal)==3 else 'pending'
            first=next((r for r in rr if 'method_capability' in r),{});row=dict(dataset=did,method=name,status=status,records=len(rr),development_records=sum(r['phase']=='development' and r['status']=='completed' for r in rr),calibration_records=len(cal),validation_records=len(val),detection_pass=sum(r['detection_validation']['detection_checks_pass'] for r in val),presence_separation_pass=sum(r['detection_validation'].get('presence_separation_pass',False) for r in val),field_constraints_pass=sum(r['field_constraints_pass'] for r in val),budget_pass=sum(r['budget_pass'] for r in val),reason=fail[0].get('reason','') if fail else '',method_parameters=first.get('method_parameters'),capability=first.get('method_capability'),information_bits=first.get('information_bits'),original_required=first.get('original_required'),side_bytes=[r['side_bytes'] for r in val],task_metrics=[r['task_metrics'] for r in val],watermark_normalized_rmse=[r['watermark_normalized_rmse'] for r in val],changed_scalar_cells=[r['changed_scalar_cells'] for r in val],changed_input_samples=[r['changed_input_samples'] for r in val],original_task=cfg['phases']['validation']['clean_task'],represented_task=cfg['phases']['validation']['represented_task'],support_cells=cfg['phases']['validation']['support_cells'],records_paths=[str(p.relative_to(ROOT)) for p in paths],protocol='domain-expansion-v5',protocol_path=str((run.CONFIG/f'{did}.json').relative_to(ROOT)),detection_condition='public_fixed_message_separation' if name=='Physics-aware' else 'alternative_public_reference' if name=='ST-Mark' else 'conditional_wrong_key',scope='same per-dataset allowed support/budget; actual scalar/window selection is method-specific; previous version controls remain tagged')
            corrections=run.read(OUT/'metadata_corrections.json')['method_literature_ids']
            if name in corrections and row['capability'] is not None:
                row['capability']=dict(row['capability'],recorded_literature_id=row['capability']['literature_id'],literature_id=corrections[name]['effective'])
                row['identity_metadata_correction']='results/rp1_domain_expansion_v5/metadata_corrections.json; IDs only, no numerical change'
            increment.append(row);current.append(row)
            for r in val:
                before=numeric(cfg['phases']['validation']['represented_task']);raw=numeric(cfg['phases']['validation']['clean_task']);after=numeric(r['task_metrics'])
                for metric,value in after.items():
                    if metric in before:taskrows.append(dict(dataset=did,method=name,repeat=r['repeat'],metric=metric,original=raw.get(metric),represented=before[metric],watermarked=value,watermark_change=value-before[metric],total_change=None if metric not in raw else value-raw[metric],protocol='domain-expansion-v5'))
    assert len(current)==480 and len(increment)==174 and len({(r['dataset'],r['method']) for r in current})==480
    assert current[:306]==run.PRIOR
    for did in run.IDS:
        a,m=run.load(did);rows=[r for r in current if r['dataset']==did]
        bydataset.append(dict(dataset=did,name=m.get('name',did),shape=list(a['values'].shape),complete_methods=sum(r['status']=='complete' for r in rows),incompatible_methods=sum(r['status']=='incompatible' for r in rows),pending_methods=sum(r['status']=='pending' for r in rows),validation_records=sum(r.get('validation_records',0) for r in rows)))
    summary=dict(methods=24,datasets=20,registered_combinations=480,prior_rows_reused=306,new_registered_combinations=174,status_counts=dict(Counter(r['status'] for r in current)),incremental_status_counts=dict(Counter(r['status'] for r in increment)),calibration_records=sum(r.get('calibration_records',0) for r in current),validation_records=sum(r.get('validation_records',0) for r in current),incremental_validation_records=sum(r.get('validation_records',0) for r in increment),detection_pass_records=sum(r.get('detection_pass',0) for r in current),public_fixed_message_presence_separation_records=sum(r.get('presence_separation_pass',0) for r in increment),prior_main_table_sha256=run.sha(ROOT/'results/rp1_legacy_uniform_v4/current_main_table.json'),code_snapshot_sha256=run.sha(OUT/'code_snapshot.json'),scope='Version-tagged consolidated matrix, not identical representation across all versions or universal method ranking')
    for name,rows in [('current_main_table',current),('incremental_main_table',increment),('task_comparison',taskrows),('dataset_coverage',bydataset)]:
        run.write(OUT/f'{name}.json',rows);csvwrite(OUT/f'{name}.csv',rows)
    run.write(OUT/'summary.json',summary)
    methods=[]
    for name in run.NAMES:
        rr=[r for r in current if r['method']==name]
        methods.append(dict(method=name,complete_datasets=sum(r['status']=='complete' for r in rr),incompatible_datasets=sum(r['status']=='incompatible' for r in rr),validation_records=sum(r.get('validation_records',0) for r in rr),detection_pass_records=sum(r.get('detection_pass',0) for r in rr),public_presence_separation_records=sum(r.get('presence_separation_pass',0) for r in rr),scope='Counts are coverage, not universal scientific quality ranking'))
    run.write(OUT/'method_coverage.json',methods);csvwrite(OUT/'method_coverage.csv',methods)
    lines=['# RP1 领域扩展与六项方法补齐 v5','','由旧306行和本批174行合并为24方法×20数据源；旧行原样保留。组合登记、完整执行、检测成功及用途保持分别报告。','','| 项目 | 当前 |','|---|---:|',f"| 完整组合 | {summary['status_counts'].get('complete',0)} |",f"| 当前适配不兼容 | {summary['status_counts'].get('incompatible',0)} |",f"| 待完成 | {summary['status_counts'].get('pending',0)} |",f"| 未解决执行异常 | {summary['status_counts'].get('execution_error',0)} |",f"| 本批正式验证 | {summary['incremental_validation_records']} |",f"| 全局正式验证 | {summary['validation_records']} |",'','## 数据与覆盖','','| 数据集 | 数值输入形状 | 完整方法/24 | 正式验证 |','|---|---|---:|---:|']
    for r in bydataset:lines.append(f"| {r['dataset']} {r['name']} | {'×'.join(map(str,r['shape']))} | {r['complete_methods']}/24 | {r['validation_records']} |")
    lines+=['','## 新领域与实际范围','','- D21：官方801样本、20531基因特征中，只依据训练集方差固定512基因；固定多类别逻辑回归。不能推广为完整转录组、通路或临床用途验证。','- D22：13910条128维化学传感派生特征，按批次1—5/6/7/8—10划分。分类下降包含真实采集漂移，水印额外变化单独对照。','- D23：官方HIGGS文件前100000条模拟事件；保留17个低层连续输入和4个受保护b-tag字段，省略7个派生高层特征。固定线性分类器只是本轮任务基线，不代表该数据集最佳预测能力。','- 新表格允许嵌入量为min(2048,max(16,32768/字段数))条记录，选择由公开行标识哈希冻结；全阶段评分。准备数据量不等于嵌入量。','','## 方法与检测条件','','| 新方法 | 保留机制与适配 | 访问/检测条件 |','|---|---|---|','| HGW | 整数误差直方图移位与恢复；通用范围、等价稀疏直方图；最多16384公开数值位置 | 密钥＋可逆侧信息，64位 |','| Medical-CP | 训练标签IG、弱属性、16粒子×24轮PSO、比例扰动；多类别与完整时间窗口属性 | 64位；侧信息等价于部分Original；不使用评价标签 |','| ST-Mark | 原生2×2模态稳定点、几何签名、QIM；冻结公开特征位置 | 64位；错误公开参考条件诊断，不称私钥验证 |','| DEM-DCT | 原生完整8×8网格、16个中频系数、密钥符号、Original残差提取 | 16位，Original必需；单位权重/完整块替代地形视觉选择，非完整原论文 |','| Physics-aware | 原UNet固定消息架构、训练空间气候参考相关损失、CUDA1500步、整数STE | 固定100位只有1种消息；公开模型区分，不作错误私钥FPR |','| Energy-frequency-NN | 原30步FFT架构、消息与特征损失、CUDA1200步、整数STE | 任意16位，真实连续时间窗，密钥与共享模型 |','','不兼容由实际结构、真实标签或窗口长度决定；不把无序表格拼成时间/空间。Physics在1%工程预算和当前训练日程下的失败只支持该配置结论；一次训练初始化不支持总体训练稳定性。','','## 对照与边界','','每个完整组合1次开发、3次校准、3次验证。其余方法每次99/199组条件负例；ST使用错误公开参考，Physics只作公开固定消息分离，三类结果单列。阈值不使用验证分数选择。','', '原始数据→同表示未水印输入→水印输入逐指标报告；1%训练标准差是工程预算，非科学可用标准。历史v2/v3/v4控制保持原身份，尤其D16旧表示边界问题需要与新增扰动区分，不能把旧控制误差算成水印新增损害。','', '本批无攻击鲁棒性、训练水印后的重新训练性能、完整领域泛化或真实用户容差达标结论。GADEW/Biomedical身份缺口、4生成类及TIN登记类仍在本共同主表外；2项媒体方法维持排除。','','## 文件','','current_main_table.csv/json：480组合；incremental_main_table：新增174；task_comparison：每次验证的原始/表示/水印用途变化；execution：成品、侧信息和检测；training：实际训练及PSO；baselines：未水印对照；summary：机器可读规模。','','项目清理盘点位于../../reports/project_retention_v5/report.md。复算入口：scripts/rp1/verify_domain_expansion_v5.py；汇总不重跑实验。']
    findings=['## 本批结果与反例','','| 新数据 | 原始分类准确率 | 水印新增准确率变化范围（个百分点） | 完整方法 |','|---|---:|---:|---:|']
    for did in run.NEW:
        rr=[r for r in increment if r['dataset']==did and r['status']=='complete'];changes=[r['watermark_change']*100 for r in taskrows if r['dataset']==did and r['metric']=='accuracy']
        if rr and changes:findings.append(f"| {did} | {rr[0]['original_task']['accuracy']:.6f} | {min(changes):+.6f} 至 {max(changes):+.6f} | {len(rr)}/24 |")
    findings+=['','D21三次验证的分类标签准确率均未改变，但log-loss有变化；D22批次漂移的原始误差与水印新增误差不能混淆；D23线性基线较弱且只改部分记录，较小分数变化不能推出所有物理用途保持。','', '新增六方法完整覆盖分别为HGW20、Medical-CP8、ST-Mark3、DEM-DCT2、Physics-aware3、Energy8个数据集。适用条件不同，表中数量不是优劣排名。','']
    cases=[r for r in taskrows if r['dataset']=='D04' and r['method']=='DEM-DCT' and r['repeat']==0 and r['metric'] in ('mhw_membership_changed_fraction','catalog_one_to_one_boundary_changed','candidate_mhw_cell_days')]
    run.write(OUT/'mechanism_case_D04_DEM_DCT.json',dict(dataset='D04',method='DEM-DCT',repeat=0,record='results/rp1_domain_expansion_v5/execution/D04/DEM-DCT/validation/r0/record.json',observed_changes=cases,scope='One registered configuration and repetition; detectable does not imply unchanged event catalog or operational unusability'))
    if cases:
        vals={r['metric']:r['watermark_change'] for r in cases}
        findings+= [f"OISST/DEM-DCT第1次正式验证检测通过，但MHW成员变化比例相对同表示控制增加{vals.get('mhw_membership_changed_fraction',0)*100:.6f}个百分点，一对一事件边界变化数增加{vals.get('catalog_one_to_one_boundary_changed',0):.0f}。这是可检测却改变科学事件的具体案例；不直接判定实际用途不可用。",'']
    findings+=['Energy在Hydraulic的3次检测均通过，OISST为2/3，其余六个已训练来源为0/3；该结果限于各自模型、数据与配置，不能把差异单独归因于数据领域。Physics的公开固定消息检查在本轮3来源均未通过，训练和失败记录完整保留；不推论其原论文方法普遍无效。','']
    lines[lines.index('## 新领域与实际范围'):lines.index('## 新领域与实际范围')]=findings
    lines+=['','元数据勘误：运行记录中Physics与Energy的S02/S03目录ID互换，合并表按范围登记修正，并保留recorded_literature_id；未改变名称、模型、嵌入或检测结果。HIGGS初期来源hash列表包含未读取的中止ZIP，实际来源解释和清理收据一并保留，详见metadata_corrections.json。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,ensure_ascii=False,indent=2));return current,increment,summary
if __name__=='__main__':build()
