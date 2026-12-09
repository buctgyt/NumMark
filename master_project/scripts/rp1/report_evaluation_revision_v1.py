"""Publish bounded science extension and the next experiment design, without runs."""
from pathlib import Path
from collections import defaultdict, Counter
import json
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.rp1 import evaluation_revision_v1 as b
R=b.REPORT;O=b.OUT


def write_text(p,s):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)


def scientific_summary():
    data=b.rows(R/'scientific_metrics.csv');artifacts=b.read(O/'scientific_artifacts.json');out=[]
    for did,name in sorted({(r['dataset'],r['method']) for r in artifacts}):
        rr=[r for r in artifacts if r['dataset']==did and r['method']==name]
        mm=[r for r in data if r['dataset']==did and r['method']==name and r['contrast']=='watermark']
        row=dict(dataset=did,method=name,records=3,detection_pass=sum(r['detection_pass'] for r in rr),
            full_message=sum(bool(r['full_message']) for r in rr) if rr[0]['information_bits'] else None,field_pass=sum(bool(r['field_pass']) for r in rr),
            budget_pass=sum(bool(r['budget_pass']) for r in rr),support_samples=rr[0]['support_samples'],
            full_samples=rr[0]['full_samples'],information_bits=rr[0]['information_bits'],
            side_bytes=[r['side_bytes'] for r in rr],comparison_group=rr[0]['comparison_group'],
            existing_full_task_delta=[r['full_task_watermark_delta'] for r in rr],
            application_verdict='not_assigned_no_registered_tolerance')
        for scope in ['full_validation','embedding_support']:
            vals={}
            for metric in sorted({r['metric'] for r in mm}):
                v=sorted([r for r in mm if r['scope']==scope and r['metric']==metric],key=lambda x:int(x['repeat']))
                vals[metric]=dict(rmse=[float(r['rmse']) for r in v],max_abs=[float(r['max_abs']) for r in v],
                    reference_rms=[float(r['reference_rms']) for r in v],
                    changed=[int(r['changed']) for r in v] if v[0]['changed'] else None,
                    denominator=[int(r['count']) for r in v],
                    reference_mean=[float(r['reference_mean']) for r in v],candidate_mean=[float(r['candidate_mean']) for r in v])
            row[scope]=vals
        out.append(row)
    b.csvwrite(R/'scientific_use_extension.csv',out);b.write(R/'scientific_use_extension.json',out)
    return out


def provenance_and_parameters():
    source=b.rows(b.INDEX);summ=b.rows(R/'method_parameter_summary.csv')
    contracts=b.read(ROOT/'configs/rp1/literature_adaptation_v8/method_contracts.json')
    zeros=b.read(ROOT/'configs/rp1/zero_expansion_v2/method_contracts.json')
    image={r['implementation']:r for r in b.rows(ROOT/'reports/rp1_image_payload_v4/candidate_mechanism_audit.csv')}
    originals={
        'ATBaM-adapted':('50万条随机生成数值记录','未复刻该合成表','reports/rp1_image_payload_v2/sources/atbam.txt','§5.1；500,000 tuples；96×96消息'),
        'Zhang2011-numeric-adapted':('KDD Cup98，4万条、1数值与1文本属性','当前21个数据源未包含KDD Cup98','reports/rp1_image_payload_v2/sources/zhang2011.txt','§IV；本项目只比较数值分支'),
        'Huang2009-cluster-adapted':('甘肃气象局兰州气象数据，22400条','ERA5同属气象领域但不是同一数据集','reports/rp1_image_payload_v4/sources/Huang2009.txt','实验节；不能将ERA5登记为复现兰州数据'),
        'Hu2009-numeric-adapted':('3万条、8属性合成数值表','未复刻该合成表','reports/rp1_image_payload_v4/sources/Hu2009.txt','PDF第3页实验设置'),
        'Sardroudi2010-adapted':('Forest CoverType，3万条、10数值属性','D24同一公开来源，输入范围与消息规模不同','reports/rp1_image_payload_v4/sources/Sardroudi2010.txt','§IV；82×80标志图'),
        'DCT2010-relational-adapted':('Forest CoverType，581012条、前10属性','D24同一公开来源，当前方法未嵌入其全量记录','reports/rp1_image_payload_v4/sources/DCT2010.txt','§IV；64×64消息'),
        'SelfID':('公开雪深时间序列，Tower2案例','现有气象/水文序列可做适配比较，不是该雪深源','reports/rp1_baseline_six_audit_v3/sources/C01.txt','§8实际数据案例'),
        'SensorStream':('温度合成传感器及望远镜站点环境温度实测','Hydraulic/ERA5等具有温度序列但来源不同','reports/rp1_baseline_six_audit_v3/sources/C03.txt','实验评价节'),
        'ECGMetadata':('MIT-BIH Arrhythmia ECG','PTB-XL属于ECG领域但不是MIT-BIH','reports/rp1_baseline_six_audit_v3/sources/C06.txt','实验节及参考文献21'),
    }
    mappings=[]
    for r in summ:
        name=r['method'];rr=[v for v in source if v['method']==name]
        if name in contracts and isinstance(contracts[name],dict):r['source']=contracts[name].get('source',r['source'])
        if name in zeros:r['source']=zeros[name]['url']
        if name in image:
            z=image[name];r['source']=z.get('source_url') or z.get('primary_or_metadata_url');r['original_paper']=z['title']
        if name=='Li2005-adapted':r['source']='https://doi.org/10.1109/TDSC.2005.12';r['original_paper']='Fingerprinting Relational Databases: Schemes and Specialties'
        if name=='BC2009-int64-adapted':r['source']='https://doi.org/10.1007/978-3-642-10772-6_19'
        if name=='DCT2018-adapted':r['source']='https://doi.org/10.5505/pajes.2018.22120'
        r['evaluated']=sum(v['status'] not in ['incompatible','known_encoding_degeneracy'] for v in rr)
        r['incompatible']=sum(v['status']=='incompatible' for v in rr)
        r['encoding_degenerate']=sum(v['status']=='known_encoding_degeneracy' for v in rr)
        original=originals.get(name)
        if original:
            ds,relation,path,locator=original;b.evidence(ROOT/path)
            status='primary_local_text_checked'
        elif name=='Gort2017-adapted':
            ds='作者2020学位论文使用Forest CoverType；不冒充2017会议逐页核查';relation='D24同源，论文版本与输入范围不同'
            path='reports/rp1_image_payload_v1/sources/gort_thesis.txt';locator='第5章实验设置';status='related_author_thesis_only';b.evidence(ROOT/path)
        else:
            ds='本轮未逐页核对原论文实验数据';relation='不以现有数据域或方法名推断原论文数据覆盖';path=r['source'];locator='原数据来源待补证据';status='not_verified_this_batch'
        mappings.append(dict(method=name,paper=r['original_paper'],paper_source=r['source'],original_dataset=ds,
            current_datasets=[v['dataset'] for v in rr if v['status'] not in ['incompatible','known_encoding_degeneracy']],
            relationship=relation,evidence=path,locator=locator,status=status,
            action='no automatic new dataset download; assess structure/label gap first'))
    b.csvwrite(R/'method_parameter_summary.csv',summ);b.csvwrite(R/'original_dataset_crosswalk.csv',mappings)
    zero_rows=[
        dict(method='Camara2014-adapted',use='数值表完整性核验',parameters='不超过4列方块；精确二进制有理数行列式/对角余子式',limitation='部分矩阵转置保留特征，不能保证任意修改可识别',source='src/watermark/benchmark/zero_numeric_v8.py'),
        dict(method='KhanHusain2013-adapted',use='统计特征完整性核验',parameters='数字频数、十进制长度、固定数值区间；整数计数与总数',limitation='置换和保持直方图的修改可能碰撞，不等于逐单元完整性',source='configs/rp1/zero_expansion_v2/method_contracts.json'),
        dict(method='CuiXu2020-adapted',use='材料数值表来源核验适配',parameters='MD5分32组；组均值比较与投票；32位外部消息/XOR证书',limitation='稀疏/空分组可使特征退化；外部消息不计嵌入容量',source='configs/rp1/zero_expansion_v2/method_contracts.json'),
        dict(method='BC2009-int64-adapted',use='固定编码下的特征完整性核验',parameters='训练精度整数化、signed-int64 MSB；密钥分组/无放回选字段',limitation='7个数据集已有编码退化；不能把未修改等同于可靠核验',source='src/watermark/benchmark/classic_numeric_v1.py'),
        dict(method='DCT2018-adapted',use='数值表变换特征完整性核验',parameters='按ID密钥分组；DCT-II ortho符号；零系数归1；末块不补齐',limitation='系数符号不变的数值修改可能不被识别',source='src/watermark/benchmark/classic_numeric_v1.py')]
    b.csvwrite(R/'zero_scenarios.csv',zero_rows)
    # Add pipeline timing/capability without recomputing any measurements.
    detail=b.rows(R/'validation_details.csv')
    for rr in detail:
        rec=b.read(ROOT/rr['record'])
        rr['recorded_seconds']=rec.get('seconds')
        rr['seconds_scope']='original record timing; protocol-specific scope, not a hardware-normalized comparison'
        rr['capability']=rec.get('method_capability',rec.get('capability',{}))
    b.csvwrite(R/'validation_details.csv',detail)
    return Counter(r['status'] for r in mappings)


def minimal_design():
    source=b.rows(b.INDEX);budget=b.rows(ROOT/'reports/rp1_budget_processing_v6/budget_main_table.csv');plan=[]
    axes=[('QIM','common_budget_and_derived_strength',[2,5,10],10),('AK','gamma',[1,2,4],1),
          ('ATBaM-adapted','gamma',[1,2,4],1),('DCT2010-relational-adapted','average_group_size',[8,16,32],16)]
    for name,axis,levels,default in axes:
        base=next(r for r in source if r['dataset']=='D15' and r['method']==name)
        base_records=b.parse(base['records']); r0=b.read(ROOT/base_records[0]);
        for level in levels:
            reuse=level==default or name=='QIM'
            if name=='QIM':
                prior=next(r for r in budget if r['dataset']=='D15' and r['method']==name and int(r['budget_cap'])==level)
                ps=b.parse(prior['record_paths'])
            else:ps=base_records if reuse else []
            for p in ps:assert (ROOT/p).exists()
            plan.append(dict(dataset='D15',method=name,axis=axis,value=level,status='reuse_existing' if reuse else 'planned_not_executed',
                support_records=169 if name in ['QIM','AK'] else 64,
                input_rows_fixed=True,information_bits=int(base['information_bits']),message_shape='8x8' if name in ['ATBaM-adapted','DCT2010-relational-adapted'] else None,
                validation_source_records=ps,anchor_records=base_records,
                new_embedding_count=0 if reuse else 7,new_validation_artifacts=0 if reuse else 3,
                repeats='development1/calibration3/validation3; same key/message seeds within each method',
                comparison='within-method curves; do not rank169-cycle and64-cycle supports as equal conditions',
                coupled_factor='budget cap also sets QIM strength; a joint configuration response, not isolated native strength' if name=='QIM' else None))
    b.csvwrite(R/'minimal_parameter_design.csv',plan)
    config=dict(status='design_only_not_executed',profiles=plan,profiles_total=len(plan),reused_profiles=sum(r['status']=='reuse_existing' for r in plan),
        new_profiles=sum(r['status']=='planned_not_executed' for r in plan),new_embeddings_upper=sum(r['new_embedding_count'] for r in plan),
        new_validation_artifacts=sum(r['new_validation_artifacts'] for r in plan),
        inference_and_domain='reuse each saved artifact for every metric; no task-specific embedding repeats',
        robustness=dict(dataset='D15',methods=['QIM','ATBaM-adapted'],levels_percent=[30,70],attacks=['delete','update','replace','zero'],
            maximum_scoring_records_before_dedup=144,new_embeddings_for_attacks=0,
            reuse='match candidate hash, controls, row IDs, masks, donors and detector threshold; unsupported receiver remains a result',
            controls='process represented-unmarked and marked inputs identically; complete60-second cycles for deletion/replacement; inherit existing hydraulic operation semantics'),
        message_length='64-bit interfaces remain fixed; AK is presence-only0bits. No claimed message-length curve. Vary native density/grouping first.',
        image_quality='reuse existing random/structured message experiment and decodings; BER/erasure/full recovery plus native postprocessing view',
        implementation_gate='add explicit parameter overrides and verify gamma/group size actually changes selections; adapter defaults are currently fixed',
        calibration='preserve each anchor negative model and count; refreeze changed-config thresholds with its calibration split only; never use validation scores',
        stopping='reuse existing points; skip byte-identical candidates; retain failures; no full Cartesian sweep',
        application_tolerance=None)
    b.write(ROOT/'configs/rp1/evaluation_revision_v1/minimal_parameter_design.json',config)
    return config


def reports(summary,audit,design):
    registry=b.read(O/'registry_receipt.json');verify=b.read(O/'verification.json');pre=b.read(O/'ml_precheck.json')
    coverage=b.rows(R/'hydraulic_anomaly_artifact_coverage.csv');split=b.rows(R/'ml_precheck_splits.csv')
    ptb=b.read(ROOT/'results/rp1_scientific_expansion_v3/ptbxl/signal_diagnostics.json')
    b.write(R/'ptbxl_existing_evidence.json',dict(source='results/rp1_scientific_expansion_v3/ptbxl/signal_diagnostics.json',
        rows=len(ptb['rows']),methods=sorted({r['method'] for r in ptb['rows']}),baseline=ptb['baseline'],
        pending=ptb['pending'],clinical_threshold=ptb['clinical_threshold'],new_computation=0,
        rule='existing method-specific diagnostics only; do not transfer to subsequently added methods'))
    science=['| 数据 | 方法 | 检测通过 | 评价输入 | 新增科学评价结果（三次） |', '|---|---|---:|---:|---|']
    for did,name in [('D07','QIM'),('D07','HGW'),('D19','QIM'),('D19','Dataset-DWT'),('D19','HGW')]:
        r=next(r for r in summary if r['dataset']==did and r['method']==name);s=r['embedding_support']
        if did=='D07':
            v=s['vorticity'];text=f"旋度变化RMSE {min(v['rmse']):.3g}—{max(v['rmse']):.3g}；符号变化{v['changed']} / {v['denominator'][0]}位置帧"
        else:
            v=s['runoff_depth32_mm'];text=f"32日径流深变化RMSE {min(v['rmse']):.4g}—{max(v['rmse']):.4g} mm；低流量日变化{s['low_flow_days']['changed']}，零流量日变化{s['zero_flow_days']['changed']} / {s['zero_flow_days']['denominator'][0]}日"
        science.append(f"| {did} | {name} | {r['detection_pass']}/3 | {r['support_samples']} | {text} |")
    checks=['| 数据 | 阶段 | 可用记录 | 正常 | 异常 |','|---|---|---:|---:|---:|']
    for r in split:
        if r['dataset']=='D15':checks.append(f"| Hydraulic | {r['phase']} | {r['records']} | {r['normal']} | {r['anomaly']} |")
    tasks=b.rows(R/'dataset_task_metric_registry.csv');task_table=['| 数据集 | 领域 | 用途 | 主指标 |','|---|---|---|---|']
    for r in tasks:task_table.append(f"| {r['dataset']} {r['name']} | {r['domain']} | {r['use']} | {r['primary_metric']} |")
    text=f'''# 参数与评价登记、科学用途补充及下一批预检

本批完成39项方法、21个数据集的参数/用途登记，并为PDEBench和CAMELS各30项方法补充科学评价；共复用180份验证成品。**新增嵌入、模型训练、模型推理、攻击运行均为0。** 参数实验仅完成最小设计，异常检测与聚类仅完成数据预检。

## 执行与来源（Material Passport）

- 日期：2026-10-25；输入为现有819行用途索引、1770份直接水印验证记录和对应成品；原始数据与冻结历史结果未修改。
- 执行：[脚本](../../scripts/rp1/evaluation_revision_v1.py)，`.venv/bin/python scripts/rp1/evaluation_revision_v1.py registry|precheck|scientific|verify`；先分别执行前三项，再verify。发布：`.venv/bin/python scripts/rp1/report_evaluation_revision_v1.py`。
- 状态：本批科学指标已计算，来源哈希核对及六份真实成品的独立公式检查通过；这是局部独立复算，不是第三方完整复现。见[验证记录](../../results/rp1_evaluation_revision_v1/verification.json)。
- 没有联系外部人员或上传项目数据。来源核查使用原论文、官方数据说明和现有本地机制材料；结论为描述性配对观察。

## 1. 统一参数与任务登记

| 产物 | 已完成规模 | 作用 |
|---|---:|---|
| [组合参数登记](parameter_registry.csv) | 819行 | 590个已评价直接组合、124个不兼容组合、105个零水印条目，保留条件差异 |
| [方法参数摘要](method_parameter_summary.csv) | 39项 | 实际参数配置、原论文来源、已评价/不兼容/退化数量 |
| [逐次验证结果](validation_details.csv) | 1770条 | 检测分数、阈值、误接受、位错误、完整消息、预算、任务变化和成本条件 |
| [表示与字段预算](representations.json) | {registry['representation_profiles']}种登记表示 | 完整字段精度、训练尺度和表示边界；参数表引用对应ID |
| [数据集—用途—指标](dataset_task_metric_registry.csv) | 21行 | 干净基线、简单参照、任务指标、模型限制、训练/独立输入证据 |
| [失败结果索引](failure_outcomes.csv) | 按已有记录汇总 | 区分不兼容、检测、约束、预算和消息恢复失败；不凭结果阶段臆测原因 |
| [零水印场景](zero_scenarios.csv) | 5项 | 完整性与来源核验目标、编码条件、碰撞或退化边界 |

当前通常采用训练尺度确定的数值刻度，结合字段整数性/原生精度覆盖；再施加共同扰动预算。**数据适配、方法原生参数、预算是不同层级。** 原生参数多为登记默认值，不能写成已完成每方法、每数据集的最优调参。比如CAMELS流量刻度约0.0024395 mm/day，常见10刻度额外预算约0.024395 mm/day；PDEBench两个速度字段的刻度约0.0003180和0.0002863，单位沿用源数据。

三次是在同一配置下的三个凭据重复；之后每项评价共享对应成品。3/3检测、完整消息恢复和任务保持分列。已有新旧检测协议的负例数、消息编码和辅助信息不同，仍按原条件分组，不产生全表统一排名。

原论文数据对应表已整理39项：[原数据对应关系](original_dataset_crosswalk.csv)。其中{audit['primary_local_text_checked']}项核对了本地原文实验数据，1项依据作者相关学位论文，其余{audit['not_verified_this_batch']}项明确标为本轮未逐页核实，不声称完整覆盖。已确认：Zhang用KDD Cup98；Sardroudi、DCT2010用CoverType；ATBaM、Hu使用合成表；Huang用兰州气象数据。ERA5不等于兰州数据，PTB-XL不等于MIT-BIH。未核实条目是文献数据覆盖的具体缺口，不因此重跑现有实验。

## 2. 科学用途新增结果

每个数据集30方法×3成品；原始、表示后未水印、水印三种输入分开比较。共9180条指标记录，含全验证范围和允许嵌入范围两种分母；它们不是9180次独立实验。

[60行科学用途扩展主表](scientific_use_extension.csv) · [可读JSON](scientific_use_extension.json) · [指标定义与单位](scientific_metric_dictionary.csv) · [逐项指标](scientific_metrics.csv) · [CAMELS逐流域结果](camels_basin_metrics.csv) · [180份成品索引](scientific_artifacts.csv)

### PDEBench：流场派生量

在64×64网格内部62×62位置，用同一中心差分计算散度、旋度，另比较速度模、速度平方构成的能量代理量及其逐帧均值。距离为原始网格索引（间隔8），不是已核实的米制坐标；不使用周期边界，不补造边界值。比较原输入派生量，不重新运行POD模型；已有POD评分直接链接到扩展主表。

### CAMELS：窗口水文统计与状态

补充流量均值、Q5/Q50/Q95、32日累计径流深、峰值和高/低/零流量日。高流量为流量大于训练期该流域中位数的9倍，低流量为小于训练期均值的0.2倍；参考值仅从原训练输入日计算并冻结。原论文表3提供定义，但本项目参考期与窗口抽样不同，因此是明确适配，不能冒充完整年度水文特征。[CAMELS原文表3](https://hess.copernicus.org/articles/21/5293/2017/hess-21-5293-2017.pdf#page=8)

{chr(10).join(science)}

上述例子说明：检测结果、连续量变化和状态变化需要并列报告。PDEBench的QIM在当前123008个内部位置帧上改变了1392—1417个旋度符号，HGW未改变符号；二者均3/3检测通过。CAMELS的Dataset-DWT保持本批高/低流量日标记，却改变了零流量日标记；不能由单一统计量保持推出所有用途保持。HGW在CAMELS的影响较小但检测0/3，也不能仅按低扰动推荐。

这里的变化均以“同表示未水印”为参照。以Dataset-DWT第一次重复为例，CAMELS的表示转换先改变1135个零流量日标记，随后水印相对表示后输入改变2200个；最终相对原始输入改变1219个。状态变化不能将两段变化数直接相加，也不能把2200个全部解释成原始零流量日消失。高/低/零状态的分母为29056个已评分输入日，领域定义、表示影响与水印增量分别保留。

**不将这些状态变化直接解释为严重损害或普遍不可用。** 旋度接近零时易改变符号，精确定义的零流量标记对数值修改敏感；指标记录同时保留参考量、变化幅度和分母。CAMELS输入只有选定非重叠32日窗口，未测跨窗口事件持续时间；PDEBench没有验证完整PDE残差、物理守恒或仿真业务容差。[PDEBench官方仿真实现](https://raw.githubusercontent.com/pdebench/PDEBench/main/pdebench/data_gen/src/sim_ns_incomp_2d.py)

PTB-XL复用既有波形、时间差分和Einthoven导联关系诊断，具体覆盖{len(ptb['rows'])}条方法重复记录，见[证据整理](ptbxl_existing_evidence.json)。它不是全部31个当前兼容方法的新科学评价，也不提供临床容差。ERA5与OISST已有领域指标只做登记，不重复计算。

## 3. 最小参数实验设计（未运行）

| 方法 | 参数轴 | 水平 | 已有/新增配置 |
|---|---|---|---|
| QIM | 共同预算与由其确定的原生强度 | 2、5、10刻度 | 3已有，复用v6；这是联动配置变化 |
| AK | 原生嵌入间隔gamma | 1、2、4 | 1已有、2待执行；存在性方法不冒充64位消息 |
| ATBaM | 原生嵌入间隔gamma | 1、2、4 | 1已有、2待执行；64位8×8消息固定 |
| DCT2010 | 平均分组大小 | 8、16、32 | 1已有、2待执行；消息长度固定 |

共12个参数配置，其中6个复用、6个待执行。按开发1＋校准3＋验证3计算，首次新增嵌入上限42份，其中验证18份。它们将统一服务所有后续评价。先补参数覆盖接口并验证参数确实生效；本批没有更改baseline实现。

输入记录数在每条曲线内固定；QIM/AK使用169周期，ATBaM/DCT使用既有64周期，不能把两种输入当成共同条件排名。图像消息的随机/结构化对照直接复用，不再次嵌入。信息长度轴暂不增加：现有图像接口固定64位，不能画出未实现的容量长度曲线。

鲁棒性最小方案只对QIM、ATBaM，在Hydraulic按删除、更新、替换、置零的30%与70%两个强度评价，上限144条攻击评分，逐项匹配成品、处理对照和阈值后继续复用。零水印不做攻击。参见[机器可读设计](../../configs/rp1/evaluation_revision_v1/minimal_parameter_design.json)和[12行配置表](minimal_parameter_design.csv)。

## 4. 机器学习任务预检（未训练）

建议的下一项任务是正常样本训练的冷却器异常检测：100为正常、3/20为异常。原官方标签已与本地ZIP逐项核对；配置组跨划分无重叠，完整数值记录跨划分未发现完全重复。[UCI原始说明](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)

{chr(10).join(checks)}

全部组件均正常且稳定的记录在训练、开发、校准阶段均为0，验证为6，所以不能把本方案改称整机健康异常检测。保留4个1Hz温度通道，结论限于同一试验台的不同配置。

31个方法都存在可复用成品：19项覆盖169周期（54正常＋115异常）；12项只覆盖64个异常周期。后12项可以评价完整验证集的AUROC/AP及被修改异常样本的分数、召回变化，但无法单独在修改范围内计算有正常对照的AUROC/FPR，也不能据此证明水印对正常样本误报没有影响。**本批不为填满这一格重新嵌入。**

后续正常样本训练仅使用训练划分；开发集冻结阈值，不借用水印检测校准集调任务阈值。开发正常样本55条，误报估计粒度和不确定性需保留，不宣称总体5%误报保证。AUROC、AP之外还应报告固定阈值下召回/实际误报和逐样本分数变化。

HAR与RNA-Seq也完成聚类候选预检，记录、标签、实体隔离和完全重复检查见[12行划分统计](ml_precheck_splits.csv)、[预检明细](../../results/rp1_evaluation_revision_v1/ml_precheck.json)。无需先新增数据集；聚类尚未拟合，簇数选择、训练期标准化/降维与ARI/NMI等评价需在执行前固定，不将标签用于拟合或选型。

## 现有21个数据集的用途概览

{chr(10).join(task_table)}

数据领域、用途和学习方式分开记录；科学预测可以同时属于机器学习任务。原始任务基线始终保留；Shuttle的补充模型已有改善，Gas仍有零召回类别，不能把弱模型输出不变解释为充分用途保持。

## 下一步与保留缺口

本次约定的登记、两项科学评价、最小参数设计、ML数据预检已完成。下一批可执行上述6个参数配置及冷却器异常检测；前者先完成参数接口，后者复用成品。原论文数据对应关系仍有明确未核实条目，PTB-XL新方法的领域诊断尚未全面补齐；不因此把已完成结果写成全条件验证。

当前39方法、21数据源、590个已评价直接组合的规模不变。[既有819行主表](../rp1_comparison_conditions_v1/use_impact_main_table.csv)与本批60行科学扩展按dataset/method关联，避免复制一份相同的大表。历史检测、成本和任务结果继续保留。
'''
    write_text(R/'report.md',text)
    b.write(O/'publication_receipt.json',dict(original_dataset_audit=audit,planned_profiles=design['profiles_total'],
        planned_new_profiles=design['new_profiles'],scientific_pairs=len(summary),ptbxl_existing_rows=len(ptb['rows']),
        sources={k:v for k,v in b.SOURCES.items() if not k.startswith(('reports/rp1_evaluation_revision_v1/','results/rp1_evaluation_revision_v1/'))},
        new_experiments_in_publisher=0))


def metric_dictionary_and_review():
    defs=[]
    for name,formula,unit in [
        ('speed','sqrt(u^2+v^2)','source velocity unit'),
        ('velocity_energy_proxy','0.5*(u^2+v^2)','source velocity unit squared; proxy only'),
        ('frame_mean_energy_proxy','spatial mean of0.5*(u^2+v^2) per trajectory/frame','source velocity unit squared'),
        ('divergence','du/dx+dv/dy; interior central difference; dx=dy=8source indices','source velocity per source grid index'),
        ('vorticity','dv/dx-du/dy; same interior stencil; sign comparison also reported','source velocity per source grid index')]:
        defs.append(dict(dataset='D07',metric=name,definition=formula,unit=unit,source='protocol.json:PDEBench',judgment='descriptive change; no physical/operational tolerance'))
    for name,formula,unit in [
        ('q_mean','mean of32daily inputs','mm/day'),('Q5','linear5th percentile within32days','mm/day'),
        ('Q50','linear50th percentile within32days','mm/day'),('Q95','linear95th percentile within32days','mm/day'),
        ('runoff_depth32_mm','sum of32daily runoff-depth rates *1day','mm'),('q_peak','max of32daily inputs','mm/day'),
        ('high_flow_days','q>9*training basin median','boolean per day'),('low_flow_days','q<0.2*training basin mean','boolean per day'),
        ('zero_flow_days','q==0 exactly','boolean per day'),('high_flow_fraction','fraction of high_flow_days per32days','fraction'),
        ('low_flow_fraction','fraction of low_flow_days per32days','fraction'),('zero_flow_fraction','fraction of zero_flow_days per32days','fraction')]:
        defs.append(dict(dataset='D19',metric=name,definition=formula,unit=unit,source='CAMELS2017Table3 definitions; training reference/window adaptation explicit',
            judgment='difference from fixed clean reference; not a full-year signature or application tolerance'))
    b.csvwrite(R/'scientific_metric_dictionary.csv',defs)
    checks=[
        ('aggregation','CAMELS basin rows retained; no pooled-ranking or basin-general claim'),
        ('ecological_inference','per-point/day changes not inferred from only mean task scores'),
        ('selection','current saved supports fixed; scientific results exploratory/posthoc'),
        ('collider_conditioning','failed detectors retained; no selecting only joint successes'),
        ('base_rate','Hydraulic normal/anomaly counts and missing normal support reported'),
        ('regression_to_mean','no before/after model-improvement claim; current artifacts paired'),
        ('survivorship','all30evaluated methods per science dataset kept; incompatible entries retained in main registry'),
        ('multiple_comparisons','all9180metric rows retained; no hypothesis tests, significant-case selection or familywise claims'),
        ('researcher_choices','new metric definitions saved before scoring; original data not independently held out for this posthoc extension'),
        ('causal_scope','paired numerical effects describe saved pipeline; no unverified mechanism or usability causation'),
        ('reverse_direction','known original->represented->marked pipeline; no reverse causal scientific inference')]
    b.write(O/'interpretation_checks.json',dict(checks=[dict(type=k,disposition=v) for k,v in checks],coverage='11/11 addressed',
        unit='three credentials share input; days/frames and scope views are not independent datasets',
        no_new_pvalues=True,no_universal_tolerance=True))


if __name__=='__main__':
    s=scientific_summary();a=provenance_and_parameters();d=minimal_design();reports(s,a,d);metric_dictionary_and_review()
    print('PUBLISHED',len(s),'science pairs;',d['new_profiles'],'planned new parameter profiles')
