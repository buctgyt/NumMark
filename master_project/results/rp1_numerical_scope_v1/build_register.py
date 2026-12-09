"""Rebuild the scope register from frozen source registration and explicit review decisions."""
from pathlib import Path
import csv
import hashlib
import json
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/rp1_numerical_scope_v1'
CFG = ROOT / 'configs/rp1/numerical_scope_v1'
SOURCE = ROOT / 'configs/rp1/benchmark_redesign_v1/method_registry.csv'
DATE = '2026-10-22'

# decision, current public interface name, review rationale, new-data condition
REVIEW = {
 'N01': ('include','AK','原论文对数值关系表执行密钥选择和低位修改，属于数值数据水印。','精度步长可精确整数化，保留记录和字段身份；不得隐式舍入输入。'),
 'N02': ('include','QIM','一般数值向量的信息嵌入机制；原文同时讨论多媒体通信，当前仅保留标量量化机制参照。','单列mechanism_reference；64信息位、至少240个数值；原生精度和强度预检。'),
 'N03': ('include','Sion','数值关系数据的分组统计水印；不是图像统计水印。','同字段数值分组、足够记录和开发集冻结搜索条件；登记本地rank-search变体。'),
 'N04': ('include','Shehab','关系数据库受约束优化水印，嵌入对象是数值记录。','稀疏局部优化；至少1280个选中值/128分组；逐成品阈值和辅助参数计成本。'),
 'N05': ('include','WATERMILL','数据库查询约束下的指纹方案，属于数值表格方法。','当前仅配对及列和保持分支；完整SQL、ILP和抗合谋功能未接入。'),
 'N06': ('include','GADEW','数值关系数据库的遗传搜索与差分扩展；文献范围明确。','当前仅原理原型；不能以原论文GADEW已复现身份进入本批主比较。'),
 'N07': ('include','Farfoura-PEE','关系数据库预测误差扩展方案，处理数值属性。','明确同字段配对、尺度、边界与位置辅助信息；适配版恢复单独检查。'),
 'N08': ('include','GAHSW','关系数据库的直方图平移与搜索，不因机制源于其他领域而排除。','同字段配对、声明整数刻度和搜索预算；计入skip等辅助信息。'),
 'N09': ('include','HGW','整数关系数据库的可逆水印；属于数值范围。','现共同接口硬编码domain=sst及整数范围[-500,4000]；本批新数据不能直接启用。'),
 'N10': ('include','NSHGW','关系数据库的非冗余直方图空隙平移方案。','声明整数刻度和分组规则；保存后检测与恢复重新预检。'),
 'N11': ('include','SDHSW','关系数据库的预测与双层直方图水印。','声明整数表示、双层顺序和恢复辅助信息；不是作者工程逐项一致复现。'),
 'N12': ('include','RCV','面向时间序列数据库，回归与补偿用于保持数值统计量。','真实连续等间隔序列、参考/目标字段；不得把无序记录或派生滞后表伪装成时间序列。'),
 'N13': ('include','SCPW','面向数值关系数据库的统计保持方案。','仅将已有第三方/本地适配明确标识后比较；全文机制缺口与保持保证不自动闭合。'),
 'N14': ('include','Ontology-guided','带语义关系约束的数值数据库水印。','先登记可表达关系；现正/零/负状态约束是工程关系，不是实际科学用途容差。'),
 'N15': ('include','TabularMark','原文研究表格数据水印及机器学习效用。','只处理数值字段；检测需对齐原始数据；存在性不计作消息容量。'),
 'N16': ('include','B2Mark','原文面向表格数据的盲检测与买方追踪。','现接口仅数值存在性子集；值域由开发数据确定；不声称已实现买方追踪。'),
 'N17': ('include','PKF','面向多属性表格数据的无主键检测；不是图像频域方案。','同字段记录配对适配单列；幅度、频率、分箱冻结后检测。'),
 'N18': ('include','TAB-DRW','原文研究合成表格的频域后编辑水印；DFT不是图像专属机制。','至少4行5列；预处理拟合仅用允许划分；数值后编辑身份与生成器控制区分。'),
 'S01': ('include','ST-Mark','直接研究海洋物理量时空数据的水印。','保留几何/坐标及参考点；无私钥版本不得使用错误私钥协议；本批无通用数据接口。'),
 'S02': ('include','Physics-aware','编码网络修改温度、涡度等科学数据值；没有给模型权重嵌入水印。','数据场神经适配独立训练协议；现固定消息版本的消息量和公开模型条件单列。'),
 'S03': ('include','Energy-frequency-NN','面向负荷/光伏数值时间序列的数据水印；神经网络是嵌入/检测器。','需要时间序列模型训练和原生量化；现OISST专用适配不等于新增数据接口。'),
 'S04': ('include','Dataset-DWT','2025原论文明确将已有DWT思想适配为时间序列数据水印；不是直接引入其音频来源算法。','保留2025数据方法身份；仅实数/Haar分支，需连续窗口；复数同步和裁剪重同步未实现。'),
 'S05': ('include','Biomedical-SVDD','2017原论文针对EEG数值时间序列；学习器负责检测数据中的水印。','现代码依据ICPR2016伴随稿；与2017目标等价性未确认，不能冒充目标方法完成。'),
 'S06': ('include','Medical-CP','关系型医疗数值记录的信息保持与分类效用水印。','现接口硬编码D01二分类及开发集IG/PSO拟合；有原始数据等价辅助信息，新数据需解除限定并验证。'),
 'S07': ('include','DEM-DCT','原文直接研究高程数值与等高线精度；使用DCT/视觉权重不使其变成普通图像水印。','原高程方法可保留；本地SST特征替代地形、单位权重替代Watson需明确，不能当完整原算法或任意表格方法。'),
 'S08': ('exclude','MIC','原论文研究多光谱遥感影像及图像分类敏感性，属于用户明确排除的图像水印。','从新主比较与新增实验禁用；现时间位置替代波段的原理原型不能改变原方法身份。'),
 'S09': ('include','TIN-DEM-zero','TIN数值地形网格的几何特征登记，嵌入对象不是模型权重或多媒体。','零水印需外部登记，独立协议；零数据修改是构造结果，不与实际嵌入方法按同一任务损失排名。'),
 'S10': ('exclude','NearLossless-DWT','目标期刊与本地采用的伴随稿都研究遥感影像的近无损水印。','从新主比较与新增实验禁用；换成OISST/PDE输入不能使其成为数值数据专用方法。'),
 'G01': ('include','WGTD','数值表格的区间划分与后编辑；论文虽强调生成表格，算法不是模型权重水印。','现数值后编辑接口可用；离散重复值下不能直接沿用连续分布检测保证。'),
 'G02': ('include','TabWak','通过扩散采样潜变量使生成表格带可核验签名；核验对象是输出数据。','生成数据独立协议；匹配无水印生成对照，不对原始观察记录计算逐行误差。'),
 'G03': ('include','MUSE','从生成候选表格行选择样本，水印在数值输出分布中。','生成/选样独立协议；当前PCA/混合模型生成器替代需披露；不是修改现有表记录的接口。'),
 'G04': ('include','TableMark','对合成表格频数和消息模式进行约束优化，保护数值数据产品。','生成表格独立协议；登记真实独立消息数，模板位数不等于自由信息容量。'),
 'G05': ('include','TimeWak','原文针对生成多变量数值序列，时间链式哈希和反演用于输出数据核验。','生成序列独立协议；生成质量与水印额外影响分开，不能当观察序列后编辑。'),
}

COMMON_MODULES = {
 **{k:'src/watermark/benchmark/methods.py' for k in ['N01','N02','N09','N15']},
 **{k:'src/watermark/benchmark/coverage_methods.py' for k in ['N03','N04','N05']},
 **{k:'src/watermark/benchmark/coverage2_methods.py' for k in ['N10','N11','N16','N18','G01']},
 **{k:'src/watermark/benchmark/coverage3_methods.py' for k in ['N07','N08','N13','N17']},
 **{k:'src/watermark/benchmark/coverage4_methods.py' for k in ['N12','N14','S04','S06']},
}
RECHECKS = {
 'N01': ('https://www.vldb.org/conf/2002/S05P03.pdf','本轮VLDB原文摘要与引言，确认关系数据库数值属性及应用要求。'),
 'N02': ('https://dsp-group.mit.edu/wp-content/uploads/2024/11/QuantizationIndexMod.pdf','本轮阅读原文摘要、引言与一般向量问题定义；包含音视频应用，但方法定义不限于这些媒介。'),
 'N04': ('https://docs.lib.purdue.edu/ccpubs/175/','本轮作者机构摘要，确认受约束关系数据库优化与阈值检测。'),
 'N15': ('https://haochengxia.com/publication/ccs24-TabularMark.pdf','本轮作者正式论文摘要与引言，确认数值/类别属性及机器学习效用。'),
 'N18': ('https://arxiv.org/html/2511.21600v2','本轮作者v2正文结构和数据/后编辑定义；不声称重新逐式审计全部代码。'),
 'S01': ('https://www.mdpi.com/2076-3417/16/16/8009','本轮出版社返回429；范围沿用本地登记与作者代码，未声称重新取得全文。'),
 'S02': ('https://arxiv.org/html/2506.12032v1','本轮作者正文摘要、数据与方法结构；确认修改科学数值场，不核验模型所有权。'),
 'S03': ('https://arxiv.org/abs/2511.07802','本轮作者v2摘要明确负荷/光伏序列及编码/解码神经网络。'),
 'S04': ('https://research.tudelft.nl/en/publications/dataset-watermarking-using-the-discrete-wavelet-transform/','本轮作者机构摘要明确研究时间序列数据，并说明适配音频文献的来源。'),
 'S05': ('https://researchprofiles.canberra.edu.au/en/publications/an-intelligent-learning-based-watermarking-scheme-for-outsourced-/','本轮作者机构摘要明确EEG、均值调制与SVDD；2017原文尚未完整取得。'),
 'S06': ('https://arxiv.org/abs/1801.09741','本轮作者长稿摘要与期刊说明，确认医疗关系记录和诊断分类任务；arXiv的Multimedia分类不改变数据对象。'),
 'S07': ('https://www.dqxxkx.cn/EN/Y2008/V10/I2/214','本轮出版社元数据及本地原文PDF转写第1—2页；本地代码模块头和DEM嵌入/提取实现。'),
 'S08': ('https://iris.polito.it/handle/11583/1413857','本轮作者机构摘要明确遥感影像、各波段及Landsat/IKONOS图像分类。'),
 'S09': ('https://www.mdpi.com/2220-9964/10/8/559','本轮出版社原文与既有登记确认TIN DEM几何零水印。'),
 'S10': ('https://doi.org/10.1117/1.1496787','目标机构页本轮403；范围依据已保存期刊元数据、伴随稿证据登记与本地代码头，二者均遥感影像。'),
 'G01': ('https://arxiv.org/html/2405.14018v1','本轮作者正文摘要和数值分箱定义，确认数值后编辑适用性。'),
 'G02': ('https://proceedings.iclr.cc/paper_files/paper/2025/file/67ea314d1df751bbf99ab664ae3049a5-Paper-Conference.pdf','本轮会议原文摘要/引言，确认潜变量采样控制与输出表格核验。'),
 'G03': ('https://arxiv.org/html/2505.24267v1','本轮作者正文结构和摘要，确认多候选选样的表格生成协议。'),
 'G04': ('https://arxiv.org/html/2603.13722v1','本轮作者正文摘要和方法结构，确认合成表格约束优化。'),
 'G05': ('https://soizhiwen.com/timewak/','本轮作者项目页摘要和流程，确认生成多变量时间序列；不以标题中的model判为模型权重水印。'),
}
SPECIAL_EVIDENCE = {
 'N06':['results/rp1_remaining3_v22/source_register.json','src/watermark/literature_v22.py'],
 'S05':['results/rp1_remaining3_v22/source_register.json','src/watermark/literature_v22.py'],
 'S07':['results/rp1_remaining5_v20/mechanism_audit.json','results/rp1_remaining5_v20/sources/S07_pdf.pdf','results/rp1_remaining5_v20/sources/S07_pdf.txt','src/watermark/literature_v20.py'],
 'S08':['results/rp1_remaining3_v22/source_register.json','src/watermark/literature_v22.py'],
 'S10':['results/rp1_remaining5_v20/mechanism_audit.json','src/watermark/literature_v20.py'],
}

# Prepared representations supplied by the parallel data-preparation work.
# These are structural recommendations, not successful adapter tests.
DATASETS = {
 'D11': ('Online Shoppers','table','数值字段可修改，类别、标签和保护字段保持；记录身份固定。'),
 'D12': ('Statlog Shuttle','table','9维数值特征，按来源划分；保护类别标签。'),
 'D13': ('Concrete Strength','table','成分和龄期保留字段单位；非负域及标签保护。'),
 'D14': ('UCI HAR','sequence','每条官方窗口128×6，total_acc与body_gyro；50Hz采样，禁止跨窗口或受试者拼接。'),
 'D15': ('Hydraulic Systems','sequence','每周期60×4，只用TS1—TS4原始1Hz温度；禁止跨周期拼接，保护工况标签。'),
 'D16': ('Appliances Energy','sequence','原始10分钟记录；保留实际时间缺口，划分边界不跨窗。'),
 'D17': ('Superconductivity','table','81维数值特征；材料身份/标签保护，划分防同成分泄漏。'),
}

def batch_matrix(rows):
    matrix=[]
    for did,(dataset,structure,data_boundary) in DATASETS.items():
        for row in rows:
            ident=row['literature_id'];state=row['new_batch_admission']
            if state=='conditional_after_dataset_precheck':
                status='conditional_structure_candidate'
                if ident in ('N12','S04') and structure=='table':
                    status='incompatible_unordered_table'
                condition=row['new_batch_conditions']
                if structure=='sequence':
                    condition += ' 所有修改必须保留样本/时间/通道映射。'
                    if ident in ('N12','S04'):
                        condition += ' 旧time_hours接口不能直接表示本采样率；需声明真实采样步长及sample_index，逐窗口适配后才可启用。'
                    else:
                        condition += ' 使用字段/记录视图时须回写原始序列，再计算任务；不能只评价派生特征。'
            else:
                status=state;condition=row['new_batch_conditions']
            matrix.append(dict(dataset_id=did,dataset_name=dataset,prepared_structure=structure,
                literature_id=ident,method=row['method'],scope_decision=row['scope_decision'],
                comparison_track=row['comparison_track'],configuration_status=status,
                ready=False,watermark_validation_run=False,
                dataset_boundary=data_boundary,conditions=condition))
    assert len(matrix)==231
    return matrix

def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()

def build():
    original=list(csv.DictReader(SOURCE.open(encoding='utf-8-sig')))
    assert len(original)==33 and set(REVIEW)=={r['literature_id'] for r in original}
    rows=[]
    for src in original:
        ident=src['literature_id'];decision,name,why,condition=REVIEW[ident]
        common=ident in COMMON_MODULES
        excluded=decision=='exclude'
        group=('excluded_media' if excluded else
               'mechanism_reference' if ident=='N02' else
               'generated_numerical_data' if ident in ('G02','G03','G04','G05') else
               'numeric_zero_watermark' if ident=='S09' else
               'numeric_data_embedding')
        if excluded:
            readiness='excluded_from_new_experiments';status='disabled_by_scope'
        elif ident in ('N06','S05'):
            readiness='identity_gap_not_main_baseline';status='historical_prototype_or_companion_only'
        elif ident in ('N09','S06'):
            readiness='existing_dataset_restricted';status='common_interface_dataset_restricted'
        elif common:
            readiness='conditional_after_dataset_precheck';status='common_interface_exists'
        else:
            readiness='separate_adapter_or_protocol_required';status='specialized_historical_interface_only'
        current_source,read_scope=RECHECKS.get(ident,(src['primary_source'],'本轮沿用已有来源登记：'+src['source_read_scope_inherited']))
        ev=['configs/rp1/benchmark_redesign_v1/method_registry.csv',src['code_entry']]+SPECIAL_EVIDENCE.get(ident,[])
        if common:ev.append(COMMON_MODULES[ident])
        ev=list(dict.fromkeys(ev))
        rows.append(dict(
            literature_id=ident,method=name,scope_decision=decision,
            include_original_scope=decision=='include',scope_reason=why,
            numeric_object=src['original_structure'],original_domain=src['original_domain'],
            operation=src['operation'],comparison_track=group,
            paper_title=src['paper_title'],paper_year=src['paper_year'],primary_source=src['primary_source'],
            review_source=current_source,source_review_scope=read_scope,
            source_rechecked_this_round=ident in RECHECKS,
            source_access_this_round=('failed_429_use_local_evidence' if ident=='S01' else
                'failed_403_use_local_evidence' if ident=='S10' else
                'publisher_metadata_and_local_pdf' if ident=='S07' else
                'primary_source_online' if ident in RECHECKS else 'inherited_evidence'),
            local_implementation_name=src['implementation_name'],implementation_identity=src['implementation_identity'],
            implementation_boundary=src['boundary_note'],
            original_paper_scope_identified=True,
            implementation_verification_status=(
                'not_a_paper_reproduction' if ident=='N02' else
                'pending_core_mechanism_identity' if ident=='N06' else
                'pending_target_companion_equivalence' if ident=='S05' else
                'declared_adaptation_partial_source_evidence' if ident=='N13' else
                'declared_mechanism_substitution' if ident=='S07' else
                'declared_adaptation_not_full_reproduction'),
            core_implementation_gap=ident in ('N06','S05'),
            mechanism_reference_only=ident=='N02',
            full_original_reproduction_claimed=False,
            local_function=src['local_function'],detector_access=src['detector_access'],
            embedding_dependencies=src['embedding_dependencies'],key_condition=src['key_condition'],
            common_interface_name=name if common else '',common_interface_status=status,
            common_interface_code=COMMON_MODULES.get(ident,''),historical_code=src['code_entry'],
            new_batch_admission=readiness,main_panel_eligibility=readiness,
            new_batch_candidate=readiness=='conditional_after_dataset_precheck',
            new_batch_validation_completed=False,
            new_batch_conditions=condition,evidence_paths=ev,
            evidence_sha256={p:sha(p) for p in ev},
        ))
    summary=dict(total=33,scope_decisions=dict(Counter(r['scope_decision'] for r in rows)),
        pending_scope=0,in_scope_paper_entries=30,general_mechanism_references=1,
        existing_common_interfaces=20,
        conditional_new_dataset_interface_candidates=18,
        existing_dataset_restricted_interfaces=2,
        excluded_interface_names=['MIC','NearLossless-DWT'],
        identity_gaps=['N06','S05'],
        no_new_watermark_experiments_in_this_scope_review=True)
    protocol=dict(schema_version='numerical-scope-v1',date=DATE,
        source_registry=str(SOURCE.relative_to(ROOT)),source_registry_sha256=sha(str(SOURCE.relative_to(ROOT))),
        purpose='数值型数据水印范围筛选；方法范围、实现身份、接口准备和新数据验证分别登记。',
        policy=dict(included_objects=['numeric_relational_table','numeric_time_series','scientific_numeric_field','numeric_terrain_mesh','generated_numeric_table_or_series'],
            excluded_objects=['image','audio','video','model_weights_or_model_ownership'],
            transformations_are_not_scope_classes=['DWT','DCT','DFT','QIM','neural_network'],
            dataset_exclusions=['D06 EuroSAT image-classification core expansion'],
            preserve_historical_artifacts=True,
            historical_excluded_results_must_not_enter_new_main_table=True,
            do_not_count_registry_as_completed_baselines=True,
            do_not_treat_declared_integer_packing_as_native_precision=True,
            every_new_dataset_requires_compatibility_precheck=True),
        summary=summary,methods=rows)
    matrix=batch_matrix(rows)
    protocol['new_dataset_structural_recommendations']=dict(
        matrix='results/rp1_numerical_scope_v1/new_batch_method_candidates.csv',
        total_registered_combinations=len(matrix),
        conditional_structure_candidates=sum(r['configuration_status']=='conditional_structure_candidate' for r in matrix),
        ready_combinations=0,
        meaning='结构候选不等于已适配；各数据精度、接口、容量及检测预检完成后才能改为ready。')
    OUT.mkdir(parents=True,exist_ok=True);CFG.mkdir(parents=True,exist_ok=True)
    (OUT/'method_scope.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    (CFG/'method_scope.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'method_scope.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
    with (OUT/'new_batch_method_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(matrix[0]));writer.writeheader();writer.writerows(matrix)
    return protocol

if __name__=='__main__':
    print(json.dumps(build()['summary'],ensure_ascii=False,indent=2))
