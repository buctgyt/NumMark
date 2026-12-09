"""Evidence inventory and additive result publication; never reruns embeddings."""
from pathlib import Path
import sys, json, csv
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1 import zero_scope_evaluate_v1 as e
from watermark.benchmark import zero_rsd_v1 as z
OUT=ROOT/'reports/rp1_zero_scope_v1'
OLD=ROOT/'reports/rp1_scientific_coverage_v1'

def mdtable(rows,columns):
    def cell(x):
        if isinstance(x,(list,dict)):x=json.dumps(x,ensure_ascii=False)
        return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+''.join('| '+' | '.join(cell(r.get(k,'')) for k in columns)+' |\n' for r in rows)

def paper_source(prefix):
    found=list((OUT/'sources').glob(prefix+'*.pages.json'))
    assert len(found)==1,(prefix,found)
    return u.rel(found[0])

def coverage():
    old=u.rows(ROOT/'reports/rp1_evaluation_revision_v1/zero_scenarios.csv')
    aux={
      'Camara2014-adapted':'密钥、字段/分块规则、行列式与余子式证书、可信登记摘要',
      'KhanHusain2013-adapted':'数字/长度/区间频数证书、固定区间、密钥、可信登记摘要；HMAC不隐藏特征',
      'CuiXu2020-adapted':'公开ID/字段名、密钥、外部XOR证书、候选32位消息',
      'BC2009-int64-adapted':'公开ID、训练精度、int64编码规则、密钥、MSB特征证书',
      'DCT2018-adapted':'公开ID、字段/分组规则、密钥、DCT符号证书'}
    rows=[]
    for r in old:
        rows.append(dict(method=r['method'],status='existing_formal',input='有限数值表；网格/序列仅按已登记数值视图适配',verification_target=r['use'],mechanism=r['parameters'],auxiliary=aux[r['method']],decision='保留已有实现与评价；不重新运行',boundary=r['limitation'],evidence=r['source']))
    rows.append(dict(method=z.NAME,status='new_formal_adaptation',input='有稳定ID及字段名的有限数值矩阵；原文为JSON数值叶节点',verification_target='候选数值内容与外部消息证书的匹配核验',mechanism='字段路径排序、数值字符LSB、RSD邻接、(7,4)循环码、BP解码',auxiliary='密钥、32位候选消息、公开ID/字段、含大量原数值信息的字符证书、可信登记摘要',decision='原文算法已核查；区别于现有5种特征机制；完成21数据集评价',boundary='适配而非逐位复现；同奇偶字符可碰撞；非逐单元完整性；无保密性及鲁棒性结论',evidence='https://doi.org/10.3390/electronics13030655; '+paper_source('Zhao2024')))
    candidates=[
      ('Salim2020','duplicate_control','混合关系表的数值字段','完整性核验','列哈希汇总、规范排序、密钥哈希','密钥（可为图像）、可信登记摘要/原表注册','核心可由已有CanonicalHash对照表达，不作为独立新基线；图像密钥并非排除理由','未实现原文完整CA系统','https://doi.org/10.35940/ijrte.F6996.038620; '+paper_source('Salim2020')),
      ('He2020','not_zero','JSON等半结构化数值数据','来源核验','RSD/循环码；直接修改数值','密钥与编码参数','属于直接嵌入方案，不能计入零水印；本批不扩展直接方法','与Zhao2024区别在于是否修改发布数据',paper_source('He2020')),
      ('ColumnarWM2018','not_zero','列式数据库','数据完整性','通过元素排列编码','列存储顺序与密钥','改变存储排列，不是外部证书型零水印','当前接口不实现列式数据库存储排序','https://doi.org/10.5220/0006857203430353'),
      ('PhiMark2026','pending_full_algorithm','关系型数据','完整性/来源核验（摘要层面）','分区掩码、GA及哈希特征（摘要）','待原文核定','未取得足够算法正文，不用猜测实现','当前仅候选，不计覆盖','https://www.sciencedirect.com/science/article/pii/S0306457326001731'),
      ('Yang2012','pending_full_algorithm','关系型数据','版权核验','分类相关特征，具体步骤待核定','待原文核定','算法证据不足，不适配','不以标题推断可复现性','https://doi.org/10.1109/ICSESS.2012.6269398'),
      ('DarwishSelim2019','pending_full_algorithm','关系型数据','完整性核验','GA与外部虚拟记录，待完整主来源核查','虚拟记录/登记信息，待核定','出版社全文未取得，不用二手摘要代替算法','尚不能确认与现有机制的实质差别','https://doi.org/10.29099/ijair.v3i1.65'),
      ('TIN-DEM2021','structure_not_covered','三角网顶点、边及连接关系','DEM来源核验','TIN边长特征','网格拓扑、密钥、外部证书','保留独立结构候选；历史TIN材料不重复计为新实现','规则网格不等于TIN；当前21数据集没有对应拓扑验证','https://www.mdpi.com/2220-9964/10/8/559'),
      ('ZIRCON2023','system_not_covered','IoT数据包及网络路径','网络数据来源追踪','网络零水印与外部登记系统','路由/节点信息与外部数据库','静态数值表不足以评价论文完整机制','不把通用哈希冒充网络溯源系统','https://arxiv.org/abs/2305.00266'),
      ('LBP-hash2023','not_pure_zero','关系型数据','完整性/版权核验','LBP、哈希与LSB混合嵌入','密钥、特征与嵌入参数','含修改数据的嵌入环节，不计纯零水印','不在本批直接方法扩展范围','https://www.sciencedirect.com/science/article/pii/S0169023X23000885'),
      ('BlockchainTTP2021','out_of_numeric_scope','非数值字符串','登记/来源核验','字符串处理与区块链登记','链上/可信第三方信息','论文机制排除数字，不满足当前数值输入条件','不做未经论文支持的数值替换','https://www.techscience.com/cmc/v70n1/44445/html'),
      ('Rel-Zero2026','out_of_numeric_scope','图像块','图像核验','图像块配对','图像特征及证书','保护对象为图像，退出当前数值方法范围','区别于以图像作为消息','https://arxiv.org/abs/2603.17531'),
      ('Hamadou2011','excluded_by_user','关系型数据库','完整性核验','不继续推断算法','未核定','用户明确因缺全文取消该baseline','不重新加入候选开发队列','用户授权记录；既有zero_expansion_v2文献登记')]
    for m,s,i,v,me,a,d,b,ev in candidates:rows.append(dict(method=m,status=s,input=i,verification_target=v,mechanism=me,auxiliary=a,decision=d,boundary=b,evidence=ev))
    u.csvwrite(OUT/'zero_watermark_coverage.csv',rows)
    (OUT/'zero_watermark_coverage.md').write_text('# 零水印覆盖与候选处置\n\n已有5项＋新增1项；另列12项候选/排除记录，后者不计正式方法数。只核验、不运行鲁棒性曲线。图像消息或图像密钥不等于保护图像的算法。\n\n'+mdtable(rows,['method','status','input','verification_target','mechanism','auxiliary','decision','boundary','evidence']),encoding='utf8')
    return rows

def crosswalk():
    rows=u.rows(ROOT/'reports/rp1_evaluation_revision_v1/original_dataset_crosswalk.csv')
    updates={}
    def add(m,data,structure,current,gap,source,locator,status='primary_fulltext_checked',relationship='结构对应，非同一原始数据'):
        updates[m]=dict(original_dataset=data,data_structure=structure,current_counterparts=current,covered='数值适配、检测/消息核验及现有用途评价；具体兼容范围见current_datasets',actual_gap=gap,evidence=source,locator=locator,status=status,relationship=relationship)
    forest='D24 Forest CoverType'
    for m,p,loc in [('AK','AK2002','§5.2，PDF第10页'),('HGW','HGW2019','§3，PDF第9页'),('SDHSW','SDHSW','§4实验设置'),('DCT2018-adapted','A fragile zero watermarking schema','§4，PDF第7页')]:
        add(m,'Forest CoverType；原文使用数值/整数属性','混合表中的数值子表',forest,'原文行数、列子集、消息长度及检测协议未逐项复现',paper_source(p),loc,relationship='同一公开数据源，不同实验配置')
    add('NSHGW','Forest CoverType（主来源摘要明确命名）','整数关系表',forest,'全文具体设置未核实','https://journals.sagepub.com/doi/10.1177/1550147720921769','摘要','primary_abstract_dataset_named','同一公开数据源；仅数据名称已核实')
    add('Camara2014-adapted','Forest CoverType，10个整数属性','整数关系表',forest,'分块、字段子集及评价目标与原文有适配差异','https://onlinelibrary.wiley.com/doi/10.1155/2014/697165','§5',relationship='同一公开数据源，不同实验配置')
    add('KhanHusain2013-adapted','Forest CoverType，10个整数属性','整数关系表',forest,'未复现原文攻击分类器；本项目不运行零水印攻击曲线','https://onlinelibrary.wiley.com/doi/10.1155/2013/796726','§3，原文记录数存在印刷差异，以数据源为准',relationship='同一公开数据源，不同实验配置')
    add('B2Mark','Forest CoverType、Boston Housing、Energy Efficiency、Student Performance、Iris、Wine、合成数据','数值/混合表',forest+'；D13 Concrete、D16 Appliances为回归结构对应','Wine Quality不是Wine；Appliances不是Energy Efficiency；其余原数据未接入','https://raw.githubusercontent.com/yihzheng258/B2Mark/main/README.md','作者仓库数据列表','author_repository_dataset_list','部分同源，其余仅结构对应')
    add('TabularMark','Forest CoverType、HOG手写数字特征、Boston Housing、合成数据；清洗实验Adult/Hospital','表格特征、混合表',forest+'；D13等数值回归表','未覆盖原文混合表清洗流程；不为匹配原文引入图像任务',paper_source('TabularMark'),'§4.1–4.2及清洗实验','primary_fulltext_checked','部分同源，其余仅结构对应')
    add('Dataset-DWT','minimum temperature与sunspots；原文使用3600/2800个条目','单变量时间序列','D09电力、D10空气质量、D18气温','不是原文两条序列；无需仅为名称一致自动新增',paper_source('Dataset Watermarking Using the Discrete Wavelet Transform - publisher'),'§4.1，PDF第4页')
    add('Energy-frequency-NN','Pecan Street住宅负荷、DKASC光伏时间序列','能源时间序列','D09电力、D16设备能耗','无原光伏数据；采样频率、频谱及数据来源不同',paper_source('Deep-Learning-based Frequency'),'案例实验节；PDF预检UNAVAILABLE，不提供页码','primary_text_checked_preflight_unavailable')
    add('CuiXu2020-adapted','材料科学数据共享网镍基高温合金成分，11352条记录','材料成分数值表','D17超导材料、D13混凝土','材料域/数值表结构对应，不是同一合金成分数据及用途',paper_source('Research on Copyright Protection'),'§5，PDF第7页')
    add('RCV','Circuit Load Data of Singapore，负荷与实时价格','多变量能源时间序列','D09、D16','无原价格—负荷联合数据；协方差机制只在现有字段上适配',paper_source('A statistical characteristics preserving'),'§3，PDF第7页')
    add('Medical-CP','CureMD肿瘤EMR、妇科EMR','含数值字段的混合记录','D20 PTB-XL仅对应数值医疗信号；D01等对应表格结构','ECG不等于EMR；没有原私有EMR字段及特征重要性约束',paper_source('An Optimized Information-Preserving'),'§IV，PDF第12页')
    add('Ontology-guided','法国住院记录，508000条、15属性','带语义约束的混合关系表','D01等字段约束数值表；D20信号数据','通用字段约束不等于原文医学本体；未覆盖原混合表语义',paper_source('Robust Watermarking of Relational'),'§VI.A，PDF第8页')
    add('Li2005-adapted','顺序主键＋均匀[0,1]数值的合成表','主键数值关系表','D01/D24等数值子表','未运行原完整多买家/合谋协议',paper_source('Fingerprinting Relational Databases Schemes'),'§5.4，PDF第9页')
    add('Shehab','CIMEG客户电力记录子集150000条；均匀/正态合成数据','能源数值表/时间序列','D09、D16','不是原CIMEG数据；原全部优化约束未逐项复现',paper_source('Watermarking Relational Databases Using Optimization'),'§9，PDF第26–27页')
    add('Sion','Walmart销售数据库StoreVisits子集；均匀/正态合成数据','业务数值关系表','D11等业务特征表','访问量、事务表及关联约束不等同于购物意向特征',paper_source('Rights Protection for Relational Data'),'§6，PDF第12–13页')
    add('QIM','数值信号与高斯信道理论分析；未据此登记单一关系型数据集','数值序列/信道模型','当前数值矩阵/序列','当前预算与字段约束适配不等于原理论条件',paper_source('QIM2001'),'§VII')
    add('MomentCorr','CASC Census（1080×13）、Tarragona（834×13）','统计数值表','D01等数值表','没有原两套统计表及相同噪声设置','https://www.researchgate.net/publication/220354602_WATERMARKING_NUMERICAL_DATA_IN_THE_PRESENCE_OF_NOISE','§6.1，作者上传全文','author_fulltext_checked')
    add('WATERMILL','Forest CoverType；合成products/carts及跨表金额约束','单表＋多表关联约束',forest+'；当前字段约束数值表','尚无跨表JOIN/购物车合计约束评价；不能用分类保持替代','https://www.researchgate.net/publication/3297880_Watermill_An_Optimized_Fingerprinting_System_for_Databases_under_Constraints','§8，作者上传全文','author_fulltext_checked','部分同源；多表约束未覆盖')
    add('Zhou2007-BCH-core-adapted','§5展示选择、增加、修改实验，未明确命名原始数值数据集','数值数据库＋图像消息','D24及其他兼容数值表','无法建立同名数据映射；当前只评价BCH数值核心，不含TTP仲裁',paper_source('An additive-attack-proof'),'§5，PDF第5页','primary_checked_dataset_not_named')
    for r in rows:
        r.setdefault('data_structure','待原文进一步确认')
        r.setdefault('current_counterparts','已有兼容数据清单见current_datasets；不据此推断原数据一致')
        r.setdefault('covered','已有实现及用途结果；原论文数据对应关系单独核定')
        r.setdefault('actual_gap','原始数据名称/设置尚无足够证据，不虚构缺口或自动下载')
        if r['status']=='primary_local_text_checked':
            r['data_structure']='ECG波形' if r['method']=='ECGMetadata' else ('数值时间序列' if r['method'] in ('SelfID','SensorStream','Huang2009-cluster-adapted') else '数值/混合关系表')
            r['current_counterparts']={'ECGMetadata':'D20 PTB-XL；不是MIT-BIH','SelfID':'D18/D19气象水文序列','SensorStream':'D15传感器、D18气象','Huang2009-cluster-adapted':'D18 ERA5；不是兰州站点','Zhang2011-numeric-adapted':'D01等数值子表；不覆盖文本嵌入'}.get(r['method'],forest if 'Forest' in r['original_dataset'] else 'D01/D24等数值表')
            r['actual_gap']='数据源/字段/记录规模/消息设置未逐项复制；混合表方法仅数值部分在范围内'
        r.update(updates.get(r['method'],{}))
    rows.append(dict(method=z.NAME,paper='Robust Soliton Distribution-Based Zero-Watermarking for Semi-Structured Power Data',paper_source='https://doi.org/10.3390/electronics13030655',original_dataset='国家电网客户服务中心南方分中心私有JSON业务文件',current_datasets=list(u.quality()),relationship='数值叶节点适配，非原JSON数据',evidence=paper_source('Zhao2024'),locator='§3算法、§4实验；PDF第11页起实验',status='primary_fulltext_checked',action='evaluate numeric adapter only; no private dataset acquisition',data_structure='层次JSON中的数值内容',current_counterparts='21数据集的现有数值视图，每个最多64行',covered='数值字符序列、证书注册、消息解码及错误凭据负例',actual_gap='未覆盖原生JSON层次/模式变化、私有业务数据及原500–3000位消息配置'))
    assert len(rows)==40 and len({r['method'] for r in rows})==40
    u.csvwrite(OUT/'original_dataset_crosswalk.csv',rows)
    (OUT/'original_dataset_crosswalk.md').write_text('# 原论文数据与当前数据对应\n\n完整登记40个方法身份；未知项明确保留，不将“登记完成”等同于“全文核查完成”。相同数据源也不表示相同划分、字段、规模、消息与检测条件。\n\n'+mdtable(rows,['method','original_dataset','data_structure','current_counterparts','covered','actual_gap','status','locator','evidence']),encoding='utf8')
    return rows

def results():
    allrec=u.read(e.OUT/'all_records.json');val=[r for r in allrec if r['phase']=='validation']
    original=u.rows(OLD/'use_impact_main_table.csv');compact=u.rows(OLD/'applicability_main_table.csv');new=[];summary=[]
    for d,quality in u.quality().items():
        rs=[r for r in val if r['dataset']==d];assert len(rs)==3
        passes=sum(r['validation']['detection_pass'] for r in rs)
        payloads=sum(r['same']['full_message'] for r in rs)
        conditions=[r['validation'] for r in rs]
        row={k:'' for k in original[0]}
        row.update(dataset=d,dataset_name=quality['dataset_name'],method=z.NAME,group='zero_watermark',status='evaluated_including_failures',source_protocol='zero_scope_v1',repeats=3,primary_metric=quality['primary_metric'],information_bits=32,coded_bits=[r['coded_bits'] for r in rs],side_bytes=[r['certificate_bytes'] for r in rs],original_required='partial_original_values_in_external_certificate',support_samples=[r['numeric_rows'] for r in rs],detection_pass=passes,full_message_recovered=payloads,full_message_observed=3,field_check_pass=3,budget_check_pass='not_applicable_no_embedding',finite_outputs_pass=3,watermark_nrmse=[0,0,0],detection_conditions=conditions,records=[u.rel(e.recorddir(d,'validation',r['repeat'])/'record.json') for r in rs],native_task_metrics=[r['original_task_metrics'] for r in rs],baseline_limitations=quality['limitations'],information_scope='32 external message bits; NOT embedding capacity',task_evidence='Unmodified input; frozen original metrics reused. No new inference; no claim of adequate task model quality.',task_change=[0,0,0],numeric_rows=[r['numeric_rows'] for r in rs],source_shape=rs[0]['source_shape'],current_comparison_group=d+'-zero-rsd-own-calibrated-condition',current_peer_count=1,current_comparison_status='different_support_and_certificate_access_not_rank_comparable',current_detector_access='certificate_with_partial_original_values',current_application_status='conditional credential checks only; no universal integrity guarantee',public_ID_required=True,partial_original_values_in_auxiliary=True,bit_accuracy=[r['same']['bit_accuracy'] for r in rs],erased_bits=[r['same']['erased_bits'] for r in rs],pipeline_seconds=[r['registration_seconds']+r['verification_seconds'] for r in rs],application_verdict='no_universal_use_or_integrity_label',new_evidence_report='reports/rp1_zero_scope_v1/report.md',zero_scope='no robustness; first min64 numerical rows; feature parity collisions; other-content negatives rejected by length',thresholds=[r['validation']['threshold'] for r in rs],conditional_upper95=[r['validation']['conditional_upper95'] for r in rs])
        new.append(row)
        cr={k:row.get(k,'') for k in compact[0]};cr.update(information_scope=row['information_scope'],task_evidence=row['task_evidence'],task_change=row['task_change'],zero_scope=row['zero_scope'],interpretation=row['current_application_status']);compact.append(cr)
        summary.append(dict(dataset=d,dataset_name=quality['dataset_name'],method=z.NAME,numeric_rows=rs[0]['numeric_rows'],fields=rs[0]['fields'],full_message_recovered=payloads,repeats=3,detection_pass=passes,bit_accuracy=[r['same']['bit_accuracy'] for r in rs],false_wrong_key=[sum(t['wrong_key_score']>=r['validation']['threshold'] for t in r['null_trials']) for r in rs],false_wrong_message=[sum(t['wrong_message_score']>=r['validation']['threshold'] for t in r['null_trials']) for r in rs],false_families=[r['validation']['false_families'] for r in rs],other_rejection_reasons=[r['other']['reason'] for r in rs],threshold=rs[0]['validation']['threshold'],certificate_bytes=[r['certificate_bytes'] for r in rs],registration_seconds=[r['registration_seconds'] for r in rs],verification_seconds=[r['verification_seconds'] for r in rs],modified_cells=0,task_change=0,task_evidence=row['task_evidence'],conditions=row['zero_scope'],records=row['records']))
    merged=original+new;assert len(merged)==len(compact)==840
    u.csvwrite(OUT/'use_impact_main_table.csv',merged);u.csvwrite(OUT/'applicability_main_table.csv',compact);u.csvwrite(OUT/'new_method_results.csv',summary)
    zero_names={r['method'] for r in u.rows(ROOT/'reports/rp1_evaluation_revision_v1/zero_scenarios.csv')}|{z.NAME}
    zero=[r for r in merged if r['method'] in zero_names];assert len(zero)==126
    fields=['dataset','dataset_name','method','status','repeats','information_bits','coded_bits','detection_pass','full_message_recovered','side_bytes','original_required','support_samples','current_comparison_group','current_comparison_status','records','task_evidence','zero_scope']
    u.csvwrite(OUT/'zero_grouped_comparison.csv',[{k:r.get(k,'') for k in fields} for r in zero])
    u.write(OUT/'method_scope.json',dict(methods=[dict(method=m,group=next(r['group'] for r in merged if r['method']==m)) for m in sorted({r['method'] for r in merged})],source_index='reports/rp1_zero_scope_v1/use_impact_main_table.csv',historical_scope='configs/rp1/numerical_scope_v9/method_scope.json',addition=z.NAME,datasets=list(u.quality()),note='Historical frozen registries untouched; adaptation identities, not perfect paper reproductions.'))
    return summary,merged

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cov=coverage();cross=crosswalk();summ,merged=results()
    counts=Counter(r['status'] for r in cross)
    failed=[r for r in summ if r['detection_pass']!=3]
    text='''# 零水印扩展、文献覆盖与原始数据对应报告

本轮完成覆盖登记、40项方法的原论文数据对应表，以及1项满足算法证据/机制差异/数值输入条件的新适配。现有5项零水印直接复用，新增Zhao2024-RSD-adapted；当前为34项直接方法＋6项零水印、21数据集、840个登记组合。组合数包含不兼容与编码退化，不能称为840个成功实验。

## 1. 交付及范围

- [零水印覆盖表](zero_watermark_coverage.md)：6项正式适配＋12项候选或排除登记，记录输入、核验目标、辅助信息、纳入/排除依据。
- [原论文数据对应表](original_dataset_crosswalk.md)：40项方法逐一登记；原始名称、结构、当前对应数据、实际缺口、证据等级独立列出。
- [新增方法结果](new_method_results.csv)、[6方法分组比较](zero_grouped_comparison.csv)、[统一适用条件表](applicability_main_table.csv)、[完整用途主表](use_impact_main_table.csv)。
- [冻结协议](../../configs/rp1/zero_scope_v1/protocol.json)、[执行记录](../../results/rp1_zero_scope_v1/execution_receipt.json)、[复核记录](../../results/rp1_zero_scope_v1/verification.json)。

## 2. 新增方法与实际结果

Zhao等2024年《Robust Soliton Distribution-Based Zero-Watermarking for Semi-Structured Power Data》保护半结构化电力数据。本项目提取排序数值字符，以RSD邻接和(7,4)循环码生成外部证书，用BP恢复32位消息。原文和适配差异见冻结协议；包括数值序列化、明确PRNG、原文歧义公式的解释及实验消息长度。它是可复算数值适配，不能称为原文系统的完全复现。[原论文](https://doi.org/10.3390/electronics13030655)

21数据集各3次校准注册、3次验证注册，共126次注册；没有新增嵌入、模型训练或任务推理，没有零水印鲁棒性实验。每份注册只使用已有输入前min(64,n)个数值行和全部选定字段；多维数据展平后的64行不等于64个完整序列或整个数据集。

63次验证均完整恢复消息（32/32位），51/63次通过冻结检测要求；13/21数据集三次均通过。8个数据集有失败，原因是错误候选消息误接受使该条件下的置信上界不满足登记要求。阈值只由校准结果确定，未根据验证失败修改。

'''
    text+=mdtable(failed,['dataset','dataset_name','detection_pass','repeats','full_message_recovered','false_wrong_key','false_wrong_message','threshold'])
    text+='''
关键限制：

- 外部证书保存大量原数值字符，不能与“不提供原数据信息”的检测方法直接排名；文件字节数单独报告，不声称保密。
- 其他真实内容负例均因字符序列长度不符而拒绝。这只能支持本次格式/长度检查，不能证明相同长度的数据可可靠区分。
- 实现测试中，不同数值（如11111111与33333333）可具有相同字符最低位，导致相同特征。这一反例保留，说明该适配不是任意单元修改都可检出的完整性校验。
- 新方法的任务变化为0来自输入未修改及既有基线复用，不是再次训练或推理产生的新任务结果，也不能修复原始模型本身的不足。
- 39组校准与59组验证错误密钥/消息负例属于本协议；不能与旧方法不同负例数、支持行数、辅助信息的结果直接比较强弱。所报上界是固定输入和伪随机凭据条件下的诊断，不是跨数据总体保证。

## 3. 数据对应结论

Forest CoverType已对应多项关系型方法的原始公开数据，但“同数据源”不等于原文的字段、规模、攻击、消息和模型配置已完全复现。Wine Quality与Wine识别数据、Appliances Energy与Energy Efficiency、PTB-XL与MIT-BIH均不能混称同一数据集。

当前覆盖数值表、时间序列、多变量信号和规则网格。实质性未覆盖条件主要是多表JOIN/聚合约束、带模式变化的原生JSON、TIN拓扑；原EMR语义约束也没有被通用字段检查代替。私有合金、医疗、电力原数据未获取不自动要求新增数据集，优先判断能否由现有结构验证目标结论。

原论文证据等级计数：

'''
    text+=mdtable([dict(status=k,methods=v) for k,v in sorted(counts.items())],['status','methods'])
    unresolved=[r['method'] for r in cross if r['status']=='not_verified_this_batch']
    text+='\n仍待补原论文数据来源证据：'+ '、'.join(unresolved)+'。Gort2017仍仅有相关作者学位论文依据；NSHGW仅核实主来源摘要的数据名称，B2Mark为作者代码仓库列表。不得将这些条目改写为已核实原文完整实验。\n'
    text+='''
## 4. 接下来只补会改变结论的证据

1. 若要支持新方法的内容区分能力，应单独预注册“长度匹配的不同内容”负例；当前报告不越过已有证据。字符奇偶碰撞已经明确，无需重复大规模证明。
2. 若要主张关系型约束覆盖，再补一个多表JOIN/聚合用途；不为复刻每个论文数据集名称批量下载。
3. 尚缺全文/机制的候选保留待查；Hamadou2011按用户决定排除。无需为增加数量实现重复哈希或不适用的图像/网络方案。

复算入口：`PYTHONPATH=src .venv/bin/python scripts/rp1/zero_scope_evaluate_v1.py run`复用保存记录并核查冻结来源；`zero_scope_report_v1.py`生成表；`zero_scope_verify_v1.py`复核。历史819行及其科学指标、参数权衡、异常检测和鲁棒性关联保持不变。
'''
    (OUT/'report.md').write_text(text,encoding='utf8')
    u.write(OUT/'audit_manifest.json',dict(source_table=u.rel(OLD/'use_impact_main_table.csv'),old_rows=819,new_rows=21,total_rows=840,methods=40,zero_methods=6,zero_candidates_or_exclusions=12,datasets=21,crosswalk_status=dict(counts),sources=u.SOURCES))
    print('PUBLISHED',len(cov),len(cross),len(merged),flush=True)

if __name__=='__main__':main()
