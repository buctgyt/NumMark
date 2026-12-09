"""Reviewed primary-source dataset facts; no watermark results are changed."""
from scripts.rp1 import relational_query_v1 as b
from scripts.rp1.zero_scope_report_v1 import mdtable
u=b.u

def audit():
    rows=u.rows(b.ROOT/'reports/rp1_zero_scope_v1/original_dataset_crosswalk.csv')
    facts={
      'BC2009-int64-adapted':dict(paper='A Generic Distortion Free Watermarking Technique for Relational Databases',
        original_dataset='已核实用于算法说明的假设Employee表：emp_id、emp_name、salary、location、position；不把示例登记为公开实验数据集。',
        paper_source='https://doi.org/10.1007/978-3-642-10772-6_19',
        evidence='https://www.researchgate.net/publication/257821937_generic_DFWTRB',
        locator='作者上传原文的Algorithm2之后Employee示例、Functional Abstraction、Watermark Detection及Conclusions片段；网页正文索引，不使用PDF页码作为已验证锚点。',
        status='primary_author_example_verified_not_public_benchmark',data_structure='混合类别/数值关系表，以主键划分并从字段取MSB',
        current_counterparts='D01等已登记数值表是数值子集适配，signed-int64编码仍是本项目规则',
        relationship='结构适配；不是同一Employee数据；仅能确认示例身份，未获得可下载的原实验数据资产',
        covered='数值表证书生成与核验；不能据此声称覆盖原文类别字段',
        actual_gap='公开索引明确示例是假设表；本次未取得本地完整PDF，因此不作“论文绝对没有其他实证数据”的穷尽断言。没有可据此复现的公开Employee数据。'),
      'DEM-DCT':dict(original_dataset='我国1:1万DEM；5m网格分辨率，512×512高程矩阵；所读数据段未给出区域名称或下载链接。',
        evidence='baselines_paper/基于DCT域数字水印技术的DEM版权保护研究.pdf',locator='PDF第5页/印刷页218，水印嵌入①；第6–8页为误差、派生地形量与攻击评价。既有结构预检PASS；pypdf正文可读，PDFium部分中文字体渲染缺失。',
        status='local_fulltext_dataset_spec_verified',data_structure='规则二维高程网格；数值DEM不是普通图像保护',
        current_counterparts='D04 OISST、D07 PDEBench目前仅提供规则网格数值适配',relationship='仅网格结构相似；数据源和变量均不同',
        covered='已有网格适配嵌入、检测及本项目任务指标',actual_gap='当前没有DEM高程数据及坡度/等高线/地形结构评价；这是明确的用途覆盖缺口，不以OISST代替。原区域/数据文件仍未识别。'),
      'Farfoura-PEE':dict(original_dataset='作者生成的合成关系表：80000行、9字段（主键1＋数值8）。',
        evidence='baselines_paper/Farfoura2012_Time_stamping_PEE.pdf',locator='PDF第11页/印刷页3195，Section5 Experiments；出版社在线Experiments片段可交叉核对。结构预检PASS。',
        status='local_fulltext_dataset_spec_verified',data_structure='含主键与多个数值字段的合成单表',
        current_counterparts='D01、D24等已有真实数值表；不把21个真实数据源称为作者生成表',relationship='结构覆盖；不是原合成数据或相同随机样本',
        covered='数值单表、不同规模和字段约束；本项目保留适配差异',actual_gap='所读实验段未提供可复用生成器、随机种子或数据下载；没有必要为匹配论文名称虚构一份“同源合成数据”。'),
      'GAHSW':dict(original_dataset='UCI Forest CoverType；论文从581012行、54属性中选1000行和10个数值属性，再加合成主键。',
        paper_source='https://doi.org/10.1109/TKDE.2018.2851517',
        evidence='https://www.researchgate.net/publication/326073099_A_New_Robust_Approach_for_Reversible_Database_Watermarking_with_Distortion_Control',
        locator='作者Donghui Hu上传全文，Section4 Experimental Results and Analysis开头；作者稿2018，卷期2019。',
        status='primary_author_fulltext_dataset_verified',data_structure='关系表中的整数数值列＋合成主键',
        current_counterparts='D24 Forest CoverType（同一UCI数据来源）',relationship='数据源相同；样本子集、主键、预算、划分与模型不等同',
        covered='D24现有适配和任务、检测结果已经覆盖该来源',actual_gap='不是新增数据集缺口；原论文1000行子集和具体实验条件不等同当前协议。'),
      'PKF':dict(original_dataset='Forest CoverType（FCT，UCI31）与Gas Sensor Array Drift（GSAD，UCI224）。',
        evidence='https://doi.org/10.1145/3820040',locator='2026 TKDD正式论文在线正文索引，Section8.1、Tables3/5及脚注2/3；直接打开403，搜索索引可见原文。未以ICPR2024前身代替。',
        status='primary_publisher_index_dataset_verified',data_structure='数值表，无需主键的水印；类别列不修改',
        current_counterparts='D24 Forest CoverType；D22 UCI Gas Sensor Drift（metadata.source_page=UCI224）',
        relationship='两项数据源相同；当前数值视图、分割、模型和消息功能须按本项目记录解释',
        covered='当前已包含两项原论文数据来源；不是要求再新增两份数据',actual_gap='原文实验子集与当前受限输入范围不同；同源不表示全量、同分割或完整复现。'),
      'SCPW':dict(original_dataset='SOCR-HW身高/体重浮点数值表，源表25000条；默认实验1500条并创建虚拟主键。原文引用Heywhale镜像；SOCR官方说明该名称对应的25000条记录为模拟数据。',
        evidence='baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf ; https://www.heywhale.com/mw/dataset/60df18bb3f2448001703fa8a/file ; https://wiki.socr.umich.edu/?title=SOCR_Data_Dinov_020108_HeightsWeights',
        locator='PDF第7页/印刷页2335，IV-A.1 Implementation Details及IV-A.2 Metrics；第8页/2336 IV-B.1；第13页/2341参考文献[34]。14页结构预检PASS，实验设置页已视觉核对。',
        status='local_fulltext_dataset_spec_verified',data_structure='低维相关浮点数值表（身高、体重）＋虚拟主键',
        current_counterparts='当前21数据集未包含SOCR-HW；D01/D13/D24等只有数值关系表结构对应，不是同源数据',
        relationship='数值表结构覆盖；原数据源未覆盖。SOCR官方来源属性可核查，但Heywhale文件字节及论文子集未取得，不宣称哈希一致。',
        covered='已有SCPW数值适配及21数据集结果保持；不是原论文SOCR-HW配置复现',
        actual_gap='缺同源SOCR-HW实验。原文设置段未说明1500条的抽样索引/随机种子；默认100信息位、p=1、k=3、sigma_R=0.01、GA种群80/迭代200。统计评价为MAE及均值/方差/协方差变化；未据此证明机器学习任务保持。是否补同源实验需由结论需求决定，不自动扩充数据。'),
      'ST-Mark':dict(original_dataset='CMEMS：Global Ocean 1/12° Physics Analysis and Forecast Updated Daily；Global Ocean Biogeochemistry Analysis and Forecast。2023年SAL、TEM、SSTA取南海，CO2取中东太平洋；前两者含深度轴。',
        evidence='https://www.mdpi.com/2076-3417/16/16/8009',locator='出版社原文索引Section4.1 Experimental Data及Data Availability Statement；直接网页429、PDF403，索引可读正文；不称本地PDF已获取。',
        status='primary_publisher_index_dataset_verified',data_structure='经度×纬度×时间表面场，以及含深度的四维数值场',
        current_counterparts='D04 OISST海温；D07 PDEBench、D18 ERA5为其他规则科学网格',
        relationship='科学网格与部分变量类型相似；NOAA OISST不是CMEMS原数据源',
        covered='本项目当前已测数值场适配和任务',actual_gap='原CMEMS四变量、深度轴及区域/年度条件未等价覆盖；如需原场景结论，再按明确需求接入，不能仅凭海洋领域名称算覆盖。')}
    revised=[]
    for row in rows:
        if row['method'] in facts:
            revised.append(dict(row,**facts[row['method']],action='retain existing benchmark; dataset-source identity audited separately',audit_date='2026-10-25'))
        else:revised.append(row)
    seven=[r for r in revised if r['method'] in facts]
    u.csvwrite(b.REPORT/'original_dataset_crosswalk.csv',revised);u.csvwrite(b.REPORT/'remaining7_source_audit.csv',seven)
    display=[dict(方法=r['method'],原论文输入=r['original_dataset'],当前对应=r['current_counterparts'],结论=r['relationship'],证据状态=r['status']) for r in seven]
    notes='''# 剩余7项原论文数据来源核查

本轮7项均完成证据审查：6项的实验输入名称或规格已确定；BC2009定位到作者原文的假设Employee示例，不能作为公开实测数据源。用户补充SCPW本地原文后，实验数据来源缺口已关闭。这里的“完成核查”不等于7项全部拿到数据文件。原40项表中其他33项原字段保持，不提升它们原有的证据等级。

'''+mdtable(display,list(display[0]))+'''

## 可复核定位

'''
    for r in seven:
        notes+=f"- **{r['method']}**：{r['paper']}。证据：{r['evidence']}。定位：{r['locator']} 实际缺口：{r['actual_gap']}\n\n"
    notes+='''## 归纳与处理

GAHSW和PKF的数据来源已有对应项，不能将同一Forest CoverType重复计为新数据集。Farfoura使用自生成表，当前真实表覆盖结构，但不声称恢复其随机数据。DEM-DCT和ST-Mark暴露的是变量/结构/用途差异，分别为DEM地形数据、CMEMS多变量及深度轴；仅增加相似二维数组不能补足这些原场景主张。

本轮不自动新增数据，也不修改任何历史水印结果或适配身份。若以后需要证明DEM地形用途，应再取得有坐标/单位的DEM并设计坡度等评价；若需要ST-Mark原多维海洋场结论，再核查可访问CMEMS切片。已有OISST科学用途结果继续有效，但不能替代这些未测输入条件。

SCPW已按用户提供的本地全文补齐：原文IV-A使用SOCR-HW，默认1500条、100信息位、间隔p=1、每组潜在信息长度k=3、sigma_R=0.01、GA种群80/迭代200。IV-B.1重复10次取均值，比较MAE、均值/方差/协方差变化；不能将统计保持直接等同于预测或分类性能保持。正文设置段未给出1500条的抽样索引和随机种子，因此仅核实默认规模，不称子集已复原。

论文参考文献[34]指向[Heywhale数据页面](https://www.heywhale.com/mw/dataset/60df18bb3f2448001703fa8a/file)。[SOCR官方说明](https://wiki.socr.umich.edu/?title=SOCR_Data_Dinov_020108_HeightsWeights)将同名25000条身高/体重记录明确称为模拟数据；不将其登记为25000人的真实观测数据或临床数据。尚未下载镜像文件逐字节比对，所以数据名称/来源链核实与文件相同性分开。现有21数据源均无SOCR-HW，不以Forest CoverType冒充对应。模拟数据集的属性与“生成型水印算法”分类是不同问题，本轮不因此修改任何算法纳入规则。

访问与文件：Farfoura全文从公开原论文镜像取得，已归档baselines_paper并与出版社题名/DOI和实验片段交叉核对。DEM使用既有本地原文；SCPW使用用户补充的14页本地原文，SHA256及结构预检已登记。GAHSW依据作者上传全文网页；PKF和ST-Mark依据出版社搜索可见的原文段落，直接访问受限。BC的作者旧PDF链接404、CiteSeer下载SSL失败，但作者上传的Algorithm2后示例可读。未取得的PDF不生成空壳文件、不标为全文已下载。

来源字段、文件hash、局部PDF结构预检和检索范围见sources/source_manifest.json。原论文数据映射不等于方法完全复现：消息、辅助信息、数值表示、预算、子集和任务条件仍由各冻结实验协议定义。
'''
    (b.REPORT/'remaining7_source_audit.md').write_text(notes)
    (b.REPORT/'original_dataset_crosswalk.md').write_text('# 40项方法的原论文数据对应\n\n最新七项审查见[说明](remaining7_source_audit.md)。完整字段见[CSV](original_dataset_crosswalk.csv)；非本批33项证据等级保持。\n\n'+mdtable([dict(方法=r['method'],原论文数据=r['original_dataset'],证据状态=r['status'],实际缺口=r['actual_gap']) for r in revised],['方法','原论文数据','证据状态','实际缺口']))
    old_by={r['method']:r for r in rows};new=u.rows(b.REPORT/'original_dataset_crosswalk.csv')
    assert len(new)==40 and all(all(r[k]==v for k,v in old_by[r['method']].items()) for r in new if r['method'] not in facts)
    files=['baselines_paper/基于DCT域数字水印技术的DEM版权保护研究.pdf','baselines_paper/Farfoura2012_Time_stamping_PEE.pdf',
      'reports/rp1_zero_scope_v1/sources/基于DCT域数字水印技术的DEM版权保护研究.preflight.json',
      'reports/rp1_relational_query_v1/sources/Farfoura.preflight.json',
      'reports/rp1_relational_query_v1/sources/DEM_DCT_pages.json','reports/rp1_relational_query_v1/sources/Farfoura_pages.json',
      'baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf',
      'reports/rp1_relational_query_v1/sources/SCPW.preflight.json','reports/rp1_relational_query_v1/sources/SCPW_pages.json']
    u.write(b.REPORT/'sources/source_manifest.json',dict(date='2026-10-25',facts=seven,local_hashes={p:u.sha(b.ROOT/p) for p in files},
        searches='Exact titles/DOIs; original publisher indexed experimental sections; author-uploaded GAHSW/BC full-text index; Jie Zhang/Fang Han author homepages and ICDE official listing for SCPW. No downstream paper dataset attributed to an upstream original.',
        source_levels='Three local original PDFs (DEM, Farfoura, user-provided SCPW); GAHSW author-uploaded text; PKF/ST publisher indexed text; BC author example. SCPW dataset origin additionally checked against SOCR official description.',
        download_url='https://iranarze.ir/storage/uploads/2017/07/7132-English-IranArze.pdf',
        resolved_experimental_dataset_specifications=6,author_example_only=1,unresolved=0,preserved_other_crosswalk_rows=33))
    print('AUDITED 7; dataset specifications 6; illustration 1; unresolved 0')

if __name__=='__main__':audit()
