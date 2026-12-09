"""Source-level adapter audit. Never runs historical experiments or classifiers."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from k1_data_adapter import ROOT,write_json,sha
sys.path.insert(0,str(ROOT/'src'))

OUT=ROOT/'reports/rp1_k1_qim_grouped_20261114_v2'


def build():
    read=lambda p:json.loads(Path(p).read_text())
    base='src/watermark/benchmark/'
    # Entry-level findings are distinct from a complete paper reproduction audit.
    definitions={
      'AK':('排除出benchmark','密钥选记录、属性与低位；输出匹配分数','当前接口为presence，无独立消息提取','按既定BER准入规则排除当前接口',base+'methods.py'),
      'B2Mark':('排除出benchmark','分字段域与密钥分组；输出匹配分数','当前接口为presence，未提供任意消息位','排除当前接口，不能把检测分数改称BER',base+'coverage2_methods.py'),
      'PKF':('排除出benchmark','同字段记录配对、PSD聚合','当前接口information_bits=0，原生PSD分数不等于消息BER','排除当前接口；该结论不代表原论文所有版本',base+'coverage3_methods.py'),
      'TabularMark':('排除出benchmark','密钥选点与噪声域；读取Original','当前接口只返回z分数，且需要原始数据','排除当前接口；不得追加虚构消息',base+'methods.py'),
      'MomentCorr':('排除出benchmark','相关性约束与矩保持优化','information_bits=0，按列相关性检测','排除当前接口',base+'literature_adapters_v8.py'),
      'QIM':('修正后已执行','全部登记候选单元均衡分64组；组内距离证据汇聚','旧K1仅64个单元；更早的通用接口额外CRC16+repeat3','新grouped64-v2已移除附加编码并恢复分组；旧配置只作诊断','scripts/rp1/k1_qim_grouped_v2.py'),
      'Li-T':('本轮机制检查通过','逐记录哈希选位置、消息位与掩码；按消息位投票','没有发现QIM式分组删减；连续数值需整数格适配和稳定行身份','复用已保存结果；精度转换对照、行身份依赖继续单列',base+'classic_numeric_v1.py'),
      'HGW':('接入前补齐覆盖规则','按消息位分组，预测误差直方图移位与逆变换','通用适配器最多选择16384个单元；这是代码中的采样上限','登记上限依据与覆盖率；不能默认全数据参与',base+'domain_methods_v5.py'),
      'Shehab':('接入前补齐覆盖规则','分区统计、受约束优化与阈值解码','旧通用接口和可配置版本默认max_rows=8192，优化预算也受限','明确选哪个版本、采样上限与优化预算；不得静默照搬',base+'recovery_foundations_v1.py'),
      'NSHGW':('接入前检查精度与边界','按消息位分组的非冗余直方图移位','旧通用runner的嵌入后投影可能破坏可解码性；历史记录有实例','保留原生输出，明确预算处理阶段，保存后核验BER',base+'coverage2_methods.py'),
      'SDHSW':('接入前检查精度与边界','方形预测、双层直方图嵌入与恢复','依赖整数表示和预测结构；不能直接把成品统一裁剪后视为同算法','明确预测输入关系及边界处理；保存后核验',base+'coverage2_methods.py'),
      'Farfoura-PEE':('接入前检查数值表示','小数预测误差扩展；辅助位置表；按位提取','本地固定点分数与位置表是适配内容；可嵌位置先检验两种消息位','登记格距、小数语义和辅助表；不能套用通用整数投影',base+'coverage3_methods.py'),
      'GAHSW':('接入前核实配对映射','同字段记录配对、GA选择与直方图移位','本地使用记录配对、有限GA样本与辅助列/skip表','核实配对与原文属性结构的对应，登记搜索覆盖',base+'coverage3_methods.py'),
      'SCPW':('接入前核实机制映射','同字段记录配对、相关性约束提案与组内提取','当前成对记录映射不同于原关系表属性结构，不能仅凭名称认定等价','对照原文明确输入映射及统计保持对象',base+'coverage3_methods.py'),
      'Sion':('接入前核实分区与搜索','统计分组、有限搜索与双阈值提取','通用接口用固定分组长度和有限搜索；旧统一投影改变输出','登记原生分区与搜索预算，禁止借裁剪满足约束后直接宣称合格',base+'coverage_methods.py'),
      'WATERMILL':('接入前核实功能范围','配对嵌入与平衡消息分配','当前是Pairing适配分支，未接完整查询约束系统；并非完整系统复现','登记支持的约束及平衡映射，保留辅助配对表',base+'coverage2_methods.py'),
      'Ontology-guided':('接入前核实领域关系','科学状态分组与约束QIM提取','数值通用版把负/零/正视为工程状态，不能替代数据集领域本体','先给出数据集状态关系，再决定是否适用',base+'numerical_adapters_v2.py'),
      'Medical-CP':('接入前核实训练依赖','训练标签估计信息增益，PSO选弱属性与幅度','允许原算法需要的训练标签；不能读评价标签；本地PSO样本和轮数受限','只用原始train拟合，登记标签依赖和搜索预算',base+'domain_methods_v5.py'),
      'DEM-DCT':('不直接用于这两套表格','真实空间块DCT，原始参照差分提取','需要空间坐标与完整块；本地最多128块，且需要Original','留在网格数据任务，不能把普通表格强制reshape为空间场',base+'domain_methods_v5.py'),
      'ST-Mark':('不直接用于这两套表格','真实空间稳定点、几何分组、量化提取','依赖空间坐标；本地稳定点块有8192上限与冻结特征表','留在空间任务，登记载体上限与参考信息',base+'domain_methods_v5.py'),
      'Dataset-DWT':('不直接用于这两套表格','连续时序窗口DWT与组内提取','通用适配要求真实连续时间窗口','留在时序任务，不以任意行顺序代替时间',base+'numerical_adapters_v2.py'),
      'RCV':('不直接用于这两套表格','时序回归、正交补偿与组内提取','存在连续版和旧整数版；不应给连续方案统一取整','留在真实时序任务，选择连续版并登记参考/目标序列',base+'recovery_foundations_v1.py'),
      'Energy-frequency-NN':('不直接用于这两套表格','原生时间窗口与频域神经编码/解码','本地最多128候选帧、实际至多64帧，16位消息及训练模型依赖','留在时序任务，登记帧覆盖、检查点与消息长度',base+'domain_neural_v5.py'),
      'SensorStream':('不直接用于这两套表格','极值、局部标签、区间均值多哈希与票数汇聚','需要时间结构；每极值最多4点、512候选搜索，16位消息；detect混入评分','留在时序任务，保留原生长度并拆分提取和评分',base+'literature_adapters_v8.py'),
      'ECGMetadata':('不直接用于这两套表格','傅里叶幅值与Hamming(7,4)；原始beta参照提取','原论文明确包含Hamming；有原始统计量依赖，detect混入评分','保留原生编码，32位信息BER与56位编码输出区分；只用于相应序列',base+'literature_adapters_v8.py'),
      'SelfID':('接入前拆分提取与核验','高位决定消息片段；低位与检查位；片段投票','32位消息；detect收到候选ID用于检查分数，返回位提取本身不依赖该ID','拆出不接收真值的位提取接口；保留原生检查位',base+'literature_adapters_v8.py'),
      'Li2005-adapted':('接入前建立K1配置','五个PRF输出分别选记录、属性、位、掩码、消息位；多数提取','数值固定点与公开稳定ID适配；不是此次Li-T同一代码身份','保留独立身份，配置精度与身份依赖，不重复计算为同一算法证据',base+'li2005_numeric_v1.py'),
      'Gort2017-adapted':('接入前检查位置同步','高位构造虚拟身份与缓存位置，低位嵌入','位置取决于高位和位长；精度转换、进位可能影响提取映射','固定表示，验证保存后位置重建；保留原生补偿',base+'image_payload_v3.py'),
      'Zhang2011-numeric-adapted':('接入前建立K1配置','消息组哈希、有效位数限制和位提取','默认固定一列、最少十进制位数；有效位数按工程ticks定义','记录候选与实际覆盖，不能把ticks位数当测量精度',base+'image_payload_v2.py'),
      'ATBaM-adapted':('接入前修正主输出选择','Arnold置乱、分组嵌入、原生票数相等判1','bits把平票变擦除，paper_bits保留原生判决；历史主BER取bits','以原生完整提取输出评分；擦除只处理原生确实未返回的位',base+'image_payload_v2.py'),
      'Hu2009-numeric-adapted':('接入前核实主输出选择','掩码与可逆XOR、组内投票','bits与paper_bits在平票处理上不同；XOR支路属于已声明适配','核实原文判决与可逆分支，再选主输出，不统一强制擦除',base+'image_payload_v4.py'),
      'Zhou2007-BCH-core-adapted':('接入前核实完整提取流程','原生BCH(7,4)与图像消息恢复','64位信息编码为112位；paper_bits另含恢复处理，主bits未取该处理','原论文已有BCH必须保留；核实最终提取输出再算64位BER',base+'image_payload_v4.py'),
      'Sardroudi2010-adapted':('接入前核实完整提取流程','位嵌入、补偿、邻域和对称恢复','bits为初始投票，paper_bits包含图像先验恢复，两者不等价','按原方法选择最终输出；不把正常恢复处理误删为外加纠错',base+'image_payload_v4.py'),
      'Huang2009-cluster-adapted':('接入前核实辅助信息','聚类分配消息位、十进制奇偶修改','侧信息带原始初始中心；“盲提取”不等于零原始信息依赖','登记中心内容与存储，核实聚类同步及字段约束',base+'image_payload_v4.py'),
      'DCT2010-relational-adapted':('接入前建立K1配置','关系表数值低位分组DCT与符号汇聚','此处8×8是算法变换块，不是数据空间；反变换低位恢复有取整','保留算法内部变换，不套外部统一裁剪；核验分组与保存精度',base+'image_payload_v4.py')
    }
    scope=read(ROOT/'configs/rp1/numerical_scope_v9/method_scope.json')['new_batch_implementation_allowlist']+['Li-T']
    assert set(scope)==set(definitions),set(scope)^set(definitions)
    rows=[]
    for name in scope:
        decision,mechanism,issue,action,code=definitions[name]
        assert (ROOT/code).exists(),code
        rows.append({'算法':name,'处理结论':decision,'保留的自身机制':mechanism,'发现与边界':issue,'下一步处理':action,'代码证据':code})
    # Concrete synthetic counterexample: an observed ATBaM tie changes the output.
    from watermark.benchmark.image_payload_v2 import ImageMessage,ATBAM
    obj=ImageMessage(ATBAM,[str(i)for i in range(512)])
    x=np.zeros((512,2),float);key=b'audit-only-synthetic'
    ii,jj,bb,groups=obj.positions(x,key)
    for group in np.unique(groups):
        use=np.flatnonzero(groups==group)
        if len(use)>=2 and len(use)%2==0:
            half=use[:len(use)//2];x[ii[half],jj[half]]=2**bb[half];break
    decoded=obj.detect(x,key,{})
    different=int(np.count_nonzero(np.array(decoded['bits'])!=decoded['paper_bits']))
    assert decoded['tied_observed_bits']==1 and decoded['missing_bits']==0 and different==1
    # Li-T source equations are replayed from saved carriers, not re-embedded.
    first=ROOT/'reports/rp1_k1_watermark_utility_20261114'
    manifest=read(first/'run_manifest.json');key=bytes.fromhex(manifest['key_hex'])
    li_records=[]
    for r in read(first/'run_summary.json')['conditions']:
        if r['method']!='Li-T-lattice64':continue
        d=r['dataset'];stage=r['stage'];p=first/r['condition'];proposal=np.load(p/'watermarked/proposal.npy')
        control=np.load(p/'representation_control/proposal.npy');ids=np.load(p/'watermarked/row_ids.npy')
        spec=read(ROOT/'configs/rp1/k1_watermark_utility_v1.json')['datasets'][d];columns=spec['mutable_indices']
        ticks=np.rint(proposal[:,columns]/np.array(r['quantum'])).astype(np.int64)
        votes=np.zeros((64,2),int);selected=[]
        for i,rid in enumerate(ids):
            h1=hashlib.sha256(key+f'{d}/{rid}'.encode()).digest();h2=hashlib.sha256(key+h1).digest()
            a,b=int.from_bytes(h1,'big'),int.from_bytes(h2,'big');j=b%len(columns);index=a%64
            votes[index,(int(ticks[i,j])&1)^(a%2)]+=1;selected.append((i,columns[j]))
        observed=np.where(votes[:,0]>votes[:,1],0,np.where(votes[:,1]>votes[:,0],1,-1))
        assert observed.tolist()==r['recovery']['extracted_bits']
        assert votes.sum()==len(ids) and votes.sum(1).min()>1
        support=set(selected);changed=set(zip(*np.nonzero(proposal-control)))
        assert changed<=support
        li_records.append({'condition':r['condition'],'selected_cells':len(selected),'group_min':int(votes.sum(1).min()),'group_max':int(votes.sum(1).max()),'actual_embedding_changes_after_representation':len(changed),'formula_and_decode_check':True})
    assert len(li_records)==12
    findings=[
      {'问题':'QIM分组被删除','证据':'K1旧实现仅选择64单元；分组版已恢复全部候选单元','处理':'已修正并执行12个新条件；旧产物保留为诊断'},
      {'问题':'统一输出覆盖了原生判决或恢复','证据':'ATBaM平票原生判1，旧主bits判擦除；Hu、Zhou、Sardroudi也同时返回bits/paper_bits','处理':'ATBaM已有合成反例；四个旧入口在明确最终原生输出前不接入K1'},
      {'问题':'存在性接口混入BER清单','证据':'AK、B2Mark、PKF、TabularMark、MomentCorr当前接口不提取独立消息','处理':'五个当前接口排除出benchmark；不据此否定原论文其他实现'},
      {'问题':'固定载体上限改变覆盖','证据':'HGW最多16384单元；Shehab默认8192行；空间和神经接口也有块/帧上限','处理':'逐算法登记原生选点与工程截断，报告覆盖；不能一概强制全量嵌入'},
      {'问题':'外部投影与原生编码处理混淆','证据':'旧通用runner嵌入后统一投影；ECG论文含Hamming，Zhou论文含BCH','处理':'不移除原生编码；不继承额外CRC/repeat3；算法输出超预算时保留不合格结果'},
      {'问题':'接口依赖与数据结构不匹配','证据':'SelfID等detect混入评分；DEM/ECG有原始参照；时空方法依赖真实结构','处理':'分离提取与评分，登记辅助信息，按数据结构确定适用范围'}
    ]
    papers=[('Li-T','baselines_paper/Constructing a Virtual Primary Key for Fingerprinting Relational Data.pdf','PDF第2–3页，§2.1–2.2：H1/H2、位置、掩码、消息位和投票阈值'),
            ('ATBaM','baselines_paper/ATBam An Arnold Transform Based Method on Watermarking Relational Data.pdf','PDF第5页，Algorithm ATBaM-Ex第13行：count1≥count0时判1'),
            ('ECGMetadata','baselines_paper/Embedding and Retrieving Private Metadata in Electrocardiograms.pdf','PDF第5页，明确Hamming(7,4)'),
            ('Zhou2007','baselines_paper/An additive-attack-proof watermarking mechanism for databases’ copyrights protection using image.pdf','PDF第2页BCH(7,4)，第3页提取步骤ECCDecode'),
            ('QIM','baselines_paper/Quantization Index Modulation - A Class of Provably Good Methods for Digital Watermarking and Information Embedding.pdf','量化码本机制；本项目分组/64位映射另行登记，不冒充论文唯一配置')]
    source_rows=[{'算法':name,'原文':p,'本轮核对范围':scope,'SHA256':sha(ROOT/p)}for name,p,scope in papers]
    evidence={p:sha(ROOT/p)for p in set(r['代码证据']for r in rows)}
    record={'date':'2026-11-14','scope':'数值型历史v9清单34个接口＋本轮Li-T，共35个；检查当前代码入口及适配风险，不等于35篇论文完整复现认证',
            'principle':'各算法保留自身提取判决、原生纠错与恢复；共同规范统一输入记录、访问权限及最终信息位BER，不强制统一分组或投票。',
            'methods':rows,'findings':findings,'sources':source_rows,'code_sha256':evidence,
            'atbam_synthetic_counterexample':{'tied_observed_bits':1,'missing_bits':0,'native_vs_common_different_bits':different,'paper_reference':'PDF第5页Algorithm ATBaM-Ex'},
            'li_t_saved_product_checks':li_records,'new_historical_experiments_run':False,
            'K1_reusable_implementations':['QIM-grouped64-v2','Li-T-lattice64'],
            'not_ber_interfaces':['AK','B2Mark','PKF','TabularMark','MomentCorr'],
            'missing_prior_crosswalks':[p for p in ['reports/rp1_image_payload_v4/mechanism_crosswalk.md'] if not (ROOT/p).exists()]}
    write_json(OUT/'algorithm_adapter_audit.json',record)
    # Current membership has one authority; never recreate a stale K1-only list.
    from build_benchmark_policy_v1 import sync_views
    sync_views()
    print(json.dumps({'audited_interfaces':len(rows),'Li_T_saved_conditions_checked':len(li_records),'ATBaM_observed_tie_counterexample':different,'BER_ineligible_interfaces':5},ensure_ascii=False))


if __name__=='__main__':build()
