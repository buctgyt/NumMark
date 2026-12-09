#!/usr/bin/env python3
"""Evidence and executable protocol contracts for the remaining ten entries."""
import csv
from pathlib import Path
import grouped_budget_v13 as g

OUT=g.OUT/'remaining10'


def build():
    old=g.read(OUT/'source_registry.json');byid={r['id']:r for r in old}
    specs={
      'N06':('mechanism_evidence_pending','已复核GA用于属性选择并兼顾记录/属性扰动；出版页摘要可读，全文下载403。','缺GA适应度定义、可扩展位置登记及逆变换的完整对应；不能用普通DE加随机搜索冒充GADEW。','以时间列为属性，逐点误差及原生整数作为可行域；补齐目标和位置图后实现。'),
      'S05':('mechanism_evidence_pending','机构摘要确认小波近似系数均值关系调制，以及SVDD学习检测；不再笼统称缺神经网络结构。','缺系数组合、训练标签/特征构造、同步与提取细节；机构页无全文附件。','适配真实SST时间窗；将SVDD训练/核验与水印嵌入重复分开登记。'),
      'S07':('mechanism_evidence_pending','期刊摘要确认地性线选址、DCT加性嵌入、DEM精度与Watson模型共同控制强度；PDF端点未取得可读全文。','缺地性线提取、系数选择、强度公式和检测规则的可核查全文。','真实SST网格可映射；需明确Watson项的保留/替代，不能把任意DCT-QIM改名。'),
      'S08':('mechanism_evidence_pending','机构摘要确认按分类敏感性调整各通道强度，并估计分类簇位移；机构记录明确无附件。','缺敏感性权重、位移估计和检测公式；不能把CP方法直接改名MIC。','真实连续时间切片映射通道，冻结分类器与标签来源；作为用途知情信息组。'),
      'S10':('mechanism_evidence_pending','区分2001同名会议稿、2002 Optical Engineering原条目及2002 IGARSS近无损伴随论文，防止把不同版本互当完整证据。','目标期刊全文尚未取得；伴随稿支持空间域最大误差约束的思想，不能替代目标两算法逐式核查。','分别登记两个变换分支及其裁剪属于算法本身；评价器仍不裁剪方法输出。'),
      'S09':('independent_mechanism_pilot_complete','实现32位边长比索引、方向比较投票及NC核验，完成480条真实数据核验。','该SST网格适配有大量相同指纹；论文阈值下不同数据全部接受，校准后无法区分。','保留为区分能力失败案例；评估坐标量纲、特征覆盖与信息量，不能因零扰动就给出适用结论。'),
      'G02':('independent_protocol_ready','固定作者仓库版本，核查水印采样、解码器优化反演、DDIM反演和分位数预处理入口。','需要适配训练SST数值型AE/扩散模型，并审计预处理参考、aux参数是否带入原始潜变量。','先完成有/无水印共同生成器及完整反演闭环，再做阈值校准和生成数据用途评价。'),
      'G03':('independent_mechanism_pilot_complete','完成固定列、Bernoulli哈希分数、多候选选择的来源支持变体；用训练数据拟合统计生成器，6/6标记表检出。','不是完整自适应列/重复掩码版本；不是TabSyn复现；30天独立窗不能直接评价年度MHW/DHW。','将行扩为有日期条件的完整序列，保留随机选择同候选池对照；再接完整科学计算。'),
      'G04':('independent_protocol_ready','复核聚类配对、簇计数不等式编码、条件生成与按簇计数解码；已保存作者稿。','需要训练表示模型和条件生成器，并验证目标簇计数与保存后实际归簇计数是否相符。','消息量、簇数量、购买者库规模和误认应共同登记；允许数值型SST适配，不要求作者原权重。'),
      'G05':('independent_protocol_ready','固定作者仓库版本，定位生成与反演入口；核查时间链式哈希及扩散路径。','需要SST时序扩散训练与反演；工具文件含其他baseline，不能把HTW辅助实现当TimeWak核心。','保留时间顺序、链式种子、噪声参数与反演条件；核验不同密钥、不同链、未标记生成及原生保存。')}
    rows=[]
    for ident,(status,progress,gap,nextstep) in specs.items():
        r=byid[ident]
        rows.append(dict(id=ident,name=r['name'],status=status,completed_this_round=progress,remaining_gap=gap,next_action=nextstep,primary_source=r['primary_source'],
            scope='independent branch; not main23' if ident in ['S09','G02','G03','G04','G05'] else 'core mechanism evidence incomplete; not excluded for absent author code'))
    g.write_csv(OUT/'progress.csv',rows)
    common=dict(protocol_version='v13-preimplementation',main23_comparable=False,
        training='daily1982-2006; development2007-2010; fixed scientific climatology1982-2011 separately disclosed; no evaluation-based normalization',
        calibration='separate generated-unmarked draws and wrong-key draws before test; false-positive rates not inferred from tiny counts',
        test='fixed generator/configurations on new random draws; real2024/2025 reference only for scientific distributions, never used for refitting',
        complete_sequence=dict(score_days=365,preceding_days=84,following_days=31,total_days=480,calendar_required=True,incomplete_MHW_events_excluded=True),
        saved_data=dict(dtype='int16',scale='native source scale',coordinates_and_calendar_required=True,quantization_before_detection=True),
        generation_controls=['same model without watermark','same candidate/latent randomness where meaningful','real held-out sequence distribution; not paired true sample identity'],
        outcomes=['detection plus unmarked/wrong-key controls','RMS between paired generation alternatives as generation-effect diagnostic only','MHW event and DHW4/8 distribution differences between generated marked and unmarked complete sequences','real-data distribution discrepancy reported separately'],
        unsupported='Fixed full-grid reconstruction unsupported unless generator preserves the full spatial grid and observed/missing masks. Do not concatenate shuffled independent30day rows into a yearly sequence.',
        operational_status='not_evaluated_no_sourced_operational_requirement',neural_device='CUDA required; no CPU fallback',
        current_status='protocol prepared; no claim of full scientific evaluation')
    specific={
      'G02':dict(kind='latent_diffusion_generation',entrypoints=['watermark/sample.py:main','watermark/detection.py:get_watermark_metric','tabsyn/latent_utils.py:get_decoder_latent'],function='presence/seed verification',required_assets=['SST AE checkpoint','SST diffusion checkpoint','training-fitted quantile transform','decoder inverse optimizer settings'],access='public models and fitted preprocessing; inspect aux separately, no silent true latent shortcut'),
      'G03':dict(kind='multi_candidate_generation',entrypoints=['independent_branches_v13.py:muse','author_code/MUSE/watermark/sample.py'],function='presence',required_assets=['generator checkpoint or statistical fit','column-selection policy','candidate count','repeat masking setting'],access='key, public selection policy and optionally training empirical ranks; current pilot uses fixed columns',compute_budget='report candidates generated per released row, not only output rows'),
      'G04':dict(kind='conditional_cluster_generation',entrypoints=['paper section3.2-3.5 implementation contract'],function='variable message and registered buyer matching',required_assets=['representation checkpoint','cluster centers','cluster-pair template','conditional generator','buyer message database'],access='decoder representation and cluster template plus buyer registry; fixed before test',capacity='Lbits requires at least2Ldistinct clusters; count all tested buyer claims in negative family'),
      'G05':dict(kind='temporal_chained_diffusion_generation',entrypoints=['Models/interpretable_diffusion/gaussian_diffusion.py:generate_mts','Models/interpretable_diffusion/gaussian_diffusion.py:inverse_bdia_sample'],function='seed/chain verification; measure actual independent message choices',required_assets=['SST diffusion checkpoint','normalization','temporal chain rule','sampling and inverse settings'],access='model and chain metadata; forbid saved true latent as detector input unless separately declared')}
    protocols=[]
    for ident,detail in specific.items():
        record=dict(common,id=ident,source=byid[ident]['primary_source'],**detail)
        g.dump(OUT/'protocols'/f'{ident}.json',record);protocols.append(record)
    zero=dict(id='S09',kind='registration_and_matching',main23_comparable=False,complete_science='unchanged data identity, no generated data',
        outcomes=['same data acceptance','different-date and different-region false acceptance','exact fingerprint collisions','nonempty bucket coverage','auxiliary registry bytes'],
        pilot_protocol='pilots/TIN/protocol.json',registered_thresholds='paper.75 vs calibration-only threshold',no_message_capacity_claim=True)
    g.dump(OUT/'protocols/S09.json',zero);protocols.append(zero)
    assert {p['id'] for p in protocols}=={'S09','G02','G03','G04','G05'}
    for p in protocols:
        if p['id']!='S09':
            n=p['complete_sequence'];assert n['total_days']==n['score_days']+n['preceding_days']+n['following_days']
            assert p['saved_data']['quantization_before_detection'] and not p['main23_comparable']
    code=[]
    for filename in ['author_code_manifest.json','author_code_supplement.json']:
        for r in g.read(OUT/filename):
            if 'path' in r:
                assert g.sha(g.ROOT/r['path'])==r['sha256'];code.append(r)
    g.dump(OUT/'verification.json',dict(status='PROTOCOLS_AND_SOURCE_HASHES_VERIFIED',entries=len(rows),independent_protocols=5,code_files=len(code),
        neural_training_executed=False,main_panel_count_changed=False,pilots=['TIN','MUSE'],
        pilot_results={name:g.read(OUT/f'pilots/{name}/summary.json') for name in ['TIN','MUSE']}))
    md=['# 剩余10项：证据、独立协议与机制验证','',
        '本轮逐项推进10项：2项完成独立机制验证，3项完成独立评价协议和实现入口核查，5项补充来源核查并明确尚缺机制。主比较仍是23种观测数据水印方法；不能把两个小规模验证计为已完成三任务的新增baseline。','',
        '| ID／方法 | 本轮完成 | 尚缺与下一步 |','|---|---|---|']
    for r in rows:md.append(f'| {r["id"]}／{r["name"]} | {r["completed_this_round"]} | {r["remaining_gap"]} {r["next_action"]} |')
    md+=['','## 两项实际运行结果','',
        '**TIN零水印：** [协议](pilots/TIN/protocol.json)按[原文§2–3](https://www.mdpi.com/2220-9964/10/8/559)的边长比、方向位与投票机制映射SST网格。160个自身匹配均在论文阈值下接受，但160个不同日期、160个不同区域也全部接受；分别有98、86次完全相同指纹。32个索引位置仅1–23个得到三角形投票。开发负例NC已达1，校准到排除这些负例后自身也不能接受。说明该量纲/规则下的适配区分不足；不表示所有零水印方案无效。[逐次核验](pilots/TIN/detections.csv)。',
        '', '**MUSE：** 采用[原文§3允许的固定列变体](https://arxiv.org/html/2505.24267v1)，以训练窗口拟合30维高斯统计生成器，比较每行2/4个候选；固定列哈希、原生整数保存、随机打破同分，并公开未启用重复列掩码。6份有水印表全部检出，6份同生成池无水印表和6次错误密钥均未接受。此结果仅证明当前变体的生成—检测链能运行；生成器可能产生范围外值，已登记；尚未评价完整科学用途。[结果](pilots/MUSE/results.csv)。',
        '', '## 三项生成方法的具体实现准备','',
        '- TabWak：作者代码固定到`74f1eceb490e95a468aad4db7a661fbd60c6d2b7`。核查采样、解码器反演和DDIM反演接口；须单列量化预处理参考与潜变量辅助参数，不能直接用保存的真实潜变量代替检测。[论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/67ea314d1df751bbf99ab664ae3049a5-Paper-Conference.pdf)、[协议](protocols/G02.json)。',
        '- TableMark：以不同簇的数量关系编码消息，条件生成后必须重新归簇验证实际计数；表示模型、簇中心、配对与购买者库都是检测条件。[作者稿§3](https://arxiv.org/html/2603.13722v1)、[协议](protocols/G04.json)。',
        '- TimeWak：作者代码固定到`7adc38ab0a03c4e36fcd3ad7ef6e0b7a93ccd1cd`。真正的生成/反演位于扩散模块；`watermark_utils.py`还包含其他baseline，不能直接据文件名认定实现身份。[作者仓库](https://github.com/soizhiwen/TimeWak)、[协议](protocols/G05.json)。',
        '', '生成分支统一登记完整日期序列、84天前置上下文和后置事件检查；480天是365天评分协议的预备输入长度，不自动保证全部MHW事件完整。短窗口机制验证不承担年度科学结论；没有完整空间网格时不报告固定全场重建已完成。',
        '', '## 五项证据缺口','',
        'GADEW的属性选择和扰动目标已从[原出版摘要](https://www.sciencedirect.com/science/article/abs/pii/S0164121213001428)确认，但原适应度及逆向登记仍不足。生物医学方法由[机构记录](https://researchprofiles.canberra.edu.au/en/publications/an-intelligent-learning-based-watermarking-scheme-for-outsourced-/)确认SVDD；DEM DCT由[期刊摘要](https://www.dqxxkx.cn/CN/Y2008/V10/I2/214)确认选址/强度机制；MIC的[机构记录](https://iris.polito.it/handle/11583/1413857)没有全文附件。S10保持[目标期刊条目](https://doi.org/10.1117/1.1496787)身份，相关会议稿只作补充，不冒称取得目标全文。',
        '', '未取得全文不是认定不能适配；当前缺的是决定算法身份的步骤。源码、作者权重与完美复现均不是强制条件。下载失败、可读范围与代码哈希分别留在[下载记录](download_manifest.json)、[代码记录](author_code_manifest.json)、[补充记录](author_code_supplement.json)和[逐项进度](progress.csv)。本轮未对作者发送请求，也未上传项目数据。','']
    (OUT/'report.md').write_text('\n'.join(md))
    print('Remaining10:2mechanism pilots,3protocols,5evidence gaps;5separate protocols verified')


if __name__=='__main__':build()
