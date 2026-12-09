"""Build current evidence reports from recorded results, including failures."""
from pathlib import Path
import numpy as np
import generation_adapters_v14 as a
g=a.g;OUT=a.b.OUT

def short(name):
    for prefix in ('DatasetDWT','Farfoura','Medical','Physics','B2Mark','WATERMILL','NSHGW','SDHSW','HGW','SCPW','GAHSW','Energy','Ontology','Sion','TAB-DRW','Shehab','WGTD','PKF','RCV'):
        if name.startswith(prefix):return prefix
    return name

def write(path,lines):path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines)+'\n')

def generation():
    rows=[];quality=[];distributions=[];coords=np.load(g.core.REF/'coordinates.npz')
    paths=list((a.OUT/'runs').glob('*/*/*/r*/metadata.json'))+list((a.OUT/'timewak/runs').glob('*/r*/metadata.json'))
    for path in sorted(paths):
        folder=path.parent;is_time='timewak' in folder.parts;meta=g.read(path);det=g.read(folder/'detection.json');sci=g.read(folder/'science.json');data=np.load(folder/'data.npz')
        method='TimeWak' if is_time else folder.parts[-4];setting=folder.parts[-2];repeat=int(folder.name[1:]);site=None if is_time else int(folder.parts[-3][4:])
        rows.append(dict(method=method,setting=setting,repeat=repeat,site=site,positive=det['accepted']['marked'],unmarked_accept=det['accepted']['unmarked'],wrong_key_accept=det['accepted']['wrong_key'],unmarked_registry_accept=bool(det.get('unmarked_registry_matches')),wrong_registry_accept=bool(det.get('wrong_template_registry_matches')),artifact=str(folder.relative_to(g.ROOT)),main23_member=False))
        for sr in sci['rows']:
            j=sr['site'];m=a.model(j);real=g.read(a.OUT/f'references/site{j}_real2025.json');q=data['marked' if sr['kind']=='generated_marked' else 'unmarked'];q=q[:,:,j] if is_time else q
            metrics,member,dhw=a.science(q,m);tropical=abs(float(coords['lat'][int(m['cell'])]))<=30
            quality.append(dict(method=method,setting=setting,repeat=repeat,site=j,kind=sr['kind'],lat=float(coords['lat'][int(m['cell'])]),DHW_domain_applicable=tropical,
                mean_C=sr['temperature_mean_C'],real2025_mean_C=real['temperature_mean_C'],daily_change_RMS_C=sr['daily_difference_RMS_C'],real_daily_change_RMS_C=real['daily_difference_RMS_C'],invalid_temperature_values=sr['invalid_temperature_values'],
                MHW_days_per_sequence=sr['MHW_member_days_per_sequence'],real_MHW_days=real['MHW_member_days_per_sequence'],DHW4_days_per_sequence=sr['DHW_ge4_days_per_sequence'] if tropical else None,real_DHW4_days=real['DHW_ge4_days_per_sequence'] if tropical else None,
                DHW_non_tropical_status='' if tropical else 'raw scientific JSON retains formula-only diagnostic;not coral-risk result',MHW_censored_events=sr['MHW_censored_events']))
            vals=dict(MHW_member_days=member.sum(0),DHW_ge4_days=(dhw>=4).sum(0),DHW_ge8_days=(dhw>=8).sum(0),DHW_max_C_weeks=dhw.max(0))
            for name,v in vals.items():
                if name.startswith('DHW') and not tropical:continue
                distributions.append(dict(method=method,setting=setting,repeat=repeat,site=j,kind=sr['kind'],metric=name,n=len(v),mean=float(v.mean()),q10=float(np.quantile(v,.1)),q50=float(np.quantile(v,.5)),q90=float(np.quantile(v,.9))))
    g.write_csv(a.OUT/'detection_comparison.csv',rows);g.write_csv(a.OUT/'scientific_quality.csv',quality);g.write_csv(a.OUT/'scientific_distributions.csv',distributions)
    summaries=[]
    for method in ('MUSE','TableMark','TabWak','TimeWak'):
        rr=[r for r in rows if r['method']==method];summaries.append(dict(method=method,n=len(rr),positive=sum(r['positive'] for r in rr),unmarked_accept=sum(r['unmarked_accept'] for r in rr),wrong_key_accept=sum(r['wrong_key_accept'] for r in rr),unmarked_registry_accept=sum(r['unmarked_registry_accept'] for r in rr),wrong_registry_accept=sum(r['wrong_registry_accept'] for r in rr)))
    g.write_csv(a.OUT/'summary.csv',summaries)
    md=['# 完整日期生成分支与剩余方法推进 v14','',
        '本轮将 MUSE 从30天短窗推进到完整年度科学评价，新增 TableMark、TabWak、TimeWak 三项可运行适配。四项共66组有／无水印数据对，每组覆盖480天，评分年度为2025年，含84天前置与31天后置上下文。生成分支单列，观测数据主比较仍为23种；TIN另作零水印区分验证。',
        '', '| 方法 | 独立运行组数 | 正例接受 | 未标记接受 | 错误密钥／模板接受 | 未标记匹配任一登记身份 |','|---|---:|---:|---:|---:|---:|']
    for r in summaries:md.append(f'| {r["method"]} | {r["n"]} | {r["positive"]} | {r["unmarked_accept"]} | {r["wrong_key_accept"]} | {r["unmarked_registry_accept"] if r["method"]=="TableMark" else "不适用"} |')
    md+=['','分母为方法各自的表级运行次数，不是每行样本数，也不是相互独立的模型训练次数。MUSE/TableMark每组512条单地点序列，4地点×2设置×3重复；TabWak4地点×3重复；TimeWak每组128条四地点联合序列，2设置×3重复，四地点不算四份独立生成。每个神经模型仅一个训练种子。',
        '', '## 保留机制与本地替换','',
        '| 方法／原始依据 | 保留内容 | 适配与结论限制 |','|---|---|---|',
        '| [MUSE](https://arxiv.org/html/2505.24267v1) | 固定列哈希、Bernoulli分数、2/4候选选择、平分随机选择 | 使用PCA16＋48簇条件高斯生成器；固定列变体无重复掩码，不宣称完整自适应实现 |',
        '| [TableMark](https://arxiv.org/html/2603.13722v1) | 16对簇计数关系、距离至少3的编码、条件生成、保存后重新归簇解码 | PCA和条件高斯替代神经表示/生成；固定计数差1/2的整数投影替代攻击概率优化；16位码字只有16个登记身份，即4位身份选择量 |',
        '| [TabWak](https://proceedings.iclr.cc/paper_files/paper/2025/file/67ea314d1df751bbf99ab664ae3049a5-Paper-Conference.pdf) | Gaussian分位数自克隆、密钥置乱、DDIM生成与反演 | PCA线性解码/投影替代非线性AE及优化反演；不含valid-bit增强；16维潜变量，不称作者模型复现 |',
        '| [TimeWak](https://proceedings.neurips.cc/paper_files/paper/2025/file/c95dc519123f890fe146478834809b29-Paper-Conference.pdf) | 真实时间轴上的链式种子、跨变量/时间置乱、BDIA近似反演 | 4个实际地点作为变量；小型卷积模型替代Diffusion-TS；HMAC派生置乱，γ=.99；不传入真实边界辅助状态，不声称已验证理论误差界或攻击鲁棒性 |',
        '', '所有模型只用1982—2006年拟合，2007—2010年仅做诊断。TabWak/TimeWak均CUDA训练3000步并使用固定最后检查点；未按2025结果选择模型或阈值。20份未标记校准表只能提供有限经验阈值，不能保证错误密钥分布也被控制。训练/阈值固定后出现的负例接受原样报告。',
        '', '## 已确认的适用边界','',
        '- MUSE的24组正例均接受，但1组错误密钥也接受；该协议不支持“零误认”结论。',
        '- TableMark对测试身份1—3均恢复，保存后的实际簇计数与目标一致；然而24组未标记数据都匹配登记身份0。当前完整身份库的来源判别不满足本轮负例要求，不能只测试指定正确身份后宣称通过。',
        '- TabWak的12组正例均接受，但2组未标记和6组错误密钥接受。当前16维自克隆置乱方案有分辨能力限制；不能借用原论文准确率替代本地结果。',
        '- TimeWak的6组正例均接受，但6组错误密钥也接受。未标记校准阈值不足以控制本地错误链负例；结果仅对应本次四变量适配。',
        '', '## 科学评价与生成质量','',
        '[科学质量表](scientific_quality.csv)同时列真实2025单序列、无水印生成和有水印生成结果；[变化分布](scientific_distributions.csv)给出逐序列MHW成员天数、热应激阈值天数与年度最大量的均值及10/50/90分位。无水印生成与真实资料的差异属于生成器质量问题，有／无水印生成的差异才用于评估新增影响。真实单年不是生成分布的无误差真值。',
        '', 'MHW在四地点计算；DHW的领域用途只报告南纬17.625°、北纬17.875°两处。北纬43.875°、40.125°处原始JSON保留了公式诊断，但报告明确排除其珊瑚热风险含义。各序列有完整时间上下文，不能因此宣称具有完整空间场或跨领域代表性，也没有接入全场固定重建。',
        '', 'TableMark行经过打乱，不把逐行RMS解释为观测海温误差。生成质量、科学分布变化和检测失败分别保留，尚未获得真实用途验收标准。',
        '', '## 修复与复算','',
        'TableMark首次运行因NumPy整数无法写入JSON而终止，失败成品留在repairs/；序列化包装器仅转换数值类型，未改算法、参数、种子或科学结果。TimeWak首次指定了不存在的cuda:3，训练未开始；保留日志后改用cuda:2，未改训练设置。',
        '', '[核验记录](verification.json)复算全部66组生成、原生保存、检测及168份地点级科学结果，核对训练时间边界和模型哈希。实际检测只读取成品、模型和密钥；保存的真实噪声仅作审计，不作为检测输入。']
    write(a.OUT/'report.md',md)
    return summaries

def main_report():
    rr=g.core.rows(OUT/'repeat_summary.csv');all23=g.core.rows(OUT/'main23_boundaries.csv');recon=g.core.rows(OUT/'reconstruction_all.csv');controls=g.core.rows(OUT/'controls_comparison.csv')
    md=['# 23种方法适用边界验证与剩余方法适配 v14','',
        '本轮完成指定范围的适用边界验证：保留全部23种方法的483份既有成品与852条固定重建，新增280次嵌入、96项机制干预、160条固定重建，并对全部23种方法在两个年份的138份日尺度成品追踪阈值与累积入口。四个生成方法完成独立检测与年度科学评价，TIN补充三个坐标尺度的区分测试。',
        '', '“完成”指已测试产品、年份、配置和要求下的证据闭环，不表示穷尽每种方法的所有边界或认证所有科学用途。业务要求缺失不阻塞研究，业务适用性仍记为未评价。',
        '', '## 新重复实验：原参数与阈值均冻结','',
        '| 配置 | 年份 | 检测及本批负例／输入联合满足 | MHW成员联合保持 | DHW4/8联合保持 | 信息位 |','|---|---:|---:|---:|---:|---:|']
    for r in rr:
        if r['dataset'].startswith('daily'):md.append(f'| {short(r["method"])} | {r["dataset"][-4:]} | {r["gate"]}/{r["n"]} | {r["MHW_joint"]}/{r["n"]} | {r["DHW48_joint"]}/{r["n"]} | {r["information_bits"]} |')
    md+=['','AK、NSHGW、SDHSW这批配置全部满足B1；HGW满足B2，不能把不同预算和功能混成总体排名。AK只有存在性检测；三种消息配置均64信息位，成品辅助信息约3.6—16KB，详细成本、类别和区间见[重复汇总](repeat_summary.csv)。科学状态联合要求包括检测成功、登记负例拒绝、产品约束满足及指定状态不变；不代表全部事件属性不变。',
        '', '**AK原先两个年份6/6的保持结果仍有效，但新增每年30次重复已出现反例。** 2024年MHW成员变化2次、DHW4/8变化1次；2025年分别4次和1次。因此只能说部分已测配置／成品满足结果保持要求，不能据旧3次结果推断稳定保证。新旧重复不合并；每输入年份的成功率附Clopper–Pearson区间。30次零失败的单侧95%失败率上界约9.50%，也只适用于固定输入和配置，不是跨年份保证。',
        '', '## 对照定位了影响环节','',
        '- 24份来源成品各做4种干预。8份原有MHW成员变化的成品，在恢复逐点阈值跨越后均恢复成员集合；其余16份本已保持成员。24份该对照仍能检测，但这不是已设计好的科学保护算法。',
        '- 9份原有DHW4/8变化的成品，恢复对应84天输入窗口后，原变化位置全部恢复；3份对照在其他位置出现新的变化，说明局部恢复不能自动保证全序列状态不变。',
        '- ±91天移动严格保留每格点的有符号扰动分布、RMS、最大值和修改数量。48项移动中23项改变了MHW变化数量，23项改变了DHW4/8变化数量，支持位置／背景依赖；移动后水印均未检出，因此这些对照不能作为有效水印方案。',
        '', '具体真实案例：HGW，2024-01-08，南纬16.625°、东经146.875°，保存后海温由29.52999934°C变为29.53999934°C，跨过本地MMM+1入口29.53001104°C。输入约增加0.01°C，有效累积热量项却由0变为约1.00998830°C。该不连续入口解释了可能的放大环节，不等于该单点已造成生态损害，也不能把整份成品的最大DHW变化全归因于这一点。见[具体点记录](mechanism_point_cases.csv)、[全部23种机制追踪](mechanism_trace_all23.csv)及[96项对照](controls_comparison.csv)。',
        '', '## 周尺度：补充证据，不覆盖2022年的不足','',
        '在查看嵌入结果前，仅根据既有误差记录的完整性，从2014—2019年选择最近的完整年份2019。DWT、QIM、ST-Mark各10/10满足检测／登记负例／输入约束，PKF为0/10，原因仍包括检测失败。四配置全部完成4个固定模型条件，共160条结果。2019有历史使用记录，不称从未接触的盲测；2022仍未知的233个误差值和对应证据不足判定保留。',
        '', '| 配置 | 检测 | 联合满足 | LSTM最大输出RMS °C | 三种POD最大输出RMS范围 °C |','|---|---:|---:|---:|---:|']
    for r in rr:
        if r['dataset']!='weekly_2019':continue
        rs=[x for x in recon if x['dataset']=='weekly_2019' and x['point']==r['point']];l=max(float(x['output_RMS_C']) for x in rs if x['condition']=='lstm_seed0');pods=[max(float(x['output_RMS_C']) for x in rs if x['condition']==c) for c in sorted({x['condition'] for x in rs if x['condition']!='lstm_seed0'})]
        md.append(f'| {short(r["method"])} | {r["detected"]}/10 | {r["gate"]}/10 | {l:.6g} | {min(pods):.6g}—{max(pods):.6g} |')
    md+=['','输出变化与相对共同参照的RMSE变化分别保留；6档容差只是分析条件，没有把它们冒充领域标准。[新重建容差表](new_reconstruction_tolerance.csv)可直接判断某个明确容差情景下哪些重复满足要求。不同模型的评分支持集并不完全相同，不据上表排模型优劣。',
        '', '## 全部23种仍在比较范围','',
        '下表主体为v13两个测试年份合计6份日成品，以及2022周配置各3份。周一方法可有多个冻结配置，分母随之变化；v14补充另列，不能把增加重复的方法与其他方法的样本量直接混同。完整消息量、辅助信息、模型成本、预算和逐用途判定沿用已核验v13记录，并由[3052条用途表](purpose_comparison.csv)按批次连接。',
        '', '| 方法 | 日MHW成员联合／n | 日DHW4/8联合／n | 周检测联合／n | v14新增嵌入 | 已观察边界 |','|---|---:|---:|---:|---:|---|']
    for r in all23:md.append(f'| {short(r["method"])} | {r["MHW_member_joint"]}/{r["daily_v13_n"]} | {r["DHW48_joint"]}/{r["daily_v13_n"]} | {r["weekly2022_gate"]}/{r["weekly2022_v13_n"]} | {r["v14_additional_n"]} | {r["observed_boundaries"]} |')
    md+=['','[23种边界表](main23_boundaries.csv)、[763份成品联结表](all_trials.csv)、[1012条重建联结表](reconstruction_all.csv)均保留来源批次；旧成品没有重复算作本轮新实验。全部23种都有原生检测、日MHW/DHW与周固定重建的已测边界，新增重复集中于已指出的证据缺口。没有另做所有参数、攻击和训练种子的全面验证。',
        '', '## 33项的当前进度','',
        '23种观测方法保留完整主比较；MUSE、TableMark、TabWak、TimeWak共4项独立生成适配现已可运行并完成完整日期科学评价；TIN完成区分和尺度敏感性验证；GADEW、Biomedical、DEM-DCT、MIC、Near-lossless共5项仍缺可核查的核心公式／版本证据，未记为已实现。总计28项有运行证据，但不能写成28种同协议观测baseline，更不能写33项全部完成。',
        '', '[生成与剩余方法报告](generation/report.md)、[33项进度](literature_progress.csv)、[剩余10项逐项登记](remaining10/progress.csv)。四个生成方法均存在本地负例接受或身份误认问题，不能仅凭正例全检出宣称适用。TIN三个坐标尺度均仍有指纹碰撞；数值审计修正了浮点余弦边界造成的伪区分，原始结果独立保留，最终采用[numerical_audit](remaining10/TIN/numerical_audit/summary.csv)。',
        '', '## 复算与后续顺序','',
        '[核验](verification.json)记录280份新成品回读、12次嵌入／24次正例及Original核验重放、8次科学复算、96项干预重放、160条固定重建全数组重放，以及66组生成全流程重放；[测试](test_results.txt)通过33项。更新索引前核对旧交付5441个文件，均一致；旧v13结果与代码冻结不改。',
        '', '后续最应补的是生成方法的声明者区分能力：在新的开发校准集合中同时设计未标记与错误密钥／身份负例，再冻结协议进行新重复；保留本轮失败，不在本轮测试集上调阈值后重新宣告通过。其次用明确用途选择真正需要的稳定性证据；其余5项按核心公式缺口继续查证。跨领域数据、攻击鲁棒性、更多训练种子和业务容差尚未完成，不因本轮结束而写成已解决。']
    write(OUT/'report.md',md);write(OUT/'boundary_report.md',['# 适用边界入口','','当前完整边界、全部23种表格和对照解释见[主报告](report.md)。','', '- [23种逐方法边界](main23_boundaries.csv)','- [固定配置重复与区间](repeat_summary.csv)','- [逐成品用途判定](purpose_comparison.csv)','- [全部23种机制追踪](mechanism_trace_all23.csv)','- [生成方法能力与失败边界](generation/report.md)'])

def progress():
    old=g.core.rows(g.OUT/'remaining10/progress.csv');updates={
        'S09':('discrimination_boundary_validated','三个z尺度，1440项核验；修正NC浮点边界后仍有校准碰撞；原数值结果保留。','32位指纹的区分能力仍不足，零扰动不等于来源可核验。'),
        'G02':('runnable_adaptation_science_complete','CUDA潜扩散与原生反演；12组完整序列，正例12、未标记误接受2、错误密钥接受6。','16维PCA＋自克隆适配；无valid-bit，未验证作者全部能力与攻击。'),
        'G03':('runnable_adaptation_science_complete','升级480天；24组完整序列，正例24、错误密钥接受1。','固定列统计生成器变体，无重复掩码；单生成器和4地点。'),
        'G04':('runnable_adaptation_science_complete','簇计数编码/整数投影/条件生成/原生归簇；24组目标均解码。','未标记24组均匹配身份0；16位码字仅16登记身份；未实现正式攻击优化。'),
        'G05':('runnable_adaptation_science_complete','CUDA真实480天×4变量扩散与BDIA反演；6组正例均接受。','6组错误密钥均接受；小卷积生成器适配，未验证理论误差界与攻击。')}
    for r in old:
        r['previous_status']=r['status']
        if r['id'] in updates:r['status'],r['completed_this_round'],r['remaining_gap']=updates[r['id']]
        else:r['completed_this_round']='保留原始来源与精确机制缺口；本轮核查未取得足够全文证据，不以代码缺失作为排除理由。'
        r['scope']='independent branch;not main23' if r['id'] in updates else 'core mechanism evidence pending;not implemented'
    g.write_csv(OUT/'remaining10/progress.csv',old)
    source_notes=[dict(id='N06',source=old[0]['primary_source'],access='出版页摘要/章节概述，未取得可核查核心公式'),dict(id='S05',source=old[1]['primary_source'],access='机构摘要与SVDD身份，未取得完整嵌入/学习规则'),dict(id='S07',source=old[2]['primary_source'],access='期刊页面本次读取超时；已有摘要不替代PDF公式'),dict(id='S08',source=old[3]['primary_source'],access='本轮再次读取机构摘要，明确无附件'),dict(id='S10',source=old[4]['primary_source'],access='目标机构页本次403；仍不以伴随会议版本替换目标期刊双算法')]
    g.dump(OUT/'remaining10/source_followup.json',dict(checked_utc=g.base.now(),notes=source_notes,conclusion='Access failure is not proof that a full text does not exist;no invented original-paper implementation.'))
    full=g.core.rows(g.OUT/'literature_progress.csv');lookup={r['id']:r for r in old}
    for r in full:
        r['v13_status']=r['current_status']
        if r['id'] in lookup:r['current_status']=lookup[r['id']]['status'];r['evidence']='results/rp1_boundary_validation_v14/remaining10/progress.csv'
        else:r['current_status']='main23_conditional_boundary_validated';r['evidence']='results/rp1_boundary_validation_v14/main23_boundaries.csv'
    assert len(full)==33;g.write_csv(OUT/'literature_progress.csv',full)

if __name__=='__main__':generation();progress();main_report()
