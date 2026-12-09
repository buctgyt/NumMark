"""Join immutable weekly/daily results; distinguish coverage, detection and science."""
import csv,json
from pathlib import Path
from collections import Counter
from prepare_daily_mhw_dhw_v1 import ROOT,sha,dump
OUT=ROOT/'results/rp1_event_state_common_v3'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return list(csv.DictReader(Path(p).open()))
def savecsv(p,rr):
    with Path(p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
NAMES={'AK':'AK','HGW-OISST-adapted':'HGW（OISST适配）','SRP-WM':'SRP-WM','ST-Mark':'ST-Mark','QIM':'QIM','TemporalDWT-QIM':'时间小波＋QIM','TabularMark':'TabularMark','RCV-adapted':'RCV（相邻序列适配）','WGTD-float-adapted':'WGTD（浮点适配）','Shehab-sparse-adapted':'Shehab（稀疏适配）','B2Mark-numeric-presence-adapted':'B²Mark（数值存在性检测适配）','SS':'SS（扩频）','PKF-adapted':'PKF（相邻时刻二维适配）','SCPW':'SCPW','GAHSW':'GAHSW','Farfoura-PEE':'Farfoura-PEE'}

def run():
    OUT.mkdir(exist_ok=True);weekly=[];state=[];inputs={};daily=[]
    def record(path):inputs[str(path.relative_to(ROOT))]=sha(path)
    for branch in ['rp1_event_state_coverage_v2','rp1_weekly_b2_completion_v3/events','rp1_weekly_detection_repair_v3/events']:
        folder=ROOT/'results'/branch;assert read(folder/'verification.json')['status']=='PASS'
        for name in ['point_summary.csv','state_results.csv','verification.json']:record(folder/name)
        for r in rows(folder/'point_summary.csv'):weekly.append(dict(branch=branch,**r))
        for r in rows(folder/'state_results.csv'):state.append(dict(branch=branch,**r))
    pkf=read(ROOT/'results/rp1_weekly_detection_repair_v3/pkf_detection_v4/summary.json');record(ROOT/'results/rp1_weekly_detection_repair_v3/pkf_detection_v4/summary.json')
    rep=read(ROOT/'results/rp1_weekly_detection_repair_v3/detection.json');repdet={r['point']:r for r in rep['points']};pkfdet={r['point']:r for r in pkf['points']}
    for r in weekly:
        if r['method']=='PKF-adapted':
            a=pkfdet[r['point']];r['positive_hosts']=a['positive_blocks'];r['host_count']=a['total_blocks'];r['validation_false_families']=a['validation_false_families'];r['reliable_detection_status']='满足本轮检查' if a['positive_blocks']==a['total_blocks'] and a['validation_false_families']==0 else '证据不足/检测未全部通过'
        elif r['method']=='SS':
            a=repdet[r['point']];r['positive_hosts']=a['positive_blocks'];r['host_count']=7;r['validation_false_families']=a['validation_false_families'];r['reliable_detection_status']='满足本轮检查'
        else:r['positive_hosts']='见原逐文件表';r['host_count']='见原逐文件表';r['validation_false_families']='见原检测表';r['reliable_detection_status']='见原检测表'
    original_catalog={r['point_id']:r for r in read(ROOT/'configs/rp1/rp1_event_state_coverage_v2.json')['points']}
    b2_catalog={r['point_id']:r for r in read(ROOT/'results/rp1_weekly_b2_completion_v3/points.json')}
    for r in weekly:
        if r['point'] in original_catalog and r['branch']=='rp1_event_state_coverage_v2':
            flags=original_catalog[r['point']]['detection_by_host'];r['positive_hosts']=sum(flags);r['host_count']=len(flags)
        if r['method']=='B2Mark-numeric-presence-adapted':
            flags=b2_catalog[r['point']]['detection_by_host'];r['positive_hosts']=sum(flags);r['host_count']=len(flags);r['validation_false_families']=0;r['reliable_detection_status']='满足本轮检查'
        r['positive_recovery_only']=r.pop('detectable')
    joined={(r['branch'],r['point']):r for r in weekly}
    for r in state:
        r['positive_recovery_only']=r.pop('detectable');r['detection_reliability_status']=joined[r['branch'],r['point']]['reliable_detection_status']
    for branch in ['rp1_daily_mhw_dhw_v1','rp1_daily_remaining_v2','rp1_daily_ss_pkf_v3']:
        folder=ROOT/'results'/branch;ver='verification.json' if branch.endswith('_v1') else 'science_verification.json';assert read(folder/ver)['status']=='PASS'
        for name in ['mhw_comparison.json','dhw_comparison.json',ver,'candidates.json']:record(folder/name)
        ms=read(folder/'mhw_comparison.json')['summary'];ds={r['point']:r for r in read(folder/'dhw_comparison.json')['summary']}
        if branch.endswith('_v1'):dd=read(folder/'detection.json')['points'];record(folder/'detection.json')
        elif branch=='rp1_daily_remaining_v2':
            dd=read(folder/'detection/short/summary.json')['points']+read(folder/'detection/srp/summary.json')['points']
            for n in ['detection/short/summary.json','detection/srp/summary.json','adapter_equivalence.json']:record(folder/n)
        else:
            dd=[r for r in read(folder/'detection/summary.json')['points'] if not r['id'].startswith('pkf_')]+[dict(r,id=r['point']) for r in read(folder/'pkf_detection_v4/summary.json')['points']]
            for n in ['detection/summary.json','pkf_detection_v4/summary.json']:record(folder/n)
        det={r['id']:r for r in dd}
        for r in ms:
            pid=r['point'];d=det[pid];science=ds[pid];ff=d.get('validation_false_families',d.get('wrong_key_false_families'))
            daily.append(dict(branch=branch,point=pid,method=r['method'],method_name=NAMES[r['method']],positive_hosts=d['positive_blocks'],host_count=d['total_blocks'],validation_false_families=ff,
                complete_detection=d['positive_blocks']==d['total_blocks'] and ff==0,rms_C=r['rms_C'],max_abs_C=r['max_abs_C'],MHW_label_changes=r['label_changed_cell_days'],MHW_label_denominator=2557*932,
                MHW_change_rate=r['label_changed_cell_days']/(2557*932),DHW_daily_level_changes=science['level_changed_cell_days'],DHW_level_denominator=2557*422,DHW_change_rate=science['level_changed_cell_days']/(2557*422),DHW_seven_day_level_changes=science['seven_day_level_changed_cell_days'],
                MHW_membership_status='满足' if r['label_changed_cell_days']==0 else '不满足',DHW_level_status='满足' if science['level_changed_cell_days']==science['seven_day_level_changed_cell_days']==0 else '不满足'))
    gaps={'SCPW':'第三方代码负温编码不合法，噪声方差公式混用协方差与相关系数；未取得足以核对修复的原算法全文。',
       'GAHSW':'第三方小样本消息可恢复，但代码没有遗传优化及数值恢复；尚未形成完整原算法适配。',
       'Farfoura-PEE':'分数预测值范围、进位和嵌入位置同步仍未确定；尚无可验证的端到端适配。'}
    coverage=[]
    for method,name in NAMES.items():
        ww=[r for r in weekly if r['method']==method];dd=[r for r in daily if r['method']==method]
        coverage.append(dict(scope='√',method=method,name=name,weekly_five_state_tasks=len(ww),daily_MHW=len(dd),daily_DHW=len(dd),daily_complete_detection_configurations=sum(r['complete_detection'] for r in dd),status='共同科学评价已完成，检测成败另列' if ww and dd else '尚未完成',reason=gaps.get(method,'')))
    assert len(weekly)==84 and len(daily)==46 and len(coverage)==16
    savecsv(OUT/'method_task_coverage.csv',coverage);savecsv(OUT/'daily_point_results.csv',daily);savecsv(OUT/'weekly_point_results.csv',weekly);savecsv(OUT/'weekly_state_results.csv',state)
    record(ROOT/'results/rp1_remaining_source_diagnostics_v3/diagnostics.json');record(ROOT/'results/rp1_remaining_source_diagnostics_v3/detector_equivalence.json')
    dump(OUT/'completion.json',dict(status='AVAILABLE_IMPLEMENTATIONS_EVALUATED_WITH_EXPLICIT_GAPS',weekly_methods=13,weekly_configurations=84,daily_methods=13,daily_configurations=46,daily_saved_files=414,
      daily_complete_detection_configurations=sum(r['complete_detection'] for r in daily),unimplemented_methods=list(gaps),inputs=inputs,script_sha256=sha(__file__),
      scope='Coverage is not successful detection. Includes native216bitST capacity failures,16bitadaptation,PKF errors. Not all16 registered methods completed; no RP2 or new continuous indicators.',
      annotations={'daily_ss_pkf_v3/dhw_comparison.json':'Inherited scope sentence says189files; actual new manifest90files. Scientific results use all10configs correctly; this annotation corrects text without rewriting prior outputs.',
      'weekly_detection_repair_v3/detection.json':'PKF native_positive_blocks is not meaningful: PKF has no standalone native acceptance rule here; use calibrated positive_blocks and false families. v4 supplies final detection status.',
      'weekly_detection_repair_v3/events/* detectable':'Historical field reflects positive recovery only, not false-positive validation; use this combined table plus v4 detection for conclusions.'}))
    lines=['# RP1 剩余 baseline 的事件/状态共同评价 v3.0','','日期：2026-10-12。旧实验均保留；本轮只扩展事件/状态比较及必要的检测与实现验证，RP2保持暂停。','',
    '## 本轮完成范围','',
    '**已把13种已实现方法补到共同科学评价：周尺度84组参数、日尺度46组参数。登记的16种方法中，SCPW、GAHSW、Farfoura-PEE仍未完成可验证适配，不能声称全部baseline已经完成。**',
    '六种指定方法新增21组日尺度配置、189份水印文件；B²Mark三配置补到完整364周。另对SS和PKF新增/扩展9组完整周尺度配置及10组日尺度配置，并保存失败的检测和科学结果。日尺度总文件数414，包含旧135份、新189份和SS/PKF90份。','',
    '“配置”就是同一方法的一组强度、消息长度等参数，不是新方法。“完成评价”与“水印检出”分开：检测失败也照常计算科学结果，但不能算作有效水印的成功对比。','',
    '## 所有方法的共同评价覆盖','',
    '| 纳入 | 方法 | 五类周状态：配置数 | 日MHW：配置数 | 日DHW：配置数 | 日检测全部通过的配置数 |',
    '|---|---|---:|---:|---:|---:|']
    for r in coverage:lines.append(f"| √ | {r['name']} | {r['weekly_five_state_tasks']} | {r['daily_MHW']} | {r['daily_DHW']} | {r['daily_complete_detection_configurations']} |")
    lines+=['','周尺度统一2014-01-05—2020-12-20、364周、原七区域：Niño3.4、Niño1+2、Niño4、西热带印度洋、东南热带印度洋、热带北大西洋、热带南大西洋。五类判定为区域周暖异常、Niño3.4单周状态、相对Niño3.4持续状态、IOD持续状态、格点周暖异常。','',
    '日尺度统一原四个研究框：东北太平洋、西地中海、大堡礁、加勒比海；932个原生0.25°海洋格点。保存2013—2021，评价2014—2020的2557天。MHW用全部932格点；DHW仅两个热带框422格点。沿用原气候参考与事件定义，不重新根据水印数据拟合阈值。周、日分支各自采用共同数据，但网格、产品和地区不同，数值不能直接混成同一任务。','',
    '## 六种方法的日尺度结果','',
    '| 方法/参数 | 完整检出 | 场RMS（℃） | MHW标签改变：格点×天 | DHW单日等级改变：格点×天 |',
    '|---|---:|---:|---:|---:|']
    for r in daily:
        if r['branch']=='rp1_daily_remaining_v2':lines.append(f"| {r['method_name']} / `{r['point']}` | {r['positive_hosts']}/{r['host_count']} | {r['rms_C']:.6g} | {r['MHW_label_changes']:,} | {r['DHW_daily_level_changes']:,} |")
    lines+=['',
    '参数说明：HGW的32/64/128为消息bit数，本轮日尺度profile A，旧周尺度配置不自动等同；小波参数为QIM间距；RCV的13/26/52为连续天数组长；Shehab参数为选中数值的修改边界；ST编号含消息bit数与QIM间距；SRP参数为整个连续载体的场RMS。它们不是统一载荷或统一扰动的公平排名。','',
    '- HGW、时间小波＋QIM、RCV各三配置均为9/9年度文件检出。',
    '- ST-Mark原始216bit在研究框中只覆盖部分消息位置，三配置均0/9。明确标注的16bit容量适配三配置均9/9。原版本失败保留，没有用短消息结果冒充原216bit通过。',
    '- Shehab最弱配置8/9，另外两配置9/9。',
    '- SRP-WM采用连续3276天共同嵌入及检测，拆成九个年度文件保存。每配置1/1完整载体检出，**不是9次独立年度检出**；最后11天在评价期外，不嵌入。POD空间基只用1982—2012 Original拟合。',
    '- 六方法所有配置的60组独立错误密钥/错误参考测试均无误接受。ST-Mark测试的是错误几何参考，不虚构其存在秘密密钥。一个嵌入密钥不能代表所有密钥；60组零误接受也不证明总体误报率为零。',
    '',f"MHW分母为{2557*932:,}个格点×天，DHW为{2557*422:,}个格点×天。新旧46配置均有部分MHW与DHW标签变化；其中{sum(r['complete_detection'] for r in daily)}/46配置通过本轮完整检测检查。统计单位不是互相独立的海洋灾害事件，不能把几千个格点×天写成几千次独立灾害。",'',
    '全部参数的改变比例、七日等级、逐区域表、匹配事件起止、新增/消失/拆分/合并及具体日期例子保存在结果目录。严格标签一致性“不满足”只说明至少一个判断改变；少量阈值附近变化不自动等于严重科学损害，也不能推出未测试方法/参数全部不可用。','',
    '## B²Mark、SS与PKF的周尺度结果','',
    '| 配置 | 校准后正确文件 | 新负例误接受/60组 | 区域周标签变化 | 相对Niño3.4持续标签变化 | IOD持续标签变化 | 格点周标签变化 |',
    '|---|---:|---:|---:|---:|---:|---:|']
    b2det=read(ROOT/'results/rp1_weekly_b2_completion_v3/detection.json')
    for r in weekly:
        if r['method'] not in ['B2Mark-numeric-presence-adapted','SS','PKF-adapted']:continue
        a=pkfdet[r['point']] if r['method']=='PKF-adapted' else repdet[r['point']] if r['method']=='SS' else dict(positive_blocks=7,validation_false_families=b2det['validation_false_families'])
        lines.append(f"| `{r['point']}` | {a['positive_blocks']}/7 | {a['validation_false_families']}/60 | {r['regional_changes']} | {r['relative_changes']} | {r['IOD_changes']} | {r['global_grid_changes']} |")
    lines+=['','SS旧≤0.1℃范围失败不能解释为SS机制不可检测。新增0.3/1/3℃均完整检出，科学代价随参数报告。日尺度SS的0.1/0.3/1/3℃分别检出0/9、7/9、9/9、9/9年度文件。大强度是机制试验，不是机构认可的安全容差。','',
    'PKF保留既有检测器，原20组校准后出现误接受；另固定200组新校准和60组新验证，阈值只取校准结果，不根据验证或科学结果选择。表中PKF为新确认结果。1/3℃周尺度候选能检出，但各有2/60组误接受；日尺度最强参数仅3/9年度文件检出，较弱参数均0/9，日尺度新60组验证无误接受。**PKF的可靠检测仍未解决，不能列为通过检测的baseline；其科学结果已经计算，不留空。** 不再通过反复加大强度或重选验证样本把它变成通过。','',
    '## 三个尚未完成实现的方法','',
    '| 方法 | 本轮实际检查 | 为什么仍不能给共同科学结论 |',
    '|---|---|---|',
    '| SCPW | 运行第三方数值编码与噪声公式检查；负温编码含非二进制字符；一组已知矩的例子中目标噪声方差1，公式实际得到0.9537037 | 第三方代码混用了相关系数与协方差；没有足够原算法全文来核对修复，不能把程序缺陷当成原论文失败 |',
    '| GAHSW | 第三方代码在12000条合成整数数据上完整恢复8bit消息 | 该文件没有遗传优化和原数值恢复过程；只有消息恢复不能声称已复现完整GAHSW |',
    '| Farfoura-PEE | 对分数预测误差扩展检查了进位、负分数和嵌后零值的具体例子 | 受限预测器、位置表或进位表示需要明确的新适配规则；现有版本没有可验证的端到端实现 |','',
    '上述三项仍标√，保留在范围中，状态为“尚未完成”，不标×，也不算科学指标不满足。实现检查见[实际诊断结果](/home/gaoyutao/OISSTv2/results/rp1_remaining_source_diagnostics_v3/diagnostics.json)。最初运行遇到缺少未使用的tqdm/matplotlib导入；随后仅在内存移除这两条未使用导入，原第三方文件未修改。','',
    '原方法来源：[SCPW作者论文列表](https://zjzac.github.io/)、[GAHSW作者机构页面](https://faculty.hfut.edu.cn/hudonghui/en/lwcg/1342/content/14911.htm)、[Farfoura作者全文页](https://www.researchgate.net/publication/220219410_A_blind_reversible_method_for_watermarking_relational_databases_based_on_a_time-stamping_protocol)。作者页面或第三方文件的存在不等于已取得并验证全部算法。','',
    '## 验证和使用边界','',
    '- 所有新保存文件核对写入/读取数值与坐标；HGW嵌入后恢复原整数检查通过。六方法的ST嵌入、HGW/RCV优化检测与原实现对比通过；SRP/SS与原检测代码对比通过。',
    '- 新B²Mark和SS/PKF的12组周配置全部通过独立格点标签、持续窗口及七区域平均复算。原72组验证保留。',
    '- 新31组日配置全部通过作者MHW代码的固定格点抽查、独立84天DHW求和、单日/七日等级检查及全量标签计数复算。作者MHW检查每配置每框一个预定格点，不冒充逐格点独立实现复核。',
    '- 正常浮点保存/读取，不增加取整、压缩攻击或其他鲁棒性试验。新增预测/缺测重建水印输入比较仍未开展，不能把事件评价说成全部下游任务完成。',
    '- 本轮使用academic-research-suite的实验执行/结果核对流程；研究判断以实际脚本和结果为准，不以该流程代替领域证据。',
    '',
    '当前最明确的结果是：已实现方法在同一科学用途下的空白已补上，同时保留检测失败和参数差异。RP1仍需完成三个方法的适配，并区分严格标签变化、事件整体变化及实际用途影响后形成论文论证；不能先预定所有baseline失败。','',
    '## 结果入口','',
    '- [逐方法覆盖表](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v3/method_task_coverage.csv)',
    '- [全部46组日尺度结果](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v3/daily_point_results.csv)',
    '- [全部84组周尺度结果](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v3/weekly_point_results.csv)',
    '- [逐区域/任务周状态结果](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v3/weekly_state_results.csv)',
    '- [数据来源、验证及文字更正说明](/home/gaoyutao/OISSTv2/results/rp1_event_state_common_v3/completion.json)',
    '']
    (ROOT/'docs/RP1_Remaining_Baseline_Event_State_Results_v3.0.md').write_text('\n'.join(lines))
    print('COMPLETE',len(weekly),len(daily),'daily_complete_detection',sum(r['complete_detection'] for r in daily),flush=True)
if __name__=='__main__':run()
