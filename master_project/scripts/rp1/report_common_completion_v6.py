"""Summarize completed fixed-parameter evidence; never invent acceptance tolerances."""
import common_evaluation_v6 as a
import csv
from collections import defaultdict
OUT=a.OUT

def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def span(rows,key):
    v=[float(r[key]) for r in rows];return f'{min(v):.6g}～{max(v):.6g}'
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def run():
    a.check_config();s=OUT/'science';d=OUT/'cpu_downstream'
    assert a.read(s/'independent_verification.json')['status']=='PASS'
    done=a.read(d/'completion.json');assert done['points']==79 and done['metrics_sha256']==a.c.b.sha(d/'metrics.csv')
    vv=a.read(d/'verification.json');assert vv['status']=='PASS' and len(vv['checks'])==79*12
    points=a.catalog();scope=a.read(a.SCOPE);methods=[r['method'] for r in scope['active_methods']];names={r['method']:r['name'] for r in scope['active_methods']}
    local=readcsv(s/'local.csv');front=readcsv(s/'front.csv');indices=readcsv(s/'indices.csv');tasks=readcsv(d/'metrics.csv');current=readcsv(a.ROOT/'results/rp1_current_baseline_scope_v1/weekly_point_results.csv');daily=readcsv(a.ROOT/'results/rp1_current_baseline_scope_v1/daily_point_results.csv')
    # Assert full per-candidate task families and preserved scope before writing summaries.
    coverage=[]
    for p in points:
        pid=p['point_id'];r=[q for q in tasks if q['point']==pid]
        assert {q['condition'] for q in r if q['task']=='forecast'}=={'lead_1','lead_4','lead_8'}
        assert len({q['condition'] for q in r if q['task']=='reconstruction'})==9
        assert len([q for q in indices if q['point']==pid])==8
        assert len(r)==182
        coverage.append(dict(point=pid,method=p['method'],weekly_science='COMPLETE_DEFINED_V6_SCENARIOS',forecast='COMPLETE_1_4_8_WEEKS',reconstruction='COMPLETE_9_MASKS',LSTM_SDEIM='NOT_RUN_GPU_UNAVAILABLE',DSOVT='NOT_RUN_IMPLEMENTATION_PENDING_AND_GPU_UNAVAILABLE',ENSO_forecast='PENDING_OUTSIDE_EXECUTION',MHW_forecast='PENDING_OUTSIDE_EXECUTION',long_trend='PARTIAL_ONLY_LAST7YEARS_WATERMARKED',front='GRADIENT_ADAPTATION_NOT_PAPER_REPRODUCTION'))
    assert {q['watermark_method'] for q in tasks}==set(methods)
    assert {q['method'] for q in local}==set(methods)
    # A constant climatology ignores watermark inputs by construction; keep this control explicit.
    assert all(float(q['output_RMS_C'])==0 for q in tasks if q['model']=='train_seasonal_climatology')
    for q in tasks:
        ori=float(q['original_RMSE_C']);can=float(q['candidate_RMSE_C']);delta=float(q['task_RMSE_change_C']);out=float(q['output_RMS_C'])
        assert abs((can-ori)-delta)<1e-12 and abs(delta)<=out+1e-10
    a.csvwrite(OUT/'point_task_coverage.csv',coverage)
    scirows=[];taskrows=[];methodrows=[]
    for m in methods:
        loc=[r for r in local if r['method']==m];fr=[r for r in front if r['method']==m and r['region']=='global'];rs=[q for q in tasks if q['watermark_method']==m and q['region']=='global'];f1=[q for q in rs if q['model']=='POD_direct_ridge' and q['condition']=='lead_1'];recon=[q for q in rs if q['model']=='regularized_gappy_POD'];f8=[q for q in rs if q['model']=='POD_direct_ridge' and q['condition']=='lead_8']
        frac=[100*int(q['label_changes'])/int(q['samples']) for q in fr]
        scirows.append([names[m],len(loc),span(loc,'field_RMS_C'),span(loc,'worst_5x5_RMS_C'),f'{min(frac):.5g}%～{max(frac):.5g}%'])
        taskrows.append([names[m],span(f1,'task_RMSE_change_C'),span(f8,'task_RMSE_change_C'),span(recon,'task_RMSE_change_C'),f"{max(float(q['output_RMS_C']) for q in f1):.6g}",f"{max(float(q['output_RMS_C']) for q in recon):.6g}"])
        methodrows.append(dict(method=m,name=names[m],weekly_points=len(loc),science_complete=len(loc),forecast_complete=len(f1),reconstruction_complete=len({r['point'] for r in recon}),daily_existing_points=len([r for r in daily if r['method']==m]),new_LSTM_points=0,new_DSOVT_points=0))
    a.csvwrite(OUT/'method_task_coverage.csv',methodrows)
    # Explicit per-method research-item coverage, including limited scenarios and blocked tasks.
    items=[
      ('science','空间场误差与局部修改','COMPLETE_DEFINED_SUPPORT','weekly','science/local.csv'),
      ('science','七区域海温异常','COMPLETE','weekly','science/regional.csv'),
      ('science','完整季节异常','COMPLETE','weekly','science/seasons.csv'),
      ('science','区域周暖异常','COMPLETE_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_point_results.csv'),
      ('science','Niño3.4单周状态','COMPLETE_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_point_results.csv'),
      ('science','DMI连续指数','COMPLETE','weekly','science/indices.csv'),
      ('science','相对Niño3.4持续状态','COMPLETE_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_state_results.csv'),
      ('science','IOD持续状态','COMPLETE_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_state_results.csv'),
      ('science','PDO','COMPLETE_FIXED_PROJECTION_ONLY','weekly','science/indices.csv'),
      ('science','TNI','COMPLETE_ADAPTED_REFERENCE','weekly','science/indices.csv'),
      ('science','大西洋指数','COMPLETE_MONTHLY_ADAPTATION','weekly','science/indices.csv'),
      ('science','长期趋势','PARTIAL_ONLY_LAST7YEARS_WATERMARKED','weekly','science/trend.csv'),
      ('science','格点周暖异常','COMPLETE_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_state_results.csv'),
      ('science','日MHW','COMPLETE_REUSED','daily','../rp1_current_baseline_scope_v1/daily_point_results.csv'),
      ('science','DHW','COMPLETE_REUSED','daily','../rp1_current_baseline_scope_v1/daily_point_results.csv'),
      ('science','锋区位置与频率','COMPLETE_GRADIENT_ADAPTATION_ONLY','weekly','science/front.csv'),
      ('science','时间结构','COMPLETE','weekly','science/temporal.csv'),
      ('task','LSTM-SDEIM','NEW_COMMON_COMPARISON_NOT_RUN_GPU_UNAVAILABLE','not_run','lstm_cuda/status.json'),
      ('task','weekly预测','COMPLETE','weekly','cpu_downstream/metrics.csv'),
      ('task','缺测重建','COMPLETE','weekly','cpu_downstream/metrics.csv'),
      ('task','DSOVT','NOT_RUN_IMPLEMENTATION_PENDING_AND_GPU_UNAVAILABLE','not_run','gpu_status.json'),
      ('task','指数与持续状态识别','COMPLETE_ADAPTED_AND_REUSED','weekly','../rp1_current_baseline_scope_v1/weekly_state_results.csv'),
      ('task','PDO模式分析','COMPLETE_FIXED_PROJECTION_ONLY','weekly','science/indices.csv'),
      ('task','日MHW识别','COMPLETE_REUSED','daily','../rp1_current_baseline_scope_v1/daily_point_results.csv'),
      ('task','DHW等级识别','COMPLETE_REUSED','daily','../rp1_current_baseline_scope_v1/daily_point_results.csv'),
      ('task','ENSO预测','PENDING_OUTSIDE_EXECUTION','not_run','../../docs/RP1_Common_Completion_Protocol_v6.0.md'),
      ('task','MHW预报','PENDING_OUTSIDE_EXECUTION','not_run','../../docs/RP1_Common_Completion_Protocol_v6.0.md'),
      ('task','锋区提取','COMPLETE_GRADIENT_ADAPTATION_ONLY','weekly','science/front.csv')]
    itemrows=[]
    for m in methodrows:
        for category,item,status,scale,evidence in items:
            itemrows.append(dict(method=m['method'],category=category,item=item,status=status,current_common_points=m['weekly_points'] if scale=='weekly' else m['daily_existing_points'] if scale=='daily' else 0,evidence=str((OUT/evidence).resolve())))
    a.csvwrite(OUT/'research_item_coverage.csv',itemrows)
    idxrows=[]
    for metric in dict.fromkeys(r['metric'] for r in indices):
        rr=[q for q in indices if q['metric']==metric];idxrows.append([metric,rr[0]['unit'],rr[0]['n'],span(rr,'rms'),span(rr,'max_abs'),'证据不足：未设用途容差'])
    fglobal=[q for q in front if q['region']=='global'];changed=sum(int(q['label_changes'])>0 for q in fglobal)
    seasons=readcsv(s/'seasons.csv');season_pass=sum(q['legacy_study_status']=='满足' for q in seasons)
    reference=a.read(s/'Original_reference.json');checksmax=max(q['public_API_max_error_C'] for q in vv['checks'])
    doc=f'''# RP1 全方法科学指标与传统下游比较 v6.0

日期：2026-10-12。**13种当前 baseline、79组周尺度参数配置的本轮科学计算和传统下游比较已完成。新增神经网络实验未运行：GPU不可用，未使用CPU替代。** ENSO指数预测和海洋热浪预报继续待定；RP2暂停。方案与适配定义见[固定方案](/home/gaoyutao/OISSTv2/docs/RP1_Common_Completion_Protocol_v6.0.md)。

## 范围与共同条件

周数据为2014-01-05至2020-12-20的364周、44,219个海洋格点及七个原研究区域。全部读取既有水印文件，没有重新调节水印参数。包含检测未完整通过的配置；先查[检测表](/home/gaoyutao/OISSTv2/results/rp1_current_baseline_scope_v1/weekly_point_results.csv)，不能把科学结果当作检测通过。SRP-WM、SS、TemporalDWT-QIM继续排除。日尺度MHW/DHW复用已有13方法45配置结果，不重复生成数据或改变阈值。

当前评价期以前已用于研究，不称未接触过的独立确认。传统预测及缺测模型、POD、归一化、缺测位置沿用Original训练1990—2009、验证2010—2013的版本；真值始终是Original。水印改变输入，不改变评分目标。

## 科学指标

七区域周异常、每区域27个完整季节、DMI、PDO固定模式投影、时间相关与频带、季节振幅、局部修改均补齐79配置。新增TNI及五个大西洋月指数，同样覆盖全部配置。

完整季节共有{len(seasons)}个“配置×区域”结果，其中{season_pass}个满足旧研究设定的季节容差；这不是机构给出的安全标准。锋区没有发生位置标签变化的6个配置均属于TabularMark。评价保留这些保持结果，不预设所有方法必须在每项任务上失败。

{table(['指数','单位','每配置样本数','输出差异RMS范围','最大绝对差范围','合格判断'],idxrows)}

TNI采用Original 1990—2009参考，周日期归月、五个月中心平滑及二次标准化，为NOAA定义的OISST适配，不是官方1950—1979基准指数。大西洋指数比较82个月；相对MDR是本研究的逐月诊断，不等同引用论文中的季节统计，更不等于飓风预测。PDO仅投影到固定Original EOF，未重新拟合候选模式。

长期趋势使用1990-01至2020-11共371个月，但**只有2014—2020尾段加水印**，早期历史不变；此实验回答尾段发布修改是否改变长期估计，不代表完成整段长期水印实验。区域斜率报告自相关修正的近似95%区间；区间不是安全容差。

锋区为明确的梯度适配：完整海洋邻域、纬度±65°，3×3平滑后按真实距离计算梯度，阈值仅用Original训练期资料确定。本轮支持{reference['front_support_cells']:,}个格点、{reference['front_support_cells']*364:,}个格点×周，阈值{reference['front_threshold_C_per_100km']:.6g}℃/100km；{changed}/79配置有位置标签变化。它不是Cayula–Cornillon或Belkin–O’Reilly原算法复现，不能推断近岸细小锋面或将标签变化全部解释为严重损害。

{table(['方法','配置数','全场修改RMS（℃）','最严重5×5局部RMS（℃）','锋区标签变化比例'],scirows)}

各方法参数数目、载荷和检测条件不同，上表不是同等预算下的排名。输入全场RMS为海洋格点等权统计；局部RMS限定于完整海洋5×5支持域。新增连续指标统一保留“证据不足”，没有为获得失败结论而选择阈值；锋区严格零标签变化判定只适用于所定义的诊断。

逐项数据：[区域](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/regional.csv)、[完整季节](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/seasons.csv)、[指数](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/indices.csv)、[时间结构](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/temporal.csv)、[趋势](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/trend.csv)、[锋区](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/front.csv)、[局部修改](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/local.csv)。逐配置NPZ保存趋势变化图、锋区位置/频率和月指数。

## 下游传统预测与缺测重建

全部79配置完成1/4/8周预测（POD-ridge、持续性、季节均值）及九种固定缺测条件（POD正则重建、季节均值）。共{len(tasks):,}行“配置×任务条件×模型×适用区域”结果，不是这么多个独立实验样本。缺测只在隐藏格点评分；九种位置分别报告，不混为随机种子。预测期起始的8/11/15个样本分别含Original前置历史，1/4/8周任务完全来自水印历史的样本数为356/353/349。

下面为全球/全部隐藏格点的纬度面积加权结果，单位均为℃。ΔRMSE是任务误差变化，正数表示误差增大；输出RMS是两次模型输出差异，不能当作输入修改量。范围跨该方法的既定参数；重建还跨九种缺测位置。

{table(['方法','1周预测ΔRMSE','8周预测ΔRMSE','缺测重建ΔRMSE','1周预测输出RMS最大值','重建输出RMS最大值'],taskrows)}

任务误差可能略降，也可能上升。任务误差变化很小不代表输出完全一致，且没有充分用途容差时不能自动判为“不受影响”。季节均值对照不读取候选SST，因此输出变化恒为零；这不证明水印保护了一个依赖输入的模型。当前实现属于有论文用途依据的传统对照，不声称完整复现GMNN或DINEOF。

完整结果：[传统下游指标](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/cpu_downstream/metrics.csv)。保留各配置JSON，可同时检查Original误差、候选误差、输出变化、MAE及偏差。

## 未完成内容与验证

- LSTM-SDEIM新增79配置未运行：NVIDIA驱动不可用，PyTorch CUDA不可用、设备数0，CPU替代为false。已准备强制CUDA入口，但真实GPU路径尚未验证，旧LSTM实验不算当前79配置共同结果。
- DSOVT仍未开始模型实验：除GPU不可用外，本地完整模型适配及训练尚未完成，不能说只差运行命令。
- ENSO指数预测、MHW预报保持待定。所引ENSO工作涉及多源资料与迁移学习；MHW工作使用动力模式集合及长期预报检验，准备成本较高，不能用简单替代版冒称完整复现。
- 完整长期记录全部加水印、论文原版锋面算法、重新拟合候选PDO模式，未被本轮的限定实验覆盖。新增连续指标仍缺充分用途容差。

科学结果对13方法各一个固定首配置独立重算区域平均、显式邻域梯度标签、局部RMS、月PDO、OLS趋势及TNI，并检查全部79配置的样本数、有限值和标签计数；合成数据检验通过。传统任务共{len(vv['checks'])}组公开推理接口检查通过，最大差{checksmax:.3g}℃；固定Original预测复核一致。检查来源摘要，模型、数据和既定参数未改。

首次运行缺少可选线程控制包，已在任何候选计算前移除该依赖并保存说明；一次复核使用旧程序的float64区域权重，与本轮沿用Original模型的float32权重有约4.61e-11℃归一化差异，已改为复核相同既定权重，未修改实验结果或放宽容差。历史失败日志保留。

验证文件：[科学复核](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/science/independent_verification.json)、[下游复核](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/cpu_downstream/verification.json)、[逐方法覆盖](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/method_task_coverage.csv)、[方法×指标/任务覆盖](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/research_item_coverage.csv)、[逐配置覆盖](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/point_task_coverage.csv)、[GPU状态](/home/gaoyutao/OISSTv2/results/rp1_common_completion_v6/gpu_status.json)。

科学定义与来源：[NOAA TNI](https://psl.noaa.gov/data/timeseries/month/TNI/)、[NOAA CPC大西洋指标](https://www.cpc.ncep.noaa.gov/products/international/ocean_monitoring/atlantic/AO_monitoring_fcsts/description.html)、[相对MDR论文](https://repository.library.noaa.gov/view/noaa/20895/noaa_20895_DS1.pdf)、[锋面用途论文](https://doi.org/10.1016/j.jmarsys.2008.11.018)、[ENSO预测论文](https://www.nature.com/articles/s41586-019-1559-7)、[MHW预报论文](https://www.nature.com/articles/s41586-022-04573-9)。具体适配限制见正文和固定方案。
'''
    report=a.ROOT/'docs/RP1_Common_Science_and_Downstream_Results_v6.0.md';report.write_text(doc)
    a.dump(OUT/'summary.json',dict(status='CPU_AND_DEFINED_SCIENCE_COMPLETE_GPU_TASKS_NOT_RUN',points=79,methods=13,daily_points_reused=45,cpu_metric_rows=len(tasks),public_API_checks=len(vv['checks']),public_API_max_error_C=checksmax,front_changed_points=changed,GPU_available=False,CPU_fallback_used=False,ENSO_forecast='PENDING',MHW_forecast='PENDING',RP2=False,coverage_sha256=a.c.b.sha(OUT/'point_task_coverage.csv'),report_sha256=a.c.b.sha(report)))
    print('Report and coverage complete',flush=True)
if __name__=='__main__':run()
