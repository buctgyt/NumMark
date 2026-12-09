"""Combine new GPU evidence with unchanged v6 science and traditional task evidence."""
import common_evaluation_v6 as a
import csv,numpy as np
from collections import defaultdict
from scipy.stats import t as student_t
OUT=a.ROOT/'results/rp1_gpu_completion_v7'
def readcsv(p):return list(csv.DictReader(p.open()))
def table(h,rs):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
def span(v):return f'{min(v):.6g}～{max(v):.6g}'
def run():
    l=readcsv(OUT/'lstm/metrics.csv');d=readcsv(OUT/'dsovt_v7_1/metrics.csv');assert len(l)==790 and len(d)==632
    assert a.read(OUT/'lstm/independent_verification.json')['status']=='PASS';assert a.read(OUT/'dsovt_v7_1/completion.json')['status']=='COMPLETE';assert a.read(OUT/'dsovt_v7_1/independent_verification.json')['status']=='PASS'
    scope=a.read(a.SCOPE);names={v['method']:v['name'] for v in scope['active_methods']};ps=a.catalog();points=[]
    for p in ps:
        r=[q for q in l if q['point']==p['point_id']];assert sorted(int(q['seed']) for q in r)==list(range(10));v=np.array([float(q['relative_error_change']) for q in r]);sd=v.std(ddof=1);half=float(student_t.ppf(.975,9)*sd/np.sqrt(10));ori=np.array([float(q['original_relative_error']) for q in r]);assert np.isfinite(v).all()
        points.append(dict(point=p['point_id'],method=p['method'],seeds=10,mean_relative_error_change=float(v.mean()),seed_sd_relative_error_change=float(sd),seed_mean_ci95_low=float(v.mean()-half),seed_mean_ci95_high=float(v.mean()+half),original_seed_sd=float(ori.std(ddof=1)),mean_output_RMS_C=float(np.mean([float(q['output_RMS_C']) for q in r])),mean_task_RMSE_change_C=float(np.mean([float(q['candidate_RMSE_C'])-float(q['original_RMSE_C']) for q in r])),verdict='证据不足：无新增用途容差'))
    a.csvwrite(OUT/'lstm/point_summary.csv',points)
    methods=[]
    for m in names:
        q=[r for r in points if r['method']==m];z=[r for r in d if r['watermark_method']==m and r['region']=='global'];assert len(q)==len(z)
        methods.append([names[m],len(q),span([r['mean_relative_error_change'] for r in q]),span([r['mean_output_RMS_C'] for r in q]),span([float(r['task_RMSE_change_C']) for r in z]),span([float(r['output_RMS_C']) for r in z])])
    # Preserve v6 tables; write current coverage in a new directory.
    coverage=readcsv(a.OUT/'research_item_coverage.csv');counts={m:sum(p['method']==m for p in ps) for m in names}
    for r in coverage:
        if r['item']=='LSTM-SDEIM':r.update(status='COMPLETE_79_CONFIGS_10_SEEDS_CUDA',current_common_points=counts[r['method']],evidence=str(OUT/'lstm/metrics.csv'))
        if r['item']=='DSOVT':r.update(status='COMPLETE_CED_LSTM_ADAPTATION_ONE_MODEL_ONE_TRAJECTORY_CUDA',current_common_points=counts[r['method']],evidence=str(OUT/'dsovt_v7_1/metrics.csv'))
    a.csvwrite(OUT/'research_item_coverage.csv',coverage)
    train=a.read(OUT/'dsovt_v7_1/training_complete.json');hist=a.read(OUT/'dsovt_v7_1/CED.history.json');lh=a.read(OUT/'dsovt_v7_1/LSTM.history.json');controls=readcsv(OUT/'dsovt_v7_1/Original_controls.csv')+readcsv(OUT/'dsovt_v7_1/Original_anomaly_control.csv');orig=next(r for r in d if r['region']=='global');ctrl={r['model']:float(r['original_RMSE_C']) for r in controls if r['region']=='global'};orierr=float(orig['original_RMSE_C'])
    original_lstm=l[:10];original_mean=float(np.mean([float(r['original_relative_error']) for r in original_lstm]));original_sd=float(np.std([float(r['original_relative_error']) for r in original_lstm],ddof=1))
    report=f'''# RP1 GPU任务共同评价 v7.0

日期：2026-10-12。本轮完成13种当前baseline、79组参数的LSTM-SDEIM和时变稀疏观测预测比较。ENSO指数预测、海洋热浪预报保持待定，RP2未推进。旧科学与传统下游结果保留，研究总览与结果总览分别维护。

## GPU原因与处理

宿主驱动550.90.12及CUDA 12.4正常。此前的受限工具执行环境没有NVIDIA设备节点，导致`nvidia-smi`和PyTorch不能访问GPU；“宿主驱动不可用”的旧表述不准确。改在具备设备访问权限的宿主执行环境后，3张V100可见。使用物理GPU 1，模型训练和推理均在CUDA执行，未用CPU替代，也没有重装驱动或终止其他任务。[实际设备与运算检查](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/gpu_diagnosis.json)。旧v6失败记录保留为当时受限环境结果。

## 两项GPU任务

LSTM-SDEIM固定已有十个Original模型种子、POD、归一化、传感器；训练[0,1253)，共同评价后续364周，13方法79配置×10种子=790行结果。Original平均相对误差{original_mean:.7g}，模型种子标准差{original_sd:.7g}。没有使用水印结果重新训练或挑模型。

时变观测任务采用[DSOVT论文](https://arxiv.org/abs/2409.00458)及固定作者代码提交的CED-LSTM结构适配：每周300个变化的海洋观测点，经球面最近邻分配、卷积编码、两层LSTM预测和解码，以过去3周预测下一周。网格180×360，模型训练1990—2009、验证2010—2013、评价2014—2020；只有训练期参与季节气候均值、海温异常尺度和潜变量尺度拟合。所有水印使用相同位置、模型及Original真值。本轮一个模型种子、一个变化观测轨迹；不代表多种观测轨迹已确认。

CED实际运行{len(hist)}轮，潜空间LSTM运行{len(lh)}轮，均按预先规定的Original验证损失选模型。作者TensorFlow实现改为PyTorch、球面最近邻、严格时间划分、单步预测、训练期季节异常、LeakyReLU、较低初始学习率及海洋掩膜损失，明确为适配，不声称论文数值完整复现。[适配方案](/home/gaoyutao/OISSTv2/docs/RP1_GPU_and_Moving_Observation_Protocol_v7.0.md)。

时变观测任务Original全球面积加权RMSE：CED-LSTM **{orierr:.6g}℃**；最近邻观测持续性 **{ctrl['Voronoi_persistence']:.6g}℃**；训练期季节均值 **{ctrl['train_seasonal_climatology']:.6g}℃**；使用相同训练季节信息的最近邻异常持续性 **{ctrl['train_climate_plus_Voronoi_anomaly_persistence']:.6g}℃**。{'当前神经网络弱于至少一个简单对照，因此其较小水印影响不能单独作为保护高质量预报的证据。' if orierr>min(ctrl.values()) else '该模型的适用性仍限于本轮时间划分和观测轨迹，不据单轮结果宣称业务预报能力。'}

最近邻异常持续性是为匹配神经网络已使用的季节信息，在训练结束后追加计算的Original对照，未据其结果重新选模型或调水印。

首次Original训练出现输入响应退化，在任何水印评价前已拒绝采用，记录原样保留。修正后先通过潜变量变化及人为改变观测值的响应检查，才开始候选比较。[训练修正说明](/home/gaoyutao/OISSTv2/docs/RP1_DSOVT_Training_Correction_v7.1.md)。

## 各方法共同结果

LSTM表项先对十个种子取均值，再列该方法不同水印参数的范围；时变观测项为全球面积加权结果。任务相对误差变化无量纲，输出RMS和任务RMSE变化单位℃。正的任务误差变化表示误差增大；参数与检测条件不同，不构成同等预算排名。

{table(['方法','配置数','LSTM相对误差变化','LSTM输出RMS（℃）','时变观测任务ΔRMSE（℃）','时变观测输出RMS（℃）'],methods)}

水印输入、模型输出和任务误差是三个不同对象。没有充分用途容差时，不自动把小差异判为“保持不受影响”；也不预设所有方法失败。部分PKF等配置的可靠检测仍有不足，科学差异必须与已有检测结果一起看。十个模型种子不代表十个水印密钥；本轮没有额外密钥实验。

数据：[LSTM逐种子结果](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/lstm/metrics.csv)、[LSTM逐配置均值和区间](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/lstm/point_summary.csv)、[时变观测全球及七区域结果](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/dsovt_v7_1/metrics.csv)、[完整方法×指标/任务覆盖](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/research_item_coverage.csv)。模型种子区间只描述所用模型面板，不是全部部署场景或科学安全保证。

## 复核与边界

LSTM Original十种子与历史数值核对、重复输入恒等检查通过；另外对13方法各固定一个配置，用独立预热状态传递和展开后的SDEIM公式复算，检验未观测格点变化不影响输入，均通过。时变观测完成位置映射、训练尺度、时间依赖与GPU推理复核，输出与Original共同真值比较。[LSTM复核](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/lstm/independent_verification.json)、[时变观测复核](/home/gaoyutao/OISSTv2/results/rp1_gpu_completion_v7/dsovt_v7_1/independent_verification.json)。

本轮关闭的是两项神经网络任务的共同评价缺口。原科学任务的限定情景不变：长期趋势只对2014—2020尾段加水印，锋区为梯度适配，PDO为固定Original模式投影。完整长期记录全段加水印、原版锋面算法和候选PDO重拟合不因GPU任务完成而自动完成。连续科学容差不足仍须明确，不把本轮运行完成写成全部科学要求均已满足。
'''
    path=a.ROOT/'docs/RP1_GPU_Downstream_Results_v7.0.md';path.write_text(report)
    a.dump(OUT/'summary.json',dict(status='GPU_TASK_COMPARISONS_COMPLETE',methods=13,points=79,LSTM_rows=790,LSTM_seeds=10,DSOVT_rows=632,DSOVT_model_seeds=1,DSOVT_trajectory_seeds=1,GPU_access_restored=True,host_driver_was_healthy=True,CPU_neural_fallback=False,ENSO_forecast='PENDING',MHW_forecast='PENDING',RP2=False,report_sha256=a.c.b.sha(path),scope_remaining=['Continuous scientific acceptance tolerances','Full-history watermarking beyond existing 2014-2020 campaign','Original-paper front algorithm and PDO refitting beyond fixed-projection scope']))
    print('v7 report and current coverage complete',flush=True)
if __name__=='__main__':run()
