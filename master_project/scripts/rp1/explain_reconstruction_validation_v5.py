"""Retrospective error-identity and temporal cases; no new trials or criteria."""
import numpy as np
import run_reconstruction_validation_v5 as v

def main():
    ref=v.reference();x=ref['original_SST_C'];q=np.rint(x/.01).astype(np.int16)
    phi=np.load(v.LSTM/'original/Phi_300.npy');mean=np.load(v.LSTM/'original/train_mean.npy');sensors=np.load(v.LSTM/'original/cpqr_sensor_indices.npy')
    folder=v.OUT/'downstream/lstm_seed0';oc=np.load(folder/'Original.npz')['coefficients'];orig=(phi@oc).T+mean
    selected=v.read(v.OUT/'report/selected_cases.json')['cases'];ems={(e['point'],e['repeat']):e for e in v.records()};details=[]
    for case in selected:
        pid,i=case['point'],case['repeat'];coef=np.load(folder/f'{pid}_r{i:03d}.npz')['coefficients'];pred=(phi@coef).T+mean
        e=orig-x;delta=pred-orig;cross=float(2*np.mean(e*delta));energy=float(np.mean(delta**2));change=float(np.mean((pred-x)**2)-np.mean(e**2))
        residual=abs(change-cross-energy);assert residual<1e-12
        y=v.load_marked(ems[pid,i],q);cell=case['cell'];ti=list(map(str,ref['dates'])).index(case['date'])
        details.append(dict(**case,twice_model_error_dot_output_change_C2=cross,output_change_energy_C2=energy,task_MSE_change_C2=change,MSE_identity_residual_C2=residual,local_watermark_input_change_C=float(y[ti,cell]-x[ti,cell]),local_cell_is_sensor=bool(cell in sensors)))
    # Earliest replicate with the fewest nonzero observed modifications; known-case illustration.
    rr=[v.read(p) for p in folder.glob('p016_r*.json')];rr=[r for r in rr if r['metrics']['observed_modified_values']>0]
    temporal=min(rr,key=lambda r:(r['metrics']['observed_modified_values'],r['repeat']))
    pid,i=temporal['point'],temporal['repeat'];y=v.load_marked(ems[pid,i],q);obs=y[:,sensors]-x[:,sensors]
    z=np.load(folder/f'{pid}_r{i:03d}.npz');dr=z['weekly_output_RMS_C'];counts=np.count_nonzero(obs,axis=1);rms=np.sqrt(np.mean(obs**2,axis=1))
    dates=ref['dates'].astype('datetime64[D]');out=v.OUT/'figures';out.mkdir(exist_ok=True)
    np.savez_compressed(out/'temporal_series.npz',dates=dates,sensor_input_RMS_C=rms,output_RMS_C=dr,observed_modified_counts=counts,repeat=i)
    first=int(np.flatnonzero(counts)[0]);assert np.all(dr[:first]==0)
    delayed=dr[(counts==0)&(dr>0)]
    record=dict(selection='posthoc first of minimum nonzero sensor-change repeats; not an independent trial',point=pid,repeat=i,observed_changed_values=int(counts.sum()),weeks_with_current_sensor_change=int(np.sum(counts>0)),weeks_without_current_sensor_change_but_output_changes=int(np.sum((counts==0)&(dr>0))),maximum_output_RMS_C=float(dr.max()),condition='lstm_seed0',first_observed_change=str(ref['dates'][first]),output_changes_before_first_observed_change=0,delayed_RMS_min_C=float(delayed.min()),delayed_RMS_median_C=float(np.median(delayed)),delayed_RMS_max_C=float(delayed.max()))
    v.dump(v.OUT/'report/error_identity_cases.json',dict(interpretation='MSE change = 2 mean(Original model error * watermark-induced output change) + mean(output change squared); only conditional numerical alignment, not improved true SST quality',cases=details,temporal_case=record))
    lines=['# 重建案例：为什么 RMSE 可升可降','',
      '令 Original 模型误差为 e，水印引起的输出变化为 d，则 ΔMSE = 2〈e,d〉 + 〈d,d〉。第二项非负，第一项随误差与扰动的方向变化。因而非零输出变化既可能增加也可能减少当前参考产品上的 RMSE；减少不能证明真实海温质量提高，也不能保证区域和局部表现。下表全部固定为 LSTM seed0、完整海洋格点上的不加权评分。以下是在已完成结果中按类型选出的说明例，不增加实验重复数。','',
      '| 配置/重复 | 类型 | 2〈e,d〉 (℃²) | 〈d,d〉 (℃²) | ΔMSE (℃²) | 最大局部输出变化 (℃) |','|---|---|---:|---:|---:|---:|']
    for r in details:lines.append(f"| {r['point']}/r{r['repeat']:03d} | {r['case_type']} | {r['twice_model_error_dot_output_change_C2']:.6g} | {r['output_change_energy_C2']:.6g} | {r['task_MSE_change_C2']:.6g} | {r['output_abs_change_C']:.6g} |")
    lines += ['',f"时间传播例选取 p016/r{i:03d}：共修改 {record['observed_changed_values']} 个传感器观测值、分布在 {record['weeks_with_current_sensor_change']} 周；另有 {record['weeks_without_current_sensor_change_but_output_changes']} 周当周观测未改变但输出发生变化。模型的历史网络项提供传播路径，r000 的 observed-only/hidden-only 实验另行检验观测入口因果关系。这里的非零包括很小的尾部数值，不等于每周都有实际用途影响。首次传感器改动发生于 {record['first_observed_change']}，此前输出差异全部为零；随后无当周输入改动周的输出 RMS 最小/中位/最大值为 {record['delayed_RMS_min_C']:.6g}/{record['delayed_RMS_median_C']:.6g}/{record['delayed_RMS_max_C']:.6g}℃。下图输出轴使用对数刻度以显示量级，零差异不绘制为正值。",'',
      '![观测与输出时间变化](../figures/temporal_propagation.png)','',
      '完整数值和局部位置见 [error_identity_cases.json](error_identity_cases.json)，按全部模型条件的结果见 [主报告](report.md)。']
    (v.OUT/'report/mechanism_cases.md').write_text('\n'.join(lines)+'\n')
    v.dump(v.OUT/'explanation_manifest.json',dict(source_sha256=v.sha(__file__),posthoc=True,outputs={str(p.relative_to(v.ROOT)):v.sha(p) for p in [v.OUT/'report/error_identity_cases.json',v.OUT/'report/mechanism_cases.md',out/'temporal_series.npz']}))

if __name__=='__main__':main()
