#!/usr/bin/env python3
"""Retrospective v5 distributions and conditional tolerance curves, no inference run."""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import hashlib
import json
import platform
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'results/rp1_reconstruction_validation_v5'
OUT = ROOT/'results/rp1_reconstruction_sensitivity_v6'
CFG = ROOT/'configs/rp1/reconstruction_sensitivity_v6/protocol.json'
METRICS = ['task_RMSE_degradation_C','output_RMS_C','output_max_C',
           'max_regional_RMSE_degradation_C','primary_and_regions_degradation_C']


def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def read(path): return json.loads(Path(path).read_text())


def dump(path, obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


def write_csv(path, data):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader();w.writerows(data)


def interval(k,n):
    if not n>0 or not 0<=k<=n:raise ValueError('Invalid counts')
    return (0. if k==0 else float(beta.ppf(.025,k,n-k+1)),
            1. if k==n else float(beta.ppf(.975,k+1,n-k)))


def curve(values, gates, grid):
    values=np.asarray(values,float);gates=np.asarray(gates,bool)
    if values.ndim!=1 or values.shape!=gates.shape or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Aligned finite nonnegative changes and gates required')
    result=[]
    for tau in grid:
        if not np.isfinite(tau) or tau<0:raise ValueError('Nonnegative finite tolerance required')
        science=values<=tau;k=int(np.sum(science&gates));lo,hi=interval(k,len(values))
        result.append(dict(tolerance_C=float(tau),n_embeddings=len(values),scientific_met=int(science.sum()),
             joint_met=k,joint_fraction=k/len(values),joint_lower95=lo,joint_upper95=hi))
    return result


def load_records():
    rr=rows(SOURCE/'report/metrics.csv');reg=defaultdict(list)
    for r in rows(SOURCE/'report/regions.csv'):reg[r['point'],r['repeat'],r['condition']].append(r)
    capabilities={(r['point'],r['repeat']):r for r in rows(SOURCE/'report/capabilities.csv')}
    out=[]
    for r in rr:
        key=(r['point'],r['repeat'],r['condition']);region=reg.pop(key)
        assert len(region) and len(set(x['region'] for x in region))==len(region)
        c=capabilities[key[:2]]
        gate=c['input_constraints_met']=='True' and c['positive_full_host']=='True' and c['false_family']=='False'
        assert gate==(r['observed_joint_gate']=='True')
        delta=float(r['task_RMSE_change_C']);regional=max(float(a['task_RMSE_change_C']) for a in region)
        out.append(dict(point=r['point'],repeat=int(r['repeat']),condition=r['condition'],
             original_RMSE_C=float(r['original_RMSE_C']),task_RMSE_change_C=delta,
             task_RMSE_change_relative_pct=100*delta/float(r['original_RMSE_C']),
             task_RMSE_degradation_C=max(0.,delta),output_RMS_C=float(r['output_RMS_C']),
             output_max_C=float(r['output_max_C']),max_regional_RMSE_change_C=regional,
             max_regional_RMSE_degradation_C=max(0.,regional),primary_and_regions_degradation_C=max(0.,delta,regional),
             registered_regions=';'.join(a['region'] for a in region),observed_joint_gate=gate,
             information_bits=int(c['information_bits']),coded_bits=int(c['coded_bits']),
             positive_full_host=c['positive_full_host']=='True',false_family=c['false_family']=='True',
             detector_reads_Original=False,stored_side_and_aux_bytes=int(c['side_bytes'])+int(c['aux_bytes']),
             algorithm_side_and_aux_bytes=0 if r['point']=='p016' else int(c['side_bytes'])+int(c['aux_bytes'])))
    assert not reg and len(out)==1710
    return out


def distribution(values):
    x=np.asarray(values,float)
    if not len(x) or not np.isfinite(x).all():raise ValueError('Finite observed values required')
    qs=np.quantile(x,[0,.05,.25,.5,.75,.95,1],method='linear')
    return dict(n_embeddings=len(x),**dict(zip(['min','q05','q25','median','q75','q95','max'],map(float,qs))),
                mean=float(x.mean()),sd=float(x.std(ddof=1)),negative=int(np.sum(x<0)),zero=int(np.sum(x==0)),positive=int(np.sum(x>0)))


def analyze():
    cfg=read(CFG)
    for rel,h in cfg['source_sha256'].items():assert sha(ROOT/rel)==h,rel
    if OUT.exists():raise FileExistsError(OUT)
    OUT.mkdir();dump(OUT/'protocol.json',cfg)
    data=load_records();groups=defaultdict(list)
    for r in data:groups[r['point'],r['condition']].append(r)
    assert len(groups)==57 and all(len(rr)==30 for rr in groups.values())
    stats=[];ecdf=[];curves=[];jumps=[];boundaries=[];joint=[]
    fields=['task_RMSE_change_C','task_RMSE_change_relative_pct','output_RMS_C','output_max_C','max_regional_RMSE_change_C']
    for (point,condition),rr in sorted(groups.items()):
        base=dict(point=point,condition=condition)
        gates=np.array([r['observed_joint_gate'] for r in rr])
        for field in fields:
            values=np.array([r[field] for r in rr])
            stats.append(dict(**base,scope='primary_or_worst_registered_region',metric=field,**distribution(values)))
            for j,idx in enumerate(np.argsort(values,kind='stable')):
                ecdf.append(dict(**base,metric=field,rank=j+1,n_embeddings=30,repeat=rr[idx]['repeat'],value=float(values[idx]),
                     empirical_fraction_le=float(np.mean(values<=values[idx])),observed_joint_gate=rr[idx]['observed_joint_gate']))
        for field in METRICS:
            values=np.array([r[field] for r in rr])
            curves += [dict(**base,metric=field,**r) for r in curve(values,gates,cfg['tolerance_grid_C'])]
            for tau in np.unique(np.r_[0.,values]):
                mask=values<=tau
                jumps.append(dict(**base,metric=field,tolerance_C=float(tau),n_embeddings=30,
                     scientific_met=int(mask.sum()),joint_met=int(np.sum(mask&gates)),identity='observed breakpoints; no confidence interval or endorsed tolerance'))
            boundaries.append(dict(**base,metric=field,n_embeddings=30,gate_met=int(gates.sum()),
                 observed_tau_for_all_scientific=float(values.max()),observed_tau_for_all_joint=float(values.max()) if gates.all() else None,
                 scope='sample maximum required budget; no future guarantee or recommended tolerance'))
        for a in cfg['two_dimensional']['RMSE_degradation_C']:
            for b in cfg['two_dimensional']['local_output_difference_C']:
                mask=np.array([r['task_RMSE_degradation_C']<=a and r['output_max_C']<=b for r in rr])
                joint.append(dict(**base,RMSE_tolerance_C=a,local_output_tolerance_C=b,n_embeddings=30,
                     scientific_met=int(mask.sum()),joint_met=int(np.sum(mask&gates))))
    regional_groups=defaultdict(list)
    for r in rows(SOURCE/'report/regions.csv'):
        for field in ['task_RMSE_change_C','output_RMS_C','output_max_C']:
            regional_groups[r['point'],r['condition'],r['region'],field].append(float(r[field]))
    for (point,condition,region,field),values in sorted(regional_groups.items()):
        assert len(values)==30
        stats.append(dict(point=point,condition=condition,scope=region,metric=field,**distribution(values)))
    for name,rs in [('records',data),('distributions',stats),('empirical_distributions',ecdf),('tolerance_curves',curves),
                    ('empirical_breakpoints',jumps),('observed_boundaries',boundaries),('joint_tolerances',joint)]:write_csv(OUT/(name+'.csv'),rs)
    dump(OUT/'analysis_summary.json',dict(records=len(data),conditions=len(groups),distribution_rows=len(stats),
         curve_rows=len(curves),breakpoints=len(jumps),two_dimensional_rows=len(joint),
         actual_use_standard=None,neural_inference_run=False,new_embeddings=0,statistical_unit='30 existing v5 embeddings per condition'))
    verify(data,curves,boundaries)
    lines=['# RP1 重建变化分布与容差敏感性分析 v6','',
      '## Material Passport','',
      '- 输入：v5 既有 90 次嵌入、19 个固定模型条件、1710 条结果；没有增加独立样本、重新训练或神经推理。',
      '- 证据身份：回顾性描述与参数敏感性分析；容差是分析条件，没有业务或领域可接受性背书。',
      '- 任务：同期海温重建；不外推未来预测、所有海温年份或跨领域。','',
      '## 如何使用结果','',
      '先按检测功能、消息量、Original／辅助信息条件选择可比较配置，再固定模型条件和需要保持的结果。读取该条件的变化分布及容差曲线。不要把 AK 存在性与 HGW/GAHSW 的 64 位消息容量混成唯一排名。',
      '严格输出一致与任务 RMSE 未增加仍在 τ=0 显示；更大 τ 说明在该假设要求下本批有多少成品满足，并不表示该 τ 科学上可接受。所有失败保留，不只分析检测成功成品。',
      '经验跃迁点和“让本批全部满足的最小容差”由当前样本计算，仅描述当前样本。未来样本可能超出；不能从图上挑一个好看的点作为验证通过标准。固定网格的区间为逐点双侧 95% Clopper–Pearson 区间，不保证整个曲线或所有条件同时覆盖。',
      '', '## 同一 LSTM seed0 条件的例子','',
      '| 配置 | 信息位 | ΔRMSE 中位数 (℃) | ΔRMSE 范围 (℃) | 输出 RMS 中位数 (℃) | 最大局部输出差异 (℃) |',
      '|---|---:|---:|---:|---:|---:|']
    for pid in ['p016','p031','gahsw_b64']:
        rr=groups[pid,'lstm_seed0'];d=distribution([r['task_RMSE_change_C'] for r in rr])
        lines.append(f"| {pid} | {rr[0]['information_bits']} | {d['median']:.6g} | {d['min']:.6g} 至 {d['max']:.6g} | {np.median([r['output_RMS_C'] for r in rr]):.6g} | {max(r['output_max_C'] for r in rr):.6g} |")
    lines += ['', '下面使用同一个假设容差同时约束主评分和所有已登记非空区域的 RMSE 增量。每个格子均为“仅主评分满足／主评分及区域共同满足”，分母 30；本批输入／检测门槛全部满足。','',
      '| 配置 | τ=0℃ | τ=1e-6℃ | τ=1e-5℃ | τ=1e-4℃ |','|---|---:|---:|---:|---:|']
    for pid in ['p016','p031','gahsw_b64']:
        rr=groups[pid,'lstm_seed0'];cells=[]
        for tau in [0,1e-6,1e-5,1e-4]:
            a=sum(r['task_RMSE_degradation_C']<=tau for r in rr);b=sum(r['primary_and_regions_degradation_C']<=tau for r in rr)
            cells.append(f'{a}/30 ／ {b}/30')
        lines.append(f"| {pid} | "+' | '.join(cells)+' |')
    lines += ['', '这些容差仅作敏感性展示，不代表推荐误差额度。主评分改善可能与局部／区域退化同时出现；主评分与输出差异也不是同一量。',
      '', '## 完整交付与边界','',
      '- [变化分布](distributions.csv)：57 个配置×条件，以及各注册区域；分位数是样本描述。',
      '- [经验分布](empirical_distributions.csv)：逐重复取值，保留零值及正负方向。',
      '- [固定网格容差曲线](tolerance_curves.csv)、[经验跃迁点](empirical_breakpoints.csv)、[样本边界](observed_boundaries.csv)。',
      '- [主评分与局部差异二维要求](joint_tolerances.csv)：同时约束两种不同结果，避免只看全局 RMSE。',
      '- [逐成品条件及方法能力](records.csv)、[核验](verification.json)、[图](figures/README.md)。',
      '', 'LSTM 主评分为全场不加权；POD 为隐藏点纬度加权。POD 不同缺测掩膜同时改变观测和评分区域。区域表只覆盖该条件下实际非空的已注册区域，不等于检查了全部局部科学用途。',
      '重复编号在模型条件间共享，因此不能合并 19 条件作为独立实验数。置信解释以固定宿主、模型和密钥／消息抽样为条件，没有实际业务数据提供的容差，也不开展等效性或非劣效性认证。',
      '', '运行：`.venv/bin/python scripts/rp1/analyze_reconstruction_sensitivity_v6.py --stage analyze`（需新输出目录）；核验：同命令改为 `--stage verify`。',
      '协议见 [v6 研究协议](../../docs/RP1_Message_Boundary_and_Sensitivity_Protocol_v6.0.md)。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    dump(OUT/'environment.json',dict(python=platform.python_version(),numpy=np.__version__))
    print('Sensitivity analysis complete',len(curves),'curve rows,',len(stats),'distribution rows',flush=True)


def verify(data=None,curves=None,boundaries=None):
    cfg=read(CFG)
    for rel,h in cfg['source_sha256'].items():assert sha(ROOT/rel)==h,rel
    assert sha(CFG)==sha(OUT/'protocol.json')
    data=load_records() if data is None else data
    # Re-read output independently, so numeric/string serialization is checked too.
    saved=rows(OUT/'records.csv')
    for a,b in zip(data,saved):
        for k,val in a.items():
            if isinstance(val,(float,int)) and not isinstance(val,bool):assert float(b[k])==val
            else:assert b[k]==str(val)
    assert len(saved)==len(data)==1710
    groups=defaultdict(list)
    for r in data:groups[r['point'],r['condition']].append(r)
    old={(r['point'],r['condition']):r for r in rows(SOURCE/'report/condition_summary.csv')}
    allcurves=rows(OUT/'tolerance_curves.csv');last={};count=0
    for r in allcurves:
        rr=groups[r['point'],r['condition']];tau=float(r['tolerance_C']);field=r['metric']
        k=sum(x[field]<=tau and x['observed_joint_gate'] for x in rr)
        assert k==int(r['joint_met']);assert sum(x[field]<=tau for x in rr)==int(r['scientific_met'])
        lo,hi=interval(k,30);assert float(r['joint_lower95'])==lo and float(r['joint_upper95'])==hi
        key=r['point'],r['condition'],field
        if key in last:assert k>=last[key]
        last[key]=k
        if tau==0 and field in ('task_RMSE_degradation_C','output_RMS_C'):
            col='RECON_NO_INCREASE_joint_met' if field=='task_RMSE_degradation_C' else 'RECON_OUTPUT_joint_met'
            assert int(old[key[:2]][col])==k;count+=1
    for r in rows(OUT/'empirical_breakpoints.csv'):
        rr=groups[r['point'],r['condition']];tau=float(r['tolerance_C'])
        assert int(r['joint_met'])==sum(x[r['metric']]<=tau and x['observed_joint_gate'] for x in rr)
    for r in rows(OUT/'joint_tolerances.csv'):
        rr=groups[r['point'],r['condition']]
        assert int(r['joint_met'])==sum(x['task_RMSE_degradation_C']<=float(r['RMSE_tolerance_C']) and x['output_max_C']<=float(r['local_output_tolerance_C']) and x['observed_joint_gate'] for x in rr)
    dump(OUT/'verification.json',dict(status='PASS',source_hashes=len(cfg['source_sha256']),records=1710,
         fixed_grid_rows=len(allcurves),zero_tolerance_matches_v5=count,monotonic_curves=len(last),
         empirical_breakpoints_and_two_dimensional_counts_recomputed=True))
    print('Sensitivity verification PASS',count,'strict results matched v5',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['analyze','verify'],required=True);args=ap.parse_args()
    analyze() if args.stage=='analyze' else verify()
