"""One main table and standalone parameter/utility figures for the grid pilot."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_v1 as run
from watermark.benchmark.common import dump,sha256

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def report():
    cfg=run.locked();out=run.OUT;rows=run.records('validation');assert len(rows)==48
    main=[]
    for did in cfg['datasets']:
        for method in cfg['methods']:
            for level in cfg['levels']:
                rs=[r for r in rows if (r['dataset'],r['method'],r['level'])==(did,method,level)]
                assert len(rs)==3
                r=dict(dataset=did,method=method,level=level,budget=rs[0]['budget'],repeats=3,
                    detection_pass=sum(r['detection']['detection_checks_pass'] for r in rs),
                    information_bits=cfg['identities'][method]['information_bits'],coded_bits=cfg['identities'][method]['coded_bits'],
                    original_access=False,support_fraction=rs[0]['support_fraction'])
                for col,get in {
                    'rmse':lambda a:a['quality']['rmse'],'max_abs':lambda a:a['quality']['max_abs'],
                    'gradient_change_rms':lambda a:a['quality']['grid_gradient_change_rms'],
                    'conditional_fpr_upper':lambda a:a['detection']['conditional_rate_upper'],
                    'score':lambda a:a['positive']['score']}.items():
                    vals=[get(a) for a in rs];r.update({col+'_mean':float(np.mean(vals)),col+'_min':min(vals),col+'_max':max(vals)})
                if did=='D06':
                    extra={'delta_accuracy':lambda a:a['task_delta']['accuracy'],
                        'delta_macro_f1':lambda a:a['task_delta']['macro_f1'],
                        'delta_log_loss':lambda a:a['task_delta']['log_loss'],
                        'probability_change_rmse':lambda a:a['task']['probability_change_rmse'],
                        'spectral_angle_rad':lambda a:a['quality']['spectral_angle_mean_rad']}
                else:
                    extra={'delta_task_rmse':lambda a:a['task_delta']['rmse'],
                        'prediction_change_rmse':lambda a:a['task']['prediction_change_rmse'],
                        'divergence_change_rms':lambda a:a['quality']['divergence_change_rms_per_grid_index'],
                        'energy_change':lambda a:a['quality']['mean_kinetic_energy_change']}
                if method=='QIM':extra['message_ber']=lambda a:a['positive']['message_ber']
                for col,get in extra.items():
                    vals=[get(a) for a in rs];r.update({col+'_mean':float(np.mean(vals)),col+'_min':min(vals),col+'_max':max(vals)})
                main.append(r)
    write_csv(out/'main_table.csv',main);dump(out/'main_table.json',main)
    flat=[dict(dataset=r['dataset'],method=r['method'],level=r['level'],repeat=r['repeat'],budget=r['budget'],
        detection_pass=r['detection']['detection_checks_pass'],rmse=r['quality']['rmse'],
        task_change=r['task_delta']['log_loss' if r['dataset']=='D06' else 'rmse'],record=r['folder']+'/record.json') for r in rows]
    write_csv(out/'validation_instances.csv',flat)
    # Static publication/export artifacts: values and uncertainty ranges remain in CSV.
    sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dump(out/'figure_environment.json',dict(matplotlib=matplotlib.__version__,numpy=np.__version__,backend='Agg',
        isolated_dependency_directory='artifacts/scientific_grid_plot_deps',benchmark_environment_modified=False))
    colors={'QIM':'#2166ac','NearLossless-DWT':'#b35806'}
    for did in cfg['datasets']:
        fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
        for method in cfg['methods']:
            rs=[r for r in main if r['dataset']==did and r['method']==method];x=np.array([r['budget'] for r in rs])
            color=colors[method]
            axes[0].plot(x,[r['detection_pass']/3 for r in rs],'o-',label=method,color=color)
            axes[1].plot(x,[r['rmse_mean'] for r in rs],'o-',color=color)
            axes[1].fill_between(x,[r['rmse_min'] for r in rs],[r['rmse_max'] for r in rs],color=color,alpha=.15)
            metric='delta_log_loss' if did=='D06' else 'prediction_change_rmse'
            xx=np.array([r['rmse_mean'] for r in rs]);yy=np.array([r[metric+'_mean'] for r in rs])
            axes[2].plot(xx,yy,'o-',color=color)
            axes[2].fill_between(xx,[r[metric+'_min'] for r in rs],[r[metric+'_max'] for r in rs],color=color,alpha=.15)
            for i,r in enumerate(rs):axes[2].annotate(f"L{r['level']}",(xx[i],yy[i]),fontsize=8,
                color=color,xytext=(3,9 if method=='QIM' else -13),textcoords='offset points')
        axes[0].set(xlabel='Maximum per-value perturbation',ylabel='Detection checks passed / 3',ylim=(-.05,1.05));axes[0].legend(fontsize=8)
        axes[1].set(xlabel='Maximum per-value perturbation',ylabel='Whole-grid data RMSE')
        axes[2].set(xlabel='Whole-grid data RMSE',ylabel='Change in log loss' if did=='D06' else 'POD output change RMSE (hidden positions)')
        axes[2].margins(x=.12,y=.15)
        for ax in axes:
            ax.grid(alpha=.2)
            if did=='D07':
                from matplotlib.ticker import MaxNLocator
                ax.xaxis.set_major_locator(MaxNLocator(4))
                ax.ticklabel_format(axis='both',style='sci',scilimits=(-3,3),useOffset=False)
        fig.suptitle(('EuroSAT: integer digital numbers' if did=='D06' else 'PDEBench: source velocity units')+' | 3 key repeats; bands = min/max, not CI',fontsize=11)
        fig.savefig(out/f'{did}_tradeoff.png',dpi=180);fig.savefig(out/f'{did}_tradeoff.pdf');plt.close(fig)
    d06=run.read(out/'D06_data.json');d07=run.read(out/'D07_data.json')
    baseline6=run.read(out/'D06_validation_baseline.json');baseline7=run.read(out/'D07_validation_baseline.json')
    highest=[r for r in main if r['dataset']=='D06' and r['level']==8]
    pod=[r for r in main if r['dataset']=='D07']
    max_pod_error_change=max(max(abs(r['delta_task_rmse_min']),abs(r['delta_task_rmse_max'])) for r in pod)
    findings=['## 本轮发现','',
        f"原始EuroSAT验证基线accuracy={baseline6['accuracy']:.6f}、macro-F1={baseline6['macro_f1']:.6f}、log loss={baseline6['log_loss']:.6f}；PDE的POD重建RMSE={baseline7['rmse']:.6f}，均值预测对照为{baseline7['mean_predictor_rmse']:.6f}。",'',
        '1. **检测通过不保证固定任务保持。** EuroSAT的QIM四档均3/3通过；DWT最小档1/3，其余3/3。在最大8 DN档，'+
        '、'.join(f"{r['method']}的macro-F1平均下降{-r['delta_macro_f1_mean']*100:.2f}个百分点" for r in highest)+'。这只针对本子集、稀疏支持与冻结分类器。',
        '2. **多通道的同一绝对预算并非同一相对扰动。** [冻结分类器诊断](feature_sensitivity_diagnostic.json)发现训练特征尺度最小的是第10存储通道的标准差，尺度约0.587 DN。所有档位固定检查第0次重复：8 DN档QIM／DWT分别有15／17幅预测改变；在线性分类器中去除该通道的特征变化后，其余特征变化均未造成预测改变。这是事后模型特征干预，不是物理因果证明，也未修改实验参数。',
        f"3. **固定重建能对这类小幅扰动表现稳定。** PDE两方法全部档位均3/3通过；重建RMSE变化绝对值至多{max_pod_error_change:.3g}。同时，重建输出变化约从1.1e-7增至9e-7量级，因此不能把误差指标近乎不变写成重建结果逐点相同。图中第三栏专门展示输出变化，任务误差差值保留在主表。",'',
        '这些结果提供了一组任务敏感案例和一组影响较小案例；不据此判断所有遥感分类器敏感、所有物理重建稳定，亦不制定通用科学可用性阈值。','']
    lines=['# 新增科学网格数据：首轮比较与参数权衡','',
        '本轮在EuroSAT与PDEBench上分别完成QIM和二维DWT适配的四档参数实验。两者并列推进，没有替用户确定后续数据集优先顺序。',
        '',f"EuroSAT保留{len(d06['samples'])}幅真实13波段影像，划分数量为{d06['counts']}。PDEBench为4个源模拟文件、16条轨迹、每条8帧，共128个完整512×512双分量速度场。",
        '', '这是一张新增结构的首轮比较表：2个方法×2个数据集×4档参数，共16行、48份验证结果；另有16份开发和48份校准结果。此前20方法×6数据集主表保持原义，不能称为20方法已覆盖8数据集。',
        '', '[比较表CSV](main_table.csv) · [逐次验证](validation_instances.csv) · [实验协议](../../docs/RP1_Scientific_Grid_Protocol_v1.md)',
        '', '## 任务与比较条件', '',
        '- EuroSAT：按地理分组划分，并排除跨划分距离不足2km的样本；固定训练集标准化及117维特征的L2多分类模型，评估标记后的输入。报告accuracy、macro-F1、log loss、概率变化和光谱角，不把数字量自动当作物理反射率。',
        '- PDEBench：按源模拟文件隔离训练、开发、校准和验证。固定rank-8 POD，输入25%规则采样位置，统一在其余75%位置对原始参考评分。训练模型从原始训练文件拟合；评测目标始终不受水印修改。这是重建任务，不是时间推进预测。',
        '- 每幅图像／速度帧选择64个完整8×8单通道空间块；两方法使用相同位置。QIM重复同一64信息位／240编码位消息；DWT为无独立消息的存在性检测。检测结论针对整个阶段数据包，不能外推为每幅图像或每帧都可检测。',
        '- QIM复用已有HMAC映射、量化器和CRC编码；适配点是独立样本内复用局部映射并汇总分数。DWT复用IGARSS伴随论文支持的简化Haar分支，不能称为完整原期刊方法复现；该方法在新增网格协议中接入，不等于旧六数据集已完成该方法。',
        '- 四档最大扰动在任何标记实验前冻结。EuroSAT为1、2、4、8 DN；PDEBench为训练集速度RMS的0.001、0.002、0.004、0.008倍。全部保留，不按验证结果选择最优点。它们是实验参数，不是实际用途容差。',
        '- 每档3次校准及3次验证。校准用3×99组错误密钥和正确密钥原件；验证每份199组错误密钥。报告逐成品、给定错误密钥抽样模型的误接受上界，不宣称总体误报率或安全性保证。',
        '- 原生uint16／float32保存后回读；预算投影是已登记适配步骤。完整候选由不可变原数据与保存的原生空间块复原，任务与质量用复原网格评分；检测器仅接收保存的空间块，不接收原数据或任务标签。',
        '',*findings, '## 验证主表', '', '| 数据 | 方法 | 档位 | 检测通过 | 数据RMSE均值 | 任务变化均值 |','|---|---|---:|---:|---:|---:|']
    for r in main:
        delta=r['delta_log_loss_mean'] if r['dataset']=='D06' else r['delta_task_rmse_mean']
        lines.append(f"| {r['dataset']} | {r['method']} | {r['level']} | {r['detection_pass']}/3 | {r['rmse_mean']:.6g} | {delta:.6g} |")
    lines += ['', 'D06任务变化为log loss差值，D07为共同隐藏位置的重建RMSE差值，均为水印减原件；负值只表示这次固定任务的该误差指标降低，不能推断水印普遍有益。完整分类指标、概率变化、重建输出变化及结构诊断见CSV与逐次记录。',
        '', '![EuroSAT参数权衡](D06_tradeoff.png)','', '![PDEBench参数权衡](D07_tradeoff.png)',
        '', '## 结论边界', '',
        '三次重复改变密钥／消息，未增加独立数据集。PDE每个阶段仅一个源模拟文件、4条轨迹；EuroSAT使用限定子集及固定特征分类器。曲线阴影为三次最小—最大值，不是置信区间。没有执行压缩、裁剪、重采样等处理后的鲁棒性测试，也未获得实际用途容差。',
        '', 'PDE网格导数为内部中心差分、步长1的离散诊断，不跨边界、不采用周期延拓。源生成代码与文件中domain_size信息不足以支持这里自动换算物理散度；因此不把诊断称为求解器残差或物理方程严格保持。',
        '', '## 来源与复算', '',
        '- [EuroSAT作者仓库](https://github.com/phelber/EuroSAT)；[官方数据记录](https://zenodo.org/records/7711810)。',
        '- [PDEBench作者仓库](https://github.com/pdebench/PDEBench)；[数据记录](https://doi.org/10.18419/darus-2986)；[生成器网格与边界实现](https://github.com/pdebench/PDEBench/blob/main/pdebench/data_gen/src/sim_ns_incomp_2d.py)。',
        '- 原始分段、逐文件哈希、空间分组和源模拟配置保存在D06_data.json与D07_*_data.json；只下载限定样本，未声称验证完整远程归档哈希。',
        '- [D06逐项复算](D06_verification.json)；[D07逐项复算](D07_verification.json)；[冻结输入与实现](execution_lock.json)；[交付核验](delivery_validation.json)。',
        '', 'Material Passport：采用academic-research-suite实验工作流；数据为官方真实子集，水印代码及报告由AI辅助开发；没有新增用户阅读或实际用途认可声明。','']
    (out/'report.md').write_text('\n'.join(lines))
    print('Report and four exported figures generated',flush=True)

if __name__=='__main__':report()
