"""Collect current preparation evidence without re-embedding or fitting models."""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_batch_v1 as b

def csv_file(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    cfg=b.read(b.CONFIG);b.verify_lock(cfg)
    rows=[]; checks=[]; dev=[]
    names={'D11':'Online Shoppers','D12':'Statlog Shuttle','D13':'Concrete','D14':'HAR',
           'D15':'Hydraulic','D16':'Appliances','D17':'Superconductivity'}
    tasks={'D11':'购买意向分类','D12':'状态多分类','D13':'抗压强度回归','D14':'活动分类',
           'D15':'冷却状态分类','D16':'下一步用电预测','D17':'已知超导体临界温度回归'}
    for did in b.IDS:
        a,m=b.load(did);x=a['values'];metric=m['task_metrics'];constant=m['constant_metrics']
        if 'validation' in metric:metric=metric['validation']
        if 'validation' in constant:constant=constant['validation']
        row=dict(id=did,dataset=names[did],structure=m.get('structure','numeric_table'),shape=' × '.join(map(str,x.shape)),
                 task=tasks[did],accuracy=metric.get('accuracy',''),macro_f1=metric.get('macro_f1',''),
                 rmse=metric.get('rmse',metric.get('rmse_Wh','')),r2=metric.get('r2',''),
                 constant_macro_f1=constant.get('macro_f1',''),constant_rmse=constant.get('rmse',constant.get('rmse_Wh','')),
                 status='real_data_and_clean_task_ready; development_interface_checked; formal_watermark_validation_not_run',
                 source=m.get('source_page',m.get('metadata_url',m.get('source_url'))))
        rows.append(row)
        for method in ('TabularMark','QIM'):
            folder=b.OUT/'execution/development'/did/method/'b1/r0'
            r=b.read(folder/'record.json')
            assert r['configuration_sha256']==b.sha(b.CONFIG)
            assert b.sha(folder/'candidate_delta.npz')==r['candidate_sha256']
            assert b.sha(folder/'task_prediction.npz')==r['task_prediction_sha256']
            with np.load(folder/'candidate_delta.npz',allow_pickle=False) as f:
                candidate=x.copy();candidate.ravel()[f['indices']]=f['values']
                assert np.array_equal(f['shape'],x.shape)
                assert len(np.unique(f['indices']))==len(f['indices'])
            assert np.array_equal(candidate[a['split']!=1],x[a['split']!=1])
            actual=b.task(did,candidate,'development')
            with np.load(folder/'task_prediction.npz',allow_pickle=False) as f:
                assert np.array_equal(actual['prediction'],f['prediction'])
            assert r['quality']['max_normalized_error']<=.01+1e-12
            assert r['declared_field_constraints_pass']
            dev.append(dict(id=did,method=method,stage=r['status'],changed_values=r['quality']['changed_values'],
                       max_training_std_error=r['quality']['max_normalized_error'],
                       positive_raw_score=r['positive']['score'],
                       field_constraints_pass=r['declared_field_constraints_pass'],
                       domain_constraints_pass=r.get('domain_constraints_pass','not_defined'),
                       domain_violations=r['task_constraints'].get('std_above_range','not_defined'),
                       detection_validity='not_calibrated_not_claimed',record=str((folder/'record.json').relative_to(ROOT))))
            checks.append(dict(id=did,method=method,phase_only=True,task_prediction_replayed=True,budget=True,
                               candidate_hash=True,prediction_hash=True,field_constraints=True))
    csv_file(b.OUT/'baseline_table.csv',rows);b.write(b.OUT/'baseline_table.json',rows)
    csv_file(b.OUT/'development_interfaces.csv',dev)
    b.write(b.OUT/'verification.json',dict(datasets=7,clean_task_checks='contract_checks.json',
        development_interfaces=14,checks=checks,formal_calibration_runs=0,formal_validation_runs=0,
        interpretation='Domain violations are recorded failures, not failed pipeline checks.',
        prior_audit='pre_dependency_audit retains identical research conditions before transitive code lock completion; not independent evidence'))
    legacy=[('D01','UCI Default','numeric_table'),('D03','Bike Sharing features','numeric_table'),
            ('D04','OISST','spatiotemporal_numeric_array'),('D07','PDEBench incompressible-flow subset','spatiotemporal_numeric_array'),
            ('D08','Wine Quality','numeric_table'),('D09','Household Power','numeric_time_series'),('D10','Beijing Air','numeric_time_series')]
    coverage=[dict(id=i,dataset=n,structure=s,state='historical_real_comparisons; retain only in-scope methods',source='existing local results') for i,n,s in legacy]
    coverage += [dict(id=r['id'],dataset=r['dataset'],structure=r['structure'],state='new clean baseline and development interfaces; formal comparison pending',source=r['source']) for r in rows]
    coverage += [dict(id='D06',dataset='EuroSAT',structure='multispectral_image',state='historical_only_excluded_from_core_expansion',source='existing local results')]
    coverage += [dict(id=i,dataset=n,structure=s,state='future_candidate_not_downloaded_or_approved_as_final_selection',source=u) for i,n,s,u in [
        ('C01','ERA5 / WeatherBench','spatiotemporal_numeric_array','https://arxiv.org/abs/2002.00469'),
        ('C02','CAMELS hydrology','numeric_time_series','https://ncar.github.io/hydrology/datasets/CAMELS_attributes'),
        ('C03','PTB-XL ECG','multichannel_numeric_signal','https://www.nature.com/articles/s41597-020-0495-6'),
        ('C04','Sleep-EDF EEG','multichannel_numeric_signal','https://physionet.org/content/sleep-edfx/1.0.0/')]]
    csv_file(b.OUT/'dataset_coverage.csv',coverage)
    lines=['# 数值型水印范围审查与首批七数据集准备', '',
        '**已完成33项方法范围审查，取得7个新数据集并完成真实任务基线；7×2项开发接口检查已回读验证。正式水印校准与验证尚未执行。**','',
        '[方法审查](../rp1_numerical_scope_v1/report.md) · [基线CSV](baseline_table.csv) · [范围与数据覆盖](dataset_coverage.csv) · [开发接口CSV](development_interfaces.csv) · [统一配置](../../configs/rp1/numerical_expansion_v1/batch.json) · [后续实施方案](../../docs/RP1_Numerical_Expansion_Plan_v1.md)','',
        '## 方法范围','',
        '33项登记中保留30项数值数据方法文献及1项通用QIM机制参照，排除MIC与NearLossless两项遥感影像方案。保留项包含25项数据修改方法文献、4项生成数据方法、1项TIN零水印；这些操作协议分别比较。GADEW原理原型、Biomedical伴随稿身份和SCPW证据限制继续登记，31项不能写成31个已完成baseline。EuroSAT停止核心扩展，历史成果未删除。','',
        '## 新增真实任务基线','',
        '| 数据集 | 数值输入规模 | 任务 | 验证结果 | 常数对照 |','|---|---|---|---|---|']
    for r in rows:
        score=f"macro-F1 {r['macro_f1']:.4f}" if r['macro_f1']!='' else f"RMSE {r['rmse']:.4f}"
        const=f"macro-F1 {r['constant_macro_f1']:.4f}" if r['constant_macro_f1']!='' else f"RMSE {r['constant_rmse']:.4f}"
        lines.append(f"| {r['id']} {r['dataset']} | {r['shape']} | {r['task']} | {score} | {const} |")
    lines += ['',
        'Concrete的误差单位为MPa；Appliances为Wh，额外持久性对照RMSE为66.9045 Wh；Superconductivity为K。不同任务分数不跨数据集排名。表内规模是原始记录/窗口，不是独立实验次数；Hydraulic的2205周期中432个边界周期不评分。','',
        'Shuttle采用官方测试集，当前Ridge对少数类较弱（macro-F1约0.326），仅作为初始任务基线；不能据此断言一般分类用途保持。Hydraulic温度识别冷却状态较容易，100%基线不能代替其他设备/物理任务。Superconductivity仅预测已记录超导体的临界温度，不能判断新材料是否超导。','',
        '## 数据与任务隔离','',
        '- 数值字段可修改；标签、ID、类别字段、时间、受试者、配方和划分均保护。CSV小数位不当作真实测量精度。',
        '- Concrete按配方、Superconductivity按组成/配方/重复特征分组；HAR按受试者；Hydraulic按配置及边界周期；Appliances按时间并检查输入窗口和目标不跨划分。',
        '- 所有模型仅用训练数据拟合。保存模型、预测、原始文件及划分哈希，候选数值替换后重新计算任务输入。',
        '- HAR为官方预过滤分窗惯性信号；其页面CC BY 4.0与包内旧非商业条款差异已记录。当前保留本地学术使用，不声明无歧义再分发许可。','',
        '## 开发接口检查及边界','',
        'TabularMark和QIM分别检查7个新数据集，共14项，只使用开发划分和固定0.01训练标准差预算。TabularMark当前256个位置、存在性检测且需Original；QIM是64信息位/240编码位的通用机制参照。实际修改比例和辅助信息不同，不能按相同最大误差直接排优劣。','',
        '全部14项已保存候选差分、原始文件哈希和任务预测；候选回读、划分保护、整数/字段范围、预算及任务预测复算通过。QIM在D17产生197处std>range描述量关系违规，已标记domain_constraints_pass=false；保留任务结果和失败状态，不调参掩盖。没有检测阈值校准，因此原始检测分数不表示检测有效。','',
        '方法审查中的231条登记和118个结构条件候选是待适配清单。本批仅2个代表接口完成开发检查，不声称118个兼容组合或全方法比较已完成。','',
        '## 规模与下一步','',
        '排除EuroSAT后，历史7个数值数据集加新增7个，共14个已取得数据源；其中7个新增数据集尚未完成正式水印比较。正式版仍以16—20个独立数据源规划，ERA5、CAMELS、PTB-XL和Sleep-EDF仅为补足气象/水文/生理信号覆盖的后续候选，没有下载或实验结果。',
        '接下来直接按共同输入/表示条件批量接入其余数值方法并开展校准和验证。整数精度、序列采样率和方法身份未满足的组合保留待适配状态；不为了填表静默量化。补充实验只围绕主结论所需证据缺口，不对每个失败自动追加。','',
        '## 复核入口','',
        '[统一回读检查](verification.json) · [七任务基线回放](contract_checks.json) · [表格三项报告](tabular/report.md) · [时间序列三项报告](timeseries/report.md) · [材料独立审查](materials/independent_review.json)','',
        '## Material Passport','',
        '- 数据：7个公开UCI来源，官方页面与原始文件分别存档，未上传外部服务。',
        '- 方法：原文范围审查与本地适配身份分开；本轮开发检查使用已标明的2个代表机制。',
        '- 执行：三个并行子任务与统一集成；基线、候选、代码、配置和预测可追溯。',
        '- 结论：准备完成及开发接口证据；不构成正式检测/科学可用性/跨领域普遍适用结论。','']
    (b.OUT/'report.md').write_text('\n'.join(lines))
    paths=set()
    for prefix in ['results/rp1_numerical_expansion_v1','results/rp1_numerical_scope_v1','configs/rp1/numerical_expansion_v1',
                   'configs/rp1/numerical_scope_v1','data/derived/numerical_expansion_v1','data/raw/numerical_expansion_v1']:
        for p in (ROOT/prefix).rglob('*'):
            if p.is_file() and 'pre_dependency_audit' not in p.parts and p.name not in ['manifest.json','final_audit.json'] and p.suffix not in ['.log','.pyc']:
                paths.add(p)
    paths.update(ROOT/p for p in cfg['code'])
    paths.update([Path(__file__),ROOT/'docs/RP1_Numerical_Expansion_Plan_v1.md',ROOT/'docs/RP1_Benchmark_Master_Plan.md'])
    for pattern in ('scripts/rp1/prepare_numerical_*_v1.py','tests/test_numerical*_v1.py'):
        paths.update(ROOT.glob(pattern))
    manifest={str(p.relative_to(ROOT)):dict(sha256=b.sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    b.write(b.OUT/'manifest.json',manifest)
    b.write(b.OUT/'final_audit.json',dict(files=len(manifest),manifest_sha256=b.sha(b.OUT/'manifest.json'),
        file_hashes_rechecked=all(b.sha(ROOT/p)==v['sha256'] for p,v in manifest.items()),
        datasets_prepared=7,development_interfaces_replayed=14,formal_watermark_validation_completed=False))
    print(json.dumps(dict(datasets=7,development_interfaces=14,manifest_files=len(manifest))))

if __name__=='__main__':main()
