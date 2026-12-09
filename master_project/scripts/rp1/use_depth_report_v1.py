"""Publish additive task evidence; preserve all840 previous rows and fields."""
from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import use_depth_v1 as w
u=w.u;OUT=w.OUT;REPORT=w.REPORT

def bounds(xs):return [min(xs),max(xs)] if xs else None
def table(rows,cols):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(r.get(k,'')) for k in cols)+' |' for r in rows])

def main():
    cfg=w.lock();records=[u.read(p) for p in sorted((OUT/'embedding').rglob('record.json'))];assert len(records)==72
    valid=[r for r in records if r['phase']=='validation'];assert len(valid)==36
    cam=[r for r in valid if r['kind']=='camels'];hyd=[r for r in valid if r['kind']=='hydraulic'];cluster=u.read(OUT/'recluster_results.json');assert len(cluster)==78
    details=[];summary=[];catalog=[];field_changes=[]
    for r in records:
        c=w.context(r['kind'],r['station'],r['phase']);folder=w.output_path(r['kind'],r['station'],r['method'],r['phase'],r['repeat']);a=u.npload(folder/'candidate.npz')['values'];delta=a-c['represented']
        for j,name in enumerate(c['a']['field_names']):
            v=delta[...,j];field_changes.append(dict(kind=r['kind'],station=r['station'],method=r['method'],phase=r['phase'],repeat=r['repeat'],field=str(name),changed_cells=int(np.count_nonzero(v)),cells=v.size,rmse=float(np.sqrt(np.mean(v**2))),absolute_max=float(abs(v).max())))
    u.csvwrite(REPORT/'field_changes.csv',field_changes)
    for r in cam:
        for contrast in ('representation','watermark','total'):
            d=w.output_path(r['kind'],r['station'],r['method'],r['phase'],r['repeat']);e=u.read(d/f'events_{contrast}.json')
            details.append(dict(station=r['station'],method=r['method'],repeat=r['repeat'],contrast=contrast,**e['metrics'],
                detection_pass=r['detection_validation']['detection_checks_pass'],information_bits=r['information_bits'],side_bytes=r['side_bytes'],
                full_message=r['positive'].get('payload_match'),normalized_rmse=r['normalized_rmse'],modified_fraction=r['scalar_modified_fraction'],
                field_pass=r['field_pass'],tmin_le_tmax_pass=r['tmin_le_tmax_pass'],budget_pass=r['budget_pass'],record=u.rel(d/'record.json')))
            for view in ('before','after'):
                dates=u.npload(OUT/'inputs/camels'/r['station']/'validation.npz')['dates']
                for i,row in enumerate(e[view]):catalog.append(dict(station=r['station'],method=r['method'],repeat=r['repeat'],contrast=contrast,view=view,event=i,
                    start_date=str(dates[row['start']]),end_date=str(dates[row['end']]),peak_date=str(dates[row['peak_day']]),**row))
    for station in [v['station'] for v in cfg['camels']]:
        for method in w.CAM_METHODS:
            rr=[r for r in cam if r['station']==station and r['method']==method];ee=[r['events']['watermark'] for r in rr]
            summary.append(dict(station=station,method=method,repeats=3,days=rr[0]['support_samples'],detection_passes=sum(r['detection_validation']['detection_checks_pass'] for r in rr),
                information_bits=rr[0]['information_bits'],side_bytes=bounds([r['side_bytes'] for r in rr]),
                changed_days=bounds([e['membership_changed'] for e in ee]),boundary_changes=bounds([e['one_to_one_boundary_changed'] for e in ee]),
                new_events=bounds([e['new'] for e in ee]),lost_events=bounds([e['disappeared'] for e in ee]),splits=bounds([e['splits'] for e in ee]),merges=bounds([e['merges'] for e in ee]),
                flow_rmse=bounds([e['flow_rmse'] for e in ee]),matched_peak_mae=bounds([e['peak_matched_uncensored_mae'] for e in ee if e['peak_matched_uncensored_mae'] is not None]),
                field_passes=sum(r['field_pass'] and r['tmin_le_tmax_pass'] for r in rr),budget_passes=sum(r['budget_pass'] for r in rr)))
    u.csvwrite(REPORT/'camels_event_details.csv',details);u.csvwrite(REPORT/'camels_event_main_table.csv',summary);u.csvwrite(REPORT/'camels_event_catalogs.csv',catalog)
    hd=[];hs=[]
    for r in hyd:
        for scope in ('full','affected'):
            for contrast in ('representation','watermark','total'):
                d=r['anomaly'][scope][contrast];hd.append(dict(method=r['method'],repeat=r['repeat'],scope=scope,contrast=contrast,normal_in_support=r['normal_in_support'],anomaly_in_support=r['anomaly_in_support'],
                    detection_pass=r['detection_validation']['detection_checks_pass'],full_message=r['positive'].get('payload_match'),side_bytes=r['side_bytes'],information_bits=r['information_bits'],
                    field_pass=r['field_pass'],budget_pass=r['budget_pass'],**d))
    for method in w.HYD_METHODS:
        rr=[r for r in hyd if r['method']==method];d=[r['anomaly']['affected']['watermark'] for r in rr]
        hs.append(dict(method=method,support=64,normal=32,anomaly=32,detection_passes=sum(r['detection_validation']['detection_checks_pass'] for r in rr),
            full_messages=sum(r['positive'].get('payload_match',False) for r in rr),
            auroc=bounds([x['metrics_after']['auroc'] for x in d]),ap=bounds([x['metrics_after']['ap'] for x in d]),
            false_positives=bounds([x['metrics_after']['false_positives'] for x in d]),false_negatives=bounds([x['metrics_after']['false_negatives'] for x in d]),
            decision_changes=bounds([x['decision_changes'] for x in d]),score_delta_rmse=bounds([x['score_delta_rmse'] for x in d]),
            side_bytes=bounds([r['side_bytes'] for r in rr]),information_bits=rr[0]['information_bits'],field_passes=sum(r['field_pass'] for r in rr),budget_passes=sum(r['budget_pass'] for r in rr)))
    u.csvwrite(REPORT/'hydraulic_anomaly_details.csv',hd);u.csvwrite(REPORT/'hydraulic_anomaly_main_table.csv',hs)
    cd=[];cs=[]
    for r in cluster:
        for contrast,comparisons in r['comparisons'].items():
            for d in comparisons:cd.append(dict(method=r['method'],repeat=r['repeat'],contrast=contrast,support_samples=r['support_samples'],detection_pass=r['detection_pass'],information_bits=r['information_bits'],side_bytes=r['side_bytes'],**d))
    for method in dict.fromkeys(r['method'] for r in cluster):
        rr=[r for r in cluster if r['method']==method];dd=[r['comparisons']['watermark'][0] for r in rr]
        cs.append(dict(method=method,repeats=3,support_samples=rr[0]['support_samples'],full_samples=120,detection_passes=sum(r['detection_pass'] for r in rr),
            selected_changes=bounds([d['aligned_changes'] for d in dd]),selected_partition_ari=bounds([d['partition']['ari'] for d in dd]),
            unmodified_row_changes=bounds([d['unmodified_changes'] for d in dd]),candidate_external_ari=bounds([d['candidate_external']['ari'] for d in dd]),
            paired_start_changed_fits=sum(d['aligned_changes']>0 for r in rr for d in r['comparisons']['watermark'][1:]),
            paired_start_total=15,information_bits=rr[0]['information_bits'],side_bytes=bounds([r['side_bytes'] for r in rr])))
    u.csvwrite(REPORT/'recluster_details.csv',cd);u.csvwrite(REPORT/'recluster_main_table.csv',cs)
    for filename in ('use_impact_main_table.csv','applicability_main_table.csv'):
        old=u.rows(ROOT/'reports/rp1_relational_query_v1'/filename);new=[]
        for row in old:
            add={};did=row['dataset'];method=row['method']
            if did=='D19' and method in w.CAM_METHODS:add['continuous_event_evidence']=dict(status='evaluated',report=u.rel(REPORT/'camels_event_main_table.csv'),basins=3,validation_artifacts=9,new_input='daily2005-2014 view, same original data source',detection_passes=sum(r['detection_validation']['detection_checks_pass'] for r in cam if r['method']==method))
            if did=='D15' and method in w.HYD_METHODS:add['mixed_normal_anomaly_evidence']=dict(status='evaluated',report=u.rel(REPORT/'hydraulic_anomaly_main_table.csv'),validation_normal=32,validation_anomaly=32,new_support=True,threshold_reused=True,detection_passes=next(r['detection_passes'] for r in hs if r['method']==method))
            if did=='D21' and method in [r['method'] for r in cs]:add['recluster_evidence']=dict(status='evaluated',report=u.rel(REPORT/'recluster_main_table.csv'),mode='transductive120; five paired starts',new_embedding=False,selected_changes=next(r['selected_changes'] for r in cs if r['method']==method))
            new.append(dict(row,**add))
        assert len(old)==len(new)==840
        u.csvwrite(REPORT/filename,new)
        reread=u.rows(REPORT/filename)
        assert all(all(b[k]==v for k,v in a.items()) for a,b in zip(old,reread))
    changed=[r for r in cluster if r['comparisons']['watermark'][0]['aligned_changes']]
    dem=u.read(REPORT/'dem_precheck.json');clean=u.read(OUT/'recluster/clean.json');best=clean['metrics'][clean['best']]
    report=f'''# 科学用途深化与机器学习评价补充

## Material Passport
模式：run；对象：已授权CAMELS连续事件、Hydraulic混合状态输入、RNA-Seq重新聚类、DEM预检。结果为固定条件下的实验观察，无外部应用容差。执行与复核脚本位于scripts/rp1/use_depth*_v1.py。

本批完成三项正式评价及一项数据预检。主矩阵保持40方法、21数据集、840登记组合；新输入条件关联到原组合，不覆盖旧结果。DEM尚未计入正式数据集。

| 工作 | 范围 | 成品与计算 |
|---|---|---|
| CAMELS连续高流量事件 | 3流域×3代表方法 | 54份首次成品：27检测校准、27验证；每个流域验证2010—2014连续1826天 |
| Hydraulic正常记录覆盖 | ATBaM、DCT2010、Gort；每份64周期 | 18份首次成品：9校准、9验证；验证32正常＋32异常 |
| RNA-Seq重新聚类 | 26方法、78份已有成品 | 零新增嵌入；每个输入5组配对初始化，保留全部结果 |
| DEM预检 | 1个公开数值高程瓦片及固定中心256×256样本 | 无水印嵌入，无新增正式方法—数据集组合 |

## CAMELS：连续事件计算

从本地已登记18个流域逐日原始数据中，按原顺序选择2005—2014每天有效、日期连续的前三个流域：{', '.join(v['station'] for v in cfg['camels'])}。预检全部保留；没有按事件数量或水印结果挑选。当前输入是此前同源数据的连续视图，不是新的独立数据确认。

事件定义为流量严格超过各流域1980—1999有效训练日Q95的连续段；不合并间断，不设置最短长度。Q95是预先指定的benchmark场景，不是洪水标签、报警标准或领域统一定义。起止跨越评分边界的事件明确标记截断，并排除其完整持续时间比较。日流量单位mm/day，逐日累计单位mm。USGS原始质量标志保留，未额外宣称所有值为最高质量实测值。

全部六个数值字段参与水印适配，事件计算只读取流量字段。沿用原训练拟合的表示与1%训练标准差扰动上限；阈值不在水印数据上重估。原始→表示、表示→水印、原始→水印三类对照分别报告。

{table(summary,['station','method','detection_passes','changed_days','boundary_changes','new_events','lost_events','flow_rmse'])}

表中检测通过数分母为3，区间为三份成品范围；不是总体成功概率。不同方法消息量与辅助信息见[逐项主表](camels_event_main_table.csv)。[逐成品变化](camels_event_details.csv)和[带日期事件目录](camels_event_catalogs.csv)保留新建、消失、合并、拆分及一对一事件峰值、累计量和边界变化。边界不变不能代替峰值与累计量保持。

27份验证成品有18份满足冻结检测条件：AK8/9、QIM9/9、NSHGW1/9。QIM有5份改变1个事件成员日，其中3份导致一个原有事件消失，2份改变一对一事件边界；其他配置也可能改变峰值或累计量。AK的一份失败同时出现正确密钥的无水印误接受和错误凭据误接受，保留原阈值，不调高后重新解释为通过。NSHGW在02046000、05291000未改变流量字段，因此事件保持不能证明它在修改流量时仍保持结果；逐字段实际修改见[field_changes.csv](field_changes.csv)。

## Hydraulic：正常记录也执行水印嵌入

这三种方法此前只处理64个异常周期。本轮固定相同周期数，按记录顺序取32正常＋32异常作为验证输入；校准集只有31个有效正常周期，因此取31正常＋33异常。这里使用状态标签是为了分层评价，不输入水印算法，也不用于选择通过检测的配置。它不是数据集总体类别比例的估计。

冻结原有正常样本训练的近邻模型及任务阈值0.118687565186；不再训练或调整报警阈值。改变了水印输入后，水印检测阈值使用独立校准划分重新冻结。完整169条验证记录与实际处理64条分别评分。

{table(hs,['method','detection_passes','full_messages','false_positives','false_negatives','decision_changes','score_delta_rmse'])}

误报/漏报列为64条处理范围的数量区间；检测与消息恢复分母为3。[详细结果](hydraulic_anomaly_details.csv)包括AUROC/AP、误报率、召回、分数分布及表示误差。其余9种原先正常记录覆盖不足的方法仍保留限制，不由这三种方法代替。旧结果没有改写成已处理正常样本。

## RNA-Seq：直接重新聚类已有水印输入

在120条既有验证记录上分别重新聚类原始、表示后和水印数值。这是对同一输入表重新求分组，不是482条训练数据上的模型训练，也不提供未见数据的预测性能。512个特征及标准化参数沿用干净训练集；k=5沿用已知任务粒度，不宣称完全未知类别数。

5个初始化分别取相同样本ID作为初始中心；每个视图按自己的最小SSE选模型，参考类别仅用于评价。干净输入选择第{clean['best']}个初始化，ARI={best['ari']:.6f}、NMI={best['nmi']:.6f}、轮廓系数={best['silhouette']:.6f}。五个干净初始化ARI范围{bounds([v['ari'] for v in clean['metrics']])}，说明基线本身有局部解差异；不能与此前固定训练中心的ARI0.974903当作同一实验直接排名。

78份成品中，{len(changed)}份的最小SSE所选分组发生变化：{', '.join(r['method']+' r'+str(r['repeat']) for r in changed)}。其余{78-len(changed)}份保持所选分组，但应同时查看中心位置和逐初始化结果。[26方法主表](recluster_main_table.csv)及[全部配对结果](recluster_details.csv)保留检测成功/失败，不能将分组保持等同于水印有效。

两份变化案例都在配对第0个初始化中改变10条分组，随后最优初始化由0切换到4，使最终分组改变16条；其他4个配对初始化分组保持。这说明结果依赖初始化和优化路径，不能描述为所有聚类配置都受到同样损害。未经修改的记录也可能因中心变化重新分组：QIM案例7条、MomentCorr案例10条。两者外部ARI略升、NMI与轮廓系数下降，结果变化不能简单等同于全部指标变差。

## DEM仅预检

状态：{dem['status']}。取得Mapzen/Tilezen Terrain Tiles的N40W106数值HGT瓦片，3601×3601、1角秒；固定中心256×256区域没有缺失值，高程2330—3434m。已计算共同内部位置的坡度与坡向基线，边缘不评分，平坦点坡向记为未定义。该纬度东西网格间距约23.5m、南北约30.8m，不能简单视为正方形30m网格。

该产品合并多个高程来源，不冒称DEM-DCT原论文的中国5m网格，也不将它直接标为纯SRTM。提供方格式说明明确声明WGS84/EGM96高程参考；本批没有独立测量验证或逐像元来源确认。正式实验前需固定数值预算、空间划分和计算协议。[预检记录](dem_precheck.json)。[提供方格式说明](https://github.com/tilezen/joerd/blob/master/docs/formats.md)、[数据来源](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md)、[署名说明](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)。

## 比较条件与复核

新增输入首次嵌入共72份，其中36份用于验证。后续任务计算均复用保存成品。Hydraulic与CAMELS的每个新输入分别使用39组校准错误凭据、59组验证错误凭据；零误接受时单侧95%上界约4.95%，只是固定成品和凭据模型下的条件结果。含消息的方法也检查错误消息，Hydraulic额外检查不同内容；同一组三次凭据不算三个独立数据样本。无新增鲁棒性实验或零水印实验。

CAMELS第一份校准成品保存后，报告序列化遇到集合类型错误；修复仅调用现有清理函数，保存旧代码与修订哈希，并直接复用成品完成后续检测。没有更换密钥、参数或数据，也没有重新嵌入。

[冻结协议](../../configs/rp1/use_depth_v1/protocol.json) · [执行修订](../../configs/rp1/use_depth_v1/execution_amendments.json) · [完整用途表](use_impact_main_table.csv) · [适用条件表](applicability_main_table.csv) · [独立复核](../../results/rp1_use_depth_v1/verification.json)。
'''
    (REPORT/'report.md').write_text(report)
    u.write(OUT/'execution_receipt.json',dict(embedding_records=len(records),new_validation_artifacts=len(valid),camels_validation=len(cam),hydraulic_validation=len(hyd),reused_recluster_artifacts=len(cluster),dem_new_embedding=0,master_rows=840,formal_methods=40,formal_datasets=21,
        cluster_changed_selected=len(changed),sources_verified=len(cfg['sources']),initialization_fits='five clean fits; represented controls cached by exact content;390 marked fits; inference metrics reuse these fits'))
    print('REPORT',len(records),len(cluster),len(details),len(cd),flush=True)
if __name__=='__main__':main()
