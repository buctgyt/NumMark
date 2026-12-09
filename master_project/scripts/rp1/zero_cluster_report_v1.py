"""Add two scoped evidence modules to the existing840-row master."""
from pathlib import Path
import sys,json
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import evaluation_revision_v1 as u
from scripts.rp1 import zero_cluster_v1 as e
from scripts.rp1.zero_scope_report_v1 import mdtable

def span(values):return [min(values),max(values)]

def main():
    cfg=u.read(e.CFG);cs=u.read(e.OUT/'clustering_records.json');zs=u.read(e.OUT/'zero_records.json');br=u.read(e.OUT/'cluster_model/record.json')
    original=u.rows(e.INDEX);rows=[dict(r) for r in original];ri={(r['dataset'],r['method']):r for r in rows}
    zero_registry={r['method']:r for r in u.rows(ROOT/'reports/rp1_zero_scope_v1/zero_watermark_coverage.csv')}
    cluster=[];zero=[];coverage=[];audit=[]
    for method in sorted({r['method'] for r in cs}):
        rs=[r for r in cs if r['method']==method]
        d=dict(dataset='D21',method=method,repeats=3,support_samples=rs[0]['support_samples'],full_samples=120,
            detection_pass=sum(r['detection_pass'] for r in rs),full_message_recovered=sum(r['full_message_recovered'] is True for r in rs),
            message_observed=sum(r['full_message_recovered'] is not None for r in rs),information_bits=rs[0]['information_bits'],side_bytes=[r['side_bytes'] for r in rs],
            field_pass=sum(r['field_pass'] in (True,'pass') for r in rs),budget_pass=sum(r['budget_pass'] in (True,'pass') for r in rs),
            model='training-only standardized K-means5, frozen centers',new_embeddings=0,
            records=[u.rel(e.OUT/'clustering'/method/f"r{r['repeat']}"/'record.json') for r in rs])
        for scope in ('full','affected'):
            con=[r['contrasts'][scope]['watermark'] for r in rs]
            for key in ('ari','nmi','silhouette','mean_squared_center_distance','median_assignment_margin'):
                d[scope+'_'+key+'_delta_range']=span([q['delta'][key] for q in con])
                d[scope+'_'+key+'_watermarked_range']=span([q['candidate'][key] for q in con])
            d[scope+'_partition_ari_range']=span([q['partition_agreement']['ari'] for q in con])
            d[scope+'_assignment_changes']=[q['changed_assignments'] for q in con]
            d[scope+'_distance_delta_max_range']=span([q['squared_distance_delta_abs_max'] for q in con])
        d['joint_detection_and_assignment_preservation']=sum(r['detection_pass'] and r['contrasts']['full']['watermark']['changed_assignments']==0 for r in rs)
        cluster.append(d)
        ri[('D21',method)].update(cluster_status='evaluated_saved_artifacts',cluster_model=d['model'],cluster_evidence=d,cluster_report='reports/rp1_zero_cluster_v1/report.md',cluster_scope='selected512 genes; full120 and saved32/64 support; fixed clean centers, not re-clustering')
    for method in sorted({r['method'] for r in zs}):
        rs=[r for r in zs if r['method']==method];outcomes=[o for r in rs for o in r['negatives']]
        zero.append(dict(dataset='D14',method=method,registrations_reused=3,numeric_rows=rs[0]['numeric_rows'],fields=rs[0]['fields'],self_acceptances=sum(r['same']['accepted'] for r in rs),
            matched_negative_acceptances=sum(r['negative_acceptances'] for r in rs),verification_calls=len(outcomes),unique_negative_tables=len({o['candidate_hash'] for o in outcomes}),
            changed_fraction_range=span([o['changed_fraction'] for o in outcomes]),score_range=span([o['score'] for o in outcomes]),
            thresholds=[r['threshold'] for r in rs],certificate_bytes=[r['certificate_bytes'] for r in rs],
            rejection_reasons=sorted({str(o.get('reason','native_feature_mismatch')) for o in outcomes}),
            known_boundary=zero_registry[method]['boundary'],auxiliary=zero_registry[method]['auxiliary'],
            evidence=[u.rel(e.OUT/'zero'/method/f"r{r['repeat']}"/'record.json') for r in rs],
            interpretation='bounded matched-content negatives; no new robustness or general FPR claim; support and certificate access differ'))
        ri[('D14',method)].update(zero_matched_content_status='evaluated_existing_certificates',zero_matched_content_evidence=zero[-1],zero_matched_content_report='reports/rp1_zero_cluster_v1/report.md')
    for r in rows:
        if r['dataset']=='D21':
            if r['group']=='zero_watermark':
                r.update(cluster_status='unchanged_input_baseline_reused',cluster_scope='No modified input and no extra inference; numerical registration failure remains separate',cluster_report='reports/rp1_zero_cluster_v1/report.md',cluster_evidence=dict(baseline=br['baselines'][-1],task_change=0,derived_from_unchanged_input=True,source_zero_status=r['status']))
            elif not r.get('cluster_status'):r.update(cluster_status='incompatible_no_saved_candidate',cluster_scope=r.get('reason',''))
            coverage.append(dict(dataset='D21',method=r['method'],source_status=r['status'],cluster_status=r['cluster_status'],support_samples=r['support_samples'],detection_pass=r['detection_pass'],scope=r['cluster_scope']))
        if r['group']=='zero_watermark':
            records=[u.read(ROOT/p) for p in u.parse(r['records'],[])]
            seen=set()
            for q in records:
                seen.update(v.get('case','') for v in q.get('outcomes',[]))
                for key in ('same_data','same','different_values_same_ids','other','one_cell_change','tampered_certificate','tampered_certificate_rejected'):
                    if key in q:seen.add(key)
                if q.get('null_trials') or q.get('wrong_key'):seen.add('wrong_credentials')
                if q.get('nulls'):seen.add('historical_grouped_credentials')
            audit.append(dict(dataset=r['dataset'],method=r['method'],status=r['status'],existing_validation_records=len(records),existing_evidence_keys=sorted(seen),
                source_records=u.parse(r['records'],[]),matched_length_status='new_D14_only' if r['dataset']=='D14' else 'not_run_here',
                rationale='reuse all old credential checks; one representative dataset for new matched-length diagnostics; preserve encoding degeneracy'))
    u.csvwrite(e.REPORT/'cluster_method_results.csv',cluster);u.csvwrite(e.REPORT/'cluster_coverage.csv',coverage)
    u.csvwrite(e.REPORT/'zero_content_discrimination.csv',zero);u.csvwrite(e.REPORT/'zero_evidence_coverage.csv',audit)
    u.csvwrite(e.REPORT/'use_impact_main_table.csv',rows)
    compact=u.rows(ROOT/'reports/rp1_zero_scope_v1/applicability_main_table.csv')
    for r in compact:
        full=ri[(r['dataset'],r['method'])]
        r.update({k:v for k,v in full.items() if k.startswith(('cluster_','zero_matched_content_'))})
    u.csvwrite(e.REPORT/'applicability_main_table.csv',compact)
    failures=[r['method'] for r in cluster if r['detection_pass']<3]
    receipt=dict(datasets_total=21,methods_total=40,master_rows=840,old_rows_fields_preserved=840,cluster_dataset='D21',cluster_methods=26,cluster_artifacts=78,
        cluster_incompatible_methods=8,zero_input_unchanged_methods=6,zero_evidence_pairs=len(audit),zero_registered_pairs=sum(bool(r['existing_validation_records']) for r in audit),
        zero_dataset='D14',zero_methods=6,zero_certificates_reused=18,zero_self_replays=18,zero_matched_negative_verifications=54,
        distinct_numerical_negatives=len({q['candidate_hash'] for r in zs for q in r['negatives']}),
        negative_acceptances=sum(r['negative_acceptances'] for r in zs),cluster_detection_pass=sum(r['detection_pass'] for r in cs),
        cluster_methods_detection_all3=sum(r['detection_pass']==3 for r in cluster),cluster_assignment_changes=sum(r['contrasts']['full']['watermark']['changed_assignments'] for r in cs),
        cluster_nonzero_distance_change=sum(r['contrasts']['full']['watermark']['squared_distance_delta_abs_max']>0 for r in cs),
        new_fixed_models=1,kmeans_initializations=20,new_embeddings=0,new_zero_registrations=0,robustness_runs=0,protocol_sha256=u.sha(e.CFG))
    u.write(e.OUT/'execution_receipt.json',receipt)
    text='''# 零水印核验补缺＋RNA-Seq聚类任务评价

本轮完成两个评价模块：6种零水印的长度匹配内容负例，及RNA-Seq上26种兼容直接方法的固定聚类模型评价。全部复用证书和水印成品。当前仍40项方法、21数据集、840个登记组合；没有增加嵌入、零水印注册或鲁棒性实验。

## 一、零水印：补的是内容区分，范围为HAR一个数据集

[6方法结果表](zero_content_discrimination.csv) · [126个方法—数据集的已有证据覆盖](zero_evidence_coverage.csv)

复用18份证书。固定原阈值、密钥、候选消息、字段、ID和形状。负例只使用另一批原始记录的同字段数值，并逐单元匹配`.17g`字符长度；没有可用不同数值的单元保留原值并计数。候选生成不读取检测结果。3个固定负例复用于3份证书，共54次负例核验，实际只有9张不同的数值表，不能当作54份独立样本。

'''
    text+=mdtable(zero,['method','numeric_rows','self_acceptances','matched_negative_acceptances','verification_calls','changed_fraction_range','score_range','thresholds'])
    text+='''
6种方法均通过原内容核验，并拒绝本批长度匹配负例。Zhao2024的拒绝原因变为解码包矛盾，已经实际进入特征解码，补上了此前仅因长度不符而拒绝的缺口。但该结果不消除已知字符奇偶碰撞，也不改变旧21数据集63次验证中51次检测通过的统计。

需保留的条件：Camara/Khan/Zhao只使用64个展平数值行，Cui512行，BC/DCT8192行；并非相同支持范围。64行负例仅约32.0%单元找到长度匹配的不同值，512行约67.8%，8192行约99.99%。这是按字段和字符长度构造的负例，不是保持时间结构的独立HAR完整序列。辅助信息、阈值和编码差异继续单列，不能用这张表作统一强弱排名。

Camara的矩阵特征碰撞、Khan的统计量碰撞、BC的编码退化、DCT的符号特征限制、Cui的稀疏分组和Zhao的字符最低位碰撞均保留原证据。其余20数据集复用历史核验结果；7个BC编码退化条目保留。没有运行零水印攻击强度曲线。

## 二、聚类：先验证干净基线，再评价78份现有成品

[原始聚类基线](cluster_clean_baseline.csv) · [26方法结果](cluster_method_results.csv) · [D21全部40项方法状态](cluster_coverage.csv)

RNA-Seq现有512维数值特征只按训练集方差选取。使用482条干净训练记录拟合标准化参数及K-means中心；k=5来自已登记任务粒度，已知类别数量是明确的先验。20个固定初始化只按训练SSE选择，类别标签不进入拟合或初始化选择。119条开发记录只检查基线质量，120条验证记录用于最后评价；样本ID互不重叠。既有划分使用了类别分层，不能称为完全不知道类别结构的发现实验。

'''
    text+=mdtable(br['baselines'],['phase','samples','clusters','ari','nmi','silhouette','mean_squared_center_distance'])
    text+='''
开发集ARI=1，超过199次标签置换参考的95%分位数0.03058。验证集ARI=0.974903、NMI=0.975603、轮廓系数0.373865。训练初始化有不同局部解，按训练SSE选择的模型固定后用于全部方法；没有把20个初始化与78份成品交叉扩成更多实验。

本任务是“干净训练数据建立无监督中心 → 固定中心对水印输入分组”。它评价聚类模型的输入影响，**不等于重新对水印数据聚类，也不等于在水印训练集上重新训练**。

每份成品区分原始数值、对应的表示转换对照和水印数值；水印增量比较使用后两者。完整120条验证样本和实际32/64条处理范围分别评分。外部ARI/NMI使用参考类别；前后分组一致性也使用ARI/NMI，但比较的是两个分组结果。固定中心编号不变时另外报告分组改变数。

主要结果：

- 26种方法、78份成品均保持分组，完整与受影响范围的分组一致性ARI/NMI均为1；参考类别ARI/NMI也保持。
- 77/78份成品仍改变到聚类中心的距离，说明“分组不变”并不代表数值几何关系完全保持。
- 完整范围轮廓系数水印增量为−0.00002729至+0.00033675。Ontology-guided出现最大正向变化；这是本固定配置的几何指标变化，不能据此宣称水印普遍改善任务。
- 78份成品中35份通过原检测协议，仅10/26种方法三次均通过检测。因此，任务分组保持不能替代水印检测有效性。
- 8种直接方法原本不兼容D21，仍不兼容；6种零水印输入未修改，复用原始聚类基线，不重复推理，也不将BC的注册退化改写为成功核验。

三次检测未全部通过的方法：'''+ '、'.join(failures)+'。\n'
    text+='''
## 三、适用条件与复算

[840行统一适用条件表](applicability_main_table.csv) · [840行完整用途表](use_impact_main_table.csv)

全部历史字段保持，聚类结果追加`cluster_*`字段，仅D14零水印追加`zero_matched_content_*`字段。原分类主指标与旧检测统计不被覆盖。本批结论限定于RNA-Seq512维数据、固定K-means中心、已保存的32/64条处理范围；不推广到全部聚类算法、全量基因特征或重新聚类场景。

执行：`scripts/rp1/zero_cluster_v1.py`依次支持prepare、baseline、cluster、zero；已有输出复用。协议已冻结，不重复prepare。报告入口`zero_cluster_report_v1.py`，独立复核入口`zero_cluster_verify_v1.py`。

[冻结协议](../../configs/rp1/zero_cluster_v1/protocol.json) · [执行统计](../../results/rp1_zero_cluster_v1/execution_receipt.json) · [复核记录](../../results/rp1_zero_cluster_v1/verification.json)。执行前修正过浮点单元测试的精确比较，并补充输入哈希；原协议和修正记录均保留，未改变算法、参数或任何结果后阈值。

算法与指标参考：[SciPy K-means](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.vq.kmeans2.html)、[ARI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)、[NMI](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.normalized_mutual_info_score.html)。实际环境及固定参数记录于协议；ARI/NMI不依赖簇编号，NMI采用算术平均熵归一化。
'''
    (e.REPORT/'report.md').write_text(text,encoding='utf8')
    print(json.dumps(receipt,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
