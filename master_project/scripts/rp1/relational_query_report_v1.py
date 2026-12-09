"""Materialize query summaries and append evidence without rewriting old results."""
from scripts.rp1 import relational_query_v1 as b
from scripts.rp1.zero_scope_report_v1 import mdtable
import numpy as np
u=b.u

def report():
    cfg=b.lock();source=u.rows(b.INDEX);a=u.npload(u.directory('D01')/'prepared.npz');val=np.flatnonzero((a['split']==3)&a['eligible'])
    summaries=[];details=[];fields=[];constraints=[]
    for method in sorted(set(j['method'] for j in cfg['jobs'])):
        jobs=[j for j in cfg['jobs'] if j['method']==method];records=[];paths=[]
        for job in jobs:
            path=b.OUT/'records'/method/f'r{job["repeat"]}.json';r=u.read(path);records.append(r);paths.append(u.rel(path))
            support,pos,raw,rep,marked=b.inputs(job,a,val)
            for j,name in enumerate(a['field_names']):
                d=marked[pos,j]-rep[pos,j];fields.append(dict(method=method,repeat=job['repeat'],field=str(name),support_rows=len(support),changed_cells=int(np.count_nonzero(d)),max_abs_delta=float(abs(d).max()),mean_abs_delta=float(abs(d).mean())))
            for scope,s in r['scopes'].items():
                for label,o in s['outputs'].items():constraints.append(dict(method=method,repeat=r['repeat'],scope=scope,view=label,**o['constraints'],protected_fields_unchanged=True,outside_support_unchanged=r['outside_support_unchanged']))
                for kind,c in s['contrasts'].items():
                    for query,q in c['selections'].items():
                        base=dict(method=method,repeat=r['repeat'],scope=scope,contrast=kind,query=query,query_kind='selection',group_key='',**{k:v for k,v in q.items() if k!='aggregate'})
                        for metric,value in zip(cfg['workload']['metrics'],q['aggregate']):details.append(dict(**base,metric=metric,**value))
                    for query,q in c['groups'].items():
                        for group_key,ag in q['aggregates'].items():
                            base=dict(method=method,repeat=r['repeat'],scope=scope,contrast=kind,query=query,query_kind='group',group_key=group_key,changed_memberships=q['changed_memberships'])
                            for metric,value in zip(cfg['workload']['metrics'],ag):details.append(dict(**base,metric=metric,**value))
        def exact(r,scope):
            c=r['scopes'][scope]['contrasts']['watermark'];return all(c[k]==0 for k in ['selection_changes','group_changes','aggregate_changed'])
        s=dict(method=method,dataset='D01',support_rows=records[0]['support_rows'],full_rows=6005,repeats=3,
            detection_passes=sum(r['detection_pass'] is True for r in records),
            full_message_assessable_repeats=sum(r['full_message_recovered'] is not None for r in records),
            full_message_recovered=sum(r['full_message_recovered'] is True for r in records) if any(r['full_message_recovered'] is not None for r in records) else None,
            information_bits=sorted(set(str(r['information_bits']) for r in records)),side_bytes=[r['side_bytes'] for r in records],original_required=[r['original_required'] for r in records],
            full_selection_preserved=sum(r['scopes']['full']['contrasts']['watermark']['selection_changes']==0 for r in records),
            full_group_membership_preserved=sum(r['scopes']['full']['contrasts']['watermark']['group_changes']==0 for r in records),
            full_aggregate_preserved=sum(r['scopes']['full']['contrasts']['watermark']['aggregate_changed']==0 for r in records),
            full_exact_query_preserved=sum(exact(r,'full') for r in records),support_exact_query_preserved=sum(exact(r,'support') for r in records),
            detection_and_full_exact=sum(r['detection_pass'] is True and exact(r,'full') for r in records),
            full_selection_changes=[r['scopes']['full']['contrasts']['watermark']['selection_changes'] for r in records],
            full_group_changes=[r['scopes']['full']['contrasts']['watermark']['group_changes'] for r in records],
            constraints_passes=sum(not any(v for k,v in r['scopes']['full']['outputs']['watermarked']['constraints'].items() if k!='rows') for r in records),
            records=paths,judgment_scope='Exact output scenario for frozen D01 SQL workload; other queries and actual application tolerances not established.')
        summaries.append(s)
    u.csvwrite(b.REPORT/'query_method_summary.csv',summaries);u.csvwrite(b.REPORT/'query_metric_details.csv',details)
    u.csvwrite(b.REPORT/'constraint_results.csv',constraints);u.csvwrite(b.REPORT/'field_changes.csv',fields)
    by={r['method']:r for r in summaries};coverage=[];merged=[]
    for old in source:
        extra=dict(query_status='not_evaluated_other_dataset')
        if old['dataset']=='D01':
            if old['method'] in by:
                s=by[old['method']];extra=dict(query_status='evaluated',query_evidence=u.rel(b.REPORT/'query_method_summary.csv'),query_records=s['records'],query_support_rows=s['support_rows'],query_full_rows=6005,
                    query_constraints_passes=s['constraints_passes'],query_full_exact_preserved=s['full_exact_query_preserved'],query_support_exact_preserved=s['support_exact_query_preserved'],query_detection_and_exact=s['detection_and_full_exact'],query_conditions=s['judgment_scope'])
            elif old['group']=='zero_watermark':
                extra=dict(query_status='unchanged_input_reuse_clean',query_evidence=u.rel(b.OUT/'clean_queries.json'),query_conditions='No data modification; query identity by input identity, not six additional SQL experiments. Verification ability remains separately assessed.')
            else:extra=dict(query_status='incompatible_no_watermark_artifact',query_conditions='D01 saved protocol does not support this method; not a query failure.')
            coverage.append(dict(dataset='D01',method=old['method'],group=old['group'],**extra))
        merged.append(dict(old,**extra))
    u.csvwrite(b.REPORT/'dataset_method_coverage.csv',coverage);u.csvwrite(b.REPORT/'use_impact_main_table.csv',merged)
    app_old=u.rows(b.ROOT/'reports/rp1_zero_cluster_v1/applicability_main_table.csv');extra_by={(r['dataset'],r['method']):{k:v for k,v in r.items() if k.startswith('query_')} for r in merged}
    u.csvwrite(b.REPORT/'applicability_main_table.csv',[dict(r,**extra_by[(r['dataset'],r['method'])]) for r in app_old])
    shown=[dict(方法=r['method'],处理记录=r['support_rows'],检测通过=f"{r['detection_passes']}/3",筛选集合保持=f"{r['full_selection_preserved']}/3",分组归属保持=f"{r['full_group_membership_preserved']}/3",聚合值保持=f"{r['full_aggregate_preserved']}/3",检测且查询全保持=f"{r['detection_and_full_exact']}/3") for r in summaries]
    txt='''# 关系型查询与约束评价＋七项原论文数据来源核查

本轮复用D01信用卡数据27种兼容直接方法的81份验证成品，完成单表SQL查询评价。覆盖表保留另外7项不兼容方法；6项零水印共享未修改数据的原始查询结果，核验能力仍单列。规模保持34项直接方法＋6项零水印、21数据集、840个登记组合；没有新增嵌入、模型训练、攻击或数据集。

## 评价对象与协议

SQL在SQLite内存表实际执行。四个条件为`50000 <= LIMIT_BAL < 240000`、`BILL_AMT1 >= 23182`、`PAY_AMT1 = 0`、`BILL_AMT1 < 0`；前两个阈值来自干净训练集分位数，后两个是自然零边界，均在查询水印结果前冻结。四类条件分别输出记录ID集合和COUNT、账单/付款SUM、AVG。另做EDUCATION固定分组及LIMIT_BAL三段分组的同类统计，合计6个查询模板。

字段意义参考[UCI官方说明](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)。金额整数单位及字段修改规则沿用本项目冻结数据协议，不将其冒称为全部真实业务规则。检查有限值、整数单位、LIMIT_BAL>=1、付款金额>=0、主键唯一与记录范围。负账单金额允许，不增加“账单<=额度”“付款<=账单”或六个月收支相等这样的假定。ID、年龄、类别、目标、划分与分组ID在成品重建时直接复用原表；这是受保护字段保持检查，不宣称算法可以独立保护主键。

比较原始→表示、表示→水印、原始→水印三个方向；完整6005条与实际处理范围分别报告。16方法处理6005条，11方法处理512条，不能跨范围作公平排名。486个“成品×范围×对照”条目不是486次嵌入。每个条目包含全部6个查询模板；同一记录可以触发多个条件变化，selection_changes是各查询对称差之和，不是去重受影响记录数。

## 结果与解释

81份水印成品均通过本轮字段约束；原始和表示对照也均通过。原始→表示的查询结果全部保持。

表示→水印：52/81份至少一个筛选ID集合变化，25/81份至少一个数值区间分组归属变化，67/81份至少一个聚合值变化。固定EDUCATION分组不变是保护字段复用的结果。查询变化来自数值改动，不能由字段合法性检查替代。

QIM第0份成品每个金额单元最大改动10单位，但`PAY_AMT1=0`从1025条变为544条（移出486、移入5）；额度范围查询从3621条变为3349条（移出327、移入55）。原始额度恰等于50000和240000的记录分别有691和120条，显示离散数值集中在筛选边界时，小改动可以改变很多条件判断。此例水印检测通过，仍不能将查询保持直接推断为成功。

四项方法的三份成品都保持全部已登记查询输出：ATBaM、Medical-CP、SDHSW、Sion；其中只有Medical-CP三次同时通过原冻结检测。未检测成功的查询保持不能作为水印成功案例。Farfoura、Gort等可保持记录集合却改变聚合值。这些只对应已测字段和查询；例如修改未被查询引用的字段，不会在这组SQL中体现，不等于所有数据未变化。逐字段修改表同时提供。

以下保持次数均针对完整6005条；处理范围的同类结果单列在CSV。3次是复用原有成品的重复观察，不是总体成功率估计。消息量、辅助信息、完整消息恢复和原始数据访问条件保留在方法CSV与完整用途表中。

'''+mdtable(shown,list(shown[0]))+'''

## 条件判定与范围

“精确查询输出保持”是显式的软件回归比较条件。需要这一条件的配置若出现记录/聚合变化，则不满足本条件；未指定实际业务容差时，不赋予普遍可用/不可用标签。聚合绝对变化和相对变化都保留，原值为0或SQL结果为NULL时相对误差为空，不用任意epsilon制造百分比。空集合Jaccard约定1，空分母precision/recall为空。

当前只证明单表范围、条件聚合、分组聚合的表现，不含JOIN、外键、事务、恢复原表后的查询或执行性能评价。并未把单表人工拆分来充当多表关系数据。查询字段范围是本批精简实验设计，不能代表所有字段和所有SQL。失败与不兼容保持区分；不调整检测阈值或查询阈值追求成功。

## 原论文数据来源

见[七项核查说明](remaining7_source_audit.md)和[更新后的40项数据对应表](original_dataset_crosswalk.csv)。对来源相同、结构相似、示例表和仍缺证据分别登记。没有为了追求覆盖数量自动下载或新增论文中的全部数据。

SCPW本地全文补充后，已核实其使用SOCR-HW，默认1500条并创建虚拟主键；当前21数据源未包含该表。SOCR官方描述同名25000条源记录为模拟数据。最新状态为6项实验输入规格明确＋BC2009假设示例，已无SCPW实验正文缺失项。该来源补录没有修改或重跑任何查询、水印或任务实验。

## 文件与复算

- [27方法摘要](query_method_summary.csv)、[40方法D01覆盖](dataset_method_coverage.csv)、[逐指标变化](query_metric_details.csv)、[字段修改](field_changes.csv)、[约束结果](constraint_results.csv)。
- [840行完整用途表](use_impact_main_table.csv)、[适用条件表](applicability_main_table.csv)。所有历史原字段保留，仅追加query_证据。
- 配置`configs/rp1/relational_query_v1/protocol.json`；查询记录`results/rp1_relational_query_v1/records/`；独立复算`results/rp1_relational_query_v1/verification.json`。
- `.venv/bin/python scripts/rp1/relational_query_v1.py run`；`.venv/bin/python -m scripts.rp1.relational_query_verify_v1`；`.venv/bin/python -m scripts.rp1.relational_query_report_v1`。已冻结协议不重复prepare。

执行前曾发现NumPy浮点repr不能直接用作SQL字面量，已改为Python float；失败发生在首条干净查询、尚未生成任何水印查询结果。旧配置另存`protocol_pre_execution_sql_repr_error.json`，阈值、查询和输入未改变。
'''
    (b.REPORT/'report.md').write_text(txt)
    # Check original master and concise master fields, without rerunning SQL.
    for name,old in [('use_impact_main_table.csv',source),('applicability_main_table.csv',app_old)]:
        new=u.rows(b.REPORT/name);assert len(old)==len(new)==840
        assert all(all(n[k]==v for k,v in o.items()) for o,n in zip(old,new))
    assert len(coverage)==40 and len(summaries)==27
    check=u.read(b.OUT/'verification.json');check.update(old_master_rows_preserved=840,old_applicability_rows_preserved=840,method_coverage_rows=40,metric_detail_rows=len(details),constraint_rows=len(constraints))
    u.write(b.OUT/'verification.json',check)
    print('REPORTED',len(summaries),len(details),len(constraints))

if __name__=='__main__':report()
