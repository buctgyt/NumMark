"""Reclassify saved evidence with the no-attack BER gate; never run experiments."""
from pathlib import Path
import csv,html,hashlib,importlib.util,json
from k1_utility_gate_v1 import utility_gate
from build_k1_extensions_report_v5 import METHODS,NAMES
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_utility_gate_20261115'
PRIOR=ROOT/'reports/rp1_k1_extensions_20261115_v5'
TITLE='DryBean_HTRU2_用途评价准入后结果'
read=lambda p:json.loads(Path(p).read_text())

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[PRIOR,ROOT/'reports/rp1_k1_extensions_20261115',ROOT/'reports/rp1_k1_qim_grouped_20261114_v2',ROOT/'reports/rp1_k1_watermark_utility_20261114']
    records={str((base/r['condition']/'result.json').relative_to(ROOT)):r for base in sources for r in read(base/'run_summary.json')['conditions'] if r.get('method') in METHODS}
    eligible={p for p,r in records.items() if utility_gate(r)['eligible']}
    with (PRIOR/'288项分类评分.csv').open(encoding='utf-8-sig') as f:historical=list(csv.DictReader(f))
    scores=[]
    for row in historical:
        r=records[row['来源']];v=next(v for v in r['watermark_results'] if v['family']==row['模型'])
        assert row['宏F1下降（百分点）']==f"{v['macro_f1_drop_pp']:.5f}"
        if row['来源'] in eligible:
            row.update(评价状态='无攻击BER=0，字段与预算通过',结果来源='已完成实验复用');scores.append(row)
    protection=[];excluded=[]
    for path,r in records.items():
        rec=r['recovery'];inp=r['input_checks'];passed=path in eligible
        prefix={'数据集':NAMES[r['dataset']],'算法':METHODS[r['method']],'用途':r['stage'],'alpha':f"{r['alpha']:g}"}
        protection.append({**prefix,'误码/信息位':f"{rec['errors']}/{rec['information_bits']}",'BER':f"{rec['ber']:.6f}",'字段与预算':'通过' if inp['status']=='valid' else '未通过',
          '实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.8f}",'后续用途评价':'纳入' if passed else '不纳入','来源':path})
        if not passed:
            cause='有效数字资格限制导致载体不足' if r['method'].startswith('Zhang') else '原生最终投票出现平票或错判'
            excluded.append({**prefix,'误码/信息位':f"{rec['errors']}/64",'BER':f"{rec['ber']:.6f}",'原因':cause,'后续处理':'不计算宏F1等用途指标；已有结果仅归档','来源':path})
    overview=[];by_use=[]
    for method,label in METHODS.items():
        allrows=[r for r in records.values() if r['method']==method];passed=[r for r in allrows if utility_gate(r)['eligible']]
        vals=[v['macro_f1_drop_pp'] for r in passed for v in r['watermark_results'] if v['status']=='completed']
        overview.append({'算法':label,'保护检查条件数':str(len(allrows)),'用途纳入条件数':str(len(passed)),'不纳入条件数':str(len(allrows)-len(passed)),'正式分类评分数':str(len(vals)),'最大宏F1下降（百分点）':f'{max(vals):.4f}' if vals else '不纳入'})
        for dataset in NAMES:
            for stage in ['S1','S2']:
                group=[r for r in passed if (r['dataset'],r['stage'])==(dataset,stage)]
                values=[v['macro_f1_drop_pp'] for r in group for v in r['watermark_results'] if v['status']=='completed']
                by_use.append({'算法':label,'数据集':NAMES[dataset],'用途':stage,'纳入强度alpha':'、'.join(f"{r['alpha']:g}" for r in group) or '无','纳入条件数':str(len(group)),'正式评分数':str(len(values)),
                  '宏F1下降范围（百分点）':f'{min(values):.4f} ～ {max(values):.4f}' if values else '不纳入用途评价'})
    assert len(records)==96 and len(eligible)==89 and len(scores)==267 and len(excluded)==7
    tables=[('八种实现总览',overview),('分数据集与用途',by_use),('96个条件保护检查',protection),('267项正式分类评分',scores),('7个不纳入用途的条件',excluded)]
    for title,rows in tables:
        assert all(all(str(v).strip() for v in row.values()) for row in rows)
        with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    def table(rows):
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</tbody></table></div>'
    body=f'<header><h1>Dry Bean、HTRU2：先检查水印，再评价用途</h1><p class="lead">无攻击BER=0，且字段与预算检查通过，才进入宏F1等用途评价。当前96个条件中，89个纳入用途比较，共267项分类评分；7个误码条件不纳入。</p><p>本次只调整评价规则和汇总范围，没有重跑实验。7个条件此前已产生的21项分类评分保留归档，本页及正式表格不展示、不汇总这些评分。</p><nav><a href="{TITLE}.xlsx">下载Excel</a><a href="267项正式分类评分.csv">正式分类评分</a><a href="7个不纳入用途的条件.csv">不纳入条件清单</a></nav></header>'
    body+='<section><h2>评价顺序</h2><p>嵌入 → 保存并重新读取数据 → 提取原生信息位 → 计算无攻击BER并检查字段与预算 → 通过后才训练或预测，并计算用途指标。</p><p>未通过时，到保护检查结束；转换对照的模型训练、预测和用途评分也不启动。每个条件只执行一次，真实擦除直接计误码。</p></section>'
    body+='<section><h2>当前纳入范围</h2>'+table(overview)+'<p>按数据集、算法配置、强度和作用阶段逐条件判定。一个条件有误码，不撤销同一算法其他已通过条件。下表列出实际纳入强度；跨算法比较须对齐相同条件，不能用不同强度范围的最小值或最大值作排名。</p></section>'
    body+='<section><h2>这7个条件到保护检查为止</h2>'+table(excluded)+'<p>Zhang2011在HTRU2的alpha=0.01、0.05下出现载体不足，共4个条件；DCT2010在Dry Bean的S1三档强度下出现误码，共3个条件。保留这些结果，不根据当前评价成绩反复调参。</p></section>'
    body+='<section><h2>下一步实验顺序</h2><p>继续补充机制不同的水印算法，优先检查直方图类和优化类候选的原生消息提取接口，再完成固定配置接入。先在Dry Bean、HTRU2上检查无攻击BER，合格条件才开展两种用途评价。已有条件直接复用。</p><p>分类用途的算法覆盖补齐后，再进入已确定的其他核心任务；本轮不扩展数据集、不启动攻击实验。</p></section>'
    for title,rows in tables[1:]:body+='<details><summary>'+html.escape(title)+'</summary>'+table(rows)+'</details>'
    body+='<section><h2>两种用途与证据</h2><p>S1只修改评价输入，原始模型和预处理器固定。S2用水印训练特征和原始标签训练一次，在干净评价数据上评分。宏F1下降以百分点计，正数表示下降，负数表示提高。</p><p><a href="../../configs/rp1/k1_extensions_v6.json">执行规则</a> · <a href="../rp1_k1_extensions_20261115_v5/independent_verification.json">原批次独立核验</a> · <a href="report_summary.json">本次筛选记录</a></p></section>'
    old=(PRIOR/'DryBean_HTRU2_八种水印用途实验结果.html').read_text();css=old.split('<style>',1)[1].split('</style>',1)[0]
    (OUT/(TITLE+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style><main>'+body+'</main></html>')
    files=list(records)+[str((PRIOR/'288项分类评分.csv').relative_to(ROOT)),'scripts/rp1/k1_utility_gate_v1.py']
    summary=dict(status='passed',conditions_checked=96,formal_utility_conditions=89,formal_utility_scores=267,excluded_conditions=7,archived_score_records=21,experiments_run=0,
                 source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},eligible_sources=sorted(eligible),excluded_sources=sorted(set(records)-eligible))
    (OUT/'report_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print({k:v for k,v in summary.items() if k not in ('source_sha256','eligible_sources','excluded_sources')})

if __name__=='__main__':build()
