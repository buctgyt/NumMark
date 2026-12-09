"""Read saved results only; produce the metric/experiment/figure map and timing inventory."""
from pathlib import Path
import csv
import html
import json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_metric_figure_audit_20261117_v1'
OUT.mkdir(exist_ok=True)

def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def csvfile(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

prefixes = ['k1_watermark_utility', 'k1_qim_grouped', 'k1_extensions_', 'k1_remaining',
            'k1_scpw', 'k1_phimark', 'k2_watermark_s1_20261115_v2', 'k2_training_',
            'tourism_training_', 'tourism_watermark_', 'task_supplement_', 'training_supplement_',
            'forecast_five_', 'forecast_four_', 'k3_reconstruction_', 'k3_twelve_', 'k4_mhw_',
            'mhw_nine_', 'farfoura_utility_', 'farfoura_classification_completion', 'phimark_task_expansion']
fields = ['embed_seconds', 'embedding_seconds', 'register_seconds', 'extract_seconds',
          'extraction_seconds', 'parameter_search_seconds', 'search_seconds']
inventory, batches = [], []
for folder in sorted((ROOT / 'reports').glob('rp1_*')):
    if not folder.is_dir() or not any(folder.name.startswith('rp1_' + p) for p in prefixes):
        continue
    records = {}
    # One saved protection record per directory, never count its result copy again.
    for name in ['watermark_condition.json', 'protection_record.json', 'protection.json', 'result.json']:
        for p in sorted(folder.rglob(name)):
            if any(x in p.relative_to(folder).parts for x in ['before', 'after', 'frozen']):
                continue
            if p.parent in records:
                continue
            d = json.loads(p.read_text())
            if not isinstance(d, dict) or 'recovery' not in d:
                continue
            if not any(k in d for k in ['method', 'condition', 'label']):
                continue
            records[p.parent] = (p, d)
    rows = []
    for p, d in records.values():
        r = {'批次': folder.name, '来源': str(p.relative_to(ROOT)),
             '算法或条件': d.get('method', d.get('condition', d.get('label', ''))),
             '数据集': d.get('dataset', ''), '用途': d.get('stage', ''), '强度': d.get('alpha', ''),
             'BER': d['recovery'].get('ber', '')}
        r.update({k: d.get(k, '') for k in fields})
        r['嵌入或注册计时存在'] = any(k in d for k in fields[:3])
        r['提取计时存在'] = any(k in d for k in fields[3:5])
        r['说明'] = '计时记录盘点；不代表当前正式准入或公平速度排名'
        rows.append(r)
    inventory.extend(rows)
    batches.append({'批次': folder.name, '识别到的保护记录': len(rows),
                    '有嵌入或注册计时': sum(r['嵌入或注册计时存在'] for r in rows),
                    '有提取计时': sum(r['提取计时存在'] for r in rows)})
csvfile('耗时记录明细.csv', inventory)
csvfile('耗时记录覆盖.csv', batches)

mapping = [
 ('P02', '无攻击BER', '各任务嵌入或注册后保存重读、原生提取', '已有；用途图只纳入通过条件', '各用途结果页的准入说明', '不作为全零雷达轴；保留通过与排除明细'),
 ('P05', '攻击后BER', 'HTRU2固定配置删除实验；其他已完成攻击另有归档', '已有删除补测结果', '第4—5页', '保留强度—BER曲线；综合页明确选用哪一强度，不平均混合攻击'),
 ('P11', '有效消息容量', 'HTRU2消息长度测试', '已有；按用户要求不在本次PPT展示', '不展示', '保留论文与报告对应，不擅自恢复容量页'),
 ('P12', '最小可恢复数据保留比例', '按登记规则进行连续截取', '当前表明确连续截取未开展', '暂无', '不能用随机删除比例直接替代；不计入已完成综合对照'),
 ('S01', '逐字段MSE', '原始载体与水印载体逐字段比较', '保护记录中已有逐字段结果，覆盖需逐来源确认', '当前没有独立结果图', '放附表或字段对照；不同单位的MSE不直接合成总分'),
 ('U01', '输入NRMSE', '按固定原始参考尺度比较原始与水印输入', '已有保护检查和联合结果', '第14页；其他页主要显示预算而非实测失真', '作为综合对照的实测失真指标；α是预算，不能代替实测NRMSE'),
 ('U04', '实际修改比例', '原始与水印输入逐位置核对', '已有计数与联合结果', '暂无独立图', '作为综合对照解释修改覆盖；核对总单元计数与字段等权口径'),
 ('U02', '归一化均值变化', '使用相同字段和原始参考尺度比较均值', '当前绘图清单未提供该指标；需核查已有统计或只读补算', '暂无', '归入数据性质分项；未形成完整来源前不画成已完成结果'),
 ('U03', '归一化方差变化', '使用相同字段和原始参考方差比较方差', '当前绘图清单未提供该指标；需核查已有统计或只读补算', '暂无', '与均值变化共同解释统计性质；不凭低NRMSE推断保持'),
 ('U05', '分类宏F1下降', 'Dry Bean、HTRU2；固定原模型，替换评价输入', '已有正式比较', '第6、8页', '按数据集和模型分组；可与同载体失真、鲁棒性关联'),
 ('U06', '预测与重建RMSE相对增加率', 'Electricity、Tourism固定DeepAR；周海温固定POD', '已有正式比较', '第10—12页', '预测与重建分面；固定原参照、评分范围和聚合规则'),
 ('U11a', '重训练后宏F1下降', '原始、水印训练数据分别建模，同一干净测试集评分', '已有正式比较', '第7、9页', '单列训练用途，不与S1载体的删除BER拼成同一条件'),
 ('U11b', '重训练后RMSE相对增加率', 'Electricity、Tourism水印训练与原始训练模型对照', '已有正式比较', '第10—11页', '与模型输入用途并列，分别标明保护条件和评分对象'),
 ('U07', '连续输出变化RMSE', '同位置原始输出与水印输出直接比较', '已有用途记录；当前图未单独展示，需逐来源核对完整覆盖', '暂无独立图', '区别于对真值的任务RMSE；作为输出保持分项'),
 ('U08', '离散输出改变率', '分类标签、海洋热浪成员格点日逐位置比较', '已有标签与事件改变结果', '第13、15页', '第15页当前用改变数，需并列分母或改变率；严格保持按未舍入改变数=0判断'),
 ('C02a', '嵌入耗时／零水印注册耗时', '单次嵌入或注册调用；参数搜索另列', '已检出大量计时；范围与环境不统一', '暂无', '先形成开销附表；核对计时边界、并发、线程和准备开销后再比较'),
 ('C02b', '提取耗时', '单次原生提取，含原生恢复', '已检出大量计时；部分字段包含检查或文件读写', '暂无', '不能与训练耗时混用；保留原始字段，不猜测拆分时间'),
 ('C03', '辅助信息大小', '接收端辅助文件、登记证书；搜索模型等另列', '已有字节记录和专项审查，格式有差异', '暂无', '注明保存内容、净数据与完整文件；可作资源开销分项'),
 ('辅助', '分类准确率', '与宏F1同一评价集、同一预测结果', '已有分类结果', '当前分类图以宏F1为主', '保留附表，不必增加一套重复的主图'),
]
cfg = json.loads((ROOT / 'configs/rp1/research_three_tables_v21.json').read_text())
assert len(mapping) == len(cfg['metrics']) + len(cfg['supplemental'])
rows = [dict(zip(['编号', '指标', '对应实验', '证据状态', '当前PPT位置', '整理决定'], r)) for r in mapping]
csvfile('指标—实验—结果图对应清单.csv', rows)

def table(records):
    keys = list(records[0])
    return '<table><thead><tr>' + ''.join('<th>'+html.escape(k)+'</th>' for k in keys) + '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in keys)+'</tr>' for r in records)+'</tbody></table>'

intro = '''<h1>指标—实验—结果图对应清单与耗时核查</h1>
<p>本轮对照最新版指标表，整理19项主指标及补充项与已有实验、当前15页阶段成果PPT的对应关系。只读取保存结果，不开展嵌入、提取、攻击、训练或预测，不修改PPT和冻结实验。</p>
<p><b>研究内容页需要补的是评价方法的可见表达。</b>框架说明评价对象；流程说明修改哪些数据、固定什么、以什么为参照；指标表说明怎样计算和解释。仅增加指标名称不能补齐评价方法。</p>
<p>建议研究内容一、二分别采用“框架与评价流程→指标表”；成果部分采用“固定条件→结果图→可核对的发现”。</p>
<h2>综合对照的组织</h2><p>先以HTRU2、S1、α=0.01的同一载体为单位，关联无攻击准入、实测NRMSE、修改比例、删除BER、分类宏F1变化和标签改变率。算法版本、消息长度、密钥、字段范围和攻击强度逐项对应；32位与64位明确分组。S2另列，不把S1鲁棒性当成S2的结果。</p>
<p>先核对联合结果与11月17日删除补测的来源，不能直接使用旧联合表替代最新删除曲线。容量按用户要求不展示，连续截取未完成不入图，耗时在计时范围核对完成前只作开销记录。图形暂不定为雷达图或多面板图，不设综合加权分数。</p>
<p>每条结果判断写明数据集、用途、模型、强度与具体数值。例如：HTRU2、HGB训练用途、α=0.01时，ATBaM宏F1不变，但6条测试记录的预测类别改变。不能把单次结果写成统计显著性或成功概率。</p>
<h2>逐指标对应清单</h2>'''
cost = '''<h2>时间开销：已有记录，尚未统一成可比结果</h2>
<p>嵌入耗时C02a、提取耗时C02b已经列在最新版补充指标中。应把它们放到研究内容一的“计算开销”栏，不需要为此另造指标。零水印称注册耗时；下游模型训练、预测时间另列。</p>
<p><b>SCPW说明了遗漏准备开销的后果。</b>HTRU2 S1旧分类批次的原生密钥搜索耗时65.5613秒，α=0.01嵌入调用仅0.6806秒，提取调用0.1428秒。只报告0.6806秒会遗漏主要准备工作。搜索结果由三档强度共用，应注明共享关系，不能重复累计成三次实测搜索，也不能没有说明就均摊。</p>
<p>该例来源：reports/rp1_k1_scpw_20261115_v8/native_key_search/htru2/S1/result.json，以及同目录htru2/SCPW-k1-v8/a0.01/S1/result.json。</p>
<ul><li>分类v7：嵌入计时包含读取预拟合参数、嵌入和辅助文件写入；提取计时包含辅助文件读取、位字段整理和结果写入。Medical-CP的预拟合不在该嵌入计时内。</li>
<li>SCPW分类v8：搜索单列，嵌入调用单列，提取包含辅助文件读取。</li>
<li>PhiMark：搜索、注册、提取分别记录。扩展批次为search_seconds，早期分类为parameter_search_seconds，不能因字段名不同漏掉准备时间。</li>
<li>SCPW停止的任务扩展：embedding_seconds包含搜索及保存；extraction_seconds还包含后续预算和转换检查。不能当作纯提取时间。已停止批次不进入正式算法速度比较。</li>
<li>不同批次曾采用不同并发与线程安排。实测墙钟时间可说明该次运行成本，不能直接据此得出算法本身的速度排名。</li></ul>
<p>后续开销表列：数据规模、消息位数、实现版本、CPU/GPU与线程、并发、准备时间、嵌入/注册时间、提取时间、计时范围。缺失记未记录；中断记截至停止的累计运行时间，不能写成完成耗时。不补跑计时、不重复种子、不补写估计值。</p>
<h2>耗时记录覆盖盘点</h2><p>下面按22个用途实验批次的保存记录盘点，同一目录优先读取保护记录并去除result副本。包含历史与未通过条件，因此不是当前正式算法或用途条件数量。未纳入攻击、容量和已停止扩展的全量计时盘点。历史记录完整不等于当前正式比较已统一。</p>
<p>已识别624份保护记录，其中621份同时保存嵌入/注册及提取时间；另外3份Farfoura分类补测记录未保存这两项独立计时。计数为0的批次表示未识别到本清单规定结构的独立保护记录，不表示该批次未运行，也不表示所有相关文件均无时间记录。Farfoura旧用途批次的summary中存在下游调用seconds，不计作水印嵌入或提取时间。</p>'''
sources = '''<h2>依据与交付</h2><ul>
<li>指标：configs/rp1/research_three_tables_v21.json（15项主指标、4项补充项）。</li>
<li>PPT：reports/rp1_stage_figures_20261117_v6/已取得的阶段性成果_适配范围更新版.pptx。</li>
<li>图中数据来源：reports/rp1_stage_figures_20261117_v4/绘图数据与来源.json；v6沿用这些图。</li>
<li>联合条件：configs/rp1/htru2_joint_comparison_v1.json；当前删除扩展：configs/rp1/htru2_deletion_extension_20261117_v1.json。</li>
<li>计时边界：run_k1_remaining_v7.py、run_k1_scpw_v8.py、run_k1_phimark_v9.py、run_phimark_task_expansion_v1.py、run_scpw_task_expansion_v1.py。</li></ul>
<p><a href="指标—实验—结果图对应清单.csv">对应清单CSV</a> · <a href="耗时记录覆盖.csv">耗时覆盖CSV</a> · <a href="耗时记录明细.csv">耗时来源明细CSV</a></p>'''
style = 'body{font:16px/1.6 "Microsoft YaHei",sans-serif;max-width:1500px;margin:32px auto;padding:0 24px;color:#17212b}h1{font-size:28px}h2{font-size:21px;margin-top:32px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d6dfe7;padding:10px;text-align:left;vertical-align:top}th{background:#edf3f8}tr:nth-child(even){background:#fafcfe}a{color:#145c9e}'
(OUT / '指标—实验—结果图对应清单与耗时核查.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>指标与结果图对应清单</title><style>'+style+'</style><body>'+intro+table(rows)+cost+table(batches)+sources+'</body></html>', encoding='utf-8')
dump('verification.json', {'read_only_experiment_audit': True, 'new_experiments': 0,
      'metric_rows': len(rows), 'timing_batches': len(batches), 'saved_protection_records': len(inventory),
      'with_embedding_or_registration_time': sum(r['嵌入或注册计时存在'] for r in inventory),
      'with_extraction_time': sum(r['提取计时存在'] for r in inventory),
      'missing_timing_sources': [r['来源'] for r in inventory if not r['嵌入或注册计时存在'] or not r['提取计时存在']],
      'cross_batch_speed_ranking_ready': False, 'ppt_modified': False})
print((OUT / 'verification.json').read_text())
