"""Publish already-computed metric analysis; no experiment execution."""
from pathlib import Path
from collections import Counter
import csv
import html
import json
import math
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment

R = Path(__file__).resolve().parents[2]
O = R / 'reports/rp1_saved_metric_analysis_20261117_v1'
D = json.loads((O / 'analysis.json').read_text())
V = json.loads((O / 'verification.json').read_text())
I, U, C, J = [D[k] for k in ['inputs', 'outputs', 'costs', 'joint']]
assert V['status'] == 'PASS'

def save(name, obj):
    (O / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')

def csvout(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (O / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

NAMES = dict(dry_bean='Dry Bean（干豆）', htru2='HTRU2（脉冲星候选体）', electricity='Electricity（电力负荷）',
             tourism='Tourism（月度旅游需求）', weekly='NOAA OISST v2（周海温）', daily='NOAA OISST v2.1（日海温）')
coverage = []
for task in NAMES:
    a = [r for r in I if r['task'] == task and not r['zero']]
    coverage.append({'数据集': NAMES[task], 'α=0.01修改型条件': sum(r['alpha'] == .01 for r in a),
                     'α=0.05已有结论案例': sum(r['alpha'] == .05 for r in a),
                     '零水印注册条件': sum(r['task'] == task and r['zero'] for r in I),
                     '用途结果数': sum(r['task'] == task for r in U)})
csvout('本轮分析覆盖.csv', coverage)

tourism = [r for r in I if r['task'] == 'tourism' and r['stage'] == 'S2' and not r['zero']]
aggregation = []
for r in tourism:
    aggregation.append({'算法': r['label'], 'α': r['alpha'], '历史NRMSE_有效单元加权': r['historical_nrmse'],
                        '现行U01_序列等权': r['U01_nrmse_field_equal'],
                        '相对历史值变化（%）': 100*(r['U01_nrmse_field_equal']/r['historical_nrmse']-1),
                        '历史修改比例_单元加权（%）': r['modified_percent_cell_weighted'],
                        '现行U04_序列等权（%）': r['U04_modified_percent_field_equal'],
                        '现行NRMSE在原预算内': r['U01_nrmse_field_equal'] <= r['alpha']+1e-10,
                        '来源': r['source']})
assert all(r['现行NRMSE在原预算内'] for r in aggregation)
def order(alpha, key):
    return [r['method'] for r in sorted([r for r in tourism if r['alpha'] == alpha], key=lambda r:r[key])]
assert order(.01, 'historical_nrmse') == order(.01, 'U01_nrmse_field_equal')
csvout('Tourism训练用途_聚合口径对照.csv', aggregation)
u07 = [r for r in U if r['task'] in ['electricity', 'tourism']]
assert all(math.isclose(r['U07_output_RMSE_series_equal'], r['historical_output_RMSE'], rel_tol=2e-6, abs_tol=1e-6) for r in u07)

joint_main = [r for r in J if not r['zero']]
scpw = next(r for r in joint_main if r['label'] == 'SCPW')
qim = next(r for r in joint_main if r['label'] == 'QIM（分组版）')
dct = next(r for r in joint_main if r['label'] == 'DCT2010')
assert scpw['U02_mean_change'] == min(r['U02_mean_change'] for r in joint_main)
assert scpw['U03_variance_change'] == min(r['U03_variance_change'] for r in joint_main)
su = next(r for r in U if r['condition'] == scpw['condition'] and r['model'] == 'HGB')
at = next(r for r in U if r['task'] == 'htru2' and r['stage'] == 'S2' and r['model'] == 'HGB' and r['label'] == 'ATBaM')
assert at['macro_F1_drop_pp'] == 0 and at['changed_count'] == 6
sc = next(r for r in C if r['condition'] == scpw['condition'])
assert len(joint_main) == 16
conclusions = [
 {'发现': '统计量变化最小的条件仍可能改变分类输出',
  '可用于论文的表述': f'在HTRU2模型输入用途、α=0.01的16种修改型方法中，SCPW的归一化均值变化和归一化方差变化分别为{scpw["U02_mean_change"]:.6g}和{scpw["U03_variance_change"]:.6g}，均为本组最小值；HGB仍有{su["changed_count"]}/{su["scored_outputs"]}条预测类别发生改变。',
  '来源': scpw['source'], '输出证据': su['output_source']},
 {'发现': '输入失真与删除后恢复表现需要分别报告',
  '可用于论文的表述': f'在HTRU2模型输入用途、α=0.01、64位消息条件下，DCT2010与QIM的NRMSE分别为{dct["U01_nrmse_field_equal"]:.6g}和{qim["U01_nrmse_field_equal"]:.6g}；删除95%记录后，两者BER分别为{100*dct["BER_delete_95percent"]:g}%和{100*qim["BER_delete_95percent"]:g}%。',
  '来源': dct['source']+'；'+qim['source'], '输出证据': qim['deletion_source']},
 {'发现': '宏F1不变不等于逐条预测不变',
  '可用于论文的表述': f'在HTRU2的HGB训练用途、α=0.01条件下，ATBaM的宏F1不变，但{at["changed_count"]}/{at["scored_outputs"]}条测试记录的预测类别改变，改变率为{at["U08_changed_percent"]:.6f}%。',
  '来源': at['source'], '输出证据': at['output_source']},
 {'发现': '搜索开销不能从嵌入时间中省略',
  '可用于论文的表述': f'在HTRU2模型输入用途的SCPW实现中，原生密钥搜索耗时{sc["preparation_seconds"]:.4f}秒；α=0.01时，嵌入和提取调用分别耗时{sc["embedding_or_registration_seconds"]:.4f}秒、{sc["extraction_seconds"]:.4f}秒。搜索结果由同一载体的三档强度共用，单独列示，不重复累计。',
  '来源': sc['preparation_source'], '输出证据': sc['source']},
]
csvout('可核对的研究发现.csv', conclusions)

status = [
 ('S01／U01／U02／U03／U04', '逐字段MSE、输入NRMSE、均值变化、方差变化、修改比例', '229个条件、42404条字段记录', '已补齐；Tourism S2保留历史聚合与现行聚合两列'),
 ('U05／U11a／准确率', '分类性能', '192项模型比较', '从保存的逐样本预测重算并与原宏F1、标签改变数核对'),
 ('U06／U11b', '预测与重建性能变化', '68项预测、15项重建', '预测读取保存输出核对；重建复用固定未观测区域评分'),
 ('U07', '连续输出变化RMSE', '68项预测、15项重建', '预测逐序列RMSE再等权平均，与历史值一致；重建沿用固定评分范围'),
 ('U08', '离散输出改变率', '192项分类、61项热浪', '分类逐记录核对；热浪从保存成员数组按固定评分掩码核对'),
 ('C02a／C02b', '嵌入或注册、提取耗时', '225个条件有分项时间；1个仅保护流程总时间；3个未记录', 'SCPW、PhiMark准备时间另列；Medical-CP预拟合缺独立耗时；不作跨批次速度排名'),
 ('C03', '接收辅助文件大小', '229个条件的文件或无独立文件状态', '公共参数、记录ID和删除接收器额外ID依赖另列；无专用文件不表示零依赖'),
 ('P02／P05', '无攻击及攻击后BER', 'HTRU2：16种修改型与3种零水印分别对照', '复用原评分，联接最新10档删除强度；载体哈希、消息位数和版本核对'),
 ('P11', '有效消息容量', '已有独立实验', '本轮未重算，按用户要求不恢复到PPT'),
 ('P12', '最小可恢复数据保留比例', '连续截取未开展', '不把随机删除结果改名为连续截取结果'),
]
statuses = [dict(zip(['指标', '内容', '本轮覆盖', '状态'], r)) for r in status]
csvout('指标分析完成情况.csv', statuses)

definitions = [
 {'指标': 'S01', '计算': '每个字段在固定有效位置上求mean((Xw-Xraw)^2)，保留字段原单位平方。'},
 {'指标': 'U01', '计算': 'sqrt(mean_j(MSE_j/s_j²))，只对原始参考标准差s_j>0的字段等权；常量字段要求不变。'},
 {'指标': 'U02', '计算': 'mean_j(abs(mean(Xw_j)-mean(Xraw_j))/s_j)，参考尺度与U01相同。'},
 {'指标': 'U03', '计算': 'mean_j(abs(var(Xw_j)-var(Xraw_j))/s_j²)，方差ddof=0；用中心化增量恒等式避免小差值相消。'},
 {'指标': 'U04', '计算': '逐字段求发生数值改变的比例，再对字段等权；同时保留总改变单元数和单元加权比例。'},
 {'指标': 'U07', '计算': '预测逐序列求原始/水印输出差的RMSE，再对序列等权；重建在冻结的未观测海点范围计算。'},
 {'指标': 'U08', '计算': '改变的类别记录数或热浪成员格点日数/固定评分单元数×100；严格保持按未舍入改变数为0判定。'},
 {'指标': '统计范围', '计算': '分类为全部登记数值字段；预测每条序列为一字段，Tourism训练填充位置排除；重建仅100个观测位置；热浪输入为既定区域2012—2021序列。均值和方差比较同一原始输入与其水印版本，不把训练集均值当评价输入均值。'},
 {'指标': '计时', '计算': '实测单次墙钟时间，保存原字段；独立准备耗时不伪装成嵌入耗时，未记录不填0，不混入下游模型训练或推理。'},
]
csvout('计算定义与范围.csv', definitions)

def fmt(v):
    if v is None:
        return '未记录'
    if isinstance(v, bool):
        return '是' if v else '否'
    if isinstance(v, float):
        return f'{v:.6g}'
    return str(v)

def table(rows):
    keys = list(rows[0])
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r.get(k)))+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table></div>'

main_display = [{'算法': r['label'], '消息位数': r['information_bits'], 'NRMSE': r['U01_nrmse_field_equal'],
                 '均值变化U02': r['U02_mean_change'], '方差变化U03': r['U03_variance_change'],
                 '修改比例（%）': r['U04_modified_percent_field_equal'], '删除95% BER（%）':100*r['BER_delete_95percent'],
                 'HGB宏F1下降（百分点）':r['HGB_F1_drop_pp'], 'HGB标签改变率（%）':r['HGB_label_change_percent']} for r in joint_main]
zero_display = [{'算法':r['label'], '消息位数':r['information_bits'], '数值修改数':r['modified_cells'],
                 '均值与方差变化': '均为0', '用途结果':'输入相同，复用原始结果',
                 '删除95% BER（%）':100*r['BER_delete_95percent']} for r in J if r['zero']]
cost_display = []
for r in C:
    if r['task']=='htru2' and r['stage']=='S1':
        cost_display.append({'算法':next(x['label'] for x in I if x['condition']==r['condition']),
                             '准备时间（秒）':r['preparation_seconds'], '嵌入或注册（秒）':r['embedding_or_registration_seconds'],
                             '提取（秒）':r['extraction_seconds'], '保护总流程（秒）':r['whole_protection_pipeline_seconds'],
                             '专用辅助文件（字节）':r['receiver_file_bytes'], '删除接收器额外ID（字节）':r['deletion_receiver_extra_ID_bytes'],
                             '计时说明':r['timing_scope']})

body = '<h1>已有结果的指标分析</h1>'
body += '<p class="lead">已补齐当前PPT展示条件的统计变化、修改比例、输出变化和开销记录。主比较采用α=0.01，另保留Tourism训练用途α=0.05的7个已有结论案例。共208个修改型条件、21个零水印注册条件、336项用途结果。</p>'
body += '<p>本轮读取保存数据与预测结果计算指标，没有重新嵌入、提取、攻击、训练、预测或运行领域程序；历史结果和PPT未改写。所有主表数值采用当前指标定义，历史口径另列。</p>'
body += '<nav><a href="#findings">研究发现</a> · <a href="#joint">HTRU2综合对照</a> · <a href="#scope">口径差异</a> · <a href="#cost">运行开销</a> · <a href="#delivery">下载明细</a></nav>'
body += '<h2 id="findings">可以直接核对的研究发现</h2>'
for r in conclusions:
    body += '<p><b>'+html.escape(r['发现'])+'。</b>'+html.escape(r['可用于论文的表述'])+'</p>'
body += '<h2>本轮覆盖</h2>'+table(coverage)
body += '<p>这里的条件数是一次固定水印数据处理，分类的三个模型分别产生用途结果。零水印单列，不把复用原始模型算作新增训练或预测；日海温包含四个固定区域。未覆盖所有历史强度，不把本轮分析数量当全项目实验总量。</p>'
body += '<h2 id="joint">HTRU2：保护、失真与用途</h2><p>模型输入用途，α=0.01，固定同一测试输入和原始模型。以下16种修改型方法均已通过无攻击检查；SelfID为32信息位，其余为64信息位，保留位数区别，不作总排名。删除列采用最新95%结果，CSV保留全部10档；训练用途在工作簿中另列。</p>'+table(main_display)
body += '<p>零水印单列。CuiXu2020已有特征退化诊断，其零BER不能单独证明鉴别能力；Zhao2024-RSD的辅助信息依赖见既有审查。这里不重新解释或抹去这些限制。</p>'+table(zero_display)
body += '<h2 id="scope">发现并处理的聚合口径差异</h2><p><b>Tourism训练用途：</b>历史NRMSE按有效单元加权，当前指标表要求序列等权。已从同一保存载体补算，22个展示条件均仍在原预算内。α=0.01的15种方法顺序不变；α=0.05中Li-T与Li2005的NRMSE先后顺序发生交换。因此保留两列，不能把新值冒充历史执行值。</p>'
body += '<p>例如Dataset-DWT、α=0.01的NRMSE由历史0.000187304对应为序列等权0.000194403。多数Tourism训练条件的总单元修改比例为97.065555%，序列等权比例为97.245731%；两者回答的聚合问题不同。</p>'
body += '<p><b>连续输出变化：</b>68项预测结果均按“逐序列RMSE再等权平均”核对，与已有记录一致（只存在浮点计算精度差异）。另存全体预测点合并RMSE用于解释聚合区别，不把它作为新增主指标。</p>'
body += '<details><summary>展开Tourism聚合口径对照</summary>'+table([{k:v for k,v in r.items() if k!='来源'} for r in aggregation])+'</details>'
body += '<h2 id="cost">运行开销</h2><p>225个条件有嵌入或注册、提取分项计时。HTRU2 S1的Farfoura只保存保护总流程时间；另3个Farfoura分类补测条件没有独立计时。SCPW和PhiMark的准备时间单列。Medical-CP的预拟合产物存在，但没有独立拟合耗时。</p>'
body += '<p>以下是HTRU2 S1的实际运行记录。各批次并发、线程和计时范围不同，不据此排算法速度名次。“未记录”不等于0。专用辅助文件为0的接口仍需要公共记录ID、密钥及固定参数；QIM／NSHGW删除接收器的额外ID存储另列。</p>'+table(cost_display)
body += '<h2>指标完成情况</h2>'+table(statuses)
body += '<details><summary>计算定义与数据范围</summary>'+table(definitions)+'</details>'
body += '<h2 id="delivery">交付与核验</h2><p>完成'+str(V['consistency_checks'])+'项已有结果一致性检查；'+str(V['source_files'])+'个来源文件前后哈希一致。分类宏F1和改变数、预测性能、热浪成员变化均有保存结果核对。没有补造缺失计时，也没有修改原准入结论。</p>'
body += '<ul><li><a href="已有结果_指标分析工作簿.xlsx">完整工作簿：条件指标、逐字段明细、输出变化、开销及来源</a></li><li><a href="HTRU2_保护失真用途联合对照.csv">HTRU2综合对照CSV</a></li><li><a href="可核对的研究发现.csv">研究发现及证据来源CSV</a></li><li><a href="Tourism训练用途_聚合口径对照.csv">Tourism聚合口径对照CSV</a></li><li><a href="verification.json">核验结果</a> · <a href="source_manifest.json">来源文件哈希</a></li></ul>'
body += '<p>后续图表可直接读取本工作簿。先用各自单位呈现差异，不设综合加权分数；连续截取仍未开展，容量按既定安排不展示。</p>'
style = 'body{font:16px/1.65 "Microsoft YaHei",sans-serif;max-width:1450px;margin:30px auto;padding:0 24px;color:#182633}h1{font-size:28px}h2{font-size:22px;margin-top:34px}.lead{font-size:18px}nav{background:#eff5fa;padding:12px}a{color:#165c9b}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:14px}td,th{border:1px solid #d6e0e8;padding:9px;text-align:left;vertical-align:top}th{background:#edf3f8}tr:nth-child(even){background:#f9fbfd}details{margin:18px 0}summary{cursor:pointer;font-weight:bold}'
(O/'已有结果的指标分析.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>已有结果的指标分析</title><style>'+style+'</style><body>'+body+'</body></html>')

wb = Workbook(write_only=True)
tables = [('分析覆盖','本轮分析覆盖.csv'), ('指标状态','指标分析完成情况.csv'), ('研究发现','可核对的研究发现.csv'),
          ('HTRU2综合对照','HTRU2_保护失真用途联合对照.csv'), ('逐条件输入指标','输入指标_逐条件.csv'),
          ('逐字段指标','输入指标_逐字段.csv'), ('用途与输出指标','用途与输出指标.csv'),
          ('开销与辅助信息','运行开销与辅助信息.csv'), ('Tourism聚合差异','Tourism训练用途_聚合口径对照.csv'),
          ('定义与范围','计算定义与范围.csv'), ('未通过条件','未通过条件_不补用途评分.csv'),
          ('一致性检查','已有结果一致性检查.csv')]
sheet_counts = {}
for name, filename in tables:
    ws = wb.create_sheet(name)
    ws.freeze_panes = 'A2'
    with (O/filename).open(encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    headers = rows[0]
    for j,k in enumerate(headers):
        from openpyxl.utils import get_column_letter
        ws.column_dimensions[get_column_letter(j+1)].width = min(48, max(16, len(k)+4))
    ws.append(headers)
    for row in rows[1:]:
        vals = []
        for v in row:
            if not v:
                vals.append('未记录／不适用')
                continue
            try:
                num = float(v)
                vals.append(num if math.isfinite(num) else v)
            except ValueError:
                vals.append(v)
        ws.append(vals)
    sheet_counts[name] = len(rows)-1
wb.save(O/'已有结果_指标分析工作簿.xlsx')
check = load_workbook(O/'已有结果_指标分析工作簿.xlsx', read_only=True, data_only=True)
assert check.sheetnames == [s for s,_ in tables]
assert sum(1 for _ in check['逐字段指标'].iter_rows())-1 == 42404
check.close()
save('presentation_verification.json', {'status':'PASS', 'sheet_rows':sheet_counts, 'PPT_modified':False,
                                      'historical_data_unchanged':V['source_files_unchanged'],
                                      'Tourism_main_alpha_order_unchanged':True,
                                      'Tourism_alpha005_LiT_Li2005_order_changed':True,
                                      'new_definition_budget_exceedances':0, 'new_experiments':0})
pointer = dict(status='completed', operation='saved_results_analysis_only', report=str((O/'已有结果的指标分析.html').relative_to(R)),
               workbook=str((O/'已有结果_指标分析工作簿.xlsx').relative_to(R)), verification=str((O/'verification.json').relative_to(R)),
               data=str((O/'analysis.json').relative_to(R)), scope=V['scope'], new_experiments=0,
               analysis_script='scripts/rp1/complete_saved_metric_analysis_v1.py', publisher='scripts/rp1/publish_saved_metric_analysis_v1.py')
(R/'configs/rp1/saved_metric_analysis_current.json').write_text(json.dumps(pointer, ensure_ascii=False, indent=2)+'\n')
print(json.dumps(pointer, ensure_ascii=False, indent=2))
