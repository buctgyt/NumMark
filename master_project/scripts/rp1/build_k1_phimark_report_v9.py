"""Build tables from saved results and baseline references; no experiment calls."""
from pathlib import Path
import csv
import json
from html import escape as h
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_phimark_20261115_v9'
read=lambda p:json.loads(Path(p).read_text())
c=read(ROOT/'configs/rp1/k1_phimark_v9.json');summary=read(OUT/'run_summary.json')
records=summary['conditions'];verification=read(OUT/'independent_verification.json')
assert verification['status']=='PASS'
names={'dry_bean':'Dry Bean','htru2':'HTRU2'}
conditions=[];utilities=[];parameters=[]
for r in records:
    checks=r['input_checks'];aux=r['auxiliary']
    conditions.append({'数据集':names[r['dataset']],'阶段':r['stage'],'注册输入':'test' if r['stage']=='S1' else 'train',
        '记录数':checks['rows'],'候选字段数':checks['candidate_features'],'采用字段数':len(r['selected_columns']),
        '信息位数':32,'误码数':r['recovery']['errors'],'BER':r['recovery']['ber'],'修改单元数':checks['modified_cells'],
        '分区数':r['partition_count'],'空分区数':r['empty_partitions'],'登记码净字节数':aux['net_code_bytes'],
        '接收端JSON字节数':aux['certificate_bytes'],'密钥文件字节数':aux['credentials_bytes'],
        '用途处理':'复用原始证据' if r['utility_gate']['eligible'] else '跳过','新增分类训练':0,'新增预测':0})
    for ref in r['utility_references']:
        metrics=ref['source_metrics'];utilities.append({'数据集':names[r['dataset']],'阶段':r['stage'],'模型':ref['family'],
            '固定候选':ref['candidate_id'],'原始宏F1':metrics['macro_f1'],'注册后宏F1（复用）':metrics['macro_f1'],
            '宏F1下降':ref['macro_f1_drop'],'原始准确率':metrics['accuracy'],'注册后准确率（复用）':metrics['accuracy'],
            '准确率下降':ref['accuracy_drop'],'预测变化比例':ref['prediction_change_fraction'],'来源':ref['scores_path']})
    search=read(OUT/r['condition']/'parameter_search.json')
    for p in search['columns']:
        parameters.append({'数据集':names[r['dataset']],'阶段':r['stage'],'字段':p['column'],'不同值数':p['distinct_values'],
            'm':p['m'],'e':p['e'],'GA代数':p['generations'],'固定种子':p['seed'],'目标偏差':p['objective'],
            '准入上限':p['threshold'],'采用':p['eligible']})

for filename,rows in [('保护结果.csv',conditions),('用途证据引用.csv',utilities),('原生参数.csv',parameters)]:
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

wb=Workbook();wb.remove(wb.active)
for name,rows in [('保护结果',conditions),('用途证据引用',utilities),('原生参数',parameters)]:
    ws=wb.create_sheet(name);ws.append(list(rows[0]))
    for row in rows:ws.append(list(row.values()))
    ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    for cell in ws[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='285E7B')
    for col in ws.columns:
        key=col[0].column_letter;ws.column_dimensions[key].width=min(45,max(14,len(str(col[0].value))*2+2))
        for cell in col:cell.alignment=Alignment(vertical='top',wrap_text=True)
wb.save(OUT/'DryBean_HTRU2_PhiMark实验结果.xlsx')

def table(rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'

short=[{'数据集':r['数据集'],'阶段 / 输入':r['阶段']+' / '+r['注册输入'],'记录数':r['记录数'],'误码 / 信息位':str(r['误码数'])+'/32','BER':r['BER'],'修改单元':r['修改单元数'],'用途处理':r['用途处理']} for r in conditions]
aux=[{k:r[k] for k in ('数据集','阶段','分区数','空分区数','登记码净字节数','接收端JSON字节数')} for r in conditions]
scores=[]
for row in utilities:
    if row['阶段']=='S1':scores.append({'数据集':row['数据集'],'模型':row['模型'],'宏F1':f"{row['原始宏F1']:.6f}",'准确率':f"{row['原始准确率']:.6f}",'S1/S2宏F1下降':'0 / 0','S1/S2准确率下降':'0 / 0'})

html=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Dry Bean / HTRU2 PhiMark实验结果</title><style>
body{{font:16px/1.75 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#192c3c;background:#f4f7f9;margin:0}}main{{max-width:1180px;margin:auto;padding:28px 22px 60px}}h1,h2{{color:#111}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:30px}}.lead{{background:white;border-left:5px solid #247292;padding:18px 23px}}table{{width:100%;border-collapse:collapse;background:white;margin:15px 0}}td,th{{border:1px solid #d4dfe7;padding:11px;text-align:left;vertical-align:top}}thead{{background:#e7eff5}}a{{color:#165e98;overflow-wrap:anywhere}}.scroll{{overflow:auto}}details{{background:white;border:1px solid #d4dfe7;padding:15px 18px;border-radius:6px;margin:16px 0}}summary{{cursor:pointer;font-weight:600}}.meta{{font-size:14px;color:#536577}}code{{overflow-wrap:anywhere}}@media(max-width:680px){{main{{padding:16px 10px}}table{{min-width:650px}}}}</style></head><body><main>
<h1>Dry Bean、HTRU2：PhiMark实验结果</h1><p class="meta">2026-11-15 · PhiMark-k1-v9 · 固定公开源码适配 · 每条件一次</p>
<div class="lead"><strong>4个条件全部完成：无攻击BER均为0，数据逐值不变。</strong><p>新增PhiMark后，当前已测零水印共3种。S1和S2均通过用途前置检查；原始模型与预测直接复用，宏F1、准确率及预测结果的变化均为0。本批新增分类训练0次、预测0次。</p></div>
<p><a href="DryBean_HTRU2_PhiMark实验结果.xlsx">下载Excel</a> · <a href="保护结果.csv">保护结果CSV</a> · <a href="用途证据引用.csv">用途证据引用CSV</a> · <a href="independent_verification.json">独立核验</a></p>
<h2>四个注册条件</h2>{table(short)}
<p><strong>S1</strong>：对原始test特征注册，固定原始分类模型和预处理器。<strong>S2</strong>：对原始train特征注册，训练数据没有变化，因此复用已保存原始模型及干净test上的结果，不再次训练。两种用途分别注册；没有设置alpha档位或重复种子。</p>
<h2>用途结果：引用原始模型证据</h2>{table(scores)}
<p>这里的0变化有逐值一致检查支持，不是重新训练得到的另一组成绩。12条模型证据引用单独保存，不加入修改型算法的576项正式分类评分。零水印不参与修改型算法的用途优劣排名。</p>
<h2>辅助信息实际占用</h2>{table(aux)}
<p>登记码净载荷按32×分区数/8计；完整JSON还包含字段、m/e、版本和hex封装。每条件另有159 B密钥文件。本批登记文件没有保存原始数值序列；四个条件均无空分区。数据载体、评分真值和密钥文件各自保存，不混计为登记码净载荷。</p>
<p>HTRU2训练输入更大，但分区总数略少：原生GA共同选择m与e，辅助存储主要取决于m，不能仅按记录数推断登记文件大小。各字段参数已在下方列出，没有按结果调参。</p>
<h2>当前进度</h2>
<table><thead><tr><th>项目</th><th>本批之后</th></tr></thead><tbody>
<tr><th>已测零水印</th><td>CuiXu2020、Zhao2024-RSD、PhiMark，共3种；12个注册条件。</td></tr>
<tr><th>保留算法覆盖</th><td>25/36种。新增PhiMark使分子、分母各增加1；其余11种的原有结构或实现缺口仍保留。</td></tr>
<tr><th>修改型结果</th><td>264个保护检查条件、192个用途条件、576项正式分类评分；本批不增加修改型条件。</td></tr>
<tr><th>全部保护检查</th><td>276个：264个修改型条件＋12个零水印注册条件。</td></tr>
</tbody></table>
<details><summary>原生参数与实施规则</summary>{table(parameters)}
<p>保留固定源码的未补零MD5表示、占位掩码、异或绑定、投票和平票取1；使用32个原始信息位，未增加ECC或CRC。GA沿用Jenetics 4.3.0的50个体、100000代上限和原生目标，逐字段固定一次搜索；所有既定候选字段本批均通过参数目标检查。</p>
<p><a href="../../configs/rp1/k1_phimark_v9.json">执行配置</a> · <a href="../../configs/rp1/k1_phimark_admission_v9.json">准入快照</a> · <a href="run_manifest.json">冻结源码与数据版本</a> · <a href="原生参数.csv">参数CSV</a></p></details>
<details><summary>证据范围与核验</summary><p>本批实现依据为<a href="https://github.com/jecopeng/PhiMark/tree/{c['source_commit']}">固定公开源码</a>，并保留<a href="../rp1_phimark_preparation_20261115/PhiMark接入准备与验证.html">先前14项测试与合成验证</a>。论文完整正文仍未取得，本结果不标为论文全部公式核对完成。</p>
<p>独立核验使用未修改的Java原生提取函数读取已保存数据与登记码，不接收真实消息。{verification['checks']}项检查通过，{verification['historical_files_unchanged']}个历史受保护文件哈希未变；没有重做GA或注册，没有训练或预测。当前名单与入口按本批授权更新，旧实验产物原样保留。</p>
<p>本轮验证无攻击消息恢复和数值不变。攻击鲁棒性、容量及最小保留比例尚未在本批开展，后续按各自协议安排。</p></details>
<p class="meta">历史结果：<a href="../rp1_k1_remaining_20261115_v7/DryBean_HTRU2_剩余算法整批评估结果.html">前23种算法</a> · <a href="../rp1_k1_scpw_20261115_v8/DryBean_HTRU2_SCPW实验结果.html">SCPW批次</a></p>
</main></body></html>'''
(OUT/'DryBean_HTRU2_PhiMark实验结果.html').write_text(html,encoding='utf-8')
print(OUT/'DryBean_HTRU2_PhiMark实验结果.html')
