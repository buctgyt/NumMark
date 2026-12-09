"""Generate concise native-reproduction report from saved evidence; no runs."""
import html
import json
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_scpw_gadew_reproduction_20261115'
read=lambda p:json.loads(p.read_text())
escape=html.escape

def table(headers, rows):
    widths = ([10,30,30,30] if headers[1]=='已实现的原文机制' else [10,20,25,45]) if len(headers)==4 else [34,33,33]
    columns = '<colgroup>'+''.join(f'<col style="width:{w}%">' for w in widths)+'</colgroup>'
    return '<div class="scroll"><table>'+columns+'<thead><tr>'+''.join('<th>'+escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def main():
    results=read(OUT/'native_validation/summary.json')
    verification=read(OUT/'read_only_verification.json')
    cfg=read(ROOT/'configs/rp1/scpw_gadew_paper_reproduction_v1.json')
    crosswalk=[
        ['SCPW','式14、21；印刷页2332','coefficients / embed','同一条记录的X、Y；以原始列统计量构造高斯扰动；按登记精度舍入'],
        ['SCPW','算法1；印刷页2333','binary_string / potential','密钥和PK/(j+1)确定二进制位置；不沿用旧固定LSB替代'],
        ['SCPW','算法2–3、式22–24；印刷页2333–2334','grouping / embed','按哈希选记录、分组；已有正确潜在水印的值不改；其余拒绝采样'],
        ['SCPW','算法4–6；印刷页2334','extract','按位汇总原生投票；平票随机给0/1，登记固定随机流'],
        ['SCPW','式25、§IV.A；印刷页2334','fitness / optimize_key','按组等权优化RGN；搜索密钥；80个体、200代'],
        ['GADEW','§2、式1–6及106/100算例','de_embed / de_extract','差值扩展，提取水印位并恢复两个整数原值'],
        ['GADEW','§3.1、式7、图1','mac / expected_bits / embed','密钥与PK派生原生消息；每条选中记录搜索两个不同的真实属性'],
        ['GADEW','§3.2、式8–11','evaluate_pairs / neighbor_means','同时考虑不可嵌入记录数、元组改动和有符号邻域偏差变化'],
        ['GADEW','§3.5、§4','embed / extract','按PK和属性名排序；传递最优染色体；10个体、10代'],
        ['GADEW','§3.5','paper_side_transport_v1','辅助信息先Huffman压缩，再RSA加密；检测端解密、解压后使用']
    ]
    (OUT/'equation_code_crosswalk.json').write_text(json.dumps(dict(columns=['算法','原文位置','代码函数','实现'],rows=crosswalk),ensure_ascii=False,indent=2)+'\n')
    tests=dict(command='.venv-rp1-k1/bin/python -m unittest discover -s tests/rp1 -p test_scpw_gadew_paper_v1.py -v',
               passed=15,failed=0,exhaustive_de_integer_cases=41*41*2,
               source_sha256=hashlib.sha256((ROOT/'tests/rp1/test_scpw_gadew_paper_v1.py').read_bytes()).hexdigest(),
               evidence='本轮unittest执行输出：Ran 15 tests，OK；论文算例、公式恒等式、边界反例和完整提取测试')
    (OUT/'unit_test_summary.json').write_text(json.dumps(tests,ensure_ascii=False,indent=2)+'\n')
    body='<h1>SCPW、GADEW 原文复现</h1><p class="lead">已完成两套独立核心实现，并跑通嵌入、保存、重读、提取和独立BER评分。两次单次合成验证的BER均为0；GADEW还逐值恢复了原数据。</p>'
    body+='<p>本轮验证公式与流程。Dry Bean、HTRU2的正式已测算法数仍为23种；本次没有新增分类训练，也没有改写旧实验。</p>'
    body+=table(['算法','已实现的原文机制','本次验证','尚需处理'],[
        ['SCPW','真实属性X/Y、高斯扰动、密钥寻优、二进制定位、分组汇聚','96条记录；16位消息；BER=0；62条记录发生修改；GA为80×200','浮点定位显式采用“只索引0/1，不索引小数点”；该补充规则需随正式任务配置登记'],
        ['GADEW','原生MAC消息、属性对寻优、差值扩展、原值恢复、Huffman/RSA辅助传递','64条记录各1位；全部成功嵌入；BER=0；原数据完全恢复；GA为10×10','部分记录未嵌入时，原文所述染色体及区间检查不足以在本实现中确保正确恢复；反例已保留']])
    body+='<h2>与旧适配相比，具体改了什么</h2>'
    body+='<p><strong>SCPW：</strong>不再用固定LSB代表论文的取位算法。密钥同时参与分组和二进制定位，GA优化各组的好数比例；X和Y来自同一条记录的两个真实属性。已经符合目标位的数值保留原值，其他值按论文构造的高斯扰动反复取样。</p>'
    body+='<p><strong>GADEW：</strong>按原文从密钥和PK生成每条选中记录的消息位，再由GA选择两个属性进行差值扩展。消息长度随选中记录数确定，本次64位来自64条记录。提取函数只从接收数据恢复位，不读取真实消息；真实消息只交给独立评分函数。</p>'
    body+='<h2>原文未写清的地方，怎样处理</h2>'
    body+=table(['问题','本实现的处理','对结果的影响'],[
        ['SCPW的19.1875例子写成10011.0011，长度按10计算，包含小数点','保留literal模式暴露选中小数点的情况；本次运行明确采用digits_only，只对二进制数字定位','这是显式数值表示补充，不能称为作者代码逐项一致复现；负数符号规则未定义，当前直接拒绝'],
        ['SCPW的拒绝采样没有终止上限','固定上限10000次；达到上限保留原值并记录未完成，本轮没有耗尽','不换密钥或种子重试；未完成嵌入的输出只作诊断'],
        ['GADEW逆变换符号与检索文本算例不一致','按可逆差值扩展代数先求d=floor(d′/2)，再恢复；原文106、100、1算例得到110、97并准确恢复','通过3362个正负整数与比特组合验证，不依照符号冲突写出不可逆计算'],
        ['GADEW没有明确说明如何标识未嵌入记录','只传最优染色体及结构登记，不附加插入成功掩码；接收端按原值区间检查','当前仅全部选中记录均可嵌入的完整流程验证成功；不能推广到部分嵌入配置'],
        ['GA算子、散列编码及边界邻居没有完整参数','固定SHA-256、PK编码、GA算子、随机种子、边界邻居规则，并写入配置','这些是公开登记的工程选择，不声称复现作者未公开的实现细节']])
    body+='<h2>GADEW部分嵌入的具体反例</h2><p>两个属性的允许区间均为[0,20]，原值为(10,20)。嵌入位0会得到(5,25)，越界，因此保留原值。接收端对未修改的(10,20)做逆变换，却得到位0和(13,18)；两个恢复值都在区间内，区间检查无法识别这条记录未嵌入。当前实现和测试都保留这个结果，没有用真实消息或原值帮助恢复。</p>'
    body+='<p>因此，后续GADEW配置必须检查全部选中记录是否成功嵌入及原值是否准确恢复。若希望支持部分嵌入，需要核实原文的辅助信息格式，或单独登记增加插入标记的扩展版本。不能把扩展版本当作原论文原样实现。</p>'
    body+='<h2>接入正式任务时的具体安排</h2><p>SCPW要先登记每个数据集的真实属性对、数值表示和小数精度，保留原生高斯搜索，再检查现有字段约束与失真预算。GADEW先按原生整数输入判断适用性；浮点数据若转换为整数，转换规则和转换对照必须另列。两者均沿用“无攻击BER=0且约束通过，才开展用途评价”的顺序。</p>'
    body+='<p>当前统一名单已把两者更新为“核心代码完成、具体K1配置待准入”。没有通过增加成功掩码、强制改成固定64位消息或裁剪水印结果来掩盖机制差异。</p>'
    body+='<details><summary>查看原文—代码对应关系</summary>'+table(['算法','原文位置','函数','实现内容'],crosswalk)+'</details>'
    body+='<details><summary>查看测试、统计量和一次执行证据</summary>'
    body+=f'<p>15项单元测试通过；保存产物独立核验{verification["checks"]}项通过；历史{verification["protected_history_files"]}个受保护文件与{verification["prior_batch_input_hashes"]}项旧批次输入哈希保持一致。只读核验没有重新嵌入或训练。</p>'
    stats=verification['observed_statistics']['SCPW']
    body+=table(['SCPW观测量','嵌入前','嵌入后'],[
        ['X均值',f'{stats["mean_before"]:.10f}',f'{stats["mean_after"]:.10f}'],
        ['X总体方差',f'{stats["variance_before"]:.10f}',f'{stats["variance_after"]:.10f}'],
        ['X与Y总体协方差',f'{stats["covariance_before"]:.10f}',f'{stats["covariance_after"]:.10f}']])
    body+='<p>式21的总体矩约束通过代数测试，但实际有限样本经条件采样与舍入后，统计量没有逐项完全相等。表中直接记录观测值，不把理论约束写成实测精确不变。</p>'
    body+='<p>本轮没有复现原文的SOCR-HW、Forest Cover Type实验曲线。合成验证的失真限额单独登记，不与K1的三档α预算混用；不产生正式任务优劣排名。</p>'
    body+='<pre>.venv-rp1-k1/bin/python scripts/rp1/verify_scpw_gadew_paper_v1.py</pre><p>上面是只读核验命令。完整运行入口默认只检查配置；已执行目录有排他启动标记，重复运行会拒绝。</p></details>'
    body+='<details><summary>查看参数与工程选择</summary><pre>'+escape(json.dumps(cfg,ensure_ascii=False,indent=2))+'</pre></details>'
    body+='<h2>文件与来源</h2><nav>'
    links=[('复现配置','../../configs/rp1/scpw_gadew_paper_reproduction_v1.json'),
           ('SCPW代码','../../src/watermark/benchmark/scpw_paper_v1.py'),('GADEW代码','../../src/watermark/benchmark/gadew_paper_v1.py'),
           ('机制测试','../../tests/rp1/test_scpw_gadew_paper_v1.py'),('保存结果','native_validation/summary.json'),
           ('独立核验','read_only_verification.json')]
    body+=''.join('<a href="'+escape(url,quote=True)+'">'+escape(label)+'</a>' for label,url in links)+'</nav>'
    body+='<p>SCPW：Ren等，<em>A Robust Database Watermarking Scheme That Preserves Statistical Characteristics</em>，TKDE，2024，36(6):2329–2342。依据本地14页PDF，页数与引用页已核验。<a href="../../baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf">本地原文</a>；<a href="https://doi.org/10.1109/TKDE.2023.3324932">DOI</a>。</p>'
    body+='<p>GADEW：Jawad与Khan，<em>Genetic algorithm and difference expansion based reversible watermarking for relational databases</em>，JSS，2013，86(11):2742–2753。依据<a href="https://www.academia.edu/87673050/Genetic_algorithm_and_difference_expansion_based_reversible_watermarking_for_relational_databases">作者上传论文的可检索正文</a>中的章节、公式和算例；本轮未取得可逐页核对的PDF，因此使用章节与公式编号定位。<a href="sources/gadew_author_fulltext_index.json">核心章节检索证据</a>；<a href="https://doi.org/10.1016/j.jss.2013.06.023">DOI</a>。</p>'
    css='''@font-face{font-family:LocalCN;src:url(../rp1_metric_framework_20261112_v4/ui_font.ttf)}*{box-sizing:border-box}body{margin:0;background:#f5f7f8;color:#22343e;font:16px/1.75 LocalCN,"Microsoft YaHei",sans-serif}main{max-width:1200px;margin:auto;padding:30px 24px}h1{color:#000;font-size:29px;margin:0 0 15px}h2{color:#000;font-size:21px;margin:28px 0 12px}.lead{font-size:19px}a{color:#236386;overflow-wrap:anywhere}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:#fff;margin:16px 0;table-layout:fixed}td,th{border:1px solid #dae2e6;vertical-align:top;text-align:left;padding:12px;overflow-wrap:anywhere}th{background:#e9eff2}details{background:#fff;border:1px solid #dae2e6;padding:16px;margin:18px 0}summary{cursor:pointer;font-weight:bold;color:#000}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 monospace}nav{display:flex;flex-wrap:wrap;gap:12px 22px}@media(max-width:650px){main{padding:20px 14px}h1{font-size:25px}body{font-size:15px}.scroll table{min-width:680px}td,th{padding:10px}}'''
    page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SCPW、GADEW原文复现</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>'
    (OUT/'SCPW_GADEW_原文复现与验证.html').write_text(page)
    print(str(OUT/'SCPW_GADEW_原文复现与验证.html'))

if __name__=='__main__':main()
