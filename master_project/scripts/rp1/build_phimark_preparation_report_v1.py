"""Render preparation evidence only; never runs the algorithm or training."""
from pathlib import Path
from html import escape as h
import json
import hashlib

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_phimark_preparation_20261115'
cfg=json.loads((ROOT/'configs/rp1/phimark_preparation_v1.json').read_text())
result=json.loads((OUT/'synthetic/result.json').read_text())
sha=cfg['source_commit']
base=f'https://github.com/jecopeng/PhiMark/blob/{sha}/src/main/java/PhiMark/'

rows=[
 ('总体流程','分区、特征掩码、消息绑定、投票恢复','出版社摘要与章节摘录；watermark.java','高层一致；完整公式尚缺全文核对',base+'watermark.java'),
 ('数值输入','有限float64；.17g转字符串；哈希时将正负0统一为0','原代码直接读取CSV字符串；项目适配规则','明确的工程输入约定；不改变原数组、不标准化、不插补',base+'Data.java#L99'),
 ('字段范围','使用已登记候选字段；标签和ID不参与','原示例硬编码前三列','改为调用方显式传入字段及对应参数；不照搬示例列号',base+'Data.java#L66'),
 ('哈希表示','每个MD5字节转十六进制时不补前导0，再拼接转整数','Util.java 24–34','原样保留；Python与Java比较通过；不能当作标准MD5整数转换',base+'Util.java#L24'),
 ('选择与分区','H(value+SK1) mod e筛选；二次哈希映射到m个分区','watermark.java 172–191','原样保留；分区计数与Java一致',base+'watermark.java#L172'),
 ('掩码与绑定','分区内哈希命中位置置1；与L位消息异或','watermark.java 251–287','原样保留；全部登记码与Java一致',base+'watermark.java#L251'),
 ('GA目标与范围','abs(U−m·e·L·ln2)；m∈[1,1000)，e∈[1,100)','genetics.java；Jenetics 4.3.0源码','目标、范围、算子默认值及停止规则保留；设置固定种子和串行执行',base+'genetics.java#L36'),
 ('不适用字段','目标偏差大于U×2.5%时不使用该字段','genetics.java淘汰分支','逐列返回决策及字段名，避免原代码删除列表后len/name索引错位',base+'genetics.java#L79'),
 ('最终信息位','每分区恢复L位，跨分区多数投票，平票取1','watermark.java 302–336','原生结果保留；不将原生判决位替换为擦除',base+'watermark.java#L302'),
 ('缺列与空分区','缺失列及其登记码跳过；空分区仍参与原生流程','Data.java缺列分支；getMaskCode','空掩码对应登记码等于消息，单列诊断；所有列缺失时保留原生全1输出',base+'Data.java#L180'),
 ('提取与评分','提取器仅接收数据、字段、两把密钥、登记码及长度','decodeWatermark不接收消息；decode示例入口读消息评分','已分离；原始消息仅在独立评分文件中',base+'watermark.java#L95'),
 ('辅助文件格式','每个分区L位登记码，以hex存储；参数及字段名写入JSON','原示例以字符打包，还混存密钥和消息','改存储封装，不改登记码；密钥另存，记录实际字节数',base+'Util.java#L195'),
]
alignment=[dict(topic=a,rule=b,source=c,disposition=d,url=e) for a,b,c,d,e in rows]
(OUT/'source_alignment.json').write_text(json.dumps(alignment,ensure_ascii=False,indent=2)+'\n')
protected=json.loads((OUT/'protected_inputs.json').read_text())
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==s for p,s in protected.items())
tests=json.loads((OUT/'unit_test_result.json').read_text())
audit=dict(status='PASS',historical_inputs_unchanged=len(protected),unit_tests=tests['tests'],
           synthetic_checks=result['checks'],new_dataset_experiments=0,new_classification_fits=0,
           current_registry_unchanged=True,paper_fulltext_obtained=False)
(OUT/'verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')

table=''.join(f'<tr><th>{h(a)}</th><td>{h(b)}</td><td><a href="{h(e)}">{h(c)}</a></td><td>{h(d)}</td></tr>' for a,b,c,d,e in rows)
ga=''.join(f'<tr><th>{r["column"]}</th><td>{r["distinct_values"]}</td><td>{r["m"]}</td><td>{r["e"]}</td><td>{r["generations"]}</td><td>{r["seed"]}</td><td>{r["objective"]:.6f} ≤ {r["threshold"]:.6f}</td></tr>' for r in result['ga_columns'])
html=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PhiMark接入准备与验证</title><style>
body{{font:16px/1.75 "Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#192637;background:#f5f7fa;margin:0}}main{{max-width:1160px;margin:auto;padding:28px 22px 60px}}h1,h2{{color:#111}}h1{{font-size:28px}}h2{{font-size:21px;margin-top:30px}}a{{color:#175c98;overflow-wrap:anywhere}}.lead{{padding:18px 23px;background:white;border-left:5px solid #1e7393}}table{{width:100%;border-collapse:collapse;background:white;margin:14px 0}}td,th{{border:1px solid #d7e0e9;padding:11px;text-align:left;vertical-align:top}}thead{{background:#eaf1f7}}.scroll{{overflow:auto}}details{{background:white;border:1px solid #d7e0e9;border-radius:6px;margin:14px 0;padding:14px 18px}}summary{{cursor:pointer;font-weight:600}}.meta{{font-size:14px;color:#536276}}code,pre{{overflow-wrap:anywhere;white-space:pre-wrap}}li{{margin:8px 0}}@media(max-width:650px){{main{{padding:16px 12px}}table{{min-width:660px}}}}</style></head><body><main>
<h1>PhiMark接入准备与验证</h1><p class="meta">2026-11-15 · PhiMark-source-v1 · 冻结公开源码：{sha[:12]}</p>
<div class="lead"><strong>源码适配、输入规则和独立提取接口已完成，合成验证通过。</strong>
<p>在一次2048行×2列的合成验证中，32位消息的BER为0，数据数值逐值不变。Python适配的分区、登记码、提取位均与Java原实现一致，14项接口与边界测试通过。</p>
<p><strong>尚缺论文全文对应。</strong>出版社接口只返回题录元数据，没有正文。目前完成的是固定公开源码复现，不能标为已完成论文全部公式核对。本轮未启动Dry Bean、HTRU2实验，当前零水印已测数量仍为2。</p></div>
<h2>已经可以明确的决策</h2><table><thead><tr><th>问题</th><th>当前答案</th></tr></thead><tbody>
<tr><th>是否修改数据？</th><td>不修改。数值仅转换成稳定字符串用于哈希，不写回数据，不做精度量化或标准化。</td></tr>
<tr><th>是否用水印数据训练？</th><td>不需要新增分类训练。S1对原始test注册，S2对原始train注册；确认消息恢复和数据不变后，复用原始模型及预测。</td></tr>
<tr><th>能否采用统一BER？</th><td>可以。提取接口独立输出32个最终信息位；原始消息只交给现有独立评分器，分母固定为32。</td></tr>
<tr><th>能否直接进入真实数据比较？</th><td>尚未进入执行名单。先补齐全文核对，明确源码细节与论文的对应，再冻结Dry Bean/HTRU2各S1/S2四个注册条件。</td></tr>
<tr><th>下一步需要增加指标吗？</th><td>不需要。继续使用既定BER及数据不变检查；辅助信息内容和大小作为算法依赖说明。</td></tr>
</tbody></table>
<h2>辅助信息已经分开</h2><table><thead><tr><th>保存位置</th><th>保存什么</th><th>本次合成验证</th></tr></thead><tbody>
<tr><th>提取登记文件</th><td>实现版本、输入编码、消息长度、字段与m/e、每分区登记码；无原始数值、无直接消息字段、无密钥字段。</td><td>{result['certificate_file_bytes']} B；其中登记码净载荷{result['net_code_bytes']} B。</td></tr>
<tr><th>密钥文件</th><td>SK1与SK2。实际应用单独保管；本次使用公开合成测试密钥。</td><td>{result['credentials_file_bytes']} B，单列计算。</td></tr>
<tr><th>评分文件</th><td>原始32位消息；提取函数不读取。</td><td>仅独立评分使用，不计为接收端必要登记码。</td></tr>
</tbody></table>
<p>原生空分区掩码为0，登记码会等于消息。这一性质保留并单独记录；不能因为删除了消息字段就宣称辅助信息不可能包含消息。本次合成数据的空分区数为<strong>{result['empty_partitions']}</strong>。此处不新增误接受率指标。</p>
<h2>实现与配置</h2><ul>
<li><a href="../../src/watermark/benchmark/phimark_source_v1.py">核心适配</a>：哈希、分区、登记、独立提取、固定参数搜索。</li>
<li><a href="../../scripts/rp1/k1_phimark_adapter_v1.py">K1适配接口</a>：沿用已有根密钥与前32个消息信息位，显式派生两把原生密钥。</li>
<li><a href="../../configs/rp1/phimark_preparation_v1.json">输入与参数规则</a>：登记候选字段、GA预算、S1/S2含义和辅助信息边界。</li>
<li><a href="../../scripts/rp1/phimark/SourceBridge.java">Java对照与GA桥接</a>：调用冻结原生核心；GA采用固定Jenetics 4.3.0，保持原目标及默认算子。</li></ul>
<details><summary>源码与论文对应：已核实内容和工程处理</summary>
<p><a href="https://doi.org/10.1016/j.ipm.2026.104782">论文</a>目前可读摘要与章节摘录；<a href="https://github.com/jecopeng/PhiMark">公开项目</a>源码已冻结。下表不为未取得的论文正文编造公式号。<a href="literature_retrieval.json">全文获取记录</a>。</p><div class="scroll"><table><thead><tr><th>环节</th><th>规则</th><th>证据</th><th>处理</th></tr></thead><tbody>{table}</tbody></table></div>
<p>GA种群50，最多100000代；TournamentSelector(3)、交叉概率0.2、变异概率0.15、后代比例0.6、最大个体年龄70，均来自指定版本默认值。随机种子与串行执行是本项目的可复现设置；逐列返回结果修正了原示例淘汰字段后索引不同步的问题。未按BER调整参数或重选字段。</p></details>
<details><summary>合成验证结果与一次执行记录</summary>
<p>数据固定生成：A=i/8−128；B=((i×13) mod 1536)/4−100；i=0…2047。先执行一次参数搜索与注册，再保存重读、独立提取、评分；Java对照使用同一组已选参数，不重复GA、不估计成功概率。</p>
<div class="scroll"><table><thead><tr><th>字段</th><th>不同值数</th><th>m</th><th>e</th><th>代数</th><th>固定种子</th><th>目标偏差 / 上限</th></tr></thead><tbody>{ga}</tbody></table></div>
<p>误码0/32；CSV读写前后值相同；改动单元0；Java登记码与提取位一致。14项测试覆盖哈希字节表示、分区、真实消息隔离、字段与记录重排、缺列、原生平票、空分区、非有限数拒绝、登记文件格式和BER擦除计分。</p>
<p><a href="synthetic/result.json">保存结果</a> · <a href="synthetic/started.json">单次执行与源码哈希</a> · <a href="unit_test_result.json">测试记录</a> · <a href="verification.json">只读核验</a>。{len(protected)}个历史受保护输入文件哈希未变；统一准入名单和当前实验入口未改写。</p></details>
<details><summary>维护命令：默认只读检查</summary><pre>.venv-rp1-k1/bin/python scripts/rp1/run_phimark_preparation_v1.py</pre><p>此命令只验证配置、源码、依赖和保存文件。合成验证已执行，排他标记会阻止再次启动同一条件。该入口没有真实数据集运行选项。</p>
<p>Java运行时用本机OpenJDK 8；四个原始Java文件未改动，数值路径已编译验证。公开README建议JDK 11以上，原pom目标为Java 8；本轮登记实际环境，不把README环境要求与实测环境混写。</p></details>
<details><summary>交付记录</summary><p>任务：PhiMark源码接入准备。输入：冻结公开源码、出版社题录与摘要、既有K1规则。产出：独立接口、配置、合成验证、对照与核验记录。原始实验重跑0，新增分类拟合0，真实数据实验0。未完成项：论文完整正文与公式对应。此项保留在接入状态中，不计为已准入或已测算法。</p></details>
</main></body></html>'''
(OUT/'PhiMark接入准备与验证.html').write_text(html,encoding='utf-8')
print(OUT/'PhiMark接入准备与验证.html')
