"""Cumulative decision report from frozen results; no experiment execution."""
from pathlib import Path
import csv,html,hashlib,importlib.util,json
from k1_data_adapter import ROOT,write_json
from k1_utility_gate_v1 import utility_gate
from build_k1_extensions_report_v5 import METHODS as OLD_METHODS
OUT=ROOT/'reports/rp1_k1_remaining_20261115_v7'
TITLE='DryBean_HTRU2_剩余算法整批评估结果'
read=lambda p:json.loads(Path(p).read_text())

PENDING=[
 ('RCV','需要真实时间序列','依赖同一实体的目标序列和参照序列；Dry Bean、HTRU2没有这些序列。','K2时序预测；登记真实配对序列','src/watermark/benchmark/recovery_foundations_v1.py'),
 ('Dataset-DWT','需要真实时间序列','小波分解需要有意义的时间顺序；不能把独立样本行当时间。','K2时序预测；按完整序列组织载体','src/watermark/benchmark/coverage4_methods.py'),
 ('Energy-frequency-NN','需要真实时间序列','需要连续时序帧、频域表示及相应水印网络检查点。','K2时序预测；固定帧、训练数据和检查点','src/watermark/benchmark/domain_methods_v5.py'),
 ('SensorStream','需要真实时间序列','依赖真实传感器流及顺序；HTRU2只有汇总统计特征。','时序任务；先拆出独立消息提取接口','src/watermark/benchmark/literature_adapters_v8.py'),
 ('ECGMetadata','需要真实医学波形','原生分段及Hamming编码作用于ECG采样，表格统计量不能替代波形。','原始ECG用途任务；保留原生32信息位与编码','src/watermark/benchmark/literature_adapters_v8.py'),
 ('Biomedical-SVDD','需要真实波形，且来源未闭合','现有版本来自2016伴随稿的适配；与登记论文的等价性、完整同步规则尚未核实。','取得原文规则后，在真实波形任务准入','scripts/rp1/remaining3_v22.py'),
 ('ST-Mark','需要真实空间坐标','依赖稳定空间点、几何签名及参照点；当前两表没有这些坐标。','空间任务；按真实坐标选择载体','src/watermark/benchmark/domain_methods_v5.py'),
 ('DEM-DCT','需要真实地形网格','需要地形栅格与物理空间块；不能将分类表强制变形为地形。','另配地形用途任务；不能直接称作海温方案','src/watermark/benchmark/domain_methods_v5.py'),
 ('TIN-DEM-zero','需要真实地形拓扑','需要TIN节点、三角面和地形关系；当前数据不具备。','地形数据用途任务；核验原生消息恢复','docs/RP1_Benchmark_Method_Registry.md'),
 ('Ontology-guided','缺少领域关系定义','算法依赖任务相关的本体或状态关系；当前两套任务尚未登记这些关系。','先确定真实领域关系和可检查约束','src/watermark/benchmark/coverage4_methods.py'),
 ('SCPW','现有实现需要修正','全文采用密钥与PK选择数值的二进制位置；旧适配只取固定最低位，配对统计对象也未对齐。','按已取得全文修正原生过程，再登记独立版本','baselines_paper/【2024】A Robust Database Watermarking Scheme That Preserves Statistical Characteristics.pdf'),
 ('GADEW','原论文实现依据不足','现有代码是原理原型；原始适应度、位置图和逆变换尚未核实。','补齐原文并完成具体实现核验','scripts/rp1/remaining3_v22.py')]


def table(rows):
    if not rows:return '<p>无。</p>'
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</tbody></table></div>'


def build():
    config=read(ROOT/'configs/rp1/k1_remaining_v7.json')
    names=dict(OLD_METHODS);names.update({m:p['canonical_method'] for m,p in config['numeric_adaptation'].items()})
    rows=[];sources=[]
    for root in ['rp1_k1_watermark_utility_20261114','rp1_k1_qim_grouped_20261114_v2','rp1_k1_extensions_20261115','rp1_k1_extensions_20261115_v5','rp1_k1_remaining_20261115_v7']:
        base=ROOT/'reports'/root
        for r in read(base/'run_summary.json')['conditions']:
            if r.get('method') in names:rows.append((base/r['condition'],r));sources.append(base/r['condition']/'result.json')
    zero={m for m,p in config['numeric_adaptation'].items() if p['zero_watermark']}
    modified=[(p,r) for p,r in rows if r['method'] not in zero]
    formal=[(p,r) for p,r in modified if utility_gate(r)['eligible']]
    excluded=[(p,r) for p,r in modified if not utility_gate(r)['eligible']]
    overview=[]
    for method,label in names.items():
        if method in zero:continue
        items=[r for _,r in modified if r['method']==method];passed=[r for r in items if utility_gate(r)['eligible']]
        values=[v['macro_f1_drop_pp'] for r in passed for v in r['watermark_results'] if v['status']=='completed']
        decision='全部条件进入用途评价' if len(passed)==len(items) else '部分条件进入用途评价' if passed else '无攻击有误码，停止用途评价'
        overview.append({'算法':label,'保护检查条件':len(items),'BER=0且约束通过':len(passed),'不进入用途评价':len(items)-len(passed),'正式分类评分':len(values),'最大宏F1下降（百分点）':f'{max(values):.4f}' if values else '不计算','判断':decision})
    protection=[];scores=[];failures=[];byuse=[];zero_rows=[]
    for path,r in rows:
        rec=r['recovery'];inp=r['input_checks'];iszero=r['method'] in zero
        prefix={'数据集':{'dry_bean':'Dry Bean','htru2':'HTRU2'}[r['dataset']],'算法':names[r['method']],'用途':r['stage'],'强度alpha':'无强度参数' if iszero else f"{r['alpha']:g}"}
        entry={**prefix,'错误位／信息位':f"{rec['errors']}/{rec['information_bits']}",'BER':f"{rec['ber']:.6f}",'实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.9f}",'预算与字段':'通过' if inp['status']=='valid' else '不通过','处理':'数据未改动，复用原始基线' if iszero else '进入用途评价' if utility_gate(r)['eligible'] else '到保护检查为止','来源':str((path/'result.json').relative_to(ROOT))}
        protection.append(entry)
        if iszero:
            zero_rows.append({**prefix,'错误位／信息位':entry['错误位／信息位'],'数据是否改动':'否，逐值核验一致','模型处理':'原始模型和预测复用，无新增拟合／预测','用途结论':'数值输入保持不变；不参与修改型水印的用途优劣排名','辅助信息':'XOR特征掩码' if r['method'].startswith('Cui') else '含原值等价信息的数值字符证书'})
        elif not utility_gate(r)['eligible']:
            reason=('原生图像恢复步骤改变固定消息，最终信息位有误码' if r['method'].startswith(('Zhou','Sard')) else
                    '固定优化预算下最终消息仍有误码' if r['method'].startswith(('Sion','Shehab')) else
                    '原生资格选择／判决未完整恢复消息')
            failures.append({**prefix,'错误位／信息位':entry['错误位／信息位'],'BER':entry['BER'],'原因':reason,'用途评分':'不纳入；旧结果只归档' if not r['method'].endswith('k1-v7') else '未训练、未预测、未评分'})
        else:
            for v in r['watermark_results']:
                if v['status']!='completed':raise ValueError('Incomplete utility result')
                control=next(t for t in r.get('representation_results',[]) if t['family']==v['family']) if r.get('representation_results') else None
                scores.append({**prefix,'模型':v['family'],'原始宏F1':f"{v['original_macro_f1']:.7f}",'水印宏F1':f"{v['metrics']['macro_f1']:.7f}",'宏F1下降（百分点）':f"{v['macro_f1_drop_pp']:.5f}",'转换本身宏F1下降（百分点）':f"{control['macro_f1_drop_pp']:.5f}" if control else '无格转换','水印准确率':f"{v['metrics']['accuracy']:.7f}",'来源':entry['来源']})
    for method,label in names.items():
        if method in zero:continue
        for d in config['datasets']:
            for stage in config['stages']:
                group=[r for _,r in formal if (r['method'],r['dataset'],r['stage'])==(method,d,stage)]
                vals=[v['macro_f1_drop_pp'] for r in group for v in r['watermark_results']]
                byuse.append({'算法':label,'数据集':d,'用途':stage,'纳入alpha':'、'.join(f"{r['alpha']:g}" for r in group) or '无','评分数':len(vals),'宏F1下降范围（百分点）':f'{min(vals):.4f} ～ {max(vals):.4f}' if vals else '不计算'})
    pending=[{'算法':m,'当前判定':state,'具体原因':reason,'后续落点':nextstep} for m,state,reason,nextstep,_ in PENDING]
    registry=read(ROOT/'configs/rp1/benchmark_registry_v1.json')
    excluded_registry=[{'实现记录':r['id'],'排除理由':r['reason']} for r in registry['methods'] if r['status']=='excluded']
    assert len(names)==23 and len(rows)==260 and len(modified)==252 and len(formal)==188 and len(scores)==564 and len(excluded)==64 and len(zero_rows)==8
    tables=[('21种修改型算法',overview),('2种零水印核验',zero_rows),('12种未执行算法',pending),('分数据集与用途',byuse),('260项保护检查',protection),('564项正式分类评分',scores),('64个不纳入用途的条件',failures),('已排除实现记录',excluded_registry)]
    for title,items in tables:
        assert all(all(str(v).strip() for v in row.values()) for row in items)
        with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    verification=read(OUT/'independent_verification.json')
    progress=[{'统计口径':'排除后保留的算法','本轮前':'8／35＝22.9%','本轮后':'23／35＝65.7%','说明':'同一算法的多个实现版本只计一种；做过保护检查不等于所有条件合格。'},
              {'统计口径':'四项核心用途','本轮前':'只有K1形成当前正式结果','本轮后':'K1扩大算法覆盖；K2、K3、K4未按当前协议形成正式整批结果','说明':'历史时序、重建、热浪结果保留；不同协议不改名并入。'},
              {'统计口径':'整体实验的粗略进度','本轮前':'无法用算法覆盖率表示','本轮后':'按七块等权规划，约一成多，尚未达到四分之一','说明':'七块指4项用途＋攻击鲁棒性＋有效容量＋最小保留比例。当前分类接近完成一个工作包；这是规划粗估，不是运行时长或严格条件完成率。'}]
    body=f'<header><h1>Dry Bean、HTRU2：剩余算法整批评估</h1><p class="lead">本轮新增15种实现、164个条件，全部执行结束。累计已测23／35种算法：21种修改数据的算法、2种零水印。剩余12种的任务或实现缺口已逐项列出。</p><p>当前252个修改型保护检查中，188个条件进入用途评价，共564项正式分类评分；64个误码条件不进入用途评价。另有8个零水印注册条件，数据逐值保持不变。</p><nav><a href="{TITLE}.xlsx">下载完整Excel</a> <a href="564项正式分类评分.csv">正式分类评分CSV</a> <a href="independent_verification.json">独立核验记录</a></nav></header>'
    body+='<section><h2>这轮完成了什么</h2><p>新增修改型算法：Sion、Shehab、WATERMILL、Farfoura-PEE、GAHSW、HGW、NSHGW、SDHSW、Medical-CP、Hu2009、Zhou2007、Sardroudi2010、SelfID；新增零水印：Cui–Xu2020、Zhao2024-RSD。13种修改型算法各12个条件，两种零水印各4个注册条件。</p><p>新增99个修改型条件通过前置检查，形成297项分类评分；57个条件有误码，未启动分类模型或转换对照。零水印不随强度重复注册，也不重复训练相同数据。已有8种算法的产物全部复用。</p></section>'
    body+='<section><h2>修改型算法：哪些继续评价用途</h2>'+table(overview)+'<p>每种算法对应2个数据集×2种用途×3档固定强度。按具体条件准入；同算法中合格与误码条件分别保留。最大下降仅用于查看问题，不作跨算法排名：有效条件范围、实际失真、消息长度和辅助信息不同。</p><p>Medical-CP新增3个合格条件均为HTRU2的S2，三档强度各1个。Sion、Shehab、Zhou、Sardroudi本轮各12个条件均有误码；Zhou和Sardroudi保留了原生图像恢复处理，没有为使BER归零关闭这些步骤。</p></section>'
    body+='<section><h2>还没执行的12种：具体卡在哪里</h2>'+table(pending)+'<p>这些算法仍保留在候选清单，未冒充已完成实验，也未因为任务不匹配直接永久排除。SCPW和GADEW需要补齐实现；其余主要需要相应时序、空间、波形或领域关系条件。</p></section>'
    body+='<section><h2>整体进度怎么看</h2>'+table(progress)+'<p>下一批主线应转向已有四任务方案中的时序与空间用途；同时修正SCPW和补齐GADEW来源。地形、ECG等超出当前四任务的数据需求单列，先确定它们是否属于研究范围，不能拿分类表格替代。</p></section>'
    body+='<section><h2>两种用途和统一规则</h2><p>S1：只修改评价输入，原模型和预处理固定。S2：只修改训练特征，用原始标签、已选参数训练一次，在干净评价集评分。宏F1下降以百分点计，负值保留为提高。</p><p>先嵌入、保存重读、原生提取、计算BER并检查约束，通过后才训练或预测。每条件一次；无攻击；不增加外部纠错、CRC或重复编码。SelfID与两种零水印为32原始信息位，其他方法64位；保留论文原生编码。</p><p>GAHSW使用同一记录的真实属性对；HGW使用全部候选单元；Shehab使用全部记录的第一候选字段；Sion最多512个16值组。原生选择规则、格距、搜索预算、完整恢复和辅助信息均在执行前登记。当前结果评价登记的数值适配实现。</p></section>'
    for title,items in tables[1:]:body+='<details><summary>'+html.escape(title)+'</summary>'+table(items)+'</details>'
    body+=f'<section><h2>核验</h2><p>{verification["checks"]}项只读检查通过；独立按保存的信息位重新核算BER，按预测混淆矩阵核算宏F1，检查预算、门控及历史文件哈希。未重新嵌入、拟合或预测。本轮新增分类模型拟合{verification["actual_new_classifier_fits"]}次，原始分类模型重训0次。</p><p><a href="../../configs/rp1/k1_remaining_v7.json">冻结执行配置</a> · <a href="run_summary.json">全部新增条件</a> · <a href="remaining_disposition.json">剩余算法依据</a></p></section>'
    css='''@font-face{font-family:Local;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#202630;font:16px/1.7 Local,"Microsoft YaHei",sans-serif}main{max-width:1380px;margin:auto;padding:28px}header,section,details{background:white;border:1px solid #dde2e7;border-radius:12px;padding:24px;margin-bottom:20px}h1{font-size:28px;margin-top:0}h2{font-size:21px}.lead{font-size:19px}nav{display:flex;gap:20px;flex-wrap:wrap}a{color:#1758a0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dbe1e7;padding:10px 12px;vertical-align:top}th{background:#edf3f9;text-align:left;white-space:nowrap}summary{cursor:pointer;font-weight:bold}details .scroll{margin-top:18px}td{min-width:75px}td:last-child{min-width:180px}@media(max-width:700px){main{padding:12px}header,section,details{padding:16px}h1{font-size:23px}}'''
    (OUT/(TITLE+'.html')).write_text('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+TITLE+'</title><style>'+css+'</style></head><body><main>'+body+'</main></body></html>')
    write_json(OUT/'remaining_disposition.json',dict(reviewed=27,newly_evaluated=15,not_executed=12,items=[dict(method=m,state=s,reason=r,next=n,evidence=e) for m,s,r,n,e in PENDING]))
    summary=dict(status='passed',retained_algorithms=35,evaluated_algorithms=23,algorithm_coverage=23/35,new_algorithms=15,new_conditions=164,new_classifier_scores=297,
        modified_algorithms=21,zero_algorithms=2,modified_protection_conditions=252,formal_utility_conditions=188,formal_utility_scores=564,
        excluded_utility_conditions=64,zero_registration_conditions=8,protection_conditions_all=260,pending_algorithms=12,archived_old_scores=21,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources})
    write_json(OUT/'report_summary.json',summary)
    print({k:v for k,v in summary.items() if k!='source_sha256'})


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':build()
