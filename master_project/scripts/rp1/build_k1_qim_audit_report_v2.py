"""Build current QIM results and the algorithm-by-algorithm adapter audit."""
from pathlib import Path
import csv
import html
import importlib.util
import json
import zipfile
import xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_k1_qim_grouped_20261114_v2'
TITLE='QIM修正与算法检查'
AUDIT='水印算法适配检查'


def build():
    read=lambda p:json.loads(Path(p).read_text());e=html.escape
    summary=read(OUT/'run_summary.json');audit=read(OUT/'algorithm_adapter_audit.json')
    verification=read(OUT/'independent_verification.json')
    old=ROOT/'reports/rp1_k1_watermark_utility_20261114'
    first=read(old/'run_summary.json');new=summary['conditions']
    retained=[r for r in first['conditions'] if r['method']=='Li-T-lattice64']
    records=new+retained
    names={'dry_bean':'Dry Bean','htru2':'HTRU2'};stage={'S1':'固定模型读取水印数据','S2':'水印数据训练'}
    methods={'QIM-grouped64-v2':'QIM（修正分组版）','Li-T-lattice64':'Li-T（复用首批结果）'}
    def table(rows):
        if not rows:return '<p>无记录。</p>'
        def cell(k,v):
            if k in ['代码证据','原文']:
                return '<a href="../../'+e(str(v),quote=True)+'">'+e(Path(v).name)+'</a>'
            return e(str(v))
        return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>'for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+cell(k,v)+'</td>'for k,v in r.items())+'</tr>'for r in rows)+'</tbody></table></div>'
    css="""@font-face{font-family:doc;src:url('../rp1_metric_framework_20261112_v4/ui_font.ttf')}*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#26333e;font:16px/1.8 doc,'Microsoft YaHei',sans-serif}main{max-width:1320px;margin:auto;padding:22px}header,section,details{background:#fff;border:1px solid #dbe2e8;border-radius:8px;padding:24px;margin-bottom:20px}h1,h2{color:#000}h1{font-size:27px}h2{font-size:21px}.lead{background:#edf4f8;border-left:4px solid #386e8f;padding:16px;font-weight:600}a,summary{color:#225f86}nav{display:flex;gap:20px;flex-wrap:wrap}table{width:100%;border-collapse:collapse;font-size:14px;table-layout:fixed}th,td{border:1px solid #dce3e8;padding:9px;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf3f7}tbody tr:nth-child(even){background:#fafbfc}.scroll{overflow:auto;margin:14px 0}details section{border:0;margin:0;padding:16px 0}summary{font-weight:bold;cursor:pointer}.wide table{min-width:1200px}li{overflow-wrap:anywhere}.muted{color:#58666f}@media(max-width:700px){main{padding:8px}header,section,details{padding:14px}h1{font-size:23px}table{min-width:780px}}@media print{nav{display:none}main{padding:0;max-width:none}body{background:white}tr{break-inside:avoid}@page{size:A3 landscape;margin:12mm}}"""
    script="""<script>function reveal(){const e=document.getElementById(location.hash.slice(1));if(!e)return;for(let p=e;p;p=p.parentElement)if(p.tagName==='DETAILS')p.open=true;e.scrollIntoView()}addEventListener('hashchange',reveal);if(location.hash)reveal();addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>{d.dataset.wasOpen=d.open;d.open=true}));addEventListener('afterprint',()=>document.querySelectorAll('details').forEach(d=>d.open=d.dataset.wasOpen==='true'));</script>"""
    def page(title,body):return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+css+'</style></head><body><main>'+body+'</main>'+script+'</body></html>'
    coverage=[];comparison=[];protection=[];scores=[];conclusions=[];native=[]
    for d in names:
        for s in stage:
            group=[r for r in new if r['dataset']==d and r['stage']==s];r=group[0];i=r['input_checks']
            coverage.append({'数据集':names[d],'用途':s,'记录数':str(i['carrier_rows']),'全部特征单元':str(i['total_cells']),
                             '候选列数':str(i['candidate_features']),'候选／参与嵌入单元':str(i['candidate_cells']),
                             '消息组数':str(r['embedding']['message_groups']),
                             '每组单元数':f"{min(r['embedding']['group_sizes'])}–{max(r['embedding']['group_sizes'])}"})
            values=[v['input_checks']['modified_cells']for v in group]
            comparison.append({'数据集':names[d],'用途':s,'旧QIM参与单元':'64','修正版参与单元':str(i['candidate_cells']),
                               '修正版实际修改单元':str(min(values)) if min(values)==max(values) else f'{min(values)}–{max(values)}',
                               '相同条件':'消息、密钥、划分、候选列、预算和模型参数'})
    for r in records:
        d,m,s=r['dataset'],r['method'],r['stage'];dest=OUT/r['condition'] if m=='QIM-grouped64-v2' else old/r['condition']
        inp=r['input_checks'];cfg=read(ROOT/'configs/rp1/k1_watermark_utility_v1.json')['datasets'][d]
        ids=np.load(dest/'watermarked/row_ids.npy');total=inp['total_cells'];candidate=len(ids)*len(cfg['mutable_indices'])
        if m=='QIM-grouped64-v2':selected=r['embedding']['selected_scalar_cells'];embed_changed=inp['modified_cells']
        else:
            selected=sum(r['embedding']['votes_per_bit'])
            embed_changed=int(np.count_nonzero(np.load(dest/'watermarked/proposal.npy')-np.load(dest/'representation_control/proposal.npy')))
        pref={'数据集':names[d],'算法':methods[m],'用途':s,'预算／训练标准差':f"{r['alpha']*100:g}%"}
        protection.append({**pref,'BER':f"{r['recovery']['ber']:.4f}",'误码／信息位':f"{r['recovery']['errors']}/64",
                           '全部单元':str(total),'候选单元':str(candidate),'嵌入选择单元':str(selected),
                           '嵌入实际修改单元':str(embed_changed),'含表示转换的总修改单元':str(inp['modified_cells']),
                           '实际NRMSE':f"{inp['nrmse_all_fields_train_sd']:.7f}",'输入／预算检查':inp['status']})
        for v in r['watermark_results']:
            assert v['status']=='completed'
            scores.append({**pref,'模型':v['family'],'原始宏F1（%）':f"{v['original_macro_f1']*100:.4f}",
                           '水印宏F1（%）':f"{v['metrics']['macro_f1']*100:.4f}",'宏F1下降（百分点）':f"{v['macro_f1_drop_pp']:.4f}",
                           '准确率下降（百分点）':f"{v['accuracy_drop_pp']:.4f}",
                           '预测类别变化（%）':f"{v['prediction_change_percent']:.4f}" if s=='S1' else 'S2仅比较任务性能',
                           '结果来源':'本轮修正版' if m=='QIM-grouped64-v2' else '首批已保存结果'})
    for d in names:
        for m in methods:
            for s in stage:
                group=[(r,v)for r in records if r['dataset']==d and r['method']==m and r['stage']==s for v in r['watermark_results']]
                values=[v['macro_f1_drop_pp']for r,v in group];worst=max(group,key=lambda x:x[1]['macro_f1_drop_pp'])
                conclusions.append({'数据集':names[d],'算法':methods[m],'用途':stage[s],
                                    '宏F1下降范围（百分点）':f'{min(values):.4f} ～ {max(values):.4f}',
                                    '范围上端条件示例':f"{worst[1]['family']}；预算{worst[0]['alpha']*100:g}%训练标准差",
                                    '比较数':'9'})
    stages=[{'用途':'S1','修改数据':'测试集候选特征','模型处理':'原始模型及预处理器保持固定','评价参照':'同一测试集原始标签和已保存预测'},
            {'用途':'S2','修改数据':'训练集候选特征','模型处理':'沿用原始开发集选定参数，训练一次','评价参照':'在干净测试集评分，与原始模型结果比较'}]
    flow=[{'步骤':'嵌入分组','修正版QIM':'候选单元按固定密钥排序，均衡分成64组；每组对应一位原始消息'},
          {'步骤':'组内嵌入','修正版QIM':'组内全部单元采用该消息位对应的量化陪集；每列半周期仍按原始train标准差确定'},
          {'步骤':'提取汇聚','修正版QIM':'重建分组，汇聚组内归一化距离分数；不接收原始数据或真值消息'},
          {'步骤':'BER评分','修正版QIM':'最终64位与原消息比较；原生擦除位计误码；不加CRC或额外消息纠错帧'}]
    worst=max((v for r in new for v in r['watermark_results']),key=lambda v:v['macro_f1_drop_pp'])
    body='<header><p class="muted">研究内容二 · 2026-11-14 · 修正版v2</p><h1>QIM修正与其他水印算法检查</h1><p class="lead">QIM已恢复载体分组和组内提取汇聚，12个新条件全部完成，BER均为0。Li-T原有12个条件经机制与保存产物核查，继续使用，没有重跑。</p><p>修正版QIM完成36项分类比较，宏F1最大下降为<strong>'+f"{worst['macro_f1_drop_pp']:.4f}"+'个百分点</strong>。其他算法的检查发现主输出选择、存在性接口、载体上限和外部投影等问题，处理清单已列出。</p><nav><a href="#coverage">覆盖修正</a><a href="#scores">用途结论</a><a href="'+AUDIT+'.html">35个算法接口检查</a><a href="#details">完整分数</a><a href="'+TITLE+'.xlsx">下载Excel</a></nav></header>'
    body+='<section id="coverage"><h2>QIM已不再只修改64个单元</h2>'+table(comparison)+'<p>64是消息长度和消息组数。参与嵌入单元由本次载体的记录数和登记候选列决定。全部单元包含未登记修改的特征；候选单元才是本轮允许嵌入的范围。</p>'+table(coverage)+'</section>'
    body+='<section><h2>两种用途与修正流程</h2>'+table(stages)+table(flow)+'<p>修正版沿用首批的消息、密钥、三个强度、列约束和模型参数，仅改变QIM的分组覆盖与提取汇聚。每个新条件一次，原始模型不重训，Li-T不重跑；旧QIM保留为稀疏诊断。</p></section>'
    body+='<section id="scores"><h2>当前可用的分类用途结果</h2><p>下降＝原始宏F1−水印宏F1；负值表示本次分数上升。范围来自三个强度和三个模型，不是重复试验区间。QIM和Li-T各自保留自身载体机制，不按这一张表直接排名。</p>'+table(conclusions)+'</section>'
    body+='<section><h2>其他算法：发现了什么</h2>'+table(audit['findings'])+'<p>本轮检查覆盖历史数值型清单34个接口及Li-T，共35个。QIM和Li-T核对执行链；ATBaM、ECG和Zhou补查相关原文。其余为代码入口与适配链检查，未进行新的数据集实验。</p><a href="'+AUDIT+'.html">查看逐算法结论、代码证据和原文位置</a></section>'
    body+='<details id="details" class="wide"><summary>展开：保护核验、72项当前用途分数与证据</summary><section><h2>载体与无攻击BER</h2><p>Li-T“嵌入实际修改单元”相对仅精度转换对照统计；“总修改单元”相对原始输入统计，两项分开，避免把表示转换全部算成水印写入。</p>'+table(protection)+'</section>'
    for d in names:
        body+='<section><h2>'+names[d]+'完整分数</h2>'+table([r for r in scores if r['数据集']==names[d]])+'</section>'
    body+='<section><h2>复核记录</h2><p>修正版独立检查'+str(verification['checks'])+'项通过：36项分数、12份提取结果、18次新训练的记录及输入来源。复核只读取保存产物，没有重复训练或预测。</p><ul>'
    for p,label in [('run_manifest.json','修正版运行前冻结配置与哈希'),('run_summary.json','修正版全部结果'),('independent_verification.json','修正版独立复核'),('algorithm_adapter_audit.json','35个接口检查与Li-T保存产物复核'),('../../configs/rp1/k1_qim_grouped_v2.json','修正版实验配置'),('../../scripts/rp1/k1_qim_grouped_v2.py','修正版嵌入与提取代码'),('../rp1_k1_watermark_utility_20261114/DryBean_HTRU2_水印用途实验结果.html','首批历史结果（旧QIM仅作诊断）')]:
        body+='<li><a href="'+e(p,quote=True)+'">'+label+'</a></li>'
    body+='</ul></section></details>'
    (OUT/(TITLE+'.html')).write_text(__import__('k1_execution_notice').add_execution_notice(page(TITLE,body)))
    abody='<header><h1>水印算法适配检查</h1><p class="lead">共同规则统一评价接口与最终消息BER；分组、选点、原生编码、恢复和判决方式由各算法自身决定。</p><p>'+e(audit['scope'])+'。</p><nav><a href="'+TITLE+'.html">返回QIM修正结果</a><a href="#findings">主要问题</a><a href="#inventory">逐算法处理</a><a href="#sources">原文核对</a></nav></header>'
    abody+='<section id="findings"><h2>需要处理的六类问题</h2>'+table(audit['findings'])+'</section><section><h2>本轮Li-T检查结论</h2><p>按论文§2.1–2.2核对H1/H2、位置、掩码、消息索引和投票阈值。12份保存产物逐条独立重建提取结果：每条记录贡献一次提取证据，每位由多条记录支持；未发现QIM式载体分组删减。连续数值的整数格转换、候选列和稳定公开行身份仍是本项目适配。</p></section>'
    abody+='<details id="inventory"><summary>展开35个算法接口的处理清单</summary>'+table(audit['methods'])+'</details>'
    abody+='<section id="sources"><h2>本轮直接核对的原文</h2>'+table(audit['sources'])+'<p>ATBaM合成反例：构造一个有实际观测、票数相等的消息组；统一bits输出擦除，原生paper_bits输出1，产生一位差异。该检查未使用真实数据集或重新开展水印实验。</p><p>ECG原文明确包含Hamming(7,4)，Zhou原文明确包含BCH(7,4)，应保留。旧报告引用的image_payload_v4机制对照文档当前缺失，原PDF仍在；新接入需补回证据对应，不能把旧“已检查”标签当成完整复现认证。</p></section>'
    (OUT/(AUDIT+'.html')).write_text(__import__('k1_execution_notice').add_execution_notice(page(AUDIT,abody)))
    tables=[('当前用途结果',conclusions),('QIM覆盖修正',coverage),('旧新QIM覆盖',comparison),('保护核验',protection),('当前72项评分',scores),('算法主要问题',audit['findings']),('35个接口处理',audit['methods']),('原文核对',audit['sources']),('两种用途',stages),('QIM修正流程',flow)]
    for title,rows in tables:
        assert rows and all(str(v).strip()for r in rows for v in r.values())
        with (OUT/(title+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    spec=importlib.util.spec_from_file_location('metric_doc',ROOT/'scripts/rp1/build_metric_framework_v4.py');lib=importlib.util.module_from_spec(spec);spec.loader.exec_module(lib);lib.OUT=OUT
    lib.make_workbook(tables,filename=TITLE+'.xlsx',verification='workbook_verification.json')
    ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(OUT/(TITLE+'.xlsx')) as z:
        for i,(title,rows) in enumerate(tables,1):
            sh=ET.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
            back=[[''.join(cell.itertext())for cell in row.findall('s:c/s:is',ns)]for row in sh.findall('s:sheetData/s:row',ns)]
            assert back==[list(rows[0])]+[list(r.values())for r in rows],title
    (OUT/'report_verification.json').write_text(json.dumps({'status':'passed','sheets':len(tables),'rows':{k:len(v)for k,v in tables},'empty_cells':0,'xlsx_matches_source':True},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'report':str(OUT/(TITLE+'.html')),'audit':str(OUT/(AUDIT+'.html')),'current_scores':len(scores),'audited_interfaces':len(audit['methods'])},ensure_ascii=False))


if __name__=='__main__':build()
