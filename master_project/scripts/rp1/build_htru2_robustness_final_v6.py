"""Publish the closed fixed-configuration HTRU2 comparison from saved results."""
import copy,csv,hashlib,html,json,os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_farfoura_robustness_20261115_v2';OLD=ROOT/'reports/rp1_qns_deletion_reextraction_20261115_v5'
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def rel(p):return str(Path(p).relative_to(ROOT))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def link(p,label):return '<a href="'+html.escape(os.path.relpath(ROOT/p,OUT),quote=True)+'">'+html.escape(label)+'</a>'
def table(rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table></div>'
assert read(OUT/'verification.json')['status']=='PASS' and read(OUT/'completion.json')['attacks_completed']==19
for p,h in read(OUT/'result_manifest.json')['files'].items():assert sha(ROOT/p)==h,p
original=read(OLD/'main_results.json');main=copy.deepcopy(original);baseline=read(OUT/'baseline/result.json');archived=[];comparison=[]
for r in main:
 if r['method']!='Farfoura-PEE-k1-v7':continue
 archived.append(copy.deepcopy(r));p=OUT/('baseline' if r['attack']=='baseline' else 'conditions/'+f'{r["attack"]}_{r["level"]:g}')/'result.json';new=read(p)
 comparison.append({'攻击':r['attack'],'强度':r['level'],'旧适配BER':r['recovery']['ber'],'新配置BER':new['recovery']['ber'],'新误码位数':new['recovery']['errors'],'新擦除位数':new['recovery']['erasures_counted_as_errors']})
 r.update(method='Farfoura-rowwise64-v2',recovery=new['recovery'],source=rel(p),origin='new_fixed_rowwise_profile',previous_profile_source=r['source'])
assert len(archived)==20 and len(main)==380 and sum(a==b for a,b in zip(main,original))==360
assert len({r['method'] for r in main})==19
assert sum(r['attack']!='baseline' for r in main)==361
dump(OUT/'main_results.json',main);dump(OUT/'archived_farfoura_v7_results.json',archived);dump(OUT/'profile_comparison.json',comparison)
delete=[]
for level in [.1,.3,.5,.7,.9]:
 p=OUT/'conditions'/f'delete_random_{level:g}';r=read(p/'result.json');n=read(p/'native.json');s=n['support_per_bit']
 delete.append({'删除比例':f'{level:.0%}','剩余记录':r['remaining_records'],'有效载体':n['received_carriers'],'有票位数':64-n['missing_bits'],'无票位数':n['missing_bits'],'每位票数':f'{min(s)}—{max(s)}','BER':r['recovery']['ber']})
display=read(OLD/'display_summary.json')
display['summary'][0]={'攻击':'随机删除','已有结论':'删90%后7种64位修改型完整恢复：Li-T、QIM、ATBaM、Li2005、Gort2017、Hu2009、SCPW。32位SelfID和零水印PhiMark也为0，分开列示。','关键解释':'Farfoura新配置仅一记录一属性，删90%剩65票覆盖38位，BER=26/64=0.40625；高覆盖配置结合实际失真与辅助信息解释。'}
display['summary'][1]['关键解释']='Farfoura新配置在最小噪声0.001即BER=0.46875；删除保留幸存数值，而噪声直接改动承载位。CuiXu特征退化单列。'
display['summary'][2]['关键解释']='量化曲线非单调；Farfoura新配置0.001时BER=0、0.002时为0.515625。保留逐档结果，不用单一失效阈值概括。'
for r in display['deletion']:
 if r['算法']=='Farfoura-PEE':
  r['算法']='Farfoura（逐记录v2）'
  for level in [.1,.3,.5,.7,.9]:r[f'删{int(level*100)}%']=next(x['recovery']['ber'] for x in main if x['method']=='Farfoura-rowwise64-v2' and x['attack']=='delete_random' and x['level']==level)
  r['使用结论']='原文记录/属性选择已修正；γ=1，整数格和预算资格适配保留'
display['findings'].insert(0,{'问题':'Farfoura载体选择已修正','判断':'每记录最多一处，640有效载体；无攻击BER=0，19项攻击完成。旧3858载体的版本退出当前主比较，保留历史适配证据。','后续处理':'使用新配置，不再追加参数或重跑。本次未运行该版本的分类用途评价。','依据':'baseline/result.json；conditions/*/result.json；configs/rp1/farfoura_robustness_v2.json'})
display['findings'].append({'问题':'高覆盖配置的结论范围','判断':'QIM、ATBaM、Gort的高冗余配置保留；不同方法α相同而实际失真、有效证据、辅助存储不同。','后续处理':'本轮固定配置比较完成。需要研究参数影响时另立协议；不为了出现误码修改当前配置。','依据':'reports/rp1_htru2_parameter_audit_20261115_v1/HTRU2_参数与冗余审查.html'})
display.update(new_experiments=20,new_attack_conditions=19,new_baseline_conditions=1,unchanged_attack_scores=342,baseline_references=19,baseline_new=1,baseline_reused=18,archived_farfoura_attack_scores=19,round_status='fixed-configuration comparison completed',original_paper_full_reproduction=False)
dump(OUT/'display_summary.json',display)
retention=[]
for method in dict.fromkeys(r['method'] for r in main):
 rr=[r for r in main if r['method']==method and r['attack'] in ['baseline','delete_random']]
 retention.append(dict(method=method,information_bits=rr[0]['information_bits'],minimum_tested_retained_fraction=min(r['actual_retained_fraction'] for r in rr if r['recovery']['ber']==0),scope='HTRU2; only0/10/30/50/70/90% random deletion; not continuous crop',BER_by_deleted_fraction={str(r['level']):r['recovery']['ber'] for r in rr}))
dump(OUT/'minimum_retention_main.json',retention)
flat=[{'算法版本':r['method'],'类型':'零水印' if r['zero'] else '修改型','信息位':r['information_bits'],'攻击':r['attack'],'强度':r['level'],'实际保留比例':r['actual_retained_fraction'],'误码数':r['recovery']['errors'],'BER':r['recovery']['ber'],'擦除数':r['recovery']['erasures_counted_as_errors'],'结果来源':r['source']} for r in main]
with (OUT/'HTRU2_最终鲁棒性明细.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
wb=Workbook();wb.remove(wb.active)
for name,rows in [('本轮结论',display['summary']),('Farfoura删除',delete),('Farfoura两版对照',comparison),('全部删除BER',display['deletion']),('全部结果',flat),('解释与处理',display['findings'])]:
 ws=wb.create_sheet(name);ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for cells in ws:
  for c in cells:c.alignment=Alignment(vertical='top',wrap_text=True);c.font=Font(name='微软雅黑',size=11)
 for c in ws[1]:c.fill=PatternFill('solid',fgColor='E6EFF5');c.font=Font(name='微软雅黑',size=11,bold=True)
 for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=44 if len(rows[0])<=4 else 22
 for i in range(2,ws.max_row+1):ws.row_dimensions[i].height=105 if name=='解释与处理' else 80 if name=='本轮结论' else 42
wb.save(OUT/'HTRU2_鲁棒性最终汇总.xlsx')
css='body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#24323f;background:#f4f6f8;margin:0}main{max-width:1320px;margin:auto;padding:28px}header,section,details{background:white;border:1px solid #dce3e9;border-radius:8px;padding:23px;margin-bottom:20px}h1,h2{color:#111}h1{margin-top:0}.lead{font-size:19px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{border:1px solid #dce3e9;padding:10px;text-align:left;vertical-align:top}th{background:#eaf1f6}.scroll{overflow:auto}summary{font-weight:bold;cursor:pointer}a{color:#175e91}nav{display:flex;gap:20px;flex-wrap:wrap}img{width:100%}'
body='<header><h1>HTRU2固定配置鲁棒性比较已完成</h1><p class="lead">QIM、NSHGW删除定位已修正；Farfoura已按原文恢复每记录一个属性的选择流程，并完成新配置的无攻击检查和19项攻击。当前比较为19种方法、361项攻击评分及19项无攻击基线。</p><p>本次新增1次嵌入、1次无攻击提取和19次攻击提取。其余18种方法全部复用，旧结果完整保留，无新训练或用途评分。</p><nav>'+link(rel(OUT/'HTRU2_鲁棒性最终汇总.xlsx'),'下载Excel')+link(rel(OUT/'HTRU2_最终鲁棒性明细.csv'),'逐条件CSV')+link(rel(OUT/'verification.json'),'单次运行核验')+'</nav></header>'
body+='<section><h2>Farfoura新配置的删除结果</h2>'+table(delete)+'<p>有效载体由旧适配的3858个降为640个，每条记录最多一处。删除90%后剩65票，只覆盖38位；26个无票位按误码计入，得到BER=0.40625。有票位均正确，无冲突或平票。</p><p>无攻击BER=0，预算和固定字段检查通过。实际NRMSE='+f'{baseline["budget"]["nrmse"]:.8f}'+'，接收辅助JSON为12358字节，只含资格ID、字段与规则，不含原始数值或真实消息；无需完整原始ID清单。全部数值修改数21480包含6列整数格转换，不等于640个有效载体。</p></section>'
body+='<section><h2>三类攻击结论</h2>'+table(display['summary'])+'</section><section><h2>当前19种方法的删除BER</h2>'+table(display['deletion'])+'</section>'
body+='<section><h2>本轮如何收尾</h2><p>现有结果用于比较HTRU2上的固定实现配置。QIM、ATBaM、Gort保留高覆盖标识，实际失真与辅助信息并列解释；CuiXu特征退化、Zhao长度限制单列。本轮不增加95%—99%删除、不扫描参数、不补重复种子。</p><p>Farfoura新版本只完成保护评价，未运行分类用途。现有分类用途分数仍来自旧本地适配，不能与新版本鲁棒性分数拼成同一配置的综合结论。参数影响研究及新版本用途评价另行安排。</p></section>'
body+='<details><summary>Farfoura参数依据与原文对应</summary><p>固定64位、α=0.01、γ=1、τ=0.5。按SHA256(密钥||公开ID)选择记录，再由同一哈希决定一个属性及消息位。原文算法4规定有票时严格多数、平票取0；无票返回擦除并按64位分母评分。</p><p>γ=1事前固定，未扫描参数。按原文共享哈希的字面规则，γ与64有公因子时，满足H mod γ=0的H只能落到部分消息位；原文实验列出的偶数γ存在这个位覆盖问题。本实现对不互素的γ明确拒绝，不私自更换哈希或在见到结果后调参。γ=1为全记录设置，不称作者默认。</p><p>本次修正记录/属性选择和PK定位，仍保留数值适配：q=α×训练字段标准差/10.5、整数格末两位、H mod100预测、两种消息位都满足10格改动预算时才保存资格ID。这些是明确的项目约定，结果不标为原论文完整复现。新旧版本还改变了哈希定位和原生平票规则，因此两版差异不作为单独γ的消融结论。</p>'+link('configs/rp1/farfoura_robustness_v2.json','冻结配置')+' · '+link('baselines_paper/Farfoura2012_Time_stamping_PEE.pdf','原文PDF（第5—7、11页）')+'</details>'
body+='<details><summary>新旧Farfoura完整对照</summary>'+table(comparison)+'<p>旧版本20条结果归档在archived_farfoura_v7_results.json。当前主表替换该方法的一套配置，总行数仍380；本次19个攻击是新载体上的新条件，不是重新提取旧数组。</p></details>'
body+='<details><summary>已解决问题与解释范围</summary>'+table(display['findings'])+'</details>'
for attack,label in [('delete_random','随机删除'),('noise','高斯噪声'),('quantization','量化舍入')]:
 body+='<details><summary>'+label+'曲线</summary>'
 for kind in ['modified','zero']:body+=f'<img src="figures/{attack}_{kind}.png" alt="{label} {kind}">'
 body+='</details>'
body+='<details><summary>证据与历史版本</summary><p>'+link(rel(OUT/'baseline/result.json'),'新无攻击基线')+' · '+link(rel(OUT/'main_results.json'),'380条当前结果')+' · '+link(rel(OLD/'HTRU2_鲁棒性修正汇总.html'),'上一版结果')+' · '+link('reports/rp1_htru2_parameter_audit_20261115_v1/HTRU2_参数与冗余审查.html','参数审查')+'</p></details>'
(OUT/'HTRU2_鲁棒性最终汇总.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HTRU2鲁棒性最终汇总</title><style>'+css+'</style><main>'+body+'</main></html>')
dump(OUT/'summary.json',dict(status='completed',methods=19,attacks=361,baseline_conditions=19,new_embedding=1,new_baseline_extraction=1,new_attack_extractions=19,reused_attack_scores=342,reused_baselines=18,new_training=0,new_predictions=0,new_utility_scores=0,previous_profile_archived=True))
print(json.dumps(read(OUT/'summary.json')))
