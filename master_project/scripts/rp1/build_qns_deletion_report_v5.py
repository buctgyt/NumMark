"""Publish saved correction outputs; no extractor or attack invocation."""
import copy,csv,hashlib,html,json,os
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment,Font,PatternFill
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/rp1_qns_deletion_reextraction_20261115_v5'
BASE=ROOT/'reports/rp1_htru2_robustness_20261115_v2'
OLDREVIEW=ROOT/'reports/rp1_htru2_robustness_review_20261115_v3'
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def link(p,label):return '<a href="'+html.escape(os.path.relpath(ROOT/p,OUT),quote=True)+'">'+html.escape(label)+'</a>'
def table(rows):
    e=lambda x:html.escape(str(x))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
assert read(OUT/'verification.json')['status']=='PASS'
for manifest in ['run_manifest.json','result_manifest.json']:
    for p,h in read(OUT/manifest)['files'].items():assert sha(ROOT/p)==h,p
corrections=read(OUT/'corrections.json');original=read(BASE/'main_results.json');main=copy.deepcopy(original)
lookup={(r['method'],r['level']):r for r in corrections};replaced=[];detail=[]
for r in main:
    k=(r['method'],r['level'])
    if r['attack']=='delete_random' and k in lookup:
        n=lookup[k];replaced.append(copy.deepcopy(r));r.update(recovery=n['recovery'],origin='authorized_corrected_receiver',source=n['source'],previous_source=r['source'])
assert len(replaced)==10 and len(main)==380
assert sum(a==b for a,b in zip(main,original))==370
for r in corrections:
    n=read(ROOT/Path(r['source']).parent/'native.json');s=n['support_per_bit']
    detail.append({'算法':r['method'],'删除比例':r['level'],'保留记录':r['remaining_records'],'旧BER':r['previous_ber'],'修正BER':r['recovery']['ber'],'误码位数':r['recovery']['errors'],'无票位数':n['missing_bits'],'有票平票位数':n['tied_observed_bits'],'有效证据数':sum(s),'每位证据最少':min(s),'每位证据最多':max(s)})
dump(OUT/'main_results.json',main);dump(OUT/'previous_ten_diagnostic_results.json',replaced);dump(OUT/'correction_comparison.json',detail)
display=read(OLDREVIEW/'display_summary.json')
display['summary'][0]={'攻击':'随机删除','已有结论':'删90%后8种64位修改型完整恢复：Li-T、QIM、ATBaM、Li2005、Gort2017、Farfoura-PEE、Hu2009、SCPW。32位SelfID和零水印PhiMark也为0，分别列示。','关键解释':'QIM修正定位后每位仍有22—46个单元；NSHGW仅22票覆盖18位，46个无票位计误码。'}
display['findings'][0]={'问题':'QIM／NSHGW删除定位已修正','判断':'10份原攻击数组各用修正接收器提取一次。QIM五档均为0；NSHGW在删除50%、70%、90%时分别有5、16、46个无票位。','后续处理':'新结果进入主比较，旧结果保留为定位问题诊断。接收端需完整原始公开ID登记；不含原始数值。','依据':'corrections.json；逐条件native.json；verification.json'}
display['findings'][4]={'问题':'部分旧条件没有保存逐位证据','判断':'四种接收器已有20份票矩阵，本次另保存10份逐位分数或票矩阵；其余65项删除旧记录只有最终位和擦除数。','后续处理':'只对有证据的条件解释无票或平票原因；不为补日志重跑。','依据':'本次conditions/*/*/native.json；旧审查deletion_votes.json'}
for row in display['deletion']:
    if row['算法'] in [r['method'] for r in corrections]:
        for level in [.1,.3,.5,.7,.9]:row[f'删{int(level*100)}%']=lookup[(row['算法'],level)]['recovery']['ber']
        row['使用结论']='采用修正接收器；依赖原始公开ID登记'
display.update(deletion_diagnostic_scores=0,archived_deletion_diagnostic_scores=10,corrected_extractions=10,new_experiments=0,new_attack_conditions=0,unchanged_attack_scores=351)
dump(OUT/'display_summary.json',display)
retention=[]
for method in dict.fromkeys(r['method'] for r in main):
    rr=[r for r in main if r['method']==method and r['attack'] in ['baseline','delete_random']]
    retention.append(dict(method=method,zero=rr[0]['zero'],information_bits=rr[0]['information_bits'],minimum_tested_retained_fraction=min(r['actual_retained_fraction'] for r in rr if r['recovery']['ber']==0),scope='HTRU2原始3580条记录；仅0/10/30/50/70/90%随机删除；不是连续截取指标',BER_by_deleted_fraction={str(r['level']):r['recovery']['ber'] for r in rr},interpretation='特征全0退化案例，不能据此认定鉴别力' if method=='CuiXu2020-k1-v7' else '当前固定配置的已测结果'))
dump(OUT/'minimum_retention_main.json',retention)
flat=[{'算法':r['method'],'类型':'零水印' if r['zero'] else '修改型','信息位数':r['information_bits'],'攻击':r['attack'],'强度':r['level'],'实际保留比例':r['actual_retained_fraction'],'误码位数':r['recovery']['errors'],'BER':r['recovery']['ber'],'擦除位数':r['recovery']['erasures_counted_as_errors'],'来源':r['source'],'状态':r['origin']} for r in main]
with (OUT/'HTRU2_鲁棒性修正明细.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
wb=Workbook();wb.remove(wb.active)
for name,rows in [('更正前后',detail),('攻击结论',display['summary']),('删除BER',display['deletion']),('全部结果',flat),('审查说明',display['findings'])]:
    ws=wb.create_sheet(name);ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    for cells in ws:
        for cell in cells:cell.alignment=Alignment(vertical='top',wrap_text=True);cell.font=Font(name='微软雅黑',size=11)
    for cell in ws[1]:cell.fill=PatternFill('solid',fgColor='E5EEF5');cell.font=Font(name='微软雅黑',size=11,bold=True)
    for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=38 if cells[0].value in ['算法','来源','状态'] else 22
    if name in ['攻击结论','审查说明']:
        for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=48
        for i in range(2,ws.max_row+1):ws.row_dimensions[i].height=105
wb.save(OUT/'HTRU2_鲁棒性修正汇总.xlsx')
css='body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#253340;background:#f4f6f8;margin:0}main{max-width:1250px;margin:auto;padding:28px}section,header,details{background:white;padding:24px;margin-bottom:20px;border:1px solid #dce3ea;border-radius:8px}h1,h2{color:#111}h1{margin-top:0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #dce3ea;padding:10px;text-align:left;vertical-align:top}th{background:#eaf1f6}.scroll{overflow:auto}a{color:#175e91}img{width:100%}summary{font-weight:bold;cursor:pointer}.lead{font-size:19px}nav{display:flex;gap:20px;flex-wrap:wrap}'
body='<header><h1>HTRU2鲁棒性比较：QIM、NSHGW删除定位已修正</h1><p class="lead">QIM五档删除的BER均为0；NSHGW在删除10%、30%时为0，之后的误码全部来自无票位。两种方法的原定位问题已解决。</p><p>按本次授权，10份已保存的删除后数据各重新提取一次。未重新嵌入、生成攻击或训练；旧结果完整保留。主比较仍是19种方法、361项攻击条件，另引用19项无攻击基线。此次更正替换其中10项读数，不增加独立实验条件数。</p><nav>'+link(rel(OUT/'HTRU2_鲁棒性修正汇总.xlsx'),'下载Excel')+link(rel(OUT/'HTRU2_鲁棒性修正明细.csv'),'逐条件CSV')+link(rel(OUT/'verification.json'),'核验结果')+link(rel(OLDREVIEW/'HTRU2_鲁棒性审查与汇总.html'),'旧审查报告')+'</nav></header>'
body+='<section><h2>更正前后</h2>'+table(detail)+'<p>QIM使用距离分数汇聚，表中的“有效证据数”是有效数值单元数；NSHGW使用原生峰值投票，对应实际票数。</p></section>'
body+='<section><h2>为什么两种方法仍有差别</h2><p>删除90%后均剩358条记录。QIM仍有2148个有效单元，每位22—46个，64位全部恢复。NSHGW只有22张有效票，覆盖18位；另外46位没有票，按约定计入BER，得到46/64=0.71875。剩余候选单元数不等于能够投票的单元数。</p><p>按当前已测随机删除档位，QIM在保留10%记录时完整恢复；NSHGW的最小已测完整恢复比例为70%。这些是固定配置的已测值，不是精确临界点，也不是连续截取结果。</p></section>'
body+='<section><h2>当前三类攻击结论</h2>'+table(display['summary'])+'</section><section><h2>19种方法的删除BER</h2>'+table(display['deletion'])+'</section>'
body+='<details><summary>接收规则与辅助信息</summary><p>接收端保存完整原始公开ID、字段顺序和原上下文，按原ID恢复消息组，再汇聚剩余单元。QIM登记JSON为66110字节，NSHGW为66105字节；其中没有原始数值或真实消息。NSHGW继续使用原预测器与峰值辅助文件。保持ID登记完整是这些修正结果的接收条件。</p><p>QIM保留归一化距离分数均值判决，NSHGW保留原生峰值／空槽投票；不增加纠错编码、CRC或补值。提取器不读取真实消息，返回64位后由独立评分器计算BER。无票、原生平票均计误码，分母固定64。</p>'+link('configs/rp1/qns_deletion_reextraction_v5.json','授权与执行配置')+'</details>'
body+='<details><summary>审查说明与保留问题</summary>'+table(display['findings'])+'</details>'
for attack,label in [('delete_random','随机删除'),('noise','高斯噪声'),('quantization','量化舍入')]:
    body+='<details><summary>'+label+'：修改型与零水印曲线</summary>'
    for kind in ['modified','zero']:body+=f'<img src="figures/{attack}_{kind}.png" alt="{label} {kind}">'
    body+='</details>'
body+='<details><summary>10份更正结果与旧结果</summary><ul>'
for r in corrections:body+='<li>'+html.escape(f"{r['method']} 删除{r['level']:.0%}：")+link(r['source'],'新结果')+' ／ '+link(r['original_result'],'旧结果')+' ／ '+link(r['saved_attacked_array'],'原攻击数组')+'</li>'
body+='</ul></details>'
(OUT/'HTRU2_鲁棒性修正汇总.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HTRU2鲁棒性修正汇总</title><style>'+css+'</style><main>'+body+'</main></html>')
dump(OUT/'summary.json',dict(methods=19,attack_conditions=361,baseline_references=19,corrected_extractions=10,reused_attack_results=351,new_attack_conditions=0,historical_results_preserved=True,review_findings=display['findings']))
print(json.dumps({'status':'REPORT_BUILT','unchanged_rows':370,'corrected_rows':10},ensure_ascii=False))
