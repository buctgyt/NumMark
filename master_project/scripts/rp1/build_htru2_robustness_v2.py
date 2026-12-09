"""Publish only the approved HTRU2 main grid; reuse saved scores verbatim."""
import csv,html,json,subprocess,sys
from pathlib import Path
from run_htru2_deletion_completion_v2 import ROOT,C,OUT,OLD,load,dump,rel,sha

def build():
 assert load(OUT/'independent_verification.json')['passed']
 rows=load(OUT/'sources.json');data=[];provenance={}
 for row in rows:
  baseline=dict(method=row['method'],zero=row['zero'],information_bits=row['bits'],attack='baseline',level=0.,actual_retained_fraction=1.,recovery=row['baseline'],origin='reused',source=rel(ROOT/row['source']/'result.json'))
  data.append(baseline)
  for plan in load(OLD/'datasets/htru2/attacks.json'):
   if plan['kind']=='delete_random' and plan['level'] not in C['deleted_fractions']:continue
   if plan['kind'] not in ('delete_random','noise','quantization'):continue
   added=row['method'] in C['methods'] and plan['kind']=='delete_random'
   path=(OUT/'conditions'/row['method'] if added else OLD/'conditions'/row['id'])/plan['id']/'result.json'
   r=load(path);assert r['status']=='completed'
   data.append(dict(method=row['method'],zero=row['zero'],information_bits=row['bits'],attack=plan['kind'],level=plan['level'],actual_retained_fraction=plan['actual_retained_fraction'],recovery=r['recovery'],origin='new' if added else 'reused',source=rel(path)))
   provenance[rel(path)]=sha(path)
 assert len(data)==380 and sum(d['origin']=='new' for d in data)==20
 dump(OUT/'main_results.json',data)
 retained=[]
 for row in rows:
  a=[d for d in data if d['method']==row['method'] and d['attack'] in ('baseline','delete_random')]
  good=[d for d in a if d['recovery']['ber']==0]
  retained.append(dict(method=row['method'],zero=row['zero'],information_bits=row['bits'],minimum_tested_retained_fraction=min(d['actual_retained_fraction'] for d in good),scope='HTRU2原始3580条记录；仅0%、10%、30%、50%、70%、90%删除；不包含历史极端删除',BER_by_deleted_fraction={str(d['level']):d['recovery']['ber'] for d in a}))
 dump(OUT/'minimum_retention_main.json',retained)
 summary=dict(dataset='HTRU2',rows=3580,methods=19,modified_methods=16,zero_methods=3,attack_scores=361,new_deletion_scores=20,reused_attack_scores=341,reused_baselines=19,verification=load(OUT/'independent_verification.json'),report=rel(OUT/'HTRU2_鲁棒性主比较.html'))
 dump(OUT/'summary.json',summary)
 with (OUT/'HTRU2_鲁棒性主比较.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['算法','类型','原始信息位数','攻击','强度','实际保留比例','误码数','擦除位数','BER','来源','证据文件'])
  for d in data:w.writerow([d['method'],'零水印' if d['zero'] else '修改型',d['information_bits'],d['attack'],d['level'],d['actual_retained_fraction'],d['recovery']['errors'],d['recovery']['erasures_counted_as_errors'],d['recovery']['ber'],d['origin'],d['source']])
 import openpyxl
 wb=openpyxl.Workbook();ws=wb.active;ws.title='删除BER'
 ws.append(['算法','类型','信息位数','无攻击','删10%','删30%','删50%','删70%','删90%','最小已测保留比例'])
 for r in retained:
  v=r['BER_by_deleted_fraction'];ws.append([r['method'],'零水印' if r['zero'] else '修改型',r['information_bits']]+[v.get(str(x),v.get('0')) for x in [0.,.1,.3,.5,.7,.9]]+[r['minimum_tested_retained_fraction']])
 ws.freeze_panes='D2';ws.auto_filter.ref=ws.dimensions
 ws=wb.create_sheet('全部主比较');ws.append(['算法','类型','信息位数','攻击','强度','保留比例','误码数','擦除位数','BER','来源','证据文件'])
 for d in data:ws.append([d['method'],'零水印' if d['zero'] else '修改型',d['information_bits'],d['attack'],d['level'],d['actual_retained_fraction'],d['recovery']['errors'],d['recovery']['erasures_counted_as_errors'],d['recovery']['ber'],d['origin'],d['source']])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions;wb.save(OUT/'HTRU2_鲁棒性主比较.xlsx')
 subprocess.run([str(ROOT/'.venv-rp1-k2/bin/python'),str(ROOT/'scripts/rp1/plot_htru2_robustness_v2.py')],check=True,cwd=ROOT)
 e=lambda x:html.escape(str(x))
 def table(headers,body):return '<table><tr>'+''.join('<th>'+e(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+e(x)+'</td>' for x in r)+'</tr>' for r in body)+'</table>'
 body='<h1>HTRU2水印鲁棒性：单配置主比较</h1><p class="lead">只检查攻击后能否提取水印。19种算法的361项主比较已齐全：本轮补齐四种方法的20项删除评分，其余341项攻击评分和19项无攻击基线直接复用。没有重新嵌入或运行分类任务。</p>'
 body+='<p>修改型固定 α=0.01，零水印固定原注册凭据。删除10%、30%、50%、70%、90%，剩余3222、2506、1790、1074、358条；95%以上删除退出主比较。噪声和量化各保留原七档。BER分母为原始信息位数，无法恢复的位计误码；32位与64位单列。</p>'
 body+='<h2>删除后能恢复多少水印位</h2><p>BER=0表示全部信息位恢复；BER=1表示所有信息位均错误或擦除。最小保留比例只取本页测试范围，100%表示只有无攻击基线完整恢复。</p>'
 for zero,title in [(False,'修改型水印'),(True,'零水印')]:
  body+='<h3>'+title+'</h3>'+table(['算法','位数','无攻击','删10%','删30%','删50%','删70%','删90%','最小保留'],[[r['method'].replace('-k1-v7',''),r['information_bits']]+[f'{r["BER_by_deleted_fraction"].get(str(x),r["BER_by_deleted_fraction"].get("0")):.4f}' for x in [0.,.1,.3,.5,.7,.9]]+[f'{100*r["minimum_tested_retained_fraction"]:.0f}%'] for r in retained if r['zero']==zero])
 body+='<h2>本轮补齐了什么</h2>'+table(['算法','删除后提取规则'],[
 ['WATERMILL','按原配对位置找剩余成员；配对不完整则不计该票。保留原位索引、掩码及汇聚。'],
 ['Farfoura-PEE','从原资格位置表取仍存在的单元，原预测哈希和消息分组不变。'],
 ['GAHSW','依据原ID对应选列和跳过信息，使用原预测器、峰值及消息组。'],
 ['SDHSW','保持原置乱和方块邻接，按原双层次序恢复；缺少预测邻行的方块不计票。']])
 body+='<p>四个接收器均使用登记的公开ID映射；该文件只含ID和字段名，不含原始数值、标签或真实消息。映射每份 '+str((OUT/'receivers'/C['methods'][0]/'identity.json').stat().st_size)+' 字节，内容相同的映射可共用。提取结果无票或平票时返回擦除，独立评分器将其计为误码。实现依据是已登记K1数值适配及本轮删除接口修订。</p>'
 body+='<details><summary>攻击曲线（修改型和零水印分别展示）</summary>'
 for attack,label in [('delete_random','随机记录删除'),('noise','高斯噪声'),('quantization','量化舍入')]:
  for typ,name in [('modified','修改型'),('zero','零水印')]:body+=f'<h3>{label} · {name}</h3><img src="figures/{attack}_{typ}.png" style="max-width:100%"><p><a href="figures/{attack}_{typ}.pdf">下载PDF</a></p>'
 body+='</details><details><summary>文献与核验</summary><p>以下论文支持固定位置、主键分组及原生恢复机制；本轮保留已有数值映射，不重新复现嵌入阶段。</p><ul>'
 refs=[('WATERMILL：§5.1–5.3、§8.2.1','https://www.researchgate.net/publication/3297880_Watermill_An_Optimized_Fingerprinting_System_for_Databases_under_Constraints'),('Farfoura：§3.5–3.7、Algorithms 2/4','https://doi.org/10.1016/j.eswa.2011.09.005'),('GAHSW：§3.1、§3.3、Algorithm 2','https://www.researchgate.net/publication/326073099_A_New_Robust_Approach_for_Reversible_Database_Watermarking_with_Distortion_Control'),('SDHSW：§3.1、§3.3、Equations 12–16','https://doi.org/10.1007/s10791-026-09981-3')]
 body+=''.join(f'<li><a href="{u}">{e(t)}</a></li>' for t,u in refs)+'</ul><p>合成测试覆盖完整输入等价、数值变动等价、剩余记录重排、全删除擦除、预测方块缺行和非法ID拒绝。真实数据单条件执行一次；最终只读核验 '+str(summary['verification']['checks'])+' 项通过。</p><p><a href="independent_verification.json">核验记录</a> · <a href="run_manifest.json">冻结清单</a> · <a href="main_results.json">逐条件来源</a></p></details>'
 body+='<p><a href="HTRU2_鲁棒性主比较.xlsx">下载Excel</a> · <a href="HTRU2_鲁棒性主比较.csv">下载CSV</a></p>'
 page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>HTRU2鲁棒性主比较</title><style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;color:#182332;margin:32px}h1{font-size:28px}.lead{background:#eef4f9;padding:18px;font-size:18px}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}th,td{border:1px solid #d5dce4;padding:8px;text-align:left}th{background:#eef2f6}details{margin:24px 0}summary{cursor:pointer;font-weight:bold}a{color:#175f9a}</style>'+body+'</html>'
 (OUT/'HTRU2_鲁棒性主比较.html').write_text(page)
 dump(OUT/'delivery_manifest.json',dict(source_results=provenance,files={rel(p):sha(p) for p in sorted(OUT.glob('*')) if p.suffix in ('.html','.xlsx','.csv')}))
 print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':build()
