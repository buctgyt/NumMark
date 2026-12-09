"""Read-only selection analysis of frozen scores; no experiment execution."""
import csv,json,hashlib,html,collections,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'reports/rp1_method_selection_v1'; OUT.mkdir(exist_ok=True)
inputs={}
def read(p):
 f=ROOT/p;inputs[p]=hashlib.sha256(f.read_bytes()).hexdigest()
 return list(csv.DictReader(f.open(encoding='utf-8-sig')))
u=read('reports/rp1_stage2_link_audit_v1/用途保护攻击联合表.csv')
a=read('reports/rp1_rq123_analysis_v1/RQ3逐强度联合结果.csv')
d=read('reports/rp1_rq123_analysis_v1/RQ3保存提取位诊断.csv')
f=read('reports/rp1_stage2_link_audit_v1/无攻击未通过条件.csv')
allatt=read('reports/rp1_stage2_link_audit_v1/攻击结果引用.csv')
zero=read('reports/rp1_research_framework_stage1_v1/零水印单列关联.csv')
D={r['攻击条件ID']:r['保存输出形态'] for r in d}
U={r['用途评分ID']:r for r in u}
for r in a:
 r['保护记录']=U[r['用途评分ID']]['保护记录']
 r['用途结果来源']=U[r['用途评分ID']]['结果来源']
 r['接收端条件核查入口']='依保护记录及其冻结清单核对原生接收端依赖；候选不代表依赖等价'
base=['数据集','用途阶段','区域','模型或程序','强度α','消息信息位数']
num=lambda r,k:float(r[k]) if r.get(k,'')!='' else None
def groups(rows,keys):
 g=collections.defaultdict(list)
 for r in rows:g[tuple(r[k] for k in keys)].append(r)
 return g
def names(rs):return '、'.join(r['算法']+'['+r['用途评分ID']+']' for r in rs)
def minima(rs,key):
 m=min(float(r[key]) for r in rs);return [r for r in rs if float(r[key])==m]
def dump(name,rows,fields=None):
 fields=fields or list(rows[0])
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as s:
  w=csv.DictWriter(s,fieldnames=fields);w.writeheader();w.writerows(rows)
# Keep all ties and every registered utility group, including 32-bit strata.
us=[]
for k,rs in groups(u,base).items():
 b=dict(zip(base,k));best=minima(rs,'输出变化');perf=[r for r in rs if num(r,'性能变化') is not None and num(r,'性能变化')<=0]
 us.append(b|{'候选配置数':len(rs),'输出变化最小候选':names(best),'最小输出变化':best[0]['输出变化'],'输出指标':best[0]['输出指标'],'性能不下降条件下的输出候选':names(minima(perf,'输出变化')) if perf else ('无性能真值，不适用' if all(num(r,'性能变化') is None for r in rs) else '无满足者'),'选择解释':'仅用途筛选；须另外查看攻击恢复和接收端依赖；单候选组不构成优劣比较'})
# Joint comparison: all observed configurations retained, with constant-output diagnostic.
js=[];detail=[];checks=0
for k,rs in groups(a,base+['攻击','强度']).items():
 for r in rs:
  r['提取位诊断']=D.get(r['攻击条件ID'],'非恒定输出')
  assert math.isfinite(float(r['攻击BER'])) and 0<=float(r['攻击BER'])<=1
 dims=['攻击BER','输出变化']+(['性能变化'] if all(num(r,'性能变化') is not None for r in rs) else [])
 def dominates(x,y):
  return all(float(x[t])<=float(y[t]) for t in dims) and any(float(x[t])<float(y[t]) for t in dims)
 for r in rs:
  sup=[x for x in rs if dominates(x,r)]
  detail.append(r|{'组内配置数':len(rs),'联合比较维度':'、'.join(dims),'未被其他配置同时超过':not bool(sup),'可替代配置评分ID':'、'.join(x['用途评分ID'] for x in sup),'推荐限制':'诊断异常，不能凭低BER推荐恢复能力' if r['攻击条件ID'] in D else '仅所列条件和指标；接收端可满足后才可采用'})
  checks+=len(rs)
 strict=[r for r in rs if float(r['攻击BER'])==0 and (num(r,'性能变化') is None or float(r['性能变化'])<=0)]
 mn=minima(rs,'攻击BER');front=[r for r in rs if not any(dominates(x,r) for x in rs)]
 js.append(dict(zip(base+['攻击','强度'],k))|{'有效配置数':len(rs),'最低BER':mn[0]['攻击BER'],'最低BER配置':names(mn),'最低BER配置中的诊断异常':names([r for r in mn if r['攻击条件ID'] in D]),'联合候选':names(front),'严格筛选条件':'该次攻击BER=0；有性能真值时要求性能不下降；再最小化输出变化','严格筛选候选':names(minima(strict,'输出变化')) if strict else '当前已测配置无满足者','严格候选最小输出变化':minima(strict,'输出变化')[0]['输出变化'] if strict else ''})
dump('用途优先选择.csv',us);dump('逐攻击条件选择.csv',js);dump('全部配置选择依据.csv',detail)
dump('排除配置及原因.csv',f);dump('攻击覆盖与不可判定项.csv',[r for r in allatt if r['纳入当前有效BER']!='True']);dump('零水印单列.csv',zero)
# Dataset-level concise summaries, preserve different stages/models/regions in the main report.
summ=[]
for dataset in sorted(set(r['数据集'] for r in u)):
 gr=[r for r in js if r['数据集']==dataset]; failures={r['保护条件ID'] for r in f if r['数据集']==dataset}
 summ.append({'数据集':dataset,'用途评分数':sum(r['数据集']==dataset for r in u),'排除保护条件数':len(failures),'联合比较组数':len(gr),'存在严格筛选候选的组数':sum(r['严格筛选候选']!='当前已测配置无满足者' for r in gr),'说明':'比较组按用途、模型、区域、α、信息位数、攻击及强度划分；不是成功概率'})
dump('六数据集选择概览.csv',summ)
def tab(rows,cols):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r[c]))+'</td>' for c in cols)+'</tr>' for r in rows)+'</tbody></table></div>'
body='''<h1>六套数据的水印方法选择依据</h1><p><b>当前已形成配置级选择结果：先排除无攻击恢复或原生嵌入不合格的配置，再按用途与目标攻击筛选。没有为每个数据集指定唯一通用最优算法。</b>所有结论来自冻结结果，只读分析，不新增实验；参数选择依据继续暂缓，推荐仍明确绑定已测α和实现版本。</p><h2>如何使用</h2><ol><li>确定数据集、用途、模型或程序及海区。S1固定原模型，S2使用含水印数据拟合，S3固定领域程序。Tourism的具体状态更新过程见原RQ报告。</li><li>固定α及信息位数。32位与64位分别比较；不跨α选优。相同预算不代表实际失真、覆盖与接收端信息相同。</li><li>只关心输出保持时查看用途表；有指定攻击时查看逐攻击条件表；同时关注多指标时查看联合候选。</li><li>打开候选的保护记录和攻击结果来源，确认自身能够提供该实现所需的密钥、稳定ID、参照或辅助信息。当前候选默认允许其已登记的原生接收端条件；不是盲提取条件下的统一排名。</li></ol><p>“严格筛选”是透明的示例决策规则：该次攻击BER=0；有任务性能指标时要求不下降，再选择输出变化最小者。它不是业务标准，也不是新增实验准入规则。没有满足者就明确报告无满足者。日海温没有性能真值，只比较事件输出保持；不能保证识别准确率。</p><h2>六套数据概览</h2>'''+tab(summ,list(summ[0]))
body+='''<h2>α=0.01、64位：用途优先的具体候选</h2><p>列出全部用途、模型与区域，不将S1结果推广到S2。并列最小者全部保留；第二候选列额外要求任务性能不下降。</p>'''+tab([r for r in us if r['强度α']=='0.01' and r['消息信息位数']=='64'],base[:-1]+['输出变化最小候选','最小输出变化','输出指标','性能不下降条件下的输出候选'])
example=[r for r in js if r['强度α']=='0.01' and r['消息信息位数']=='64' and r['攻击']=='noise' and r['强度']=='0.001']
body+='<h2>具体选择示例：高斯噪声β=0.001</h2><p>α=0.01、64位；全部用途及模型列出。此档位仅作阅读示例，完整选择覆盖全部已关联强度，不代表推荐该攻击强度。</p>'+tab(example,['数据集','用途阶段','区域','模型或程序','严格筛选候选','严格候选最小输出变化'])
body+='''<h2>指定攻击后的选择</h2><p>以下各数据集可展开查看所有已关联攻击条件。最低BER配置可能包含恒定提取输出，旁列明确标注；这些记录保留原始分数，不因低BER称为恢复能力较强。联合候选按BER、输出变化及可用的任务性能变化同时比较：若没有另一配置在全部维度不差且至少一项更好，则保留。它们仍需满足实际接收端约束。仅有一个有效配置的组只列可用结果，不构成优劣比较；不能将未进入该组的缺失方法视为更差。</p>'''
for dataset in sorted(set(r['数据集'] for r in u)):
 rows=[r for r in js if r['数据集']==dataset]
 body+='<details><summary>'+html.escape(dataset)+'：'+str(len(rows))+'个比较组</summary>'+tab(rows,base[1:]+['攻击','强度','有效配置数','最低BER','最低BER配置','最低BER配置中的诊断异常','严格筛选候选','联合候选'])+'</details>'
body+='''<h2>解释范围与排除依据</h2><p>用途评价只覆盖通过无攻击BER及约束检查的配置。125条阶段级失败记录对应120个唯一保护条件；Tourism复用载体会在两种用途下出现，不能重复计为独立实验。只排除具体配置，不排除整种算法。攻击接口不支持、执行异常或历史缺失属于证据不足，不记作BER失败。</p><p>攻击后的BER与攻击前用途关联，不代表攻击后仍保持用途。按不同攻击单独筛选不能自动得到同时满足多类攻击要求的方法；用户给定多攻击要求时应对候选取交集。这里未设置任意加权总分，也未把组数当作概率。</p><p>输出最小并不表示性能最好；性能提高也不表示保持了原有输出。零水印不修改数据，单独列出登记与用途证据，不能用零输出变化直接压过修改型方法；其接收端登记信息和威胁条件需单独核查。</p><h2>下载与追溯</h2>'''
for fn in ['六数据集选择概览.csv','用途优先选择.csv','逐攻击条件选择.csv','全部配置选择依据.csv','排除配置及原因.csv','攻击覆盖与不可判定项.csv','零水印单列.csv']:
 body+='<p><a href="'+fn+'">'+fn+'</a></p>'
body+='<p><a href="../rp1_rq123_analysis_v1/RQ1—RQ3分析结果与研究结论.html">RQ分析与保存提取位诊断</a></p>'
(OUT/'六数据集水印方法选择.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六数据集水印方法选择</title><style>body{font:16px/1.7 "Microsoft YaHei",sans-serif;max-width:1400px;margin:30px auto;padding:0 20px;color:#17212b}h1,h2{color:#000}table{border-collapse:collapse;font-size:13px;width:100%}td,th{border:1px solid #ccd4df;padding:8px;vertical-align:top}th{background:#edf2f8}.scroll{overflow:auto}summary{cursor:pointer;font-weight:bold;padding:16px}a{color:#175b9c}</style>'+body+'</html>',encoding='utf8')
assert len(detail)==len(a)==9812
assert len({r['保护条件ID'] for r in f})==120
assert len(u)==791 and len(allatt)==7560
assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in inputs.items())
(OUT/'source_manifest.json').write_text(json.dumps(inputs,ensure_ascii=False,indent=2))
(OUT/'verification.json').write_text(json.dumps({'status':'passed','utility_rows':len(u),'utility_groups':len(us),'attack_utility_rows':len(detail),'joint_groups':len(js),'pair_comparisons':checks,'excluded_unique_conditions':120,'source_hashes_unchanged':True,'new_experiments':0,'parameter_selection':'deferred','comparison_rule':'同数据、用途、区域、模型、α、信息位数及攻击条件，BER/输出/可用性能共同最小化；恒定输出单列诊断'},ensure_ascii=False,indent=2))
print(json.dumps(summ,ensure_ascii=False,indent=2));print('utility groups',len(us),'joint groups',len(js))
