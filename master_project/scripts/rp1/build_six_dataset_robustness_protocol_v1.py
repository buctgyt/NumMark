from pathlib import Path
import json,csv,hashlib,collections,html
from openpyxl import Workbook
R=Path('/home/gaoyutao/OISSTv2'); O=R/'reports/rp1_six_dataset_robustness_protocol_20261122_v1'; O.mkdir(exist_ok=True)
P=R/'reports/rp1_results_parameters_20261122_v1'
used={}
def read(p):
 p=R/p if not Path(p).is_absolute() else Path(p)
 b=p.read_bytes();used[str(p.relative_to(R))]=hashlib.sha256(b).hexdigest();return json.loads(b)
def csvread(n):
 p=P/(n+'.csv');used[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def dump(p,obj):
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def tablefile(name,rows):
 if not rows:return
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rel(p):return str(p.relative_to(R))
mods=csvread('修改型保护条件');zeros=csvread('零水印注册'); ht=csvread('HTRU2攻击条件')
ets=read('configs/rp1/tourism_ets_utility_v1.json')
fc=read('papers/dsit2026/evidence/coverage_20261117/forecast_conditions.json')
oldroot=R/'reports/rp1_robustness_20261115_v1'; old=read(oldroot/'sources.json')
read('configs/rp1/robustness_single_config_v1.json');read('configs/rp1/htru2_robustness_review_v3.json')
selected=[];excluded=[];seen=set()
for x in mods:
 if float(x['强度α'])!=.01:continue
 sig=(x['数据集'],x['区域'],x['实现版本'],x['保护记录'], '' if x['数据集']=='Tourism' else x['用途阶段'])
 if sig in seen:continue
 seen.add(sig)
 if x['保护检查结果']!='通过':excluded.append(x);continue
 y=dict(x);y['用途阶段']='S1/S2共用' if x['数据集']=='Tourism' else x['用途阶段'];y['类型']='修改型';selected.append(y)
assert len(selected)==187
for x in zeros:
 if x['数据集']=='Tourism' and x['用途阶段']=='S1':continue
 y={'数据集':x['数据集'],'用途阶段':x['用途阶段'],'区域':x['注册条件'].removeprefix('daily_') if x['数据集']=='日海温' else '', '算法':x['算法'],'实现版本':x['注册条件'].split('/')[1] if '/' in x['注册条件'] else 'PhiMark-task-expansion-v1', '强度α':'不适用','原始信息位数':x['原始信息位数'],'无攻击BER':x['无攻击BER'],'NRMSE':'0','字段与预算检查':'通过','保护检查结果':'通过','保护记录':x['结果来源'],'类型':'零水印','注册条件':x['注册条件']}
 selected.append(y)
# Resolve existing protection directories, never import or execute an experiment runner.
def directory(x):
 p=R/x['保护记录'];d=x['数据集'];stage=x['用途阶段'];impl=x['实现版本']
 if x['类型']=='零水印':
  return p.parent/('conditions' if d not in ['Dry Bean','HTRU2'] else '')/x['注册条件']
 if d=='Tourism':return R/next(m['carrier'] for m in ets['methods'] if m['implementation']==impl)
 if d=='Electricity':
  z=next(z for z in fc if z['数据集']=='electricity' and z['用途']==stage and z['实现']==impl and z['α']==.01)
  job=(R/z['prediction_path']).parent
  if (job/'request.json').exists():return R/read(job/'request.json')['input']
  if (job.parent/'watermarked.npy').exists():return job.parent
  if (p.parent/'S1'/'electricity'/x['算法']/'history.npy').exists():return p.parent/'S1'/'electricity'/x['算法']
  if (job.parent/'history.npy').exists():return job.parent
  if (job/'history.npy').exists():return job
  found=list(p.parent.glob('**/'+impl+'/a0.01/history.npy'))
  if len(found)==1:return found[0]
  return job
 if d in ['周海温','日海温']:return p
 if x['算法']=='SCPW':return p.parent/('dry_bean' if d=='Dry Bean' else 'htru2')/'SCPW-k1-v8'/'a0.01'/stage
 if p.name=='result.json':return p.parent
 if x['算法']=='Farfoura' and d=='HTRU2' and stage=='S1':
  z=read(p)
  # Keep explicit source evidence if the summary layout differs.
  if isinstance(z,dict) and z.get('protection_source'):return R/z['protection_source']/'baseline'
 return p.parent
carriers=[]
for i,x in enumerate(selected):
 dr=directory(x);files=[]
 if dr.is_file() and dr.suffix=='.npy':files=[dr];dr=dr.parent
 if dr.is_dir():
  for name in ['watermarked/carrier.csv','carrier.npz','history.npy','train.npy','observations.npy','sst.npy','carrier.npy','watermarked.npy']:
   if (dr/name).is_file():files.append(dr/name)
 side=[rel(p) for p in dr.glob('*.json') if any(t in p.name for t in ['side','certificate','credential','condition','protection','result'])] if dr.is_dir() else []
 carriers.append({'载体编号':f'C{i+1:03d}','数据集':x['数据集'],'用途阶段':x['用途阶段'],'区域':x['区域'],'类型':x['类型'],'算法':x['算法'],'实现版本':x['实现版本'],'强度α':x['强度α'],'信息位数':x['原始信息位数'],'无攻击BER':x['无攻击BER'],'嵌入NRMSE':x['NRMSE'],'保护记录':x['保护记录'],'产物目录':rel(dr),'已定位载体文件':' | '.join(rel(p) for p in files),'相关记录':' | '.join(side),'准备状态':'待核对接收端依赖、冻结清单及攻击接口','备注':'Tourism零水印S2完整历史凭据待核对；不自动复用旧S1凭据' if x['数据集']=='Tourism' and x['类型']=='零水印' else 'CuiXu2020特征退化，独立诊断，不参加优劣排名' if x['算法']=='CuiXu2020' else ''})
# Saved historical results remain separate and are only reuse candidates until semantic matching.
history=[];oldindex={}
for s in old:
 for p in sorted((oldroot/'conditions'/s['id']).glob('*/result.json')):
  z=read(p);row={'原载体目录':s['source'],'数据集':s['dataset'],'实现版本':s['method'],'用途阶段':s['stage'],'攻击':z.get('attack',''),'强度':z.get('level',''),'状态':z.get('status',''),'BER':z.get('recovery',{}).get('ber',''),'记录':rel(p)};history.append(row)
  key=(s['source'],z.get('attack'),float(z.get('level',0)));oldindex[key]=row
hindex={(x['method'],x['attack'],float(x['level'])):x for x in ht}
levels=[.001,.002,.005,.01,.02,.05,.1];deletions=[.1,.2,.3,.4,.5,.6,.7,.8,.9,.95];retentions=[.9,.8,.7,.6,.5,.4,.3,.2,.1]
conditions=[]
for c in carriers:
 d=c['数据集'];attacks=[('noise',levels),('quantization',levels),('delete_random',deletions),('crop_records_center' if d in ['Dry Bean','HTRU2'] else 'crop_time',retentions)]
 if d in ['周海温','日海温']:attacks.append(('crop_space',retentions))
 for attack,grid in attacks:
  for level in grid:
   keylevel=round(level*100) if attack=='crop_records_center' else level
   h=hindex.get((c['实现版本'],attack,float(keylevel))) if d=='HTRU2' and c['用途阶段']=='S1' else None
   o=oldindex.get((c['产物目录'],attack,level))
   status='待补测；先核对准入与接收端' if attack in ['noise','quantization'] else '待核对删除或截取接口'
   evidence='';ber=''
   if o:status='历史同名条件待核对，禁止直接重跑';evidence=o['记录'];ber=o['BER']
   if h:status='引用HTRU2现有审查表；不重跑';evidence=h['source'];ber=h['ber']
   note=''
   if attack.startswith(('delete','crop')) and c['算法'] in ['WATERMILL','GAHSW','SDHSW'] and not h:note='旧接收端存在位置或形状依赖；须证明原生接收流程支持此输入，不能传入删前索引映射'
   if attack=='delete_random' and c['算法'] in ['QIM','NSHGW']:note='须保留既有审查中的重新分组诊断，不将适配器引起的失步当作原论文普遍结论'
   if c['算法']=='CuiXu2020':note='特征退化诊断；BER稳定不证明鉴别能力'
   conditions.append({'条件编号':f'R{len(conditions)+1:05d}','载体编号':c['载体编号'],'数据集':d,'用途阶段':c['用途阶段'],'区域':c['区域'],'类型':c['类型'],'算法':c['算法'],'实现版本':c['实现版本'],'强度α':c['强度α'],'攻击':attack,'攻击强度':level,'强度含义':'噪声标准差/冻结尺度' if attack=='noise' else '舍入步长/冻结尺度' if attack=='quantization' else '目标删除比例' if attack=='delete_random' else '目标保留比例','优先级':'第一批' if attack in ['noise','quantization'] else '第二批','当前状态':status,'历史BER仅供核对':ber,'历史记录':evidence,'说明':note})
assert len(carriers)==207 and len(conditions)==7560
summary=[]
for d in ['Dry Bean','HTRU2','Electricity','Tourism','周海温','日海温']:
 cs=[c for c in carriers if c['数据集']==d];rs=[r for r in conditions if r['数据集']==d]
 summary.append({'数据集':d,'含水印数据份数':sum(c['类型']=='修改型' for c in cs),'零水印登记':sum(c['类型']=='零水印' for c in cs),'每载体目标条件':42 if d in ['周海温','日海温'] else 33,'第一批噪声与量化':sum(r['优先级']=='第一批' for r in rs),'目标条件总数':len(rs),'HTRU2现有表引用':sum(r['当前状态'].startswith('引用') for r in rs),'其他历史同名候选':sum(r['当前状态'].startswith('历史') for r in rs)})
protocol={
 'version':'1.0','status':'proposal_not_executable','execution_authorized':False,'output':rel(O),'scope':'六套数据已保存载体的鲁棒性实验方案与候选条件；不运行攻击、提取、训练、预测或注册',
 'selection':{'alpha':.01,'reason':'沿用现有中间强度及HTRU2主实验，减少新增嵌入成本；不是最优参数或业务合格线','gate':'已有无攻击BER=0、字段和预算通过、原生嵌入完整','modified_carriers':187,'zero_registrations':20,'target_condition_rows':7560,'tourism':'ETS两用途共用15份合格含水印数据，仅测一次；PhiMark只列S2完整历史凭据待核对，旧S1短历史不纳入','excluded_at_alpha_001':len(excluded)},
 'attacks':{'noise':{'levels':levels,'formula':'y=x_w+beta*s*z','z':'同一载体范围与公开坐标共享固定标准正态场，各算法和强度不重新抽样；新范围以20261112和范围ID的SHA256前8字节大端派生PCG64种子，旧范围完全沿用冻结噪声文件','scale':'固定原始训练期或原保护实验方案参照标准差，ddof=0；不使用攻击后数据重算','mask':'所有算法共享该任务已登记候选数值字段或有效观测，不只攻击该算法实际修改位置；常量、padding、标签及ID不动'},'quantization':{'levels':levels,'formula':'delta=beta*s; y=delta*rint(x_w/delta)','rounding':'零原点，半整数取偶数；s=0保持原值','distinction':'攻击舍入步长不同于嵌入量化步长'},'delete_random':{'levels':deletions,'rule':'保留k=max(1,floor((1-d)*N+1e-9))个单元；固定哈希顺序取前k个再恢复公开坐标顺序；强度间嵌套','seed':'20261112；旧范围沿用原dataset标识的SHA256排序；新范围标识包含数据版本、阶段、区域、范围，不含算法与强度','unit':'分类为记录；Electricity和Tourism为各序列时间点；周/日海温为空间观测位置（删除其全部时间记录）'},'crop_records_center':{'levels':retentions,'rule':'固定原存盘记录顺序，k=max(1,floor(q*N+1e-9))，从floor((N-k)/2)开始；这是记录子集截取，不是时间截取'},'crop_time':{'levels':retentions,'rule':'每个实体在原有效历史中取居中连续k点；保留原始时间ID，不压缩时间轴，不补值'},'crop_space':{'levels':retentions,'rule':'在登记的原始网格边界内取居中矩形，边长ceil(sqrt(q)*H)、ceil(sqrt(q)*W)；只保留原载体的传感器或海洋格点','denominator':'实际留下的载体观测单元/原载体观测单元；目标面积比例不冒充实际保留比例；空交集列不可评价，相同实际子集去重'}},
 'dataset_protocols':[
 {'dataset':'Dry Bean','scope':'S1已存test；S2已存train，分开评价','numeric_fields':'沿用登记的8个候选字段；不得用标签、ID或其他字段承载攻击','scale':'原始train逐字段标准差','structural':'随机记录删除、存盘行序居中截取'},
 {'dataset':'HTRU2','scope':'S1已存test；S2已存train，分开评价','numeric_fields':'沿用登记的6个候选字段','scale':'原始train逐字段标准差','structural':'随机记录删除、存盘行序居中截取；S1已有33档逐条件引用'},
 {'dataset':'Electricity','scope':'S1既有模型输入历史；S2完整训练历史，不能混用','numeric_fields':'各客户有效电力负荷观测','scale':'冻结训练期每客户标准差','structural':'按客户时间点随机删除、每客户时间居中截取；客户ID和原时间索引不变'},
 {'dataset':'Tourism','scope':'ETS完整训练历史，S1/S2载体共用；366条序列、未来24月不进入载体','numeric_fields':'lengths.npy界定的真实历史，padding不攻击、不计保留比例','scale':'原始训练历史每序列标准差','structural':'按每条有效长度随机删除与时间居中截取；不同序列不能按补齐后矩阵长度裁剪'},
 {'dataset':'周海温','scope':'已登记576周×100传感器观测，固定POD模型','numeric_fields':'传感器观测值，不扩展到全球待重建网格','scale':'冻结训练期每传感器标准差','structural':'随机删除传感器、连续周截取、真实全球网格居中空间矩形；周和格点ID保留'},
 {'dataset':'日海温','scope':'四区域分别评价，既有2012—2021载体','numeric_fields':'已登记有效海洋格点；不改陆地掩码、气候态和事件阈值','scale':'原实验方案冻结的每格点参照标准差，不用攻击样本重新估计','structural':'随机删除格点、连续日截取、区域真实网格居中空间矩形；四区域分开报告'}],
 'receiver':{'allowed':'攻击后数据、保留数据附带的公开ID/坐标、冻结密钥与原生辅助信息。原算法确需含原值的辅助信息单列依赖类别，不能宣称盲提取。','forbidden':'不传真实消息；不额外传删前位置映射、原始数值或攻击标签帮助恢复；不重新嵌入或注册','native':'保留原生分组、汇聚、ECC/CRC及最终信息位字段；同一算法不同适配版本不得混称','shape':'不能静默补零、插值、重编号或改分组来让删除输入可运行；不支持标记接口限制并说明，不赋假BER'},
 'scoring':{'primary':'各条件BER=错误及擦除信息位数/原始信息位总数；提取与评分分离','exceptions':'原生明确返回未恢复位计错；调用异常、超时或接口不支持单独记录，不自动赋0或1','secondary':'记录攻击后实际保留单元数、输入形状、相对水印载体的攻击失真、越界情况；不以嵌入预算过滤攻击结果','no_business_threshold':'报告BER曲线和既有用途影响，不作实际业务可用判定','aggregation':'按数据集、阶段、区域、消息长度、接收端依赖分别比较；逐攻击均值仅在网格完整时报告；不把缺项当0，不跨不同攻击语义汇总总mBER','legacy_mber':'HTRU2原有四类等权mBER保留原定义；新增海温第五类空间截取单列，不悄悄改变mBER定义','utility':'只引用攻击前用途结果，联列表述为同一初始载体的保护与用途表现；不声称攻击后用途保持'},
 'parameter_basis':{'grid':'噪声和舍入沿用既有1—2—5对数式七档；删除10%—90%逐10%及95%；截取保留90%—10%。用于覆盖弱至强扰动与复用HTRU2，不称领域标准或最优网格。','alpha':'本批仅alpha=.01，覆盖优先；随后才能讨论其他既有强度的敏感性，不据新攻击成绩改参数','scope':'同alpha不意味着相同实测失真、修改比例、消息长度或冗余；结果必须同时报告这些条件'},
 'execution_gate':['检查具体实现与任务准入','逐载体冻结文件哈希、数据版本、消息密钥来源、辅助信息及接收器版本','先检索已完成或已启动条件，语义和产物相同必须复用','结构攻击用合成机制测试核对接收接口，不在真实载体上重复试跑','固定攻击范围、随机源、尺度、掩码和实际索引；相同子集去重','运行授权后才执行，每条件一次，无自动重试；本配置没有运行入口'],
 'priority':['先只读核对历史条件与接收端依赖','第一批补齐六数据噪声和量化，14档/载体','第二批补删除、时间/记录截取及海温空间截取；不支持者保留范围说明','汇总BER曲线，与同载体已有用途结果关联，之后再安排参数敏感性'],
 'historical_caution':'旧报告含Dry Bean、电力、周/日海温部分攻击。找到同名记录不等于已匹配全部实验方案；尤其旧Farfoura、重分组诊断、零水印特征退化和旧Tourism载体不得直接并表。',
 'citations':[{'title':'WaterBench, ACL 2024','url':'https://aclanthology.org/2024.acl-long.83.pdf','location':'§3.2、§4.2—4.3、表4—5','evidence':'统一检测强度后联合报告检测和生成质量下降；检测z阈值与TPR校准目标不是业务生成质量合格线。'},{'title':'Monash Time Series Forecasting Archive, NeurIPS 2021','url':'https://forecastingdata.org/','location':'Results段及结果表','evidence':'按各数据集平均MASE比较并突出最佳方法；RMSE/MAE只适用于单位可比的特定任务。'},{'title':'HELM','url':'https://crfm.stanford.edu/2022/11/17/helm.html','location':'Multi-metric measurement、Standardization','evidence':'在统一场景中报告准确性等多指标，揭示权衡并明示覆盖缺口。'}]
}
dump(R/'configs/rp1/six_dataset_robustness_protocol_v1.json',protocol)
dump(O/'实验方案.json',protocol)
for name,rows in [('载体清单',carriers),('攻击条件清单',conditions),('六数据安排',summary),('未纳入的无攻击条件',excluded),('历史攻击记录索引',history)]:tablefile(name,rows)
wb=Workbook();wb.remove(wb.active)
for name,rows in [('六数据安排',summary),('载体清单',carriers),('攻击条件清单',conditions),('未纳入条件',excluded),('历史攻击索引',history)]:
 ws=wb.create_sheet(name)
 if rows:
  ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=22
wb.save(O/'六套数据鲁棒性实验方案与条件清单.xlsx')
def tab(rows):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table></div>'
b='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>六套数据鲁棒性评价实验方案与条件清单</title><style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#202b35;background:#f5f7fa;margin:0}main{max-width:1250px;margin:auto;padding:30px}h1,h2,h3{color:black}table{border-collapse:collapse;background:white;font-size:14px}th,td{padding:10px;border:1px solid #ccd3dc;text-align:left;vertical-align:top;min-width:95px}.scroll{overflow:auto}a{color:#175b92}section{background:white;padding:18px 24px;margin:20px 0;border:1px solid #dce3e9}li{margin:8px 0}code{overflow-wrap:anywhere}</style><main><h1>六套数据鲁棒性评价实验方案与条件清单</h1><p>本轮完成方案和现有材料核对，未运行攻击、提取、嵌入、训练或预测。建议先补齐六数据的噪声与量化评价，再完成删除和截取。所有条件均复用已保存载体；需先核对历史产物及接收端接口，再形成可执行清单。</p><p><a href="六套数据鲁棒性实验方案与条件清单.xlsx">下载Excel完整清单</a> · <a href="攻击条件清单.csv">逐条件CSV</a> · <a href="实验方案.json">完整实验方案JSON</a></p>'''
b+='<section><h2>一、是否必须设置业务合格阈值</h2><p>比较性评价可以用指标、基线和统一实验方案分析方法差异，不必预先设置统一业务合格线。需要判断能否满足特定用途时，应另给出该用途的接受标准。检测阈值、参数校准目标和业务接受标准分别承担不同作用。</p>'+tab(protocol['citations'])+'<p>以上依据是各benchmark实际采用的评价方式，不是声称论文明确宣布“评价不需要阈值”。WaterBench最接近水印保护与用途联合评价；其文本水印机制不能直接当作数值水印的攻击依据。</p></section>'
b+='<section><h2>二、范围及工作量</h2>'+tab(summary)+'<p>共187份含水印数据、20份零水印登记，展开为7560条目标条件。这是去重前的实验方案覆盖清单，不是7560次新实验：其中包括现有结果引用、历史待核对记录和接口尚不支持的条件。实际保留子集相同的档位还需去重。第一批14档×207份，共2898条噪声和量化目标条件，同样须扣除可复用结果。</p><p>Tourism两种用途共用15份合格含水印数据。零水印只列完整历史S2凭据待核对，旧S1短历史凭据不沿用。日海温四区域分别登记。所有未通过无攻击检查的条件保留在排除清单，不为了覆盖率调整参数。</p></section>'
b+='<section><h2>三、各数据的攻击对象</h2>'+tab(protocol['dataset_protocols'])+'</section>'
b+='<section><h2>四、攻击设置与参数依据</h2><p>固定嵌入强度α=0.01，沿用现有中间档及HTRU2主实验，不将其称为最优参数。噪声标准差和舍入步长均为预先确定的参照标准差的β倍，β取0.001、0.002、0.005、0.01、0.02、0.05、0.1。删除比例为10%至90%（间隔10%）及95%；截取目标保留比例为90%至10%（间隔10%）。海温另加九档空间截取。</p><p>这些档位用于覆盖弱到强的扰动并复用已有结果，是本项目的实验设计，不是领域通用阈值。噪声和舍入只处理既定公共候选数值；常量、补齐位置、标签和ID保持不变。攻击不裁剪或修补，越界情况保留，不能用嵌入预算过滤攻击结果。</p><p>随机删除采用固定种子20261112，强度间使用嵌套子集；噪声使用固定随机场，不增加重复种子。时间截取保留原时间坐标；空间截取以真实网格居中矩形选点，记录实际保留比例。完整公式、舍入规则和随机源定义见实验方案JSON。</p></section>'
b+='<section><h2>五、提取、评分与结果解释</h2><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in protocol['scoring'].values())+'</ul><p>保持原生恢复和分组流程，不额外添加纠错。原算法需要的含原值辅助信息单独登记；其结果不能与盲提取无区别排名。删除输入不支持时记录接口限制，不能补零、插值或传入删前位置映射来制造可运行结果。</p><p>QIM、NSHGW既有删除重分组诊断必须保留。CuiXu2020低BER存在特征退化解释，单独展示。零水印与修改型、32位与64位分别标注。</p></section>'
b+='<section><h2>六、先做什么及完成标准</h2><ol>'+''.join('<li>'+html.escape(v)+'</li>' for v in protocol['priority'])+'</ol><p>启动前每份载体须锁定文件、消息、密钥、尺度、有效掩码、原生辅助信息和接收器版本；每条已启动条件须先查重。第一批完成标准是六数据各算法条件都有结果引用、待测项或明确接口限制。第二批完成后给出逐攻击BER曲线与覆盖表，不用缺项填零形成总排名。</p><p>已有历史攻击索引共'+str(len(history))+'条；本轮只检查记录文件及来源，未重新验证全部载体数值或接收端实现。条件表中“历史同名条件待核对”不等于准入通过，也不允许重跑。新实验方案未修改现有运行入口或实验名单。</p></section></main></html>'
(O/'六套数据鲁棒性评价实验方案.html').write_text(b)
dump(O/'source_manifest.json',{'files':used,'note':'哈希覆盖本轮读取的记录和实验方案，不代表全部大数组及接收端已核验'})
assert len({r['条件编号'] for r in conditions})==len(conditions)
assert len({(r['载体编号'],r['攻击'],r['攻击强度']) for r in conditions})==len(conditions)
assert all((R/c['保护记录']).exists() for c in carriers)
assert all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in used.items())
verification={'status':'PASS','scope':'清单完整性、唯一编号、保护来源存在、读取来源未变；非实验或接收端验证','carriers':len(carriers),'modified':187,'zero':20,'target_rows':len(conditions),'phase1_rows':sum(r['优先级']=='第一批' for r in conditions),'statuses':dict(collections.Counter(r['当前状态'] for r in conditions)),'historical_index':len(history),'sources_unchanged':len(used),'unresolved_carrier_files':sum(not c['已定位载体文件'] for c in carriers),'no_new_experiments':True}
dump(O/'verification.json',verification)
print(json.dumps(verification,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
