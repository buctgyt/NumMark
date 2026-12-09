"""Read frozen metadata and saved outputs; no embedding, extraction or attacks."""
import csv,hashlib,html,json,os
from pathlib import Path
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,Font,PatternFill
ROOT=Path(__file__).resolve().parents[2];SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
 p=ROOT/p;SOURCES[str(p.relative_to(ROOT))]=sha(p);return p

def read(p):return json.loads(track(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
C=read('configs/rp1/htru2_parameter_audit_v1.json');OUT=ROOT/C['output'];OUT.mkdir(exist_ok=True)
if (OUT/'delivery_manifest.json').exists():raise RuntimeError('Published audit is frozen')
track('scripts/rp1/build_htru2_parameter_audit_v1.py')
protected={}
for name in ['run_manifest.json','result_manifest.json','delivery_manifest.json']:
 protected.update(read('reports/rp1_qns_deletion_reextraction_20261115_v5/'+name)['files'])
for p,h in protected.items():assert sha(ROOT/p)==h,p
sources=read(C['sources']);results=read(C['current_results']);review=read('reports/rp1_htru2_robustness_review_20261115_v3/method_review.json')
R={r['实现版本']:r for r in review};D={r['method']:r for r in C['rows']};details=[];main=[];costs=[];paper_rows=[]
for p in ['scripts/rp1/k1_qim_grouped_v2.py','scripts/rp1/qns_deletion_receivers_v4.py','scripts/rp1/htru2_deletion_receivers_v2.py','scripts/rp1/k1_message_extensions_v1.py','scripts/rp1/k1_message_extensions_v2.py','scripts/rp1/k1_remaining_adapters_v7.py','scripts/rp1/k1_scpw_adapter_v8.py','src/watermark/benchmark/classic_numeric_v1.py','src/watermark/benchmark/li2005_numeric_v1.py','src/watermark/benchmark/image_payload_v2.py','src/watermark/benchmark/image_payload_v3.py','src/watermark/benchmark/image_payload_v4.py','src/watermark/benchmark/coverage2_methods.py','src/watermark/benchmark/coverage3_methods.py']:
 track(p)
assert len(sources)==len(D)==19
for s in sources:
 method=s['method'];d=D[method];prev=R[method];source=s['source'];rec=read(source+'/result.json');emb=rec.get('embedding',{});checks=rec['input_checks'];track(s['source_config'])
 nativefile=ROOT/source/'native_extraction.json';native=read(str(nativefile.relative_to(ROOT))) if nativefile.exists() else {}
 counts=emb.get('votes_per_bit',emb.get('votes_per_message_position',emb.get('group_sizes')))
 count_kind='登记分配次数' if method.startswith('DCT') else '嵌入位置数' if counts else '未保存'
 if method=='SCPW-k1-v8':counts=[sum(v) for v in native['votes']];count_kind='原生位票数（一条可投多位）'
 number=sum(counts) if counts else None
 if method=='Farfoura-PEE-k1-v7':number=emb['carriers'];count_kind='资格单元数'
 if method=='WATERMILL-k1-v7':number=emb['pairs'];count_kind='完整配对数'
 if method=='GAHSW-k1-v7':number=sum(b['peak_carriers'] for b in emb['blocks']);count_kind='峰值载体数'
 if method=='SDHSW-k1-v7':number=emb['repeated_bit_slots'];count_kind='原生重复位槽数'
 before=prev['删除前载体或结构']
 if number is not None:
  before=f'{number}个{count_kind}；平均{number/s["bits"]:.2f}/位'
  if counts:before+=f'；逐位{min(counts)}—{max(counts)}'
 if method=='SelfID-k1-v7':before+='；719种高位字'
 post=next(r for r in results if r['method']==method and r['attack']=='delete_random' and r['level']==.9)
 support=None;post_native=None
 if method in ['QIM-grouped64-v2','NSHGW-k1-v7']:
  post_native=str(Path(post['source']).parent/'native.json');n=read(post_native);support=n['support_per_bit']
 elif method in ['WATERMILL-k1-v7','Farfoura-PEE-k1-v7','GAHSW-k1-v7','SDHSW-k1-v7']:
  post_native=f'reports/rp1_htru2_robustness_20261115_v2/conditions/{method}/delete_random_0.9/native.json';n=read(post_native)
  # Four receivers store native vote matrices.
  support=[sum(v) for v in n['votes']]
 if support is not None:
  after=f'{sum(support)}个有效证据；覆盖{sum(v>0 for v in support)}/{s["bits"]}位；每位{min(support)}—{max(support)}'
 else:
  after='剩358条记录；攻击后逐位证据未保存'
  if s['zero']:after='剩358条记录；按注册凭据重算特征，逐位证据未保存'
 after+=f'；BER={post["recovery"]["ber"]:g}'
 side_bytes=prev['专用辅助文件字节'];id_bytes=prev['公开ID映射字节'];aux=prev['辅助信息']
 if method in ['QIM-grouped64-v2','NSHGW-k1-v7']:
  ident=f'reports/rp1_qns_deletion_correction_20261115_v4/receivers/{method}/identity.json';id_bytes=track(ident).stat().st_size
  aux=('原始公开ID、字段序和上下文；无原值。' if method.startswith('QIM') else '原预测器/峰空位/范围＋原始公开ID；无原值。')
 if method=='PhiMark-k1-v9':side_bytes=track(source+'/receiver_certificate.json').stat().st_size
 else:
  sf=ROOT/source/'extraction_side.json'
  if sf.exists():assert track(str(sf.relative_to(ROOT))).stat().st_size==side_bytes
 nrmse=checks.get('nrmse_all_fields_train_sd',checks.get('budget_contract',{}).get('nrmse'))
 if s['zero']:nrmse=0.
 assert nrmse is not None
 modified=checks.get('modified_cells',0);total=checks.get('total_cells',3580*8)
 native_changed=emb.get('changed_native_cells',emb.get('changed_tick_cells',emb.get('embedding_changed_cells',emb.get('changed_tuples'))))
 if s['zero']:native_changed=0
 cost={'算法':prev['算法'],'实际NRMSE':nrmse,'全部数值修改数':modified,'总单元数':total,'修改比例':modified/total,'格转换后的原生修改数':native_changed if native_changed is not None else '未单列保存','专用辅助JSON字节':side_bytes,'额外完整ID登记字节':id_bytes,'辅助内容':aux}
 row={'算法／信息位':f'{prev["算法"]}／{s["bits"]}位','当前配置':d['parameters'],'删除前承载情况':before,'删除90%后的证据':after,'判断与处理':d['decision']+'。'+d['action']}
 main.append(row);costs.append(cost)
 detail=dict(d,display_name=prev['算法'],information_bits=s['bits'],zero=s['zero'],source=source,source_config=s['source_config'],before=before,after=after,effective_units=number,evidence_kind=count_kind,per_bit_counts=counts,post_support=support,post_native=post_native,ber90=post['recovery']['ber'],cost=cost,embedding_parameters=emb.get('parameters',{}))
 if d['paper_id']:
  paper=read(C['output']+f'/evidence/paper_{d["paper_id"]}.json');track(paper['source']);detail['paper_source']=paper['source']
  paper_rows.append({'算法':prev['算法'],'原文核对':d['paper_comparison'],'当前解释':d['origin'],'PDF页码':','.join(map(str,d['pdf_pages'])),'论文文件':paper['source']})
 details.append(detail)
# Assert concrete findings against saved metadata, rather than recomputing extraction.
by={r['method']:r for r in details}
assert by['QIM-grouped64-v2']['effective_units']==21480 and min(by['QIM-grouped64-v2']['post_support'])==22
assert by['ATBaM-lattice64-v1']['effective_units']==3580
assert by['Farfoura-PEE-k1-v7']['effective_units']==3858>3580
assert sum(by['NSHGW-k1-v7']['post_support'])==22
assert by['Li2005-lattice64-v1']['effective_units']==3580
assert all(r['ber90']==next(x['recovery']['ber'] for x in results if x['method']==r['method'] and x['attack']=='delete_random' and x['level']==.9) for r in details)
decisions=[
 {'顺序':'1','决定':'优先修正Farfoura的原文对应','依据':'当前遍历全部候选单元；原文按记录抽样后每条选一个属性。','处理':'先修选择/定位流程并做合成核验，再提交固定真实数据配置。旧结果保留为本地适配证据；本轮不改算法、不运行实验。'},
 {'顺序':'2','决定':'固定下一批代表配置的选择规则','依据':'QIM、ATBaM、Gort当前位于高覆盖端，单一α没有约束冗余和辅助信息。','处理':'依据原文参数含义、既定消息长度及训练/开发数据确定每种算法一套配置；保留原生分组，不强行统一票数，不按当前删除BER反向选参。'},
 {'顺序':'3','决定':'保留当前固定配置结果','依据':'高冗余能够解释低BER，不能据此否定已保存读数；Li2005平均冗余与原文一组实验接近。','处理':'当前结果作为3580记录、固定消息、ID与辅助信息完整条件下的结果；32/64位和修改型/零水印分开，实际失真与辅助大小并列。'},
 {'顺序':'4','决定':'不扩大删除梯度，不补重复种子','依据':'目前缺口在配置依据及原文对应，95%—99%不能解决。','处理':'继续使用10/30/50/70/90%。参数影响研究另立协议；本次无新嵌入、提取、攻击、训练。'}]
summary={'reviewed_methods':19,'modified_methods':16,'zero_methods':3,'priority_original_flow_correction':['Farfoura-PEE-k1-v7'],'high_coverage_profiles':['QIM-grouped64-v2','ATBaM-lattice64-v1','Gort2017-lattice64-v1'],'paper_files_checked':7,'new_experiments':0,'new_extractions':0,'decisions':decisions,'disposition_counts':dict(Counter(r['decision'] for r in details))}
dump(OUT/'audit_details.json',details);dump(OUT/'main_table.json',main);dump(OUT/'cost_table.json',costs);dump(OUT/'paper_comparison.json',paper_rows);dump(OUT/'summary.json',summary)
for filename,rows in [('参数与冗余对照表.csv',main),('失真与辅助信息.csv',costs)]:
 with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
wb=Workbook();wb.remove(wb.active)
for name,rows in [('决策',decisions),('参数与冗余',main),('实际成本',costs),('原文对照',paper_rows)]:
 ws=wb.create_sheet(name);ws.append(list(rows[0]));[ws.append(list(r.values())) for r in rows];ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for cells in ws:
  for cell in cells:cell.alignment=Alignment(wrap_text=True,vertical='top');cell.font=Font(name='微软雅黑',size=11)
 for c in ws[1]:c.fill=PatternFill('solid',fgColor='E7EEF5');c.font=Font(name='微软雅黑',size=11,bold=True)
 for cells in ws.columns:ws.column_dimensions[cells[0].column_letter].width=23 if name=='实际成本' else 48
 for i in range(2,ws.max_row+1):ws.row_dimensions[i].height=110 if name!='实际成本' else 80
 ws.row_dimensions[1].height=40
wb.save(OUT/'HTRU2_参数与冗余审查.xlsx')
e=lambda x:html.escape(str(x))
def table(rows):return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+e(k)+'</th>' for k in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(v)+'</td>' for v in r.values())+'</tr>' for r in rows)+'</tbody></table></div>'
def link(path,label):return '<a href="'+e(os.path.relpath(ROOT/path,OUT))+'">'+e(label)+'</a>'
css='body{margin:0;background:#f4f6f8;color:#24313e;font:16px/1.7 "Microsoft YaHei",sans-serif}main{max-width:1460px;padding:28px;margin:auto}header,section,details{background:#fff;border:1px solid #dce3e9;border-radius:8px;padding:22px;margin-bottom:20px}h1,h2{color:#111}h1{margin-top:0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{border:1px solid #dce3e9;padding:11px;vertical-align:top;text-align:left}th{background:#eaf0f5}td{min-width:100px}td:last-child{min-width:240px}.scroll{overflow:auto}a{color:#175e91}summary{font-weight:bold;cursor:pointer}.lead{font-size:19px}nav{display:flex;gap:22px;flex-wrap:wrap}'
body='<header><h1>HTRU2参数与冗余审查</h1><p class="lead">19种实现已审查。QIM、ATBaM和Gort当前采用高覆盖配置；Farfoura的载体选择流程与原文不同，应优先修正。其余方法按各自有效证据解释，不能因BER低就判为参数极端。</p><p>本轮只读取冻结配置、代码、论文和已保存结果，没有嵌入、提取、生成攻击或训练。重点核对7份原文，其余方法依据已冻结的实现登记；逐项来源在下方展开。</p><nav>'+link(C['output']+'/HTRU2_参数与冗余审查.xlsx','下载Excel')+link(C['output']+'/参数与冗余对照表.csv','主表CSV')+link('reports/rp1_qns_deletion_reextraction_20261115_v5/HTRU2_鲁棒性修正汇总.html','现有鲁棒性结果')+'</nav></header>'
body+='<section><h2>先做什么</h2>'+table(decisions)+'</section>'
body+='<section><h2>当前比较能说明什么</h2><p>现有结果比较的是固定实现配置的表现：3580条HTRU2记录、32或64位消息、保留原始ID和辅助信息，随机删行后剩余数值不变。统一α=0.01控制改动预算，但不保证实际失真、重复承载次数和辅助存储相同。因此可以报告各配置的BER，不能据此给出脱离配置的算法总体优劣排名。</p><p>QIM在删除前每位335—336个单元，删除90%后仍有22—46个；ATBaM当前每位平均55.94个记录，原文实验约5.44个；Gort在记录和属性两个选择因子均为1时使用14463个位置，平均225.98个/位。高覆盖有真实成本，需要与失真和辅助信息一起看。</p><p>64位本身不构成“人为缩短”的证据：Farfoura原文同样采用64位；Li2005当前每位55.94次，与原文一组串谋实验设置的50次接近。原文的任务、规模和评分口径不同，不能直接对照曲线。</p></section>'
body+='<section><h2>参数与冗余对照表</h2><p>“承载数量”按原生机制记录单元、配对或位槽；这些单位不同，不把它们混成统一冗余分数。未保存的攻击后逐位证据明确标出。</p>'+table(main)+'</section>'
body+='<details><summary>实际失真、修改范围与辅助信息</summary><p>全部数值修改数包含精度转换；格转换后的原生修改数只统计水印步骤造成的变化。两者都不等于有效载体数：本来符合目标位的单元可承载消息却不发生修改，直方图移位也可修改不投票的单元。ID登记和专用JSON按实际文件字节分别列出；不含公共配置、密钥与原有记录ID列，不能称为接收端全部存储。PhiMark净登记码1904字节是其10340字节JSON内部内容，不能重复相加。</p>'+table(costs)+'</details>'
body+='<details><summary>原文与当前配置的关键对照</summary>'+table(paper_rows)+'</details>'
for d in details:
 body+='<details><summary>'+e(d['display_name'])+'：来源和判断依据</summary><p>'+e(d['origin'])+'</p><p>'+e(d['paper_comparison'])+'</p><p>'+e(d['action'])+'</p><p>'+link(d['source_config'],'冻结配置')+' · '+link(d['source']+'/result.json','原嵌入诊断与失真')
 if d['post_native']:body+=' · '+link(d['post_native'],'删除90%原生证据')
 if d.get('paper_source'):body+=' · '+link(d['paper_source'],'原文PDF（页码'+','.join(map(str,d['pdf_pages']))+'）')
 body+='</p></details>'
body+='<section><h2>下一批实验的选择规则</h2><p>先确定真实用途要求的消息长度、字段约束和失真预算，保持不同算法相同的数据与攻击计划。每种算法依据原文可调参数和训练／开发数据登记一套代表配置，记录实际载体、失真和辅助信息；不根据已看到的删除曲线挑参数。保留原生分组与汇聚，不通过强制相同票数抹去算法机制差异。</p><p>QIM全覆盖、ATBaM和Gort高覆盖结果继续保留。只有要回答“参数改变会怎样”时，才另设多参数实验；不为制造误码更换消息或扩大到99%删除。Farfoura先修选择流程，再确定是否开展新的真实数据条件。本轮不更改准入名单或任何冻结分数。</p></section>'
(OUT/'HTRU2_参数与冗余审查.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HTRU2参数与冗余审查</title><style>'+css+'</style><main>'+body+'</main></html>')
for p,h in SOURCES.items():assert sha(ROOT/p)==h,p
for p,h in protected.items():assert sha(ROOT/p)==h,p
check=load_workbook(OUT/'HTRU2_参数与冗余审查.xlsx',read_only=True,data_only=True)
assert check['参数与冗余'].max_row==20 and check['实际成本'].max_row==20
for ws in check:
 for row in ws.values:assert all(v is not None and str(v).strip() for v in row)
check.close()
dump(OUT/'source_manifest.json',{'files':SOURCES,'protected_files':protected})
dump(OUT/'verification.json',dict(status='PASS',reviewed_methods=19,source_files=len(SOURCES),protected_files=len(protected),new_embedding=0,new_extractions=0,new_attacks=0,new_training=0,unchanged_saved_scores=380))
print(json.dumps(read(C['output']+'/verification.json'),ensure_ascii=False))
