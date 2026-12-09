"""Once-only native PhiMark registrations on frozen task inputs; no task execution."""
import os
for _n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_n]='1'
from pathlib import Path
import sys,json,hashlib,shutil,time,traceback,concurrent.futures,html,csv
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'scripts/rp1')]
from src.watermark.benchmark import phimark_source_v1 as phi
from k1_phimark_adapter_v1 import keys
from benchmark_contract_v1 import require_admission,native_information_bits,score_information_bits,CLAIMS
O=R/'reports/rp1_phimark_task_expansion_20261117_v1'
CFG=R/'configs/rp1/phimark_task_expansion_v1.json'
REG=R/'configs/rp1/benchmark_registry_v1.json'
METHOD='PhiMark-task-expansion-v1'
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def rel(p):return str(Path(p).relative_to(R))
def claim(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f)
def verify(files):
 for p,h in files.items():assert sha(R/p)==h,p
def carrier(c):
 p=R/c['input'];a=np.load(p,allow_pickle=False)
 if isinstance(a,np.lib.npyio.NpzFile):
  with a:x=a[c['array']].copy()
 else:x=np.asarray(a)
 assert x.ndim==2 and np.isfinite(x).all()
 valid=np.ones(x.shape,bool)
 if c.get('lengths'):
  lengths=np.load(R/c['lengths']);assert len(lengths)==len(x)
  valid=np.arange(x.shape[1])[None,:]<lengths[:,None]
 return x,valid
def candidates(x,valid):return np.asarray(x[valid],dtype=np.float64).reshape(-1,1)
def synth():
 p=O/'synthetic';claim(p/'started.json',{'one_run':True})
 x=np.linspace(-3,19,4096).reshape(64,64);x[0,0]=-0.;valid=np.ones_like(x,bool);valid[:3,-2:]=False
 a=candidates(x,valid);k1,k2=keys(hashlib.sha256(b'PhiMark-expansion-synthetic').digest());bits=np.unpackbits(np.frombuffer(b'\x07\x55\x70\x5c',np.uint8))
 params,search=phi.select_parameters(a,['value'],32,20261114);assert params
 side,diag=phi.register(a,['value'],k1,k2,bits,params);dump(p/'certificate.json',side)
 np.save(p/'carrier.npy',x);saved=np.load(p/'carrier.npy');out=phi.extract(candidates(saved,valid),['value'],k1,k2,read(p/'certificate.json'))
 strings=phi.canonical_table(a,['value'])
 j=phi.java_bridge(dict(operation='extract',columns=strings,parameters=[[v['m'],v['e']] for v in params],key1=k1,key2=k2,length=32,codes=[''.join(map(str,np.unpackbits(np.frombuffer(bytes.fromhex(code),np.uint8)))) for v in side['attributes'] for code in v['codes_hex']]))
 assert np.array_equal(saved,x) and out['bits']==bits.tolist()==list(map(int,j['bits']))
 try:phi.canonical_table(np.array([[np.nan]]),['value']);raise AssertionError('NaN accepted')
 except ValueError:pass
 assert candidates(saved,valid).size==4090
 dump(p/'result.json',dict(status='PASS',negative_and_signed_zero=True,padding_excluded=True,save_reload_identical=True,java_native_matches=True,no_truth_to_decoder=True,search=search,diagnostics=diag))
def prepare():
 assert not CFG.exists() and not (O/'run_manifest.json').exists()
 O.mkdir(parents=True,exist_ok=True);synth()
 c=dict(method=METHOD,source_commit=phi.SOURCE_COMMIT,implementation_basis='固定公开源码适配；沿用已核验原生GA、哈希、消息绑定和提取流程',authorization='用户明确要求适配并开始其余四数据集零水印实验',repeats=1,attack='none',extra_ecc_crc=False,information_bits=32,distortion_budget=0,workers=4,automatic_retry=False,ga=read(R/'configs/rp1/k1_phimark_v9.json')['ga'],seed=20261114,conditions=[],input_rule='每个真实标量观测作为一条记录，按原数组C顺序组织为单一value数值属性；保留原单位、零值、负值；不归一化，不重排原载体，不用标签、时间或坐标计算掩码。仅排除已登记填充位置。',scope='注册完整既定任务输入，不注册未用于当前任务的全球海温场。分区机制使用数值特征，不检验时间与空间顺序。',message_hex=hashlib.sha256(b'K1-utility-20261114/message').digest()[:4].hex(),key_derivation='沿用K1根密钥及PhiMark SK1/SK2派生',new_model_fits=0,new_predictions=0,output=rel(O))
 files={};old={'electricity':'reports/rp1_k2_watermark_s1_20261115_v2_gpu','tourism':'reports/rp1_tourism_watermark_20261116_v1'}
 for task in old:
  spec=read(R/f'configs/rp1/{task}_four_s2_v1.json')
  refs=[spec['clean_prediction'],spec['targets_file'],spec['baseline_estimator'],spec['series_file'],f'configs/rp1/{task}_four_s2_v1.json']
  for stage in ['S1','S2']:
   row=dict(id=task+'_'+stage,dataset=spec['dataset'],name='Electricity（电力负荷）' if task=='electricity' else 'Tourism（月度旅游需求）',stage=stage,input=old[task]+'/inputs.npz' if stage=='S1' else spec['train_file'],array='history' if stage=='S1' else None,utility_references=refs,purpose='固定原模型及预测' if stage=='S1' else '训练数据不变，复用原模型及干净评价结果')
   if task=='tourism' and stage=='S2':row['lengths']=spec['lengths_file']
   if task=='tourism' and stage=='S1':assert np.load(R/spec['lengths_file']).min()>=52
   c['conditions'].append(row)
 base='reports/rp1_k3_reconstruction_20261115_v1'
 c['conditions'].append(dict(id='weekly_S1',dataset='oisst_v2_weekly_global_1990_2016',name='NOAA OI SST V2（周海温）',stage='S1',input=base+'/baseline/observations.npy',array=None,utility_references=[base+'/baseline/result.json',base+'/baseline/model.npz',base+'/baseline/receiver_metadata.npz',base+'/baseline/coefficients.npy'],purpose='固定100观测位置、576周，复用原POD重建结果'))
 base='reports/rp1_k4_mhw_20261115_v1'
 for region in read(R/'configs/rp1/k4_mhw_domain_v1.json')['regions']:
  rid=region['id'];c['conditions'].append(dict(id='daily_'+rid,dataset='oisst_v21_daily_'+rid,name='NOAA OISST v2.1（日海温）/'+region['name'],stage='S3',input=base+'/inputs/'+rid+'/arrays.npz',array='original',utility_references=[base+'/baseline/'+rid+'/result.json',base+'/baseline/'+rid+'/arrays.npz',base+'/baseline/'+rid+'/events.json','configs/rp1/k4_mhw_domain_v1.json'],purpose='2012—2021区域海温注册；气候参照不变，复用原热浪事件与成员日结果'))
 for row in c['conditions']:
  x,v=carrier(row);row.update(shape=list(x.shape),candidate_cells=int(v.sum()),padding_cells=int((~v).sum()))
  for p in [row['input']]+row['utility_references']+([row['lengths']] if row.get('lengths') else []):files[p]=sha(R/p)
 for root in [R/'third_party/phimark'/phi.SOURCE_COMMIT,phi.CLASSES]:
  for p in root.rglob('*'):
   if p.is_file() and p.suffix in ['.java','.jar','.class']:files[rel(p)]=sha(p)
 for p in [Path(__file__),R/'scripts/rp1/k1_phimark_adapter_v1.py',R/'scripts/rp1/benchmark_contract_v1.py',R/'src/watermark/benchmark/phimark_source_v1.py',O/'synthetic/result.json']:
  files[rel(p)]=sha(p)
 dump(CFG,c);files[rel(CFG)]=sha(CFG)
 reg=read(REG);dump(O/'before/benchmark_registry_v1.json',reg);assert METHOD not in [r['id'] for r in reg['methods']]
 entry=dict(id=METHOD,family='PhiMark',aliases=[],status='admitted',reason='四数据集既定任务载体的零修改数值适配；合成Java对照通过，真实条件单次核验',datasets=sorted({r['dataset'] for r in c['conditions']}),stages=['S1','S2','S3'],information_bits=32,native_output=dict(field='bits',reviewed=True),approved_source_sha256={p:h for p,h in files.items() if p.startswith(('scripts/','src/','third_party/')) or p==rel(CFG)},source='src/watermark/benchmark/phimark_source_v1.py',runner=rel(Path(__file__)),config=rel(CFG))
 reg['methods'].append(entry);reg.setdefault('task_execution',{})['phimark_task_expansion_v1']={'config':rel(CFG),'method':METHOD};dump(REG,reg);dump(O/'admission_snapshot.json',entry)
 dump(O/'run_manifest.json',dict(files=files,conditions=[r['id'] for r in c['conditions']],created_unix=time.time()))
 for p in [CFG,Path(__file__)]:shutil.copy2(p,O/p.name)
 dump(R/'configs/rp1/zero_task_expansion_current.json',dict(status='prepared',config=rel(CFG),entrypoint=rel(Path(__file__)),output=rel(O)))
 print('PREPARED',len(c['conditions']),flush=True)
def worker(row):
 c=read(CFG);require_admission(METHOD,row['dataset'],row['stage']);p=O/'conditions'/row['id']
 ident=dict(dataset=row['dataset'],method=METHOD,stage=row['stage'],operation='zero_registration',input_sha256=sha(R/row['input']),information_bits=32)
 claim(CLAIMS/(hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()+'.json'),ident);claim(p/'started.json',dict(time=time.time(),identity=ident))
 rec=dict(condition=row['id'],dataset=row['name'],stage=row['stage'],new_model_fits=0,new_predictions=0)
 try:
  x,valid=carrier(row);a=candidates(x,valid);assert a.size==row['candidate_cells']
  k1,k2=keys(hashlib.sha256(b'K1-utility-20261114/key').digest());dump(p/'private_credentials.json',dict(key1=k1,key2=k2));dump(p/'scorer_reference.json',dict(payload_hex=c['message_hex']))
  start=time.monotonic();params,search=phi.select_parameters(a,['value'],32,c['seed']);dump(p/'parameter_search.json',dict(parameters=params,columns=search));rec['search_seconds']=time.monotonic()-start
  if not params:
   rec.update(status='not_eligible',reason='原生GA没有选出满足目标的参数；不调参或重跑',utility_references=[]);dump(p/'result.json',rec);return rec
  start=time.monotonic();side,diag=phi.register(a,['value'],k1,k2,np.unpackbits(np.frombuffer(bytes.fromhex(c['message_hex']),np.uint8)),params);rec['register_seconds']=time.monotonic()-start
  dump(p/'receiver_certificate.json',side);dump(p/'registration_diagnostics.json',diag);np.save(p/'carrier.npy',x);np.save(p/'valid_mask.npy',valid);del a
  saved=np.load(p/'carrier.npy');mask=np.load(p/'valid_mask.npy');assert saved.dtype==x.dtype and saved.shape==x.shape and saved.tobytes()==x.tobytes() and np.array_equal(mask,valid)
  start=time.monotonic();native=phi.extract(candidates(saved,mask),['value'],k1,k2,read(p/'receiver_certificate.json'));rec['extract_seconds']=time.monotonic()-start;dump(p/'native_extraction.json',native)
  bits=native_information_bits(METHOD,native,32);score=score_information_bits(bits,bytes.fromhex(c['message_hex']));empty=sum(d['empty_partitions'] for d in diag['attributes'])
  eligible=score['errors']==0
  rec.update(status='completed' if eligible else 'ber_nonzero',recovery=score,data_bitwise_unchanged=True,modified_cells=0,nrmse=0.0,distortion_budget=0,utility_gate=eligible,shape=row['shape'],candidate_cells=row['candidate_cells'],padding_cells=row['padding_cells'],partition_count=sum(q['m'] for q in params),empty_partitions=empty,mask_one_bits=sum(int(np.count_nonzero(np.unpackbits(np.frombuffer(bytes.fromhex(code),np.uint8))^np.unpackbits(np.frombuffer(bytes.fromhex(c['message_hex']),np.uint8)))) for a0 in side['attributes'] for code in a0['codes_hex']),auxiliary=dict(net_code_bytes=diag['net_code_bytes'],certificate_bytes=(p/'receiver_certificate.json').stat().st_size,credentials_bytes=(p/'private_credentials.json').stat().st_size,original_values_saved_in_certificate=False,direct_message_field=False,empty_partition_discloses_message=bool(empty),mapping='冻结原任务坐标和有效位置；valid_mask.npy为完整性核验副本，公开任务元数据不计入登记码'),utility_references=row['utility_references'] if eligible else [],utility_change=0 if eligible else None,utility_evidence='原输入逐位不变，复用固定原始模型或程序结果；训练用途复用原模型，不新增随机训练结果')
 except Exception:rec.update(status='error',error=traceback.format_exc())
 rec['finished_unix']=time.time();dump(p/'result.json',rec);dump(p/'artifacts.json',{q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='artifacts.json'});print(row['id'],rec['status'],rec.get('recovery',{}).get('ber'),flush=True);return rec
def report():
 c=read(CFG);verify(read(O/'run_manifest.json')['files']);rows=[read(O/'conditions'/r['id']/'result.json') for r in c['conditions']]
 for r in c['conditions']:
  p=O/'conditions'/r['id'];result=read(p/'result.json')
  if (p/'artifacts.json').exists():
   for n,h in read(p/'artifacts.json').items():assert sha(p/n)==h
  if result['status']=='completed':
   original,valid=carrier(r);saved=np.load(p/'carrier.npy');assert original.tobytes()==saved.tobytes()
   b=read(p/'native_extraction.json')['bits'];assert score_information_bits(b,bytes.fromhex(c['message_hex']))==result['recovery'];phi.validate_certificate(read(p/'receiver_certificate.json'))
 summary=dict(status='completed' if all(r['status']=='completed' for r in rows) else 'completed_with_exclusions',conditions=rows,completed=sum(r['status']=='completed' for r in rows),total=len(rows),new_model_fits=0,new_predictions=0,old_inputs_unchanged=True)
 dump(O/'run_summary.json',summary);dump(O/'verification.json',dict(status='PASS',frozen_sources_unchanged=True,read_only=True,new_extractions=0,completed=summary['completed']))
 table=[]
 for r in rows:table.append({'数据集':r['dataset'],'用途':{'S1':'模型输入','S2':'训练','S3':'领域计算'}[r['stage']],'状态':r['status'],'BER':r.get('recovery',{}).get('ber','—'),'修改单元':r.get('modified_cells','—'),'登记码字节':r.get('auxiliary',{}).get('net_code_bytes','—'),'证书文件字节':r.get('auxiliary',{}).get('certificate_bytes','—'),'空分区':r.get('empty_partitions','—')})
 with (O/'零水印扩展结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 grid='<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in table[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r.values())+'</tr>' for r in table)+'</table>'
 page='<meta charset="utf-8"><title>PhiMark零水印数据覆盖扩展</title><style>body{font-family:sans-serif;max-width:1250px;margin:36px auto;line-height:1.7}table{border-collapse:collapse;width:100%}td,th{padding:9px;border:1px solid #ccd4dc;text-align:left}th{background:#edf2f7}</style><h1>PhiMark零水印数据覆盖扩展</h1><p>本轮覆盖两套预测数据、周海温重建输入和日海温四个区域，共9个新条件，完成'+str(summary['completed'])+'个。每个条件一次注册和无攻击提取；32位原始消息，失真预算为0。</p>'+grid+'<h2>用途结果如何处理</h2><p>逐位核对注册前后数据；BER为0且数值不变后，复用原预测、重建或热浪结果。训练数据没有改变，复用原模型。新增训练与预测均为0，结果不并入修改型算法的用途排名。</p><h2>输入与辅助信息</h2><p>保留完整既定任务载体，将同一变量的真实数值按原顺序作为value属性；旅游训练序列填充位不参与。时间、坐标、标签、气候参照和目标不参与消息绑定。周海温范围为576周×100观测位置，日海温范围为既定四区域2012—2021数据。</p><p>登记证书保存分区参数与异或码，不存原始数据。空分区会直接暴露对应消息，表中单列。无攻击恢复不代表已经验证鲁棒性或时间空间顺序保持。</p><p>实现依据为已固定的PhiMark公开源码。未新增算法家族；零水印仍为3种，本轮扩展其中PhiMark的数据覆盖。</p><p><a href="零水印扩展结果.csv">下载结果表</a> · <a href="run_summary.json">逐条件证据</a> · <a href="verification.json">只读核验</a></p>'
 (O/'零水印四数据集扩展结果.html').write_text(page)
 dump(R/'configs/rp1/zero_task_expansion_current.json',dict(status=summary['status'],config=rel(CFG),entrypoint=rel(Path(__file__)),output=rel(O),report=rel(O/'零水印四数据集扩展结果.html'),summary=rel(O/'run_summary.json')))
 print('SUMMARY',summary['completed'],'/',len(rows),flush=True)
def run():
 c=read(CFG);verify(read(O/'run_manifest.json')['files']);claim(O/'batch_started.json',dict(time=time.time(),conditions=9,retries=False))
 with concurrent.futures.ProcessPoolExecutor(max_workers=c['workers']) as pool:
  futures=[pool.submit(worker,row) for row in c['conditions']]
  for f in concurrent.futures.as_completed(futures):f.result()
 report()
if __name__=='__main__':
 action=sys.argv[1] if len(sys.argv)>1 else 'validate'
 if action=='prepare':prepare()
 elif action=='run':run()
 elif action=='report':report()
 elif action=='validate':verify(read(O/'run_manifest.json')['files']);print('VALID; no experiments run')
 else:raise ValueError(action)
