"""Merge verified utility completion and AK parameter observations without rewriting history."""
from pathlib import Path
import sys,csv,json,hashlib,statistics,math,io
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.rp1 import build_protection_utility_master_v1 as h
OUT=ROOT/'reports/rp1_nonqim_joint_v1'
FILES={}
def read(p):
 p=ROOT/p;data=p.read_bytes();FILES[str(p.relative_to(ROOT))]=hashlib.sha256(data).hexdigest();return data.decode('utf-8-sig')
def js(p):return json.loads(read(p))
def rows(p):return list(csv.DictReader(io.StringIO(read(p))))
def dump(name,obj):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def save(name,rr):
 fields=list(dict.fromkeys(k for r in rr for k in r))
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr)
def apply_utility(r,cc,source):
 before=r['total_NRMSE_input'];h.add_stats(r,cc,source)
 if before!='':assert math.isclose(float(before),r['total_NRMSE_input'],rel_tol=1e-10,abs_tol=1e-12)
 h.set_task(r,[c['task']['total'] for c in cc],source);h.add_science(r,cc,source)
 r['input_sha256']=cc[0]['input_sha256'];r['input_shape']=json.dumps(cc[0]['input_shape'])
 r['sources']=r['sources']+';'+source
 r['gap_codes']=';'.join(g for g in r['gap_codes'].split(';') if g not in {'G-STATS-SUMMARY','G-SCI-SCORE','G-TASK-SCORE'})
 r['audit_notes']='原始数据到最终水印数据总影响；核对同一输入和水印数据；固定模型完整验证范围；本次没有重新训练。'

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 oldmaster=rows('reports/rp1_qim_midpoint_joint_v1/results_master.csv');master={r['config_id']:dict(r) for r in oldmaster}
 old=rows('reports/rp1_qim_midpoint_joint_v1/共同攻击与用途结果.csv');joined=[dict(r) for r in old]
 inventory=rows('reports/rp1_qim_midpoint_joint_v1/当前逐配置清单.csv')
 comp_source='results/rp1_nonqim_utility_completion_v1/complete.json';comp=js(comp_source)
 p=js('configs/rp1/nonqim_utility_completion_v1/protocol.json')
 assert comp['status']=='complete' and len(comp['checks'])==12
 for f,digest in p['sources'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest
 for cid in p['targets']:
  cc=[c for c in comp['checks'] if c['config_id']==cid];assert len(cc)==3
  for c in cc:assert hashlib.sha256((ROOT/c['saved_product']).read_bytes()).hexdigest()==c['product_sha256']
  apply_utility(master[cid],cc,comp_source)
  for r in joined:
   if r['配置ID']!=cid:continue
   assert r['输入哈希']==cc[0]['input_sha256']
   r.update(输入总NRMSE=master[cid]['total_NRMSE_input'],模型指标=master[cid]['ML_metric'],模型变化均值=master[cid]['ML_change_mean'],模型状态=master[cid]['ML_status'],科学总影响=master[cid]['science_summary'])
 # Frozen new AK runs.
 protocol=js('configs/rp1/ak_parameter_joint_v1/protocol.json')
 for f,digest in protocol['sources'].items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==digest
 parent=protocol['parent_config_id'];base=master[parent];new_conditions=[];new_checks=[]
 curves=[]
 for job in protocol['jobs']:
  cid=job['config_id'];source=f'results/rp1_ak_parameter_joint_v1/{cid}/complete.json';run=js(source)
  assert run['status']=='complete' and run['protocol_sha256']==FILES['configs/rp1/ak_parameter_joint_v1/protocol.json']
  rr=run['records'];assert len(rr)==3
  r=dict(base,config_id=cid,origin='AK固定阈值单参数联合实验',parameter='gamma' if job['gamma']!=1 else 'xi',parameter_value=job['gamma'] if job['gamma']!=1 else job['xi'],
    parameters_json=h.pack(dict(quantum=1.,gamma=job['gamma'],xi=job['xi'])),parameter_summary=f"quantum=1.0; gamma={job['gamma']}; xi={job['xi']}",
    total_NRMSE_input='',sources=source)
  r.update(positive_accept_count=sum(q['clean']['accepted'] for q in rr),wrong_key_false_count=sum(n['accepted'] for q in rr for n in q['clean_nulls']),wrong_key_trials=90,
    unmarked_accept_count=sum(q['unmarked']['accepted'] for q in rr),detection_status='统一固定Z阈值；本批检出与误报计数',
    attack_status='五类共同攻击已完成',attack_conditions=25,attack_observations=2250,attack_matching='同一水印数据、输入和凭据',
    paper_status='可写固定阈值下参数变化；无攻击失败参数排除候选',
    supported_statement='同一RNA-Seq输入、固定判定阈值下的检测保护与用途变化。',
    limitations='固定旧校准阈值，不代表逐参数最优阈值或总体误报保证；科学指标在120条验证记录上计算，64条被嵌入。',gap_codes='')
  apply_utility(r,[q['utility'] for q in rr],source);master[cid]=r
  adapted=[]
  expected={(a,l,s) for a in protocol['attacks'] for l in protocol['levels'] for s in protocol['seeds']}
  for i,q in enumerate(rr):
   assert q['repeat']==i and q['baseline_replay_identical'] and q['input_sha256']==base['input_sha256']
   assert hashlib.sha256((ROOT/q['product']).read_bytes()).hexdigest()==q['product_sha256']
   assert {(o['attack'],o['level'],o['seed']) for o in q['observations']}==expected
   assert all(o[k]['status']=='evaluated' and isinstance(o[k]['accepted'],bool) for o in q['observations'] for k in ('positive','wrong_key'))
   # Adapter exposes new clean controls to the common-comparison reader.
   ap=f'adapted_records/{cid}/r{i}.json'
   wrapper=dict(repeat=i,parameters=q['parameters'],positive=q['clean'],unmarked_control=q['unmarked'],
    detection_validation=dict(threshold=q['threshold'],false_families=sum(n['accepted'] for n in q['clean_nulls']),families=len(q['clean_nulls']),unmarked_correct_key_accepted=q['unmarked']['accepted']),
    original_source=source,product=q['product'])
   dump(ap,wrapper);adapted.append(dict(q,source=str((OUT/ap).relative_to(ROOT))))
  adapted_source=f'adapted_records/{cid}/complete.json';dump(adapted_source,dict(run,records=adapted))
  for attack in protocol['attacks']:
   for level in protocol['levels']:
    obs=[o for q in rr for o in q['observations'] if o['attack']==attack and o['level']==level];assert len(obs)==90
    template=next(q for q in joined if q['配置ID']==parent and q['攻击代码']==attack and q['强度百分比']==str(level))
    z=dict(template,配置ID=cid,参数=r['parameter_summary'],检出率=statistics.mean(o['positive']['accepted'] for o in obs),错误密钥误报率=statistics.mean(o['wrong_key']['accepted'] for o in obs),
      错误密钥误报次数=sum(o['wrong_key']['accepted'] for o in obs),无攻击接受数=r['positive_accept_count'],
      输入总NRMSE=r['total_NRMSE_input'],模型变化均值=r['ML_change_mean'],模型状态=r['ML_status'],科学总影响=r['science_summary'],来源=str((OUT/adapted_source).relative_to(ROOT)))
    new_conditions.append(z)
   inv=next(q for q in inventory if q['配置ID']==parent and q['攻击代码']==attack)
   inventory.append(dict(inv,配置ID=cid,参数=r['parameter_summary'],当前状态='已有',当前已有强度百分比='10,30,50,70,90',当前完整任务观测数=450,本轮范围='是',本轮任务完成='1/1',当前说明='AK参数联合实验完成；保留无攻击未通过配置。',结果来源=source))
  new_checks.append(dict(config_id=cid,baseline_replay_equal=True,product_hashes_verified=True,attacks=2250,utility_repeats=3,clean_accepts=r['positive_accept_count']))
 joined+=new_conditions
 for cid in p['targets']+[j['config_id'] for j in protocol['jobs']]:
  r=master[cid];qq=[z for z in joined if z['配置ID']==cid]
  r.update(attack_status='当前范围可执行共同攻击已完成',attack_conditions=len(qq),attack_observations=sum(int(z['观测数']) for z in qq),attack_matching='按同一输入和配置关联当前共同攻击表')
  if r['function']=='存在性检测':
   r['detection_status']='已有固定阈值下的检出率及错误密钥误报结果；不是总体误报保证'
   r['gap_codes']=';'.join(g for g in r['gap_codes'].split(';') if g!='G-DETECTION')
  r['sources']=';'.join(dict.fromkeys(r['sources'].split(';')+[z['来源'] for z in qq]))
 assert len(master)==1340 and len(joined)==4505 and len(new_conditions)==150
 # Old protective evidence is byte-for-byte equivalent after CSV serialization.
 allowed={'输入总NRMSE','模型指标','模型变化均值','模型状态','科学总影响'}
 for a,b in zip(old,joined):assert all(str(a[k])==str(b[k]) for k in a if k not in allowed)
 assert all(c['passed'] for c in h.CHECKS)
 # All AK points, with one shared baseline shown in each single-parameter series.
 for param in ('gamma','xi'):
  jobs=[dict(config_id=parent,gamma=1,xi=1)]+[j for j in protocol['jobs'] if (j['xi']==1 if param=='gamma' else j['gamma']==1)]
  for job in jobs:
   cid=job['config_id'];r=master[cid];science=json.loads(r['science_summary'])
   for q in joined:
    if q['配置ID']!=cid:continue
    curves.append(dict(参数系列=param,参数值=job[param],gamma=job['gamma'],xi=job['xi'],配置ID=cid,无攻击接受数=r['positive_accept_count'],无攻击凭据数=3,
     无攻击错误密钥误报次数=r['wrong_key_false_count'],无攻击错误密钥次数=r['wrong_key_trials'],阈值=protocol['threshold'],
     攻击=q['攻击'],攻击代码=q['攻击代码'],强度百分比=q['强度百分比'],检出率百分比=100*float(q['检出率']),错误密钥误报率百分比=100*float(q['错误密钥误报率']),正例次数=90,错误密钥次数=90,
     总NRMSE=r['total_NRMSE_input'],宏F1下降百分点=r['ML_change_mean'],Top20平均重合率=next(s['mean'] for s in science if s['metric']=='Top20平均重合率'),表达排序相关=next(s['mean'] for s in science if s['metric']=='表达排序相关'),
     来源=q['来源']))
 save('results_master.csv',list(master.values()));save('共同攻击与用途结果.csv',joined);save('当前逐配置清单.csv',inventory)
 save('AK双参数系列联合结果.csv',curves);save('statistics_total_by_field.csv',h.STATS);save('science_total_details.csv',h.SCIENCE)
 save('Forest非QIM参数联合结果.csv',[r for r in joined if r['数据集']=='D24' and r['方法'] in ('Shehab','Sion','SCPW')])
 save('RNA检测方法保护与用途.csv',[r for r in joined if r['配置ID'] in (parent,'D21-B2Mark-ec2434e3f1')])
 prior=js('reports/rp1_qim_midpoint_joint_v1/联合分析协议.json');dump('联合分析协议.json',dict(prior,utility_addendum=comp_source,presence_parameter_addendum='configs/rp1/ak_parameter_joint_v1/protocol.json'))
 verification=dict(status='passed',historical_protection_conditions_unchanged=4355,total_conditions=4505,total_master_rows=1340,
  utility_completion_repeats=12,new_parameter_configs=6,new_embeddings=18,new_parameter_utility_repeats=18,new_attack_conditions=150,new_attack_observations=13500,
  positive_and_wrong_key_decisions=27000,new_models=0,clean_failures_retained=['D21-AK-g8-xi1-joint-v1'],checks=new_checks,helper_checks=h.CHECKS)
 dump('verification.json',verification)
 FILES[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();dump('source_manifest.json',FILES)
 from scripts.rp1 import analyze_results_systematically_v1 as excel
 excel.OUT=OUT
 excel.make_workbook([('Forest非QIM参数',rows(str((OUT/'Forest非QIM参数联合结果.csv').relative_to(ROOT)))),('AK双参数系列',curves),('RNA检测方法',rows(str((OUT/'RNA检测方法保护与用途.csv').relative_to(ROOT)))),('完整配置用途',list(master.values()))])
 (OUT/'三张系统分析表.xlsx').replace(OUT/'非QIM参数保护与用途联合结果.xlsx')
 print(json.dumps({k:v for k,v in verification.items() if k not in ('checks','helper_checks')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
