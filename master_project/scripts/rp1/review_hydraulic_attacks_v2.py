"""Verify and publish conventional-attack curves without modifying old evidence."""
from pathlib import Path
from collections import Counter
import sys,json,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import hydraulic_attacks_v2 as run
from scripts.rp1.review_covertype_expansion_v1 import csvwrite
read,write,sha=run.read,run.write,run.sha
REPORT=ROOT/'reports/rp1_hydraulic_attacks_v2'
def rel(p):return str(p.relative_to(ROOT))
def paths():return sorted((run.OUT/'execution').rglob('record.json'))
def verify():
 run.lock();pp=paths();assert len(pp)==1380,len(pp);counts=Counter()
 for p in pp:
  r=read(p);assert r['dataset']=='D15' and r['protocol_sha256']==sha(run.CFG)
  for f,d in r['artifacts'].items():assert sha(ROOT/f)==d
  assert sha(ROOT/r['source_record'])==r['source_sha256'];counts['records_hashed']+=1
  n,a,l,k=r['method'],r['attack'],r['level'],r['repeat'];c,old,sp,pos,y,mv,cv,ov,mask,donors=run.attacked(n,a,l,k)
  arrays=run.h.readnp(p.parent/'arrays.npz')
  for label,val in [('marked',mv),('unmarked',cv),('other',ov),('positions',pos),('target',y),('mask',mask),('donors',donors)]:np.testing.assert_array_equal(arrays[label],val)
  assert r['threshold']==old.get('detection_validation',old.get('validation'))['threshold']
  pred=run.h.readnp(p.parent/'prediction.npz');classes=run.h.readnp(run.h.prior.v3.entry('D15')/'model.npz')['classes']
  np.testing.assert_array_equal(pred['target'],y)
  assert run.class_metrics(y,pred['marked'],classes)==r['task_marked'];assert run.class_metrics(y,pred['unmarked'],classes)==r['task_control']
  assert r['class_flips']==np.count_nonzero(pred['marked']!=pred['unmarked']);counts['attack_arrays_and_task_metrics_recomputed']+=1
  for field,values in [('stats_marked',mv),('stats_control',cv)]:
   flat=values.reshape(-1,4);np.testing.assert_allclose(flat.mean(0),r[field]['mean'],rtol=0,atol=0);np.testing.assert_allclose(flat.var(0),r[field]['variance'],rtol=0,atol=0)
   assert r[field]['below_lower']==int((flat<c['lo']).sum()) and r[field]['above_upper']==int((flat>c['hi']).sum())
  if r['validation']:
   v=r['validation'];threshold=r['threshold']
   assert v['positive_accepted']==run.h.accepted(n,r['positive'],threshold)
   assert v['unmarked_accepted']==run.h.accepted(n,r['unmarked_control'],threshold)
   assert v['other_accepted']==run.h.accepted(n,r['other_data'],threshold)
   if not r['reused_record']:
    false=sum(t['accepted'] for t in r['null_trials']);assert v['wrong_family_false_count']==false
    assert v['conditional_upper95']==run.upper_binomial(false,59)
   assert v['detection_checks_pass']==(v['positive_accepted'] and not v['unmarked_accepted'] and not v['other_accepted'] and v['conditional_upper95']<=.05)
  if k!=0:continue
  cc=np.rint(cv/c['rep'].quantum).reshape(-1,4);mc=np.rint(mv/c['rep'].quantum).reshape(-1,4);oc=np.rint(ov/c['rep'].quantum).reshape(-1,4)
  meth,policy=run.fix.receiver(n,pos);key,payload=run.h.credentials(n,k,old);side=read(sp.parent/'side.json')
  if r['validation']:
   for f,x in [('positive',mc),('unmarked_control',cc),('other_data',oc)]:
    d=run.h.detect(n,meth,cc,x,side,key,payload);assert d['score']==r[f]['score']
    if 'bits' in d:assert d['bits']==r[f]['bits']
    counts['detector_replays']+=1
   if not r['reused_record']:
    bad=run.h.seed(n,k,'wrong-key',0);bp=run.h.seed(n,k,'wrong-message',0)[:len(payload)] if n=='SelfID' else payload
    for f,x in [('unmarked_score',cc),('marked_score',mc)]:assert run.h.detect(n,meth,cc,x,side,bad,bp)['score']==r['null_trials'][0][f];counts['negative_spotchecks']+=1
  else:
   try:run.h.detect(n,meth,cc,mc,side,key,payload)
   except (IndexError,ValueError,RuntimeError):counts['receiver_limitations_reproduced']+=1
   else:raise AssertionError(('limitation not reproduced',p))
  locations=np.searchsorted(c['fullidx'],c['idx'][pos])
  if a=='delete':
   np.testing.assert_array_equal(pred['marked'],run.h.readnp(sp.parent/'prediction.npz')['prediction'][locations])
  else:
   for f,x in [('marked',mv),('unmarked',cv)]:
    full=c['a']['values'].copy();full[c['idx']]=x;t=run.h.prior.v3.evaluate('D15',full,'validation');np.testing.assert_array_equal(t['prediction'][locations],pred[f]);counts['fixed_model_replays']+=1
 print('VERIFIED',dict(counts),flush=True)
 write(run.OUT/'verification.json',dict(passed=True,counts=dict(counts),review_code_sha256=sha(Path(__file__)),protocol_sha256=sha(run.CFG)))
def publish():
 assert read(run.OUT/'verification.json')['passed'];allrows=[read(p) for p in paths()];rows=[]
 baseline=[]
 for name in run.h.METHODS:
  c=run.h.context(name);meth=run.h.method(name)
  other=c['rep'].encode(c['a']['values'][c['neg']]).reshape(c['x'].shape)
  for k in range(3):
   sp=run.h.source(name,k);old=read(sp);key,payload=run.h.credentials(name,k,old);side=read(sp.parent/'side.json');v=old.get('detection_validation',old.get('validation'))
   ot=run.h.detect(name,meth,c['x'],other,side,key,payload);accepted=run.h.accepted(name,ot,v['threshold'])
   baseline.append(dict(dataset='D15',method=name,repeat=k,source_record=rel(sp),source_sha256=sha(sp),source_validation=v,other_data=ot,other_accepted=accepted,
    detection_pass=bool(v['detection_checks_pass'] and not accepted),reuse='source unprocessed positive/unmarked/wrong-credential evidence reused; only same-protocol other-content check added'))
 csvwrite(REPORT/'unprocessed_reference.csv',baseline);write(run.OUT/'unprocessed_reference.json',baseline)
 for name in run.h.METHODS:
  for attack in run.ATTACKS:
   for level in run.LEVELS:
    rr=[r for r in allrows if (r['method'],r['attack'],r['level'])==(name,attack,level)];assert len(rr)==3
    ev=[r for r in rr if r['validation']]
    rows.append(dict(dataset='D15',method=name,attack=attack,level=level,repeats=3,evaluable=len(ev),unsupported=3-len(ev),
     source_detection_pass=sum(r['source_validation']['detection_checks_pass'] for r in rr),unprocessed_reference_pass=sum(b['detection_pass'] for b in baseline if b['method']==name),detection_pass=sum(r['validation']['detection_checks_pass'] for r in ev),
     positive_accepted=sum(r['validation']['positive_accepted'] for r in ev),other_accepted=sum(r['validation']['other_accepted'] for r in ev),
     full_message_recovered=sum(r['positive'].get('payload_match',False) is True for r in ev) if rr[0]['information_bits'] else None,
     message_ber=[r['positive'].get('message_ber') for r in ev],information_bits=rr[0]['information_bits'],side_bytes=[r['side_bytes'] for r in rr],original_required=rr[0]['original_required'],
     source_samples=rr[0]['source_samples'],scored_samples=rr[0]['scored_samples'],selected_units=rr[0]['selected_units'],rate_denominator=rr[0]['rate_denominator'],
     actual_rate=rr[0]['selected_units']/rr[0]['rate_denominator'],actual_changed_cells=[r['actually_changed_control_cells'] for r in rr],
     class_flips=[r['class_flips'] for r in rr],task_accuracy=[r['task_marked']['accuracy'] for r in rr],control_accuracy=[r['task_control']['accuracy'] for r in rr],
     stats_marked=[r['stats_marked'] for r in rr],stats_control=[r['stats_control'] for r in rr],stats_original=rr[0]['stats_original'],
     watermark_nrmse=[r['watermark_nrmse'] for r in rr],processing_nrmse=[r['processing_nrmse'] for r in rr],
     wrong_false=sum(r['validation']['wrong_family_false_count'] for r in ev),wrong_total=sum(r['validation']['wrong_family_count'] for r in ev),
     seconds=[r['seconds'] for r in rr],reused_records=sum(bool(r['reused_record']) for r in rr),receiver_policy=rr[0]['receiver_policy'],
     records=[rel(run.OUT/'execution'/name/attack/str(level)/f'r{k}'/'record.json') for k in range(3)]))
 csvwrite(REPORT/'main_table.csv',rows);write(run.OUT/'main_table.json',rows)
 counts=dict(records=len(allrows),methods=23,datasets=['D15'],attacks=4,levels=list(run.LEVELS),profiles=len(rows),reused_records=sum(bool(r['reused_record']) for r in allrows),
  evaluable=sum(r['validation'] is not None for r in allrows),unsupported=sum(r['validation'] is None for r in allrows),detection_pass=sum(r['validation']['detection_checks_pass'] for r in allrows if r['validation']),new_embeddings=0,zero_robustness=False)
 write(run.OUT/'summary.json',counts)
 lines=[]
 for name in run.h.METHODS:
  cells=[]
  for attack in run.ATTACKS:
   rr=[r for r in rows if r['method']==name and r['attack']==attack];cells.append(' / '.join(str(r['detection_pass']) if r['evaluable'] else 'NA' for r in rr))
  lines.append('| '+name+' | '+' | '.join(cells)+' |')
 text='''# Hydraulic常规攻击主实验

已完成23种兼容方法×4类攻击×5档强度×3重复，共1380条评价，69条50%删除检测结果复用。仅D15 Hydraulic；没有新增嵌入、训练或零水印鲁棒性实验。ST-Mark、DEM-DCT、ECGMetadata不兼容该结构，不强行计入。

参考Rani–Halder2022 §III.C（PDF第12–13页），采用10%、30%、50%、70%、90%攻击强度。本实验明确补充了原文未完整交代的攻击单位与取值规则，属于适配实验，不能声称复现其数值结果。

| 攻击 | 本次定义 |
|---|---|
| 删除 | 删除完整60步周期；保留floor((1-p)N)，公开ID随保留周期保留；确定性哈希顺序，沿用旧50%条件 |
| 更新 | 按周期×60步×4字段的数值单元计比例；同字段训练数据抽样替换；保持目标ID及原标签 |
| 记录替换 | 按完整周期计比例，从独立开发集抽取真实周期；保持目标位置公开ID；用替换周期标签评分，不向检测器提供标签 |
| 置零 | 与更新共用数值单元选择规则，设置0；保留产生的约束违规，不修复 |

抽样数量取整，名义比例、实际比例和真正改变的数值数量分别登记。更新/替换的不同强度使用嵌套选择，三个重复对应既有三份密钥成品和三份攻击随机种子。删除沿用相同位置，三个重复仅改变密钥成品。169周期历史组与64周期新方法组分别保留，不能当作完全统一输入规模排名。替换测试限定为保留ID的记录内容替换，不包含新ID插入或追加记录。

0信息位方法提供存在性检测；SelfID提供公开候选标识核验；Energy使用既有共享模型。外部辅助信息和原数据访问条件沿用各自来源配置。记录中的耗时包括处理、负例检测、任务与I/O，复用条目的耗时不等价于重新计算成本，不能用于纯算法速度排名。

所有处理同时应用到水印成品与未水印对照，保持相同修改位置和替换来源；固定原检测阈值。保留错误凭据、不同内容、完整消息恢复和误接受指标。不同内容对照也使用相同替换值，高比例替换使输入相似，本身是该攻击定义的一部分。原数据依赖方法使用对齐的处理后原始对照，这一参考条件与历史实验一致。

[未处理参考](unprocessed_reference.csv)复用原始正例、未水印和错误凭据记录，仅补69次与本批相同的不同内容核验；主表同时记录原始历史判定与增加该负例后的判定。源错误凭据数量保持原协议，不能把协议差异全部归因于攻击。

## 检测强度曲线主表

每格依次为10/30/50/70/90%攻击下的通过次数，每个点3次。NA表示当前接收器不支持紧凑输入，不是0次检出。通过包含正例、未标记/不同内容和错误凭据检查；完整消息另列。原始配置即失败的记录不能归因于攻击。

| 方法 | 删除 | 更新 | 记录替换 | 置零 |
|---|---|---|---|---|
'''+ '\n'.join(lines)+'''

[完整460行主表](main_table.csv)包括实际比例、消息量、辅助信息、检测/完整恢复、BER、均值/方差、约束违规、任务与成本。[曲线图](detection_curves.png)按方法显示五个强度点，不能跨协议合成总体鲁棒率。

## 用途评价与边界

本批可直接观察到的差异：Dataset-DWT在更新/置零10%、30%通过，50%起失败；其记录替换在50%仍通过，70%起失败。QIM删除10%为2/3通过、30%起0/3，但更新/替换/置零的各强度均通过检测。两种攻击分别改变记录布局和数值内容，不能把一种处理的结果外推到另一种。

AK与Li2005本批多数常规攻击点仍可检测，与历史2q/4q失败并不矛盾：对低位适配，量化会系统性改变低位结构，随机更新还保留部分原嵌入位置。这是实现层面的机制解释，尚不是跨数据集保证；尤其不能将高强度攻击下的部分匹配检测等同于完整消息恢复。

固定分类器在相同保留位置上评分。报告处理后未水印与水印的分类差异，并保留处理前对照。更新与置零保留原周期标签，这是输入损坏下的预测测试；替换使用真实替换周期的标签，避免错误地用被删除记录的标签评分。任务对照与检测都可能在严重攻击下失败；攻击后可检测不说明数据仍有用途。

原q2/q4结果仅作量化敏感性补充，不作为本轮主攻击类型。旧25%删除点保留为附加证据；已知统计/特征碰撞证据不重复执行。组合攻击及新ID插入不在本次四类攻击范围内。当前原始配置、有限窗口、三个重复和固定分类器的结论不可推广为所有数值数据或所有攻击下的保证。

[冻结协议](../../configs/rp1/hydraulic_attacks_v2/protocol.json) · [复核收据](../../results/rp1_hydraulic_attacks_v2/verification.json) · [当前统计](../../results/rp1_hydraulic_attacks_v2/summary.json)。原历史成品和报告保持不变。
'''
 REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'report.md').write_text(text)
 # Standard plotting library; existing local plotting dependencies, no installs.
 sys.path.insert(0,str(ROOT/'artifacts/scientific_grid_plot_deps'))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(6,4,figsize=(16,19),sharex=True,sharey=True)
 for ax,name in zip(axes.flat,run.h.METHODS):
  for attack in run.ATTACKS:
   rr=[r for r in rows if r['method']==name and r['attack']==attack];ax.plot(run.LEVELS,[r['detection_pass']/3 if r['evaluable']==3 else np.nan for r in rr],marker='o',label=attack)
  ax.set_title(name);ax.set_ylim(-.05,1.05);ax.grid(alpha=.25);ax.set_xlabel('Attack (%)');ax.set_ylabel('Checks passed / 3')
 axes.flat[-1].axis('off');handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4)
 fig.suptitle('Hydraulic: fixed thresholds, 3 paired repeats; missing curves = unsupported receiver');fig.tight_layout(rect=(0,.025,1,.98));fig.savefig(REPORT/'detection_curves.png',dpi=150);plt.close(fig)
 current=ROOT/'CURRENT.md';content=current.read_text();marker='<!-- conventional-attacks-current -->'
 if marker in content:content=content.split(marker)[0]
 content=content.replace('**已完成：剩余零水印覆盖＋一般水印单数据集鲁棒性补缺。**','**已完成：剩余零水印覆盖＋Hydraulic四类常规攻击主实验；2q/4q保留为补充诊断。**\n\n[最新常规攻击报告](reports/rp1_hydraulic_attacks_v2/report.md) · [强度曲线](reports/rp1_hydraulic_attacks_v2/detection_curves.png)')
 content=content.replace('| 本轮一般水印鲁棒性 |','| 前批精度与抽样诊断 |').replace('| 处理条件 |','| 前批处理条件 |')
 current.write_text(content+'\n'+marker+'\n## 最新常规攻击主实验\n\n已完成Hydraulic单数据集的删除、更新、记录替换、置零，强度10/30/50/70/90%；23方法、1380记录，69条旧50%删除检测复用。2q/4q降为补充诊断。此前“鲁棒性补缺”仅指该批精度/抽样条件，常规攻击以本次为主。\n\n[最新报告](reports/rp1_hydraulic_attacks_v2/report.md) · [460行主表](reports/rp1_hydraulic_attacks_v2/main_table.csv) · [强度曲线](reports/rp1_hydraulic_attacks_v2/detection_curves.png)。零水印覆盖数量保持98实测＋7预检。\n')
 for doc in ('RP1_Benchmark_Overview_Current.md','RP1_Evaluation_Design_v1.md','RP1_Applicability_Conditions_Current.md'):
  path=ROOT/'docs'/doc;text=path.read_text();tag='<!-- hydraulic-attacks-v2 -->'
  if tag not in text:
   first,rest=text.split('\n',1);path.write_text(first+'\n\n'+tag+'\n最新执行：Hydraulic单数据集常规攻击主实验已完成，删除/更新/记录替换/置零各10、30、50、70、90%，23方法共1380条评价，69条50%删除检测复用。2q/4q仅作补充诊断。此前版本的结果和协议保留，[当前攻击主表与范围](../reports/rp1_hydraulic_attacks_v2/report.md)以本次为准。\n'+rest)
 print('PUBLISHED',counts,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','publish']);args=p.parse_args();verify() if args.action=='verify' else publish()
