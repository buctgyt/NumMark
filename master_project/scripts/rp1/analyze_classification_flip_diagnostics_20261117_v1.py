"""Read saved paired labels to assess proposed classification diagnostics; no inference."""
from pathlib import Path
import json,csv,hashlib,html,math
R=Path(__file__).resolve().parents[2]
O=R/'reports/rp1_classification_metric_candidates_20261117_v1';O.mkdir(exist_ok=True)
H={}
def readtext(p):
 p=R/p;H[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();return p.read_text()
def code(v):
 try:return str(int(float(v)))
 except ValueError:return v
A=json.loads(readtext('reports/rp1_saved_metric_analysis_20261117_v1/analysis.json'))
rows=[r for r in A['outputs'] if r['task'] in ['dry_bean','htru2']]
assert len(rows)==192
summary=[];classes=[];identities={};checks=0
for r in rows:
 rr=list(csv.DictReader(readtext(r['output_source']).splitlines()));n=len(rr)
 assert n==r['scored_outputs']
 ids=[v['row_id'] for v in rr];assert len(set(ids))==n
 pk='candidate_prediction' if 'candidate_prediction' in rr[0] else 'watermarked_prediction'
 y=[code(v['true_code']) for v in rr];b=[code(v['original_prediction']) for v in rr];w=[code(v[pk]) for v in rr]
 identity=(ids,y,b);k=(r['task'],r['stage'],r['model'])
 if k in identities:assert identities[k]==identity
 else:identities[k]=identity
 neg=sum(a==t and z!=t for t,a,z in zip(y,b,w));pos=sum(a!=t and z==t for t,a,z in zip(y,b,w));wrong=sum(a!=t and z!=t and a!=z for t,a,z in zip(y,b,w));changed=sum(a!=z for a,z in zip(b,w))
 bothok=sum(a==t and z==t for t,a,z in zip(y,b,w));samewrong=n-neg-pos-wrong-bothok
 assert neg+pos+wrong==changed==r['changed_count']
 assert math.isclose(100*(r['original_accuracy']-r['watermarked_accuracy']),100*(neg-pos)/n,abs_tol=1e-10)
 info={key:r[key] for key in ['condition','task','stage','method','label','model','alpha','output_source']}
 for c in sorted(set(y)):
  ix=[i for i,v in enumerate(y) if v==c];support=len(ix)
  a=sum(b[i]==c for i in ix);z=sum(w[i]==c for i in ix)
  cn=sum(b[i]==c and w[i]!=c for i in ix);cp=sum(b[i]!=c and w[i]==c for i in ix)
  assert a-z==cn-cp
  classes.append(dict(info,class_code=c,support=support,original_recall=a/support,watermarked_recall=z/support,recall_drop_pp=100*(a-z)/support,negative_flips=cn,positive_flips=cp,negative_flip_rate_within_class_percent=100*cn/support))
  checks+=1
 summary.append(dict(info,samples=n,negative_flips=neg,positive_flips=pos,wrong_to_different_wrong=wrong,both_correct=bothok,same_wrong=samewrong,NFR_percent=100*neg/n,PFR_percent=100*pos/n,label_change_percent=100*changed/n,accuracy_drop_pp=100*(neg-pos)/n,macro_F1_drop_pp=r['macro_F1_drop_pp'],probabilities_saved=False))
 checks+=4
example=next(r for r in summary if r['task']=='htru2' and r['stage']=='S2' and r['label']=='ATBaM' and r['model']=='HGB')
assert (example['negative_flips'],example['positive_flips'],example['samples'])==(3,3,3580)
for file,rr in [('负向与正向翻转_192项.csv',summary),('逐类召回变化.csv',classes)]:
 with (O/file).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(O/'diagnostics.json').write_text(json.dumps({'classification_comparisons':summary,'class_diagnostics':classes,'example':example,'status':'candidate_analysis_not_added_to_metric_registry'},ensure_ascii=False,indent=2)+'\n')
links={
'NFR':'https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf',
'PR':'https://pmc.ncbi.nlm.nih.gov/articles/PMC4349800/',
'AP':'https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html',
'Brier':'https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html'}
body='''<h1>分类用途：补充指标建议与已有结果核对</h1>
<p><b>建议优先增加负向翻转率，保留正向翻转作为解释；逐类召回变化作为诊断。</b>现有宏F1与准确率描述总体性能，类别改变率描述输出是否变化，负向翻转率进一步区分变化是否损害了原有正确判断。</p>
<p>本页仅分析已保存的192项分类预测。未重新嵌入、提取、训练或预测；下述建议尚未自动加入正式指标体系。</p>
<table><tr><th>维度</th><th>指标与定义</th><th>建议</th></tr>
<tr><td>决策稳定性</td><td>类别改变率＝原始与水印条件预测类别不同的样本数／N</td><td>现有U08，继续使用</td></tr>
<tr><td>原有正确判断的损失</td><td>负向翻转率NFR＝原来正确、加水印后错误的样本数／N；正向翻转率PFR反向定义</td><td>优先作为补充指标；N为全部固定评价样本数，不能换成原本正确样本数而仍沿用同名定义</td></tr>
<tr><td>不同类别受到的影响</td><td>逐类召回下降＝100×（原始召回率−水印召回率），单位百分点；同时报告该类样本数</td><td>优先作为诊断。HTRU2关注少数类，但两个类别都报告；Dry Bean报告七类，不按结果只挑最大下降类</td></tr>
<tr><td>候选排序质量</td><td>AP下降＝原始平均精度−水印条件平均精度，使用连续决策分数或概率</td><td>需要排序用途时再补；HTRU2有候选筛查解释。当前逐样本文件只有硬标签，尚不能计算AP</td></tr>
<tr><td>概率预测质量</td><td>Brier分数增加＝水印条件Brier−原始Brier，比较概率与真实类别</td><td>需要概率用途时再补。它不等同于单独测校准；当前未保存完整概率，不填数。不得用0/1硬标签冒充概率</td></tr></table>
<h2>已有的实际例子</h2><p>HTRU2，HGB训练用途，ATBaM，α＝0.01：3580条评价记录中，3条由正确变为错误，3条由错误变为正确。宏F1与准确率均不变，类别改变率为0.167598%，NFR和PFR均为0.083799%。</p>
<p>准确率下降（百分点）＝NFR（%）−PFR（%）。多分类中，还存在“错误类别变为另一错误类别”，计入类别改变率，但不计入NFR或PFR。</p>
<p>本次HTRU2和Dry Bean的全部192项已有比较都已补算上述分解，并核对整数计数与原准确率变化一致。单次固定模型比较不解释为重复训练的成功概率；训练用途结果仍包含该次模型训练带来的变化。</p>
<h2>指标依据</h2><p>NFR借鉴CVPR 2021的Positive-Congruent Training；原论文研究模型更新，本研究将比较对象换为原始与水印用途条件，不把它表述为新提出的指标。</p>'''
body+='<ul>'+''.join('<li><a href="'+v+'">'+k+'：原论文或官方定义</a></li>' for k,v in links.items())+'</ul>'
body+='<p><a href="负向与正向翻转_192项.csv">192项分解结果</a>　<a href="逐类召回变化.csv">逐类召回明细</a></p>'
(O/'分类用途补充指标建议.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>body{max-width:1180px;margin:30px auto;font:16px/1.7 sans-serif;color:black}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cad2da;padding:10px;text-align:left}th{background:#eef3f8}</style>'+body+'</html>')
for p,h in H.items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
(O/'source_hashes.json').write_text(json.dumps(H,ensure_ascii=False,indent=2)+'\n')
(O/'verification.json').write_text(json.dumps({'status':'PASS','comparisons':192,'class_rows':len(classes),'checks':checks,'sources_unchanged':True,'new_training':0,'new_predictions':0,'metric_registry_changed':False},ensure_ascii=False,indent=2)+'\n')
print('PASS',len(summary),len(classes),example)
