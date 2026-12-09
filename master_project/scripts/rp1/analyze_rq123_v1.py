"""Exploratory analysis of audited saved results; no experiment or inference calls."""
from pathlib import Path
import csv,json,hashlib,math,itertools,collections,html
import numpy as np
from scipy.stats import rankdata
from openpyxl import Workbook,load_workbook
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rp1_rq123_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];S=R/'reports/rp1_stage2_link_audit_v1';O=R/'reports/rp1_rq123_analysis_v1';O.mkdir(exist_ok=True)
sources={}
def readcsv(p):
 p=Path(p);sources[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def export(name,rs):
 if not rs:return
 ks=list(dict.fromkeys(k for r in rs for k in r))
 with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=ks);w.writeheader();w.writerows(rs)
def num(x):return float(x) if x not in ('',None) else None
def sign(x):return 0 if abs(x)<=1e-12 else (1 if x>0 else -1)
def direction(x):return {0:'数值不变',1:'下降/恶化',-1:'提升/改善'}[sign(x)]
def rho(x,y):
 if len(x)<3 or len(set(x))<2 or len(set(y))<2:return None
 return float(np.corrcoef(rankdata(x),rankdata(y))[0,1])
def group(rs,keys):
 d=collections.defaultdict(list)
 for x in rs:d[tuple(x[k] for k in keys)].append(x)
 return d
U=readcsv(S/'用途保护攻击联合表.csv');A=readcsv(S/'攻击结果引用.csv')
C=readcsv(R/'reports/rp1_research_framework_stage1_v1/攻击载体索引.csv');ci={x['攻击载体ID']:x for x in C}
for u in U:
 u['_perf']=num(u['性能变化']);u['_out']=num(u['输出变化']);u['_dist']=num(u['嵌入NRMSE'])
assert len(U)==791 and len({u['用途评分ID'] for u in U})==791
# RQ1: preserved metric direction and output-change magnitude.
r1=[];examples=[]
for ds,rs in group(U,['数据集']).items():
 ps=[x for x in rs if x['_perf'] is not None]
 same=[x for x in ps if sign(x['_perf'])==0 and x['_out']>0]
 nonworse=[x for x in ps if sign(x['_perf'])<=0 and x['_out']>0]
 r1.append({'数据集':ds[0],'正式用途评分数':len(rs),'有任务性能指标':len(ps),'输出变化非零':sum(x['_out']>0 for x in rs),'任务性能数值不变但输出变化':len(same),'任务性能未下降但输出变化':len(nonworse),'输出变化最小值':min(x['_out'] for x in rs),'输出变化最大值':max(x['_out'] for x in rs),'输出指标':rs[0]['输出指标'],'说明':'数值零容差1e-12仅处理浮点误差；非业务阈值；不同任务单位不混合。'})
 for x in same:examples.append({k:v for k,v in x.items() if not k.startswith('_')})
# Within identical dataset, stage, region, model AND budget, assess ranking reversals.
keys=['数据集','用途阶段','区域','模型或程序','强度α'];rankrows=[];inversions=[]
for k,rs0 in group(U,keys).items():
 rs=[x for x in rs0 if x['_dist'] is not None]
 if len(rs)<2:continue
 concord=discord=tie=0
 for a,b in itertools.combinations(rs,2):
  dx=sign(a['_dist']-b['_dist']);dy=sign(a['_out']-b['_out'])
  if dx==0 or dy==0:tie+=1
  elif dx*dy<0:
   discord+=1;lo,hi=(a,b) if dx<0 else (b,a)
   inversions.append({**dict(zip(keys,k)),'较低失真用途ID':lo['用途评分ID'],'较低失真算法':lo['算法'],'较低NRMSE':lo['_dist'],'对应输出变化':lo['_out'],'较高失真用途ID':hi['用途评分ID'],'较高失真算法':hi['算法'],'较高NRMSE':hi['_dist'],'对应输出变化_较高失真':hi['_out'],'解释范围':'跨配置观察性对照；不同覆盖、机制及辅助信息未被控制，不作因果解释。'})
  else:concord+=1
 rankrows.append({**dict(zip(keys,k)),'评分数':len(rs),'NRMSE与输出变化Spearman':rho([x['_dist'] for x in rs],[x['_out'] for x in rs]),'顺序一致对数':concord,'较低失真反而输出变化较大对数':discord,'含并列的对数':tie,'解释':'仅描述本组排序，不报告显著性或把配置对当独立样本。'})
# RQ2: pair identity, preserve nonmatched rows.
pairs=[];unmatched=[]
for k,rs in group([x for x in U if x['用途阶段'] in ['S1','S2']],['数据集','区域','算法','强度α','模型或程序']).items():
 by={x['用途阶段']:x for x in rs};assert len(by)==len(rs)
 if set(by)!=set(['S1','S2']):
  unmatched.extend({k:v for k,v in x.items() if not k.startswith('_')} for x in rs);continue
 a,b=by['S1'],by['S2']
 pairs.append({'数据集':k[0],'区域':k[1],'算法':k[2],'强度α':k[3],'模型或程序':k[4],'S1用途ID':a['用途评分ID'],'S2用途ID':b['用途评分ID'],'S1实现':a['实现版本'],'S2实现':b['实现版本'],'同一保护产物':a['保护条件ID']==b['保护条件ID'],'S1性能变化':a['_perf'],'S2性能变化':b['_perf'],'S1性能方向':direction(a['_perf']),'S2性能方向':direction(b['_perf']),'性能方向相反':sign(a['_perf'])*sign(b['_perf'])<0,'S1输出变化':a['_out'],'S2输出变化':b['_out'],'S2输出变化更大':b['_out']>a['_out'],'解释范围':'同一含水印历史，固定ETS参数更新状态与重新拟合后读取干净历史的对照' if k[0]=='Tourism' else '阶段、含水印数据范围及可能的适配共同变化；不能只归因于用途阶段'})
r2=[]
for k,rs in group(pairs,['数据集']).items():
 r2.append({'数据集':k[0],'有效用途配对':len(rs),'同一保护产物配对':sum(x['同一保护产物'] for x in rs),'性能方向相反':sum(x['性能方向相反'] for x in rs),'S2输出变化更大':sum(x['S2输出变化更大'] for x in rs),'未配对用途评分':sum(x['数据集']==k[0] for x in unmatched)})
# RQ3: every valid attack, explicit failed/unsupported statuses and native bit length.
bycarrier=group([a for a in A if a['纳入当前有效BER']=='True'],['攻击载体ID'])
points=[]
for u in U:
 if not u['攻击载体ID']:continue
 for a in bycarrier[(u['攻击载体ID'],)]:
  points.append({**{k:u[k] for k in ['用途评分ID','保护条件ID','攻击载体ID','数据集','用途阶段','区域','算法','实现版本','强度α','模型或程序','消息信息位数','嵌入NRMSE','性能指标','性能变化','输出指标','输出变化']},**{k:a[k] for k in ['攻击条件ID','攻击','强度','实际保留比例','状态','结果来源']},'攻击BER':float(a['原记录BER']),'解释范围':'攻击后BER与攻击前用途；模型/用途展开不增加攻击条件数'})
curve=[]
for k,rs in group(A,['攻击载体ID','攻击']).items():
 good=[x for x in rs if x['纳入当前有效BER']=='True'];c=ci[k[0]]
 curve.append({**{n:c[n] for n in ['攻击载体ID','数据集','用途阶段','区域','水印类型','算法','实现版本','消息信息位数','强度α']},'攻击':k[1],'登记强度档数':len(rs),'有效强度档数':len(good),'完整强度序列':len(rs)==len(good),'BER为零的已测档数':sum(float(x['原记录BER'])==0 for x in good),'最小已测BER':min((float(x['原记录BER']) for x in good),default=None),'最大已测BER':max((float(x['原记录BER']) for x in good),default=None),'缺项状态':json.dumps(dict(collections.Counter(x['状态'] for x in rs if x not in good)),ensure_ascii=False),'说明':'档数不是恢复成功概率；不跨攻击求总分，不推断未测强度。'})
# Full strength-by-strength comparisons, not a single selected strength or an overall ranking.
gkeys=['数据集','用途阶段','区域','模型或程序','强度α','消息信息位数','攻击','强度']
trade=[]
for k,rs in group(points,gkeys).items():
 if len(rs)<2:continue
 total=joint=opposed=tied=0
 for a,b in itertools.combinations(rs,2):
  # Both lower BER and lower output-change are desirable only for preservation.
  dx=sign(a['攻击BER']-b['攻击BER']);dy=sign(float(a['输出变化'])-float(b['输出变化']))
  total+=1
  if not dx or not dy:tied+=1
  elif dx*dy>0:joint+=1
  else:opposed+=1
 trade.append({**dict(zip(gkeys,k)),'可比较已测配置数':len(rs),'配置对数':total,'较低BER同时较小输出变化对数':joint,'较低BER同时较大输出变化对数':opposed,'至少一个维度并列对数':tied,'BER与输出变化Spearman':rho([x['攻击BER'] for x in rs],[float(x['输出变化']) for x in rs]),'比较限制':'同预算和信息位数，非等实际失真、等覆盖或等接收端信息；仅描述配置表现，不作总体算法排名。'})
# Primary illustrative RQ3 family: all Tourism 64-bit methods, all numerical strengths.
tour=[p for p in pairs if p['数据集']=='Tourism'];assert len(tour)==15
tables={'RQ1指标与输出':r1,'RQ1同预算排序':rankrows,'RQ1全部排序反例':inversions,'RQ1性能不变案例':examples,'RQ2用途配对汇总':r2,'RQ2全部用途配对':pairs,'RQ2未配对记录':unmatched,'RQ3完整攻击曲线索引':curve,'RQ3逐强度联合结果':points,'RQ3同条件配置对照':trade}
for n,rs in tables.items():export(n,rs)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.2,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42})
def save(fig,name):
 fig.tight_layout(pad=1.8)
 for ext in ['png','svg','pdf']:fig.savefig(O/(name+'.'+ext),dpi=300,bbox_inches='tight')
 plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.6))
for ax,ds in zip(axes,['Dry Bean','HTRU2']):
 for model,color,mark in [('LR','#0F4D92','o'),('HGB','#B64342','^'),('SVM','#42949E','s')]:
  rs=[x for x in U if x['数据集']==ds and x['模型或程序']==model]
  ax.scatter([x['_perf'] for x in rs],[x['_out'] for x in rs],s=26,c=color,marker=mark,alpha=.6,label=model)
 ax.axvline(0,color='#767676',lw=1,ls='--');ax.set_title(ds);ax.set_xlabel('Macro-F1 decrease (percentage points)');ax.set_ylabel('Changed class predictions (%)');ax.legend()
save(fig,'RQ1_classification_performance_output')
fig,axes=plt.subplots(1,2,figsize=(13,7))
names=[x['算法'] for x in tour];y=np.arange(len(tour))
for i,(field,title) in enumerate([('性能变化','RMSE relative change (%)'),('输出变化','Prediction-output RMSE (original units)')]):
 ax=axes[i];ax.barh(y-.18,[x['S1'+field] for x in tour],height=.34,color='#3775BA',label='S1: fixed model');ax.barh(y+.18,[x['S2'+field] for x in tour],height=.34,color='#B64342',label='S2: retrained model');ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel(title);ax.axvline(0,color='#767676',lw=.8);ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),fontsize=10)
save(fig,'RQ2_tourism_all_pairs')
levels=[.001,.002,.005,.01,.02,.05,.1]
fig,axes=plt.subplots(1,2,figsize=(13,7))
for ax,attack in zip(axes,['noise','quantization']):
 arr=np.full((len(tour),len(levels)),np.nan)
 for i,t in enumerate(tour):
  u=next(x for x in U if x['用途评分ID']==t['S1用途ID'])
  for a in bycarrier[(u['攻击载体ID'],)]:
   if a['攻击']==attack:arr[i,levels.index(float(a['强度']))]=float(a['原记录BER'])
 im=ax.imshow(np.ma.masked_invalid(arr),aspect='auto',cmap='Blues',vmin=0,vmax=1)
 ax.set_yticks(range(len(names)),names);ax.set_xticks(range(7),[str(x) for x in levels],rotation=45);ax.set_title('Gaussian noise' if attack=='noise' else 'Quantization');ax.set_xlabel('Attack scale beta')
 for i in range(len(names)):
  for j in range(7):
   if not np.isnan(arr[i,j]):ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if arr[i,j]>.55 else 'black')
 fig.colorbar(im,ax=ax,label='BER')
save(fig,'RQ3_tourism_complete_numeric_attacks')
stats={'utility_scores':len(U),'utility_scores_with_distortion':sum(x['_dist'] is not None for x in U),'rq1_ranking_groups':len(rankrows),'rq1_groups_with_order_reversal':sum(x['较低失真反而输出变化较大对数']>0 for x in rankrows),'rq1_same_metric_changed_output':len(examples),'rq2_pairs':len(pairs),'rq2_tourism_opposite':sum(x['性能方向相反'] for x in tour),'rq2_tourism_s2_output_larger':sum(x['S2输出变化更大'] for x in tour),'rq3_joint_rows':len(points),'rq3_unique_attack_ids_in_join':len({x['攻击条件ID'] for x in points}),'rq3_strata':len(trade),'rq3_strata_with_tradeoff':sum(x['较低BER同时较大输出变化对数']>0 for x in trade),'rq3_strata_with_joint_advantage':sum(x['较低BER同时较小输出变化对数']>0 for x in trade),'new_experiments':0}
(O/'analysis_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
(O/'source_manifest.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2))
wb=Workbook();wb.remove(wb.active)
for n,rs in tables.items():
 if not rs:continue
 ws=wb.create_sheet(n[:31]);ks=list(dict.fromkeys(k for r in rs for k in r));ws.append(ks)
 for r in rs:ws.append([r.get(k) for k in ks])
 ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(48,max(14,len(str(col[0].value))*2))
wb.save(O/'RQ1_RQ3完整分析.xlsx')
print(json.dumps(stats,ensure_ascii=False))
print('RQ1',json.dumps(r1,ensure_ascii=False))
print('RQ2',json.dumps(r2,ensure_ascii=False))
