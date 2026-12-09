"""Review saved MHW outputs; strict preservation uses integer membership differences."""
from pathlib import Path
import json,csv,html,os,hashlib,math
import numpy as np
from openpyxl import Workbook
import k4_mhw_domain_v1 as m
import mhw_nine_adapter_v1 as adapter
from benchmark_contract_v1 import score_information_bits
from k1_utility_gate_v1 import utility_gate
R=m.ROOT;O=R/'reports/rp1_mhw_nine_20261117_v1'
def dump(p,x):m.dump(p,x)
def link(path,label):return '<a href="'+html.escape(os.path.relpath(R/path,O),quote=True)+'">'+label+'</a>'
def main():
 s=m.load(O/'run_summary.json');rows=[];verified=0;sourcehash={};actuals={}
 def read(p):
  sourcehash[str(p.relative_to(R))]=m.sha(p);return m.load(p)
 def arrays(p):sourcehash[str(p.relative_to(R))]=m.sha(p);return np.load(p)
 def row(r,p,batch):
  nonlocal verified
  region=r['region'];a=m.inputs(region);expected=int(a['score'].sum())*len(a['grid']);u=r.get('utility');gate=utility_gate(r);assert bool(u)==gate['eligible']
  bits=adapter.payload_for(r['label'],m.credentials()[1]);assert score_information_bits(r['recovery']['extracted_bits'],bits)==r['recovery']
  changed=percent=None;judge='不纳入用途';conversion_change=None
  if batch=='新增9种':
   native=read(p/'native_extraction.json');assert native[adapter.field(r['label'])]==r['recovery']['extracted_bits']
   assert m.checks(a['original'],arrays(p/'sst.npy'),a['sd'],.01)==r['input_checks']
   assert m.checks(a['original'],arrays(p/'conversion.npy'),a['sd'],.01)==r['conversion_checks']
   for path,d in r['protected_files'].items():assert m.sha(R/path)==d,path
  if u:
   saved=arrays(p/'utility/arrays.npz');base=arrays(m.OUT/'baseline'/region/'arrays.npz');pred=saved['membership'];orig=base['membership'];assert pred.shape==orig.shape==a['original'].shape
   assert np.array_equal(saved['threshold'],base['threshold']) and np.array_equal(saved['seasonal'],base['seasonal'])
   xx=pred[a['score']];yy=orig[a['score']];assert xx.size==expected==u['score_grid_days'];changed=int(np.count_nonzero(xx!=yy));percent=100*changed/expected
   assert changed==u['changed_grid_days'] and math.isclose(percent,u['change_percent'],abs_tol=1e-12)
   judge='满足成员日保持' if changed==0 else '发生变化';verified+=1
   ref=u.get('conversion',{}).get('path') or r.get('conversion_utility',{}).get('source')
   if ref:
    conv=arrays(R/ref/'arrays.npz')['membership'];assert conv.shape==orig.shape
    conversion_change=int(np.count_nonzero(conv[a['score']]!=yy))
    inc=int(np.count_nonzero(xx!=conv[a['score']]))
    stored=u.get('watermark_vs_conversion_changed_grid_days')
    if stored is not None:assert inc==stored
  else:assert not (p/'utility').exists(),p
  rows.append({'区域':region,'算法':r['label'],'实现':r['method'],'α':r['alpha'],'信息位数':r['recovery']['information_bits'],'BER':r['recovery']['ber'],'NRMSE':r['input_checks']['nrmse'],'修改单元':r['input_checks']['modified_cells'],'用途状态':'完成' if u else 'BER非零，未开展' if r['recovery']['ber'] else '预算或约束未通过','评分格点日':expected,'改变格点日':changed,'改变率（%）':percent,'转换改变格点日':conversion_change,'用途判定':judge,'批次':batch,'来源':str(p.relative_to(R))})
 old=read(m.OUT/'run_summary.json');assert old['status']=='completed'
 for r in old['conditions']:row(r,m.OUT/'conditions'/r['region']/r['method']/('a'+format(r['alpha'],'g')),'原8种')
 supp=read(R/'reports/rp1_task_supplement_20261116_v1/run_summary.json')
 for r in supp['conditions']:
  if r['task']=='mhw':row(r,R/'reports/rp1_task_supplement_20261116_v1/conditions/mhw'/r['region']/r['label'],'补充3种')
 for r in s['conditions']:row(r,R/r['source'],'新增9种')
 rows.sort(key=lambda r:(r['算法'],r['区域'],r['α']));assert len(rows)==108+len(s['conditions']);assert len({(r['区域'],r['算法'],r['α']) for r in rows})==len(rows)
 mainrows=[r for r in rows if r['α']==.01];ok=[r for r in rows if r['用途状态']=='完成'];passed=[r for r in ok if r['改变格点日']==0]
 summary={'已测算法':len({r['算法'] for r in rows}),'保护条件':len(rows),'完成用途':len(ok),'满足成员日保持':len(passed),'发生变化':len(ok)-len(passed),'未进入用途':len(rows)-len(ok),'同预算条件':len(mainrows),'同预算满足保持':sum(r['用途判定']=='满足成员日保持' for r in mainrows)}
 dump(O/'用途保持证据.json',{'rule':'changed_grid_days == 0 with complete fixed evaluation grid-days','rule_source':'configs/rp1/utility_preservation_rules_v1.json','scope':'2013—2020热浪成员日；不代表强度等连续量不变','reference':'1982—2011原始气候参照与作者程序固定','application':'历史条件为事后归类；本轮新增条件执行前已固定规则','summary':summary,'rows':rows})
 newrows=[r for r in rows if r['批次']=='新增9种'];regions=[r['id'] for r in m.C['regions']];matrix=[]
 for name in sorted({r['算法'] for r in mainrows}):
  z={'算法':name}
  for region in regions:
   r=next((r for r in mainrows if r['算法']==name and r['区域']==region),None)
   z[region]='未完成' if r is None else ('保持（0个改变）' if r['改变格点日']==0 else f"改变{r['改变格点日']}个（{r['改变率（%）']:.5f}%）") if r['用途状态']=='完成' else f"未评价（BER={r['BER']:.5g}）"
  matrix.append(z)
 def table(rr):
  if not rr:return '<p>无。</p>'
  keys=list(rr[0]);return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+('未开展' if r[k] is None else link(r[k],'逐条件来源') if k=='来源' else html.escape(str(r[k])))+'</td>' for k in keys)+'</tr>' for r in rr)+'</table></div>'
 for fname,rr in [('热浪全部条件.csv',rows),('热浪同预算对照.csv',mainrows)]:
  with (O/fname).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 wb=Workbook();wb.remove(wb.active)
 for name,rr in [('完成情况',[summary]),('20种算法同预算对照',matrix),('新增36条件',newrows),('全部条件与保持证据',rows)]:
  ws=wb.create_sheet(name);ws.append(list(rr[0]))
  for r in rr:ws.append(list(r.values()))
  ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=min(65,max(18,max(len(str(c.value or '')) for c in col)+2))
 wb.save(O/'热浪新增算法与用途保持.xlsx')
 lead=f"本轮新增{s['protection_completed']}个保护条件，{s['utility_completed']}个完成用途评价。热浪累计{summary['已测算法']}种算法、{len(rows)}个保护条件、{len(ok)}项用途评分；{len(passed)}项满足严格热浪成员日保持。"
 rationale='满足要求的依据是：在固定海洋格点及2013—2020全部评分日上，水印结果与原始结果的热浪成员日逐项一致，整数改变数为0。该判据是本项目指定的严格输出保持要求；作者定义决定事件怎样识别，并未规定水印的通用容差。'
 (O/'热浪新增算法与用途保持.html').write_text('<!doctype html><meta charset="utf-8"><title>热浪新增算法与用途保持</title><style>body{font:16px/1.7 sans-serif;margin:30px auto;max-width:1400px;padding:0 20px}h1,h2{color:black}.scroll{overflow:auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:8px;text-align:left}th{background:#edf3f8}</style><h1>热浪新增算法与用途保持</h1><p><b>'+lead+'</b></p><p>固定α=0.01；四个区域分别评价。原始海温参照、日期、气候阈值和作者程序固定，未训练模型；无攻击BER非零不运行用途。</p><p><a href="热浪新增算法与用途保持.xlsx">Excel</a> · <a href="执行安排.md">适配与执行规则</a></p><h2>哪些条件满足用途要求</h2><p>'+rationale+'</p>'+table([{'区域':r['区域'],'算法':r['算法'],'α':r['α'],'改变格点日':0,'完整比较格点日':r['评分格点日']} for r in passed])+'<p>保持成员日不等于事件强度完全不变。未满足严格保持的条件仍报告改变程度，不改阈值使其通过。预测继续报告RMSE变化，未判为用途合格。</p><h2>同预算算法对照</h2><p>每格列整数改变数及比例；未评价明确列出BER。SelfID为32信息位，其余64，实际失真与修改覆盖详见完整表。</p>'+table(matrix)+'<details><summary>新增条件、原生消息与预算</summary>'+table(newrows)+'</details><details><summary>全部条件与历史保持判定</summary>'+table(rows)+'</details>')
 dump(O/'delivery_verification.json',{'status':'PASS' if not s['failures'] else 'INCOMPLETE','new_conditions_checked':len(newrows),'saved_membership_arrays_checked':verified,'strict_preservation_count':len(passed),'complete_scoring_scope_checked':True,'frozen_climate_arrays_equal':True,'source_hashes_unchanged':all(m.sha(R/p)==h for p,h in sourcehash.items()),'repeated_extraction':0,'new_calculation_by_reviewer':0,'new_training':0})
 dump(O/'evidence_sources.json',sourcehash)
 (O/'用途保持结论.md').write_text('# 热浪用途保持结论\n\n'+lead+'\n\n'+rationale+'\n\n保持成员日不等于连续强度全部不变。预测仍仅报告性能影响，未设置事后合格线。历史结果按已有规则事后归类，本轮新增条件执行前已固定判据。\n\n详见热浪新增算法与用途保持.html和用途保持证据.json。\n')
 print('DELIVERY_PASS',summary,flush=True)
if __name__=='__main__':main()
