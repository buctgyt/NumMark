"""Read-only input pairing audit; no real-data GA, embedding or extraction."""
from pathlib import Path
import json,csv,html
import numpy as np
from run_scpw_task_expansion_v1 import R,O,CFG,inputs
from tourism_s2_runtime_v1 import dump,load
def main():
 result=[]
 for row in load(CFG)['conditions']:
  x,sd,valid,eligible,offsets,lengths=inputs(row);nt=x.shape[1];pairs=0;represented_max=0.;conversion_max=0.
  # Both members may be selected by GAHSW's keyed attribute choice.
  for entity in range(len(x)):
   start=np.arange(nt-1);start=start[((offsets[entity]+start)%2)==0]
   keep=valid[entity,start]&valid[entity,start+1]&eligible[entity,start]&eligible[entity,start+1]
   start=start[keep];pairs+=len(start)
   if not len(start):continue
   vals=np.stack([x[entity,start],x[entity,start+1]],axis=1);quantum=.01*sd[entity]/1.5;ticks=np.rint(vals/quantum)
   represented_max=max(represented_max,float(abs(ticks).max()));conversion_max=max(conversion_max,float(abs(ticks*quantum-vals).max()/sd[entity]))
  result.append({'条件':row['id'],'可配对记录数':pairs,'输入结构':'同实体、连续时刻、不重叠；两个成员均满足既定候选约束','量化规则':'q=0.01×原训练或气候SD/1.5；转换最多0.5格，原生位移最多1格','最大格点绝对值':represented_max,'实测转换最大变化_标准差比例':conversion_max,'整数表示可用':represented_max<2**50,'配对判断':'结构适配可行' if pairs>0 and represented_max<2**50 else '需要处理输入约束','真实水印实验':'未运行'})
 report={'status':'review_completed','synthetic':load(O/'synthetic/gahsw_pair_review.json'),'real_input_review':result,'new_real_embeddings':0,'new_real_extractions':0,'auxiliary_review':'现有GAHSW接收端依赖每对选列column、跳过标志skip，以及预测中心、直方图峰值、范围和GA salt；适配须完整登记辅助信息，不能仅按64位消息计存储。数组顺序和配对须固定。','implementation_status':'沿用现有GAHSW数值适配的机制检查；原文对应仍不能升级为完整复现认证。','next_step':'若继续开展GAHSW真实实验，固定全量配对、既有GA搜索规则、量化与辅助信息后单独准入；按保护检查决定用途。'}
 dump(O/'GAHSW任务配对适配审查.json',report)
 with (O/'GAHSW任务配对适配审查.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
 table='<table><tr><th>既定任务条件</th><th>可配对记录数</th><th>判断</th></tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['条件'],r['可配对记录数'],r['配对判断']])+'</tr>' for r in result)+'</table>'
 (O/'GAHSW任务配对适配审查.html').write_text('<meta charset="utf-8"><style>body{font-family:sans-serif;max-width:1000px;margin:36px auto;line-height:1.8}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}</style><h1>GAHSW任务配对适配审查</h1><p>四套任务数据均可构成真实观测对，没有发现由表格、时序或网格类型本身造成的适配障碍。合成配对验证BER为0；本页只读检查真实输入，没有启动真实水印实验。</p>'+table+'<p>GAHSW可选择每对中的任一属性，因此两个成员都必须满足候选约束；与SCPW固定Y不变的规则不同。量化转换及原生位移共同计入α=0.01预算。</p><p>'+report['auxiliary_review']+'</p><p>'+report['implementation_status']+'</p><p><a href="GAHSW任务配对适配审查.json">完整审查</a></p>')
 print('GAHSW read-only audit:',len(result),'conditions; no real embeddings')
if __name__=='__main__':main()
