"""Diagnose saved extraction outputs only; no extraction or score changes."""
from pathlib import Path
import csv,json,collections,hashlib
R=Path(__file__).resolve().parents[2];O=R/'reports/rp1_rq123_analysis_v1'
with (R/'reports/rp1_stage2_link_audit_v1/攻击结果引用.csv').open(encoding='utf-8-sig') as f:A=list(csv.DictReader(f))
rows=[];states=collections.Counter();manifest={}
for a in A:
 if a['纳入当前有效BER']!='True':continue
 p=R/a['结果来源'];b=p.read_bytes();manifest[a['结果来源']]=hashlib.sha256(b).hexdigest();v=json.loads(b);rec=v['recovery'];bits=rec['extracted_bits'];n=rec['information_bits']
 counts=collections.Counter(bits)
 kind='混合输出'
 if len(counts)==1:kind={0:'全部为0',1:'全部为1',-1:'全部擦除'}.get(bits[0],'其他恒定输出')
 states[kind]+=1
 if kind=='混合输出':continue
 expected=[(byte>>i)&1 for byte in hashlib.sha256(b'K1-utility-20261114/message').digest()[:n//8] for i in range(7,-1,-1)]
 assert sum(i>=len(bits) or bits[i]!=expected[i] for i in range(n))==rec['errors']
 rows.append({**{k:a[k] for k in ['攻击条件ID','攻击载体ID','数据集','用途阶段','区域','水印类型','算法','实现版本','消息信息位数','攻击','强度','原记录BER','结果来源']},'保存输出形态':kind,'原始消息中1的位数':sum(expected),'说明':'保留原BER；恒定输出的BER取决于固定消息构成，不能单凭较低BER解释为较强恢复能力。全部擦除仍按原规则计误码。'})
def save(n,rs):
 with (O/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
save('RQ3保存提取位诊断',rows)
summary=[{'数据集':ds,'水印类型':typ,'算法':alg,'输出形态':kind,'已测攻击条件数':n} for (ds,typ,alg,kind),n in sorted(collections.Counter((r['数据集'],r['水印类型'],r['算法'],r['保存输出形态']) for r in rows).items())]
save('RQ3保存提取位诊断汇总',summary)
(O/'attack_bits_diagnostic_verification.json').write_text(json.dumps({'saved_attack_records_checked':sum(states.values()),'output_states':dict(states),'new_extraction':0,'changed_scores':0,'scope':'保存位的解释性诊断，不增设指标或修改准入规则。'},ensure_ascii=False,indent=2))
(O/'attack_bits_source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(dict(states))
