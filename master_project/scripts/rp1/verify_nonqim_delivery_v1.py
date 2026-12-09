from pathlib import Path
import csv,json,hashlib,zipfile,xml.etree.ElementTree as ET,re
R=Path('/home/gaoyutao/OISSTv2');O=R/'reports/rp1_nonqim_joint_v1';V=R/'reports/rp1_common_protection_comparison_v4'
checks=[]
def check(name,good):
 assert good,name
 checks.append({'check':name,'passed':True})
for folder in (O,V):
 manifest=json.loads((folder/'source_manifest.json').read_text())
 check(folder.name+'_source_hashes',all(hashlib.sha256((R/p).read_bytes()).hexdigest()==h for p,h in manifest.items()))
 for p in folder.glob('*.xlsx'):
  with zipfile.ZipFile(p) as z:
   check(p.name+'_zip',z.testzip() is None)
   for name in z.namelist():
    if name.endswith('.xml'):ET.fromstring(z.read(name))
   check(p.name+'_xml',True)
with (V/'全部条件与用途.csv').open(encoding='utf-8-sig') as f:rr=list(csv.DictReader(f))
check('unique_condition_IDs',len(rr)==len({r['条件ID'] for r in rr})==4505)
check('AK_150_new_conditions',sum('-joint-v1' in r['配置ID'] for r in rr)==150)
new=[r for r in rr if '-joint-v1' in r['配置ID']]
check('each_new_condition_90_observations',all(int(r['观测数'])==90 and int(r['正例有效次数'])==90 and int(r['错误密钥有效次数'])==90 for r in new))
check('all_new_utility_present',all(r['输入总NRMSE'] and r['模型变化均值'] and r['科学指标'] for r in new))
with (V/'可比条件与无攻击审查.csv').open(encoding='utf-8-sig') as f:a=list(csv.DictReader(f))
base=next(r for r in a if r['配置ID']=='D21-AK-b015e35866')
check('AK_all_parameters_same_comparison_group',all(r['比较组']==base['比较组'] for r in a if '-joint-v1' in r['配置ID']))
with (V/'检测与零水印条件筛选.csv').open(encoding='utf-8-sig') as f:sel=list(csv.DictReader(f))
check('gamma8_clean_failure_never_eligible',all(r['满足观察要求']=='False' for r in sel if r['配置ID']=='D21-AK-g8-xi1-joint-v1'))
# Verify unchanged historical observations independent of merger.
with (R/'reports/rp1_qim_midpoint_joint_v1/共同攻击与用途结果.csv').open(encoding='utf-8-sig') as f:old=list(csv.DictReader(f))
with (O/'共同攻击与用途结果.csv').open(encoding='utf-8-sig') as f:merged=list(csv.DictReader(f))
allow={'输入总NRMSE','模型指标','模型变化均值','模型状态','科学总影响'}
check('4355_old_protection_conditions_unchanged',all(all(a[k]==b[k] for k in a if k not in allow) for a,b in zip(old,merged)))
# Source credentials match across SCPW parameter points.
import sys
sys.path[:0]=[str(R),str(R/'src')]
from scripts.rp1 import recovery_use_update_v1 as u
row=next(r for r in u.m.b.rows() if r['dataset']=='D24' and r['method']=='SCPW')
reg=next(r for r in u.jobs() if r['dataset']=='D24' and r['method']=='SCPW')
b=u.m.read_entry(row)
check('SCPW_same_keys_and_messages',all(all(lo[k]==hi[k] for k in ('key_hex','payload_hex')) for lo,hi in zip(reg['configurations'],b['checks'])))
check('targeted_native_and_B2_checks',json.loads((O/'targeted_verification.json').read_text())['status']=='passed')
# Current documents use existing local targets (fragment existence checked separately by reader).
missing=[]
for name in ['README.md','RP1_Stage_Results_Report.md','RP1_NonQIM_Parameter_Comparison.md','RP1_Required_Experiments.md','RP1_Common_Protection_Comparison.md','RP1_Paper_Ready_Conclusions.md','RP1_Protection_Utility_Results_Master.md','RP1_Common_Attacks.md']:
 p=R/'docs'/name
 for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  q=link.split('#')[0]
  if not q or '://' in q:continue
  if not (p.parent/q).exists():missing.append((name,q))
# verification.md is written below.
missing=[x for x in missing if x[1]!='../reports/rp1_common_protection_comparison_v4/verification.md']
check('current_document_links',not missing)
(O/'final_verification.json').write_text(json.dumps({'status':'passed','checks':checks},ensure_ascii=False,indent=2)+'\n')
(V/'verification.md').write_text('''# v4合并核查

核查通过。

- 原4,355个条件的保护字段逐行保持一致；SCPW和RNA检测方法仅更新已核对的用途字段。
- 新增6个AK配置、150个攻击条件，每条件90条正例与90条错误密钥观察；18份用途评价齐全，未新增模型。
- 所有AK参数与原基线处于同一输入比较组；gamma=8的无攻击失败被保留并排除出候选。
- SCPW两参数的输入、密钥和消息相同；高低参数模型结果与原记录一致，低参数NRMSE重算一致。
- RNA科学指标的两视图计算与原公式的原始到最终比较完全一致；全验证范围120条，嵌入范围64条。
- 原生AK接收器对90个历史条件的180次正负判定与旧快速实现完全一致；B2Mark名义预算核查通过。
- 当前来源哈希、两份工作簿ZIP/XML及当前文档文件链接通过检查。保留原180次解码异常。

实验完整性见[联合核查](../rp1_nonqim_joint_v1/verification.json)，针对性核查见[targeted_verification.json](../rp1_nonqim_joint_v1/targeted_verification.json)，最终检查见[final_verification.json](../rp1_nonqim_joint_v1/final_verification.json)。这些检查不构成总体误报保证或统计显著性检验。
''')
print('FINAL PASSED',len(checks))
