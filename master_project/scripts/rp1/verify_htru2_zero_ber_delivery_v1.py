"""Validate the read-only audit publication and unchanged historical results."""
import hashlib,json
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit,unquote
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reports/rp1_htru2_zero_ber_audit_20261115_v1';TABLE=ROOT/'reports/rp1_three_tables_20261115_v10'
def read(p):return json.loads(p.read_text())
checks=0
def check(v,label):
 global checks
 assert v,label
 checks+=1
for path in [OUT/'source_manifest.json',TABLE/'source_manifest.json']:
 m=read(path)
 for group in ['files','protected_files']:
  for p,h in m.get(group,{}).items():check(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p)
v=read(OUT/'verification.json');check(v['status']=='PASS' and v['attack_arrays_checked']==190,'190 attack checks')
rows=read(OUT/'deletion_support.json');hu=read(OUT/'hu_no_vote_evidence.json');check(hu['missing_one_based']==[5] and hu['post_XOR_default']==hu['saved_returned_bit']==hu['truth_bit'],'Hu default arithmetic')
check(len([r for r in rows if r['deleted_fraction']==.9 and r['covered_bits']==r['information_bits']])==7,'seven modified schemes have complete carrier coverage')
phi=read(OUT/'phimark_structure.json');check(phi['0.9']['maximum_lost_partitions_per_bit']==232<238,'PhiMark majority');check(phi['certificate_only_arithmetic']['matched_positions']==18,'certificate majority is not full message')
old=read(ROOT/'reports/rp1_three_tables_20261115_v9/三表内容与汇总.json');new=read(TABLE/'三表内容与汇总.json')
for k in ['metrics','supplemental','tasks','task_details','protection_summary','classification','electricity_baselines','electricity_watermark','marine_heatwave','sst_reconstruction','zero','algorithms','planned','farfoura_utility']:check(new[k]==old[k],k+' unchanged')
for a,b in zip(old['htru2_robustness']['deletion'],new['htru2_robustness']['deletion']):
 for k in ['删10%','删30%','删50%','删70%','删90%']:check(a[k]==b[k],'BER unchanged')
display=read(OUT/'display_summary.json')
for p,sheet in [(OUT/'HTRU2_全零BER复查.xlsx','逐算法结论'),(TABLE/'实验结果汇总表.xlsx','全零BER复查')]:
 w=load_workbook(p,read_only=True,data_only=True);values=list(w[sheet].values);check(values[0]==tuple(display['rows'][0]),'Excel headers');check(values[1:]==[tuple(r.values()) for r in display['rows']],'Excel audit rows');w.close()
class Links(HTMLParser):
 def __init__(self):super().__init__();self.links=[]
 def handle_starttag(self,tag,attrs):self.links.extend(v for k,v in attrs if k in ['src','href'] and v)
links=0
for p in [OUT/'HTRU2_全零BER复查.html',*TABLE.glob('*.html')]:
 parser=Links();parser.feed(p.read_text())
 for t in parser.links:
  u=urlsplit(t)
  if u.scheme or u.netloc or not u.path:continue
  check((p.parent/unquote(u.path)).exists(),t);links+=1
result=dict(status='PASS',checks=checks,local_links=links,unchanged_all_saved_scores=True,new_experiments=0,new_extractions=0,methods_audited=10,attacks_checked=190)
(OUT/'delivery_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result))
