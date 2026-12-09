from pathlib import Path
import csv,json,hashlib,sys
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'src'))
from watermark.system.web.csv_data import file_hash
from watermark.system.web.service import write_json,read_json
out=root/'reports/system_maintenance/web_purpose_v11';before=read_json(out/'before.json')
audit={'historical_files':len(before['files']),'changed_historical_files':[], 'changed_existing_code':[], 'cases':[]}
for name,expected in before['files'].items():
 p=root/name
 if not p.exists() or file_hash(p)!=expected:audit['changed_historical_files'].append(name)
for name,expected in before['code'].items():
 p=root/name
 if not p.exists() or file_hash(p)!=expected:audit['changed_existing_code'].append(name)
for item in read_json(out/'real_cases.json')['cases']:
 d=root/'results/system_web_v1/purpose_runs'/item['run_id'];r=read_json(d/'report.json');col=r['plan']['configuration']['column'];bad=[];minimum=float('inf')
 for path in d.glob('*/p*/r*/watermarked.csv'):
  with path.open() as f:values=[float(row[col]) for row in csv.DictReader(f)]
  minimum=min(minimum,min(values))
  if any(v<0 for v in values):bad.append({'file':str(path.relative_to(d)),'sha256':file_hash(path),'negative_rows':sum(v<0 for v in values),'minimum':min(values)})
 original_manifest=out/(item['name']+'_original_manifest.json')
 assert file_hash(original_manifest)==item['prepared_manifest_sha256']
 audit['cases'].append({'name':item['name'],'run_id':item['run_id'],'minimum_saved_watermarked_value':minimum,'negative_carrier_files':bad,
  'original_pre_execution_manifest_preserved':True,'annotation':'First exploration omitted domain lower bound. New-example presets revised to lower bound 0; original runs were not replaced or retuned.'})
assert not audit['changed_historical_files']
assert audit['changed_existing_code']==['src/watermark/system/web/server.py']
write_json(out/'preservation_and_domain_audit.json',audit)
print(json.dumps(audit,ensure_ascii=False,indent=2))
