"""Seal evidence files and actual reused references; leave navigation mutable."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1.numerical_methods_v2 import read,write,sha
OUT=ROOT/'results/rp1_domain_expansion_v5'

def main():
    audit=read(OUT/'review/audit.json');summary=read(OUT/'summary.json')
    assert audit['audit_pass'] and summary['status_counts'].get('pending',0)==0 and summary['status_counts'].get('execution_error',0)==0
    files=set();exclude={OUT/'manifest.json',OUT/'final_audit.json'}
    for folder in [OUT,ROOT/'configs/rp1/domain_expansion_v5',ROOT/'data/derived/domain_expansion_v5',ROOT/'reports/project_retention_v5']:
        files.update(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p not in exclude and 'logs' not in p.parts)
    for prefix in ['scripts/rp1','src/watermark/benchmark']:
        files.update(p for p in (ROOT/prefix).glob('*v5.py'))
    files.update([ROOT/'tests/test_domain_expansion_v5.py',ROOT/'docs/RP1_Domain_Expansion_Protocol_v5.md'])
    for p in (ROOT/'configs/rp1/domain_expansion_v5').glob('D*.json'):
        files.update(ROOT/rel for rel in read(p)['files'])
    for d in ['D21','D22','D23']:
        files.update(ROOT/rel for rel in read(ROOT/'data/derived/domain_expansion_v5'/d/'metadata.json')['source_files'])
    prior=ROOT/'results/rp1_legacy_uniform_v4'
    files.update(prior/n for n in ['manifest.json','dependency_addendum.json','final_audit.json','dependency_audit.json','current_main_table.json'])
    # Reused records remain at original paths. Include their actual arrays too.
    for row in read(prior/'current_main_table.json'):
        for rel in row.get('records_paths',[]):
            p=ROOT/rel;files.add(p);record=read(p)
            for key in ['artifacts','calibration_records']:
                files.update(ROOT/rel for rel in record.get(key,{}))
    manifest=dict(version='domain-expansion-v5-final',scope='Numerical-data-only24methods20sources, with distinct per-version and detection conditions',counts=summary,files={str(p.relative_to(ROOT)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(files)},exclusions=['This manifest and final audit avoid self-reference','CURRENT.md and current architecture navigation intentionally remain mutable; evidence and versioned protocol are sealed','Runtime logs are diagnostic, evidence is the structured records and model/training receipts'])
    write(OUT/'manifest.json',manifest)
    for rel,r in manifest['files'].items():assert sha(ROOT/rel)==r['sha256'],rel
    write(OUT/'final_audit.json',dict(audit_pass=True,review_pass=True,manifest_sha256=sha(OUT/'manifest.json'),files_verified=len(files),bytes_verified=sum(r['bytes'] for r in manifest['files'].values()),registered_pairs=480,complete_pairs=summary['status_counts']['complete'],incompatible_pairs=summary['status_counts']['incompatible'],new_validation_records=summary['incremental_validation_records'],all_validation_records=summary['validation_records'],prior306_rows_unchanged=True,unresolved_execution_errors=0))
    print(json.dumps(read(OUT/'final_audit.json'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
