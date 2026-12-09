"""Check paper links and provenance, then create a compact delivery manifest."""
from pathlib import Path
import json,re
import grouped_budget_v13 as g
ROOT=g.ROOT;OUT=ROOT/'reports/rp1_paper_evidence_v18'
def links(text):return set(re.findall(r'\]\(([^)]+)\)',text))
def main():
    verified=g.read(OUT/'verification.json');assert verified['status']=='VERIFIED'
    for name,h in g.read(OUT/'source_manifest.json')['sources'].items():assert g.sha(ROOT/name)==h,name
    nav=g.read(OUT/'navigation_changes.json')['files']
    for name,value in nav.items():assert g.sha(ROOT/name)==value['after_sha256'],('Concurrent navigation change',name)
    entry=ROOT/'docs/RP1_Paper_Results_and_Validation_Plan_v18.0.md'
    docs=[entry]+[p for p in OUT.rglob('*.md') if 'navigation_before' not in p.parts]
    count=0;missing=[]
    for p in docs+[ROOT/name for name in nav if name.endswith('.md')]:
        targets=links(p.read_text())
        if str(p.relative_to(ROOT)) in nav:targets-=links((OUT/'navigation_before'/p.relative_to(ROOT)).read_text())
        for target in targets:
            if target.startswith(('http:','https:','mailto:','#')):continue
            t=target.split('#')[0];dest=Path(t) if t.startswith('/') else p.parent/t
            if dest.resolve()==(OUT/'delivery_manifest.json').resolve():continue
            count+=1
            if not dest.exists():missing.append((str(p.relative_to(ROOT)),target))
    assert not missing,missing
    script_names=['build_paper_evidence_v18.py','plot_paper_evidence_v18.py','plan_paper_validation_v18.py',
      'write_paper_material_v18.py','verify_paper_evidence_v18.py','finalize_paper_evidence_v18.py']
    files=[p for p in OUT.rglob('*') if p.is_file() and not any(x in ['matplotlib_cache','__pycache__'] for x in p.parts)
      and p.name not in ['delivery_manifest.json','delivery_check.json']]
    files += [entry]+[ROOT/name for name in nav]+[ROOT/'scripts/rp1'/name for name in script_names]
    files=sorted(set(files));entries={str(p.relative_to(ROOT)):dict(sha256=g.sha(p),bytes=p.stat().st_size) for p in files}
    g.dump(OUT/'delivery_manifest.json',dict(created_utc=g.base.now(),identity='Paper evidence organization;no new independent scientific experiments',
       file_count=len(files),total_bytes=sum(x['bytes'] for x in entries.values()),files=entries,
       excluded='Self/delivery_check to avoid circular hashing;matplotlib cache;old scientific assets referenced by source_manifest'))
    for name,value in entries.items():assert g.sha(ROOT/name)==value['sha256'],name
    result=dict(status='VERIFIED',created_utc=g.base.now(),delivered_files=len(files),total_bytes=sum(x['bytes'] for x in entries.values()),
        newly_introduced_local_links_checked=count,missing_links=0,source_files=verified['checks']['source_files'],
        navigation_files=len(nav),new_independent_experiments=0,followups_executed=0,
        manifest_sha256=g.sha(OUT/'delivery_manifest.json'))
    g.dump(OUT/'delivery_check.json',result);print('DELIVERED',result,flush=True)
if __name__=='__main__':main()
