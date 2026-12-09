"""Extend the v4 seal with historically frozen dynamic helper dependencies."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/rp1_legacy_uniform_v4'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
    current=OUT/'manifest.json';audit=read(OUT/'final_audit.json');assert audit['audit_pass'] and sha(current)==audit['manifest_sha256']
    m=read(current);old_rel='results/rp1_scientific_expansion_v3/manifest.json';old_path=ROOT/old_rel
    assert sha(old_path)==m['files'][old_rel]['sha256']
    old=read(old_path);files={}
    for rel,value in old['files'].items():
        if rel.startswith('scripts/rp1/') and rel.endswith('.py') and rel not in m['files']:
            p=ROOT/rel;assert sha(p)==value['sha256'],'Historical helper changed: '+rel
            files[rel]=dict(sha256=sha(p),bytes=p.stat().st_size,prior_manifest=old_rel,prior_sha256=value['sha256'])
    for required in ['scripts/rp1/daily_mhw_dhw_v1.py','scripts/rp1/expanded_methods_v4.py','scripts/rp1/expanded_methods_v5.py']:
        assert required in files or required in m['files'],required
    source=Path(__file__);files[str(source.relative_to(ROOT))]=dict(sha256=sha(source),bytes=source.stat().st_size,role='this dependency verifier')
    target=OUT/'dependency_addendum.json';final=OUT/'dependency_audit.json'
    assert not target.exists() and not final.exists(),'Do not silently overwrite the addendum'
    addendum=dict(version='legacy-uniform-v4-helper-dependency-addendum',extends_manifest_sha256=sha(current),prior_manifest_sha256=sha(old_path),
        rationale='Historical numerical algorithms dynamically import scripts/rp1 helper modules; event scoring also imports daily_mhw_dhw_v1. Seal every previously frozen script helper omitted from the new main manifest. Existing main seal and data/results remain unchanged.',files=files)
    target.write_text(json.dumps(addendum,indent=2)+'\n')
    for rel,value in files.items():assert sha(ROOT/rel)==value['sha256'],rel
    assert sha(current)==audit['manifest_sha256'] and sha(old_path)==m['files'][old_rel]['sha256']
    result=dict(audit_pass=True,main_audit_pass=True,main_manifest_sha256=sha(current),dependency_addendum_sha256=sha(target),
        additional_files_verified=len(files),historical_helper_files_verified=len(files)-1,all_additional_files_rehashed=True,main_and_prior_seals_unchanged=True)
    final.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
