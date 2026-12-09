"""Package v17 research delivery and check newly introduced links and file hashes."""
from pathlib import Path
import hashlib,json,re,platform
import generation_controls_v17 as c
g=c.g
def main():
    c.check()
    out=c.OUT;nav=g.read(out/'navigation_changes.json')['files']
    for name,x in nav.items():assert g.sha(g.ROOT/name)==x['after_sha256'],('Concurrent navigation update',name)
    scripts=[g.ROOT/'scripts/rp1'/n for n in ['generation_controls_v17.py','verify_generation_controls_v17.py',
      'report_generation_controls_v17.py','synthesize_benchmark_v17.py','write_reports_v17.py',
      'plot_generation_controls_v17.py','verify_delivery_v17.py','finalize_controls_v17.py']]
    docs=[g.ROOT/'docs/RP1_Control_and_Benchmark_Synthesis_v17.0.md',out/'report.md',out/'README.md',
          out/'benchmark/report.md',out/'benchmark/README.md']
    def links(text):return set(re.findall(r'\]\(([^)]+)\)',text))
    checked=0;bad=[]
    for p in docs+[g.ROOT/n for n in nav if n.endswith('.md')]:
        targets=links(p.read_text())
        if str(p.relative_to(g.ROOT)) in nav:
            before=out/'navigation_preupdate'/p.relative_to(g.ROOT)
            targets-=links(before.read_text())
        for target in targets:
            if target.startswith(('http:','https:','mailto:','#','data:')):continue
            target=target.split('#')[0].strip('<>')
            path=Path(target) if target.startswith('/') else p.parent/target
            if path.resolve()==(out/'delivery_manifest.json').resolve():continue
            checked+=1
            if not path.exists():bad.append((str(p.relative_to(g.ROOT)),target))
    assert not bad,bad
    import numpy,scipy,torch
    g.dump(out/'environment.json',dict(python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__,
       torch=torch.__version__,cuda=torch.version.cuda,
       generation_devices=dict(MUSE='cpu',TableMark='cpu',TabWak='cuda:1',TimeWak='cuda:0'),
       note='No neural CPU fallback;system GPU work is unrelated. Absolute runtime/model hashes in protocol. Plotting uses existing faiss_env matplotlib.'))
    paths=[p for p in out.rglob('*') if p.is_file() and not any(x in ['tmp','matplotlib_cache','__pycache__'] for x in p.relative_to(out).parts)
      and p.name not in ['delivery_manifest.json','delivery_check.json']]
    paths+=scripts+[c.CFG,g.ROOT/'tests/test_generation_controls_v17.py',docs[0]]+[g.ROOT/n for n in nav]
    paths=sorted(set(paths))
    files={str(p.relative_to(g.ROOT)):dict(sha256=g.sha(p),bytes=p.stat().st_size) for p in paths}
    manifest=dict(created_utc=g.base.now(),protocol_sha256=g.sha(c.CFG),file_count=len(files),
       total_bytes=sum(x['bytes'] for x in files.values()),files=files,
       exclude='Self and delivery_check.json to avoid circular hashes;temporary/cache files excluded.',
       scope='Research v17 only;existing system S2 navigation preserved,system implementation and runs not part of v17.')
    g.dump(out/'delivery_manifest.json',manifest)
    for name,x in files.items():assert g.sha(g.ROOT/name)==x['sha256'],name
    checks=dict(status='VERIFIED',created_utc=g.base.now(),files_checked=len(files),bytes_checked=manifest['total_bytes'],
      new_local_document_links_checked=checked,new_local_document_links_missing=0,
      navigation_files=9,parallel_system_navigation_preserved=['docs/README.md','docs/Project_Architecture.md'],
      manifest_sha256=g.sha(out/'delivery_manifest.json'),scientific_semantics='verification.json',
      old_source_check=c.check()['version'],new_system_work=False)
    g.dump(out/'delivery_check.json',checks)
    print('DELIVERED',checks,flush=True)
if __name__=='__main__':main()
