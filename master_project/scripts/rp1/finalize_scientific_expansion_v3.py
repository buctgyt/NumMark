"""Seal completed v3 delivery only after reports, review and entry docs are final.

Does not run experiments or change frozen inputs. Fail closed on missing or stale
records, report totals, review scope, provenance or required documentation.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse,csv,hashlib,json,sys,platform
from importlib.metadata import version,PackageNotFoundError

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_scientific_expansion_v3'
CONFIG=ROOT/'configs/rp1/scientific_expansion_v3'
DATASETS=('D14','D15','D16','D18','D19','D20')
DOCS=('docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Numerical_Expansion_Plan_v1.md',
      'docs/RP1_Scientific_Expansion_Protocol_v3.md')
TESTS=('tests/test_scientific_expansion_v3.py','tests/test_numerical_methods_v2.py')
SELF_OUTPUTS={OUT/'manifest.json',OUT/'final_audit.json'}

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def check(condition,message):
    if not condition:raise RuntimeError(message)
def excluded(p):return p in SELF_OUTPUTS or '__pycache__' in p.parts or p.suffix in ('.part','.tmp','.pyc')
def rel(p):return str(Path(p).resolve().relative_to(ROOT))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Check completion gates without writing a seal')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();files=set();expected={};records={};combos=[]
    def add(path,digest=None):
        path=Path(path)
        if not path.is_absolute():path=ROOT/path
        path=path.resolve();check(path.is_file(),'Missing required file: '+str(path));files.add(path)
        if digest is not None:
            check(path not in expected or expected[path]==digest,'Conflicting frozen hashes: '+str(path))
            expected[path]=digest
    for did in DATASETS:
        path=CONFIG/(did+'.json');cfg=read(path);add(path)
        check(cfg['dataset']==did and len(cfg['methods'])==18 and len(set(cfg['methods']))==18,'Dataset registry mismatch '+did)
        for path,h in {**cfg['code'],**cfg['files']}.items():add(path,h)
        for phase,row in cfg['phases'].items():add(OUT/'baselines'/did/phase/'controls.npz',row['controls_sha256'])
        for method in cfg['methods']:
            paths=sorted((OUT/'execution'/did/method).glob('*/r*/record.json'));rr=[read(p) for p in paths]
            check(bool(rr),'Pending combination '+did+'/'+method)
            check(all(r['status']!='execution_error' for r in rr),'Execution error '+did+'/'+method)
            terminal=[r for r in rr if r['status']=='incompatible']
            if not terminal:
                desired={(p,i) for p,n in cfg['repeats'].items() for i in range(n)}
                actual={(r['phase'],r['repeat']) for r in rr}
                check(len(rr)==len(desired) and actual==desired,'Incomplete/duplicate records '+did+'/'+method)
                check(all(r['status']==('validation_complete_including_failures' if r['phase']=='validation' else 'completed') for r in rr),'Unexpected status '+did+'/'+method)
            else:
                check(all(r['status'] in ('incompatible','completed') for r in rr),'Invalid terminal history '+did+'/'+method)
            combos.append(dict(dataset=did,method=method,status='incompatible' if terminal else 'complete'))
            for p,r in zip(paths,rr):
                check(r['dataset']==did and r['method']==method,'Record registry mismatch '+rel(p))
                check(r['configuration_sha256']==sha(CONFIG/(did+'.json')),'Record configuration mismatch '+rel(p))
                records[rel(p)]=r;add(p)
                for source,h in {**r.get('artifacts',{}),**r.get('calibration_records',{})}.items():add(source,h)
    check(len(combos)==108,'Expected108 new method–dataset combinations')
    valid={p for p,r in records.items() if r['status']=='validation_complete_including_failures'}
    review=read(OUT/'review/summary.json')
    check(review['audit_pass'] and not review['errors'],'Independent review failed')
    check(set(review['datasets'])==set(DATASETS),'Independent review does not cover all six datasets')
    check(review['registered_combos']==108 and review['accounted_combos']==108,'Review combination count mismatch')
    check(review['record_count']==len(records) and review['validation_decisions']==len(valid),'Review stale record counts')
    check(not review['replay_skipped'] and not review['allow_incomplete'],'Review used incomplete/skip mode')
    check(review['task_dataset_replays']==6,'Missing task replay for one dataset')
    report=read(OUT/'reports/summary.json');verification=read(OUT/'reports/report_verification.json')
    for name,count in (('v3_main_table',108),('current_main_table',180),('protocol_history_index',234),('dataset_inventory',17)):
        rows=read(OUT/'reports'/f'{name}.json')
        with (OUT/'reports'/f'{name}.csv').open() as f:csvrows=list(csv.DictReader(f))
        check(len(rows)==count and len(csvrows)==count,'Wrong table size '+name)
        if name!='dataset_inventory':check(all(r['status'] in ('complete','incompatible') for r in rows),'Nonterminal status in '+name)
    check(report['new_protocol_combinations']==108 and report['current_main_table_rows']==180 and report['history_index_rows']==234,'Main report row counts stale')
    check(report['source_inventory_rows']==17 and report['source_evidence_files_present']==17,'Missing source evidence')
    check(report['new_validation_records']==len(valid),'Main report validation count stale')
    check(verification['full_scope_metrics_reproduced']==len(valid) and set(verification['record_paths'])==valid and len(verification['record_paths'])==len(valid),'Report metric replay does not exactly cover validation records')
    check(report['exposure_records']==len(valid),'Affected-input comparison incomplete')
    diag=read(OUT/'ptbxl/signal_diagnostics.json')
    d20valid={p for p in valid if records[p]['dataset']=='D20'}
    check(len(diag['rows'])==len(d20valid) and not diag['pending'],'ECG diagnostics incomplete')
    for p,h in diag['input_sha256'].items():add(p,h)
    # Snapshot all delivery files, including original-source preparation and
    # archived pre-convergence provenance, but never partial downloads/caches.
    for p in OUT.rglob('*'):
        if p.is_file() and not excluded(p):add(p)
    for p in (*DOCS,*TESTS):add(p)
    for p in DOCS:
        check('rp1_scientific_expansion_v3' in (ROOT/p).read_text(),'Entry/protocol doc has no v3 evidence link: '+p)
    add(Path(__file__))
    # Official source members are individually sealed; do not claim a partial
    # archive was verified as the complete upstream archive.
    raw=ROOT/'data/raw/scientific_expansion_v3'
    era=read(raw/'era5/source_manifest.json');add(raw/'era5/source_manifest.json')
    for p,v in era['files'].items():add(raw/'era5'/p,v['sha256'])
    add(raw/'era5/LICENSE',era['license']['sha256']);add(raw/'era5/regional_grid.npz',era['subset_sha256'])
    camels=read(raw/'camels/source_manifest.json');add(raw/'camels/source_manifest.json')
    for v in camels['members']:add(raw/'camels/members'/v['member'],v['sha256'])
    ptb=raw/'ptbxl';add(ptb/'consumed_file_manifest.json')
    for v in read(ptb/'consumed_file_manifest.json'):add(ptb/'official_files'/v['path'],v['sha256'])
    for root in (raw/'era5',raw/'camels',ptb):
        for p in root.iterdir():
            if p.is_file() and p.suffix in ('.json','.txt','.csv','.md'):add(p)
    for name in ('LICENSE.txt','SHA256SUMS.txt','ptbxl_database.csv','scp_statements.csv','example_physionet.py'):
        add(ptb/'official_files'/name)
    # Keep history/source references usable without pretending all sources were
    # evaluated under this new protocol.
    for row in read(OUT/'reports/dataset_inventory.json'):
        for key in ('data_or_protocol','evidence','metadata_path'):
            if row.get(key):add(row[key])
    for row in read(OUT/'reports/current_main_table.json'):
        for key in ('source_table','protocol_path'):
            if row.get(key):add(row[key])
        if row.get('protocol')=='numerical-methods-v2':
            for path in row.get('records_paths',[]):
                add(path);r=read(ROOT/path)
                for p,h in {**r.get('artifacts',{}),**r.get('calibration_records',{})}.items():add(p,h)
    check(all(p.is_relative_to(ROOT) for p in files),'External manifest path')
    print('GATES_PASS',len(combos),'combinations',len(valid),'validation records',len(files),'files',flush=True)
    if args.check_only:return
    paths=sorted(files)
    def entry(p):
        h=sha(p)
        if p in expected:check(h==expected[p],'Frozen/source digest mismatch '+rel(p))
        return rel(p),dict(sha256=h,bytes=p.stat().st_size)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:entries=dict(pool.map(entry,paths))
    packages={}
    for name in ('numpy','scipy','requests','matplotlib'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    manifest=dict(version='scientific-expansion-v3-final',release_date='2026-10-22',files=entries,
        environment=dict(python=sys.version,platform=platform.platform(),packages=packages),
        totals=dict(combinations=108,validation_records=len(valid),new_table_rows=108,current_table_rows=180,history_index_rows=234,sources=17),
        exclusions=['This manifest and its final_audit companion to avoid self-reference','Temporary .part/.tmp files and Python caches'],
        source_integrity='All actually consumed new source members and declared hashes verified; CAMELS full upstream archive MD5 is not claimed')
    target=OUT/'manifest.json';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    def verify(item):
        path,entry=item;p=ROOT/path
        check(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],'Post-seal content changed '+path)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(verify,entries.items()))
    audit=dict(audit_pass=True,manifest_sha256=sha(target),files_verified=len(entries),bytes_verified=sum(v['bytes'] for v in entries.values()),
        combination_status=dict(Counter(c['status'] for c in combos)),validation_records=len(valid),independent_review_pass=True,
        full_validation_metrics_reproduced=verification['full_scope_metrics_reproduced'],table_rows=dict(v3=108,current=180,history=234),sources=17,
        frozen_hashes_checked=len(expected),all_manifest_entries_rehashed=True)
    (OUT/'final_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(audit,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
