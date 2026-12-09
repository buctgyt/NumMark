"""Fail-closed final seal for 126 legacy-v4 pairs and the 306-pair current table.

No fitting, embedding, threshold tuning or historical artifact mutation. A single
independently verified input-structure resolution may classify the preserved
D04 SDHSW generic-layout exception as superseded; current comparison requires
the independent original cell-time adaptation. Unexplained errors remain fatal.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse,csv,hashlib,json,sys,platform
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/rp1_legacy_uniform_v4';CONFIG=ROOT/'configs/rp1/legacy_uniform_v4'
IDS=('D01','D03','D04','D07','D08','D09','D10')
DOCS=('docs/RP1_Legacy_Uniform_Protocol_v4.md','docs/RP1_Current_Research_Status_v4.md')
TESTS=('tests/test_legacy_adapters_v4.py','tests/test_legacy_series_v4.py','tests/test_sdhsw_temporal_v4b.py')
PRIOR=ROOT/'results/rp1_scientific_expansion_v3/reports/current_main_table.json'
SELF_OUTPUTS={OUT/'manifest.json',OUT/'final_audit.json'}

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def check(ok,why):
    if not ok:raise RuntimeError(why)
def relative(p):return str(Path(p).resolve().relative_to(ROOT))
def excluded(p):return p in SELF_OUTPUTS or '__pycache__' in p.parts or p.suffix in ('.tmp','.part','.pyc','.report-tmp','.audit-tmp')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check-only',action='store_true');parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();files=set();expected={};records={};combos=[];raw_errors=[];resolved_errors=[];superseded=[];replacement_records=[]
    def add(path,digest=None):
        path=Path(path);path=(path if path.is_absolute() else ROOT/path).resolve()
        check(path.is_relative_to(ROOT),'External manifest path '+str(path));check(path.is_file(),'Missing file '+str(path));files.add(path)
        if digest:
            check(path not in expected or expected[path]==digest,'Conflicting frozen hashes '+relative(path));expected[path]=digest
    def declared_maps(obj,base):
        # Consume declared source/dependency maps, including local model entries;
        # source URLs and upstream whole-archive MD5s are not local SHA claims.
        if isinstance(obj,dict):
            for key,value in obj.items():
                if isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value):
                    options=[ROOT/key,base/key]
                    found=next((p for p in options if p.is_file()),None)
                    if found is not None:add(found,value)
                elif isinstance(value,(dict,list)):declared_maps(value,base)
        elif isinstance(obj,list):
            for value in obj:declared_maps(value,base)
    resolution_file=OUT/'resolutions/D04_SDHSW.json'
    resolution=read(resolution_file) if resolution_file.exists() else None
    def resolved(path,r,cfg_hash):
        if resolution is None:return False
        if relative(path)!=resolution['original_record']:return False
        check(relative(path)=='results/rp1_legacy_uniform_v4/execution/D04/SDHSW/development/r0/record.json','Unsupported execution-error resolution')
        check(r['dataset']=='D04' and r['method']=='SDHSW' and r['phase']=='development' and r['repeat']==0,'Resolved identity mismatch')
        check(resolution['original_status']=='execution_error' and resolution['resolved_status']=='incompatible','Resolution not a structural incompatibility')
        check(resolution['original_record_sha256']==sha(path) and resolution['configuration_sha256']==cfg_hash,'Resolution record/config hashes stale')
        check(resolution['actual_flattened_input_shape'][1]==1 and resolution['effective_columns']==0,'Invalid structural evidence')
        source=resolution['source_evidence'];add(source['file'],source['sha256']);add(resolution_file)
        check(resolution['original_exception_preserved'] and resolution['no_second_field_fabricated'] and resolution['no_original_record_or_frozen_code_modified'],'Resolution altered original evidence')
        check(not resolution['detection_threshold_or_validation_outcome_used'],'Outcome-dependent resolution')
        return True
    for did in IDS:
        config_path=CONFIG/(did+'.json');cfg=read(config_path);add(config_path);cfg_hash=sha(config_path)
        check(cfg['dataset']==did and len(cfg['methods'])==18 and len(set(cfg['methods']))==18,'Invalid method registry '+did)
        for p,h in {**cfg['code'],**cfg['files']}.items():add(p,h)
        for phase,control in cfg['phases'].items():
            add(OUT/'baselines'/did/phase/'controls.npz',control['controls_sha256'])
            add(OUT/'baselines'/did/phase/'record.json')
        folder=ROOT/'data/derived/legacy_uniform_v4'/did;meta=read(folder/'metadata.json');declared_maps(meta,folder)
        for p in folder.iterdir():
            if p.is_file() and not excluded(p):add(p)
        for method in cfg['methods']:
            pair_cfg=cfg;pair_hash=cfg_hash;pair_out=OUT
            if (did,method)==('D04','SDHSW'):
                original=OUT/'execution/D04/SDHSW/development/r0/record.json';old_record=read(original)
                check(old_record['status']=='execution_error' and resolved(original,old_record,cfg_hash),'Missing preserved generic SDHSW failure provenance')
                check(old_record['configuration_sha256']==cfg_hash,'Superseded generic configuration mismatch')
                records[relative(original)]=old_record;add(original);raw_errors.append(relative(original));resolved_errors.append(relative(original));superseded.append(relative(original))
                pair_out=OUT/'adaptations/sdhsw_temporal';pair_path=ROOT/'configs/rp1/legacy_uniform_v4_sdhsw_temporal/D04.json';pair_cfg=read(pair_path);pair_hash=sha(pair_path);add(pair_path)
                check(pair_cfg['version']=='legacy-uniform-v4b-sdhsw-temporal' and pair_cfg['methods']==['SDHSW'],'Invalid dedicated SDHSW protocol')
                replacement=read(pair_out/'replacement.json');add(pair_out/'replacement.json')
                check(replacement['configuration_path']==relative(pair_path) and replacement['configuration_sha256']==pair_hash,'Stale SDHSW replacement selection')
                check(replacement['original_record']['path']==relative(original) and replacement['original_record']['sha256']==sha(original),'Stale SDHSW superseded exception link')
                for source,h in {**pair_cfg['code'],**pair_cfg['files']}.items():add(source,h)
                for phase,control in pair_cfg['phases'].items():
                    add(pair_out/'baselines'/did/phase/'controls.npz',control['controls_sha256']);add(pair_out/'baselines'/did/phase/'record.json')
            paths=sorted((pair_out/'execution'/did/method).glob('*/r*/record.json'));rows=[read(p) for p in paths]
            if pair_out!=OUT:replacement_records.extend(relative(p) for p in paths)
            check(bool(rows),'Pending pair '+did+'/'+method);terminal=[]
            for path,r in zip(paths,rows):
                check(r['dataset']==did and r['method']==method,'Record identity mismatch '+relative(path))
                check(r['configuration_sha256']==pair_hash,'Record config stale '+relative(path));add(path);records[relative(path)]=r
                if r['status']=='execution_error':
                    raw_errors.append(relative(path));check(resolved(path,r,pair_hash),'Unresolved execution error '+relative(path));resolved_errors.append(relative(path));terminal.append(r)
                elif r['status']=='incompatible':terminal.append(r)
                else:check(r['status'] in ('completed','validation_complete_including_failures'),'Unknown/nonterminal status '+relative(path))
                for p,h in {**r.get('artifacts',{}),**r.get('calibration_records',{})}.items():add(p,h)
                if r['status']=='validation_complete_including_failures':
                    check(len(r.get('calibration_records',{}))==3 and 'detection_validation' in r,'Missing calibrated validation evidence '+relative(path))
            if terminal:
                check(len(terminal)==1,'Multiple incompatible/error records '+did+'/'+method)
                check(not any(r['phase']=='validation' for r in rows),'Terminal incompatible has validation outputs '+did+'/'+method)
                check(terminal[0]['phase']=='development','Compatibility decision deferred beyond development '+did+'/'+method)
                check(len(rows)==1,'Unexpected later records after development incompatibility '+did+'/'+method)
            else:
                required={(phase,i) for phase,n in pair_cfg['repeats'].items() for i in range(n)}
                actual={(r['phase'],r['repeat']) for r in rows}
                check(len(rows)==len(required) and actual==required,'Incomplete repeat history '+did+'/'+method)
                check(all(r['status']==('validation_complete_including_failures' if r['phase']=='validation' else 'completed') for r in rows),'Wrong phase status '+did+'/'+method)
            combos.append(dict(dataset=did,method=method,status='incompatible' if terminal else 'complete'))
    check(len(combos)==126,'Incomplete126 registry');valid={p for p,r in records.items() if r['status']=='validation_complete_including_failures'}
    review=read(OUT/'review/summary.json')
    check(review['audit_pass'] and not review['errors'],'Independent final review failed')
    check(set(review['datasets'])==set(IDS) and review['full_126_registry'],'Independent review missing datasets')
    check(review['registered_combos']==126 and review['accounted_combos']==126 and review['pending_combos']==0,'Independent review incomplete combinations')
    check(review['record_count']==len(records) and review['validation_decisions']==len(valid),'Independent review stale record count')
    check(not review['replay_skipped'] and not review['allow_incomplete'] and review['task_dataset_replays']==7,'Missing final detector/task replays')
    check(review['raw_execution_errors']==len(raw_errors) and review['resolved_execution_errors']==len(resolved_errors) and review['unresolved_execution_errors']==0,'Review resolution counts stale')
    check(review['superseded_generic_records']==len(superseded)==1 and review['replacement_records']==len(replacement_records)==7,'Wrong SDHSW replacement record scope')
    check(review['current_record_count']==len(records)-len(superseded) and review['sdhsw_temporal_replacement_complete'],'SDHSW replacement review incomplete')
    check(set(review['raw_legacy_sources_hashed'])==set(IDS),'Missing raw source provenance audit')
    report=read(OUT/'summary.json');generator=read(OUT/'report_generator_checks.json')
    check(generator and all(v is True for v in generator.values()),'Report-generator regression checks failed')
    check(report['execution_complete'] and not report['snapshot_unreadable_records'],'Report incomplete or snapshot unreadable')
    check(report['registered_combinations']==126 and report['current_registered_combinations']==306 and report['current_independent_sources']==17 and report['current_methods']==18,'Wrong report dimensions')
    check(report['records']==len(records)-len(superseded) and report['validation_records']==len(valid),'Report current selected record counts stale')
    check(report['prior_table']==relative(PRIOR) and report['prior_table_sha256']==sha(PRIOR),'Historical180 reference changed')
    for name,count in [('main_table',126),('current_main_table',306)]:
        rows=read(OUT/(name+'.json'))
        with (OUT/(name+'.csv')).open() as f:csvrows=list(csv.DictReader(f))
        check(len(rows)==count and len(csvrows)==count,'Wrong table rows '+name)
        pairs={(r['dataset'],r['method']) for r in rows};check(len(pairs)==count,'Duplicate table pair '+name)
        check(all(r['status'] in ('complete','incompatible') for r in rows),'Nonterminal main-table row '+name)
        if name=='current_main_table':check(len({r['dataset'] for r in rows})==17,'Wrong independent source count')
        else:
            check({(r['dataset'],r['method'],r['status']) for r in rows}=={(r['dataset'],r['method'],r['status']) for r in combos},'Main-table status disagrees with saved record evidence')
    prior_rows=read(PRIOR);current=read(OUT/'current_main_table.json');prior_ids={(r['dataset'],r['method']) for r in prior_rows}
    check(len(prior_rows)==180 and [r for r in current if (r['dataset'],r['method']) in prior_ids]==prior_rows,'Historical180 rows changed during merge')
    tasks=read(OUT/'task_comparison.json');check({r['record'] for r in tasks}==valid,'Task comparison does not cover each validation record')
    regression=read(OUT/'preparation/D16_representation_regression.json')
    check(regression['audit_pass'] and regression['previous_represented_field_violations']==8 and regression['bounded_represented_field_violations']==0 and regression['old_files_unchanged'],'D16 representation regression failed')
    add(regression['new_control_file'],regression['new_control_sha256'])
    for p,h in regression['old_frozen_inputs'].items():add(p,h)
    check(read(OUT/'preparation/grid_preparation_verification.json')['audit_pass'],'Grid preparation verification failed')
    for p in OUT.rglob('*'):
        if p.is_file() and not excluded(p):add(p)
    for p in (*DOCS,*TESTS):add(p)
    for p in DOCS:check('rp1_legacy_uniform_v4' in (ROOT/p).read_text(),'Documentation missing v4 evidence '+p)
    add(ROOT/'scripts/rp1/check_d16_bounded_representation_v4.py');add(Path(__file__))
    for source in ('scripts/rp1/report_legacy_uniform_v4.py','scripts/rp1/verify_legacy_uniform_v4.py','scripts/rp1/write_legacy_status_v4.py','tests/test_numerical_methods_v2.py','scripts/rp1/parallel_key_trials_v4.py','tests/test_parallel_key_trials_v4.py'):add(ROOT/source)
    for p in (PRIOR,PRIOR.with_suffix('.csv'),ROOT/'results/rp1_scientific_expansion_v3/manifest.json',ROOT/'results/rp1_scientific_expansion_v3/final_audit.json'):add(p)
    # Hash before writing, including --check-only, so a gate pass includes actual
    # frozen input/artifact comparisons rather than merely reading declarations.
    def entry(path):
        digest=sha(path)
        if path in expected:check(digest==expected[path],'Frozen/source hash changed '+relative(path))
        return relative(path),dict(sha256=digest,bytes=path.stat().st_size)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:entries=dict(pool.map(entry,sorted(files)))
    print('GATES_PASS',len(combos),'pairs',len(valid),'validation records',len(entries),'files',flush=True)
    if args.check_only:return
    check(not (OUT/'manifest.json').exists() and not (OUT/'final_audit.json').exists(),'Existing seal must not be silently overwritten')
    manifest=dict(version='legacy-uniform-v4-final',date_Asia_Shanghai='2026-10-23',files=entries,
        environment=dict(python=sys.version,platform=platform.platform()),
        totals=dict(new_combinations=126,current_combinations=306,independent_sources=17,validation_records=len(valid),raw_execution_errors=len(raw_errors),resolved_execution_errors=len(resolved_errors),unresolved_execution_errors=0,superseded_generic_records=len(superseded),replacement_records=len(replacement_records),current_records=len(records)-len(superseded)),
        source_integrity='Checks cover declared actually consumed source files and previous sealed extraction receipts; full upstream archive checksum is not inferred from partial range access.',
        exclusions=['This manifest and final_audit.json prevent self-reference','Temporary downloads and Python caches'])
    target=OUT/'manifest.json';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    def verify(item):
        name,item=item;p=ROOT/name
        check(p.stat().st_size==item['bytes'] and sha(p)==item['sha256'],'Content changed after sealing '+name)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(verify,entries.items()))
    audit=dict(audit_pass=True,manifest_sha256=sha(target),files_verified=len(entries),bytes_verified=sum(v['bytes'] for v in entries.values()),
        pair_status_counts=dict(Counter(r['status'] for r in combos)),validation_records=len(valid),current_pairs=306,independent_sources=17,
        raw_execution_error_count=len(raw_errors),resolved_execution_error_count=len(resolved_errors),unresolved_execution_error_count=0,
        resolved_error_records=resolved_errors,superseded_generic_records=superseded,replacement_records=replacement_records,current_record_count=len(records)-len(superseded),independent_full_review_pass=True,D16_clean_representation_regression_pass=True,
        frozen_hashes_checked=len(expected),all_manifest_entries_rehashed=True)
    (OUT/'final_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n');print(json.dumps(audit,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
