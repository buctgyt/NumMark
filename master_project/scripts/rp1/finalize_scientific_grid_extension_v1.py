"""Validate delivery, update navigation, and hash the completed extension."""
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v1 as run
import scientific_grid_v1 as parent
from watermark.benchmark.common import dump,sha256


def finalize():
    cfg=run.locked();out=run.OUT
    proofs=[run.read(out/f'{did}_verification.json') for did in cfg['datasets']]
    assert all(p['passed'] and p['records_replayed']==112 and p['null_calls_replayed']==28608 for p in proofs)
    for phase,n in [('development',32),('calibration',96),('validation',96)]:assert len(run.records(phase))==n
    table=run.read(out/'main_table.json');assert len(table)==48
    assert len({(r['dataset'],r['method'],r['level']) for r in table})==48
    assert all(r['repeats']==3 and r['scientific_usability_verdict']=='not_assigned_without_use_specific_tolerance' for r in table)
    for old in run.read(parent.OUT/'main_table.json'):
        new=next(r for r in table if (r['dataset'],r['method'],r['level'])==(old['dataset'],old['method'],old['level']))
        assert all(new[k]==v for k,v in old.items())
    preservation=run.read(out/'parent_preservation.json')
    for p,expected in preservation.items():assert sha256(ROOT/p)==expected,p
    test_log=(out/'tests.log').read_text();match=re.search(r'(\d+) passed',test_log)
    assert match and 'FAILED' not in test_log and 'ERROR' not in test_log
    tests=int(match[1]);assert tests>=92
    detection_pass=sum(r['detection_pass'] for r in table)
    validation=dict(passed=True,methods=6,datasets=2,levels=4,main_table_rows=48,validation_artifacts=144,
        new_records=224,new_validation_artifacts=96,new_task_replays=224,new_null_detection_replays=57216,
        detection_checks_pass=detection_pass,tests_passed=tests,parent_files_unchanged=len(preservation),
        parent_main_rows_preserved=16,full_20_methods_on_8_datasets=False,scientific_usability_threshold_invented=False,
        decision_receipt_unchanged=True,parent_manifest_sha256=cfg['parent_manifest_sha256'])
    receipt=ROOT/'configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json'
    assert sha256(receipt)==run.read(parent.OUT/'execution_lock.json')['priority_receipt_sha256']
    dump(out/'delivery_validation.json',validation)

    navs=['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md',
        'docs/RP1_Experimental_Results_Overview.md','docs/RP1_Benchmark_Method_Registry.md']
    for name in navs:
        p=ROOT/name;text=p.read_text();prefix='../' if name.startswith('docs/') else ''
        card=('<!-- scientific-grid-extension-v1-current -->\n'
            f'**最新交付（2026-10-22）：**EuroSAT／PDEBench已由2方法扩展至6方法：新增TabularMark、WATERMILL、Ontology-guided、DEM-DCT；'
            f'形成6方法×2数据集×4档预算的48行主表、144份验证结果（本批新增96份）。新增224份记录及57,216次负例检测全部回放，{tests}项测试通过。'
            '按存在性／消息量、Original依赖和辅助信息分组，检测失败保留任务结果。原20方法×6数据集面板保持不变，尚非完整20×8。'
            f' [多方法报告]({prefix}results/rp1_scientific_grid_extension_v1/report.md)；'
            f'[48行主表]({prefix}results/rp1_scientific_grid_extension_v1/main_table.csv)；'
            f'[协议]({"" if name.startswith("docs/") else "docs/"}RP1_Scientific_Grid_Extension_Protocol_v1.md)。以下旧批次入口保留其历史范围。\n'
            '<!-- /scientific-grid-extension-v1-current -->')
        if '<!-- scientific-grid-extension-v1-current -->' in text:
            text=re.sub(r'<!-- scientific-grid-extension-v1-current -->.*?<!-- /scientific-grid-extension-v1-current -->',card,text,flags=re.S)
        else:
            first,rest=text.split('\n',1);text=first+'\n\n'+card+'\n'+rest
        if name=='docs/RP1_Benchmark_Master_Plan.md':
            text=text.replace('版本：2.1。','版本：2.2。')
            text=text.replace('原20方法×6数据集统一面板，加上QIM／二维DWT在EuroSAT与PDEBench上的四档网格参数实验。',
                '原20方法×6数据集统一面板，加上6方法在EuroSAT与PDEBench上的四档网格参数比较（48行主表）。')
            text=text.replace('不把首轮两方法试验计为完整20×8面板。','不把当前六方法网格比较计为完整20×8面板。')
        p.write_text(text)
    config=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';d=run.read(config)
    d['version']='2.1';d['scientific_grid_extension_executed']=validation
    d['scientific_grid_extension_executed']['report']='results/rp1_scientific_grid_extension_v1/report.md'
    d['next_work']='Expand remaining grid-compatible methods and genuine temporal adapters; preserve groups, frozen splits and equal candidate priority.'
    for dataset in d['datasets']:
        if dataset['id'] in ['D06','D07']:
            dataset['status']='six_method_four_level_grid_comparison_complete'
            dataset['evidence']='results/rp1_scientific_grid_extension_v1/report.md'
    dump(config,d)
    config=ROOT/'configs/project_layout.json';d=run.read(config)
    entry=dict(id='rp1_scientific_grid_extension_v1',implementation='src/watermark/benchmark/scientific_grid_extension.py',
        entry='scripts/rp1/scientific_grid_extension_v1.py',verifier='scripts/rp1/verify_scientific_grid_extension_v1.py',
        protocol='configs/rp1/scientific_grid_extension_v1/protocol.json',report='results/rp1_scientific_grid_extension_v1/report.md',
        main_table='results/rp1_scientific_grid_extension_v1/main_table.csv',results='results/rp1_scientific_grid_extension_v1',
        acceptance='results/rp1_scientific_grid_extension_v1/delivery_validation.json',datasets=['D06','D07'],
        methods=['QIM','NearLossless-DWT',*cfg['methods']],parameter_levels=4,comparison_rows=48,
        validation_artifacts=144,new_records=224,full_20_method_8_dataset_panel=False)
    d['benchmark_framework']['scientific_grid_extension_v1']=entry
    d['current_experiments']=[x for x in d['current_experiments'] if x['id']!=entry['id']]+[entry]
    dump(config,d)
    assert sha256(receipt)==run.read(parent.OUT/'execution_lock.json')['priority_receipt_sha256']
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ['manifest.json','final_audit.json']]
    files += [ROOT/p for p in navs]+[ROOT/'configs/project_layout.json',ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json',
        run.PROTOCOL,ROOT/'docs/RP1_Scientific_Grid_Extension_Protocol_v1.md',ROOT/'src/watermark/benchmark/scientific_grid_extension.py',
        ROOT/'tests/test_scientific_grid_extension_v1.py',ROOT/'scripts/rp1/scientific_grid_extension_v1.py',
        ROOT/'scripts/rp1/verify_scientific_grid_extension_v1.py',ROOT/'scripts/rp1/report_scientific_grid_extension_v1.py',
        ROOT/'scripts/rp1/diagnose_scientific_grid_extension_v1.py',Path(__file__)]
    dump(out/'manifest.json',dict(files={str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(files))},
        parent_manifest_sha256=cfg['parent_manifest_sha256'],
        note='Execution inputs additionally bound by execution_lock; historical navigation hashes remain historical snapshots'))
    print(validation,flush=True)


if __name__=='__main__':finalize()
