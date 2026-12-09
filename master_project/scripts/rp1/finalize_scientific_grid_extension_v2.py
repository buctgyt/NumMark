"""Check all evidence, update navigation, and freeze the delivery manifest."""
import re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_extension_v2 as run
from watermark.benchmark.common import dump,sha256


def finalize():
    cfg=run.locked();out=run.OUT;proofs=[run.read(out/f'{eid}_verification.json') for eid in cfg['experiments']]
    assert all(p['passed'] for p in proofs)
    assert sum(p['records_replayed'] for p in proofs)==252
    assert sum(p['null_calls_replayed'] for p in proofs)==64368
    assert sum(p['real_data_reversible_restorations'] for p in proofs)==56
    assert sum(p['development_selection_replayed'] for p in proofs)==2
    for phase,count in [('development',36),('calibration',108),('validation',108)]:assert len(run.records(phase))==count
    main=run.read(out/'main_table.json');assert len(main)==84 and sum(r['repeats'] for r in main)==252
    assert len({(r['experiment'],r['method'],r['level']) for r in main})==84
    assert len({r['method'] for r in main if r['comparison_panel']=='EuroSAT-spatial'})==10
    assert len({r['method'] for r in main if r['dataset']=='D07'})==8
    for old in run.read(run.previous.OUT/'main_table.json'):
        r=next(r for r in main if r['experiment']=='S'+old['dataset'][1:] and r['method']==old['method'] and r['level']==old['level'])
        assert all(r[k]==v for k,v in old.items())
    preserved=run.read(out/'parent_preservation.json')
    for path,expected in preserved.items():assert sha256(ROOT/path)==expected,path
    tests=(out/'tests.log').read_text();m=re.search(r'(\d+) passed',tests);assert m and int(m[1])>=104 and 'FAILED' not in tests and 'ERROR' not in tests
    receipt=ROOT/'configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json'
    assert sha256(receipt)==run.read(run.base.OUT/'execution_lock.json')['priority_receipt_sha256']
    pairs=run.read(out/'matched_rmse_pairs.json');assert len(pairs)==6
    diagnostic=run.read(out/'temporal_diagnostics.json');assert len(diagnostic['exposure'])==48
    assert sum(r['pod_input_exposure']=='none' for r in diagnostic['exposure'])==12
    validation=dict(passed=True,eurosat_methods=10,pde_distinct_methods=8,pde_aligned_temporal_panel_methods=4,
        total_grouped_main_rows=84,total_validation_artifacts=252,new_records=252,new_validation_artifacts=108,
        new_null_detection_calls_replayed=64368,native_reversible_restorations=56,tests_passed=int(m[1]),
        matched_rmse_pairs_within_10pct=sum(r['within_registered_10pct'] for r in pairs),matched_rmse_pairs=6,
        parent_main_rows_preserved=48,parent_files_unchanged=len(preserved),new_data_download=False,
        rcv_pod_input_unaffected_cases=12,rcv_zero_task_change_not_robustness_evidence=True,
        decision_receipt_unchanged=True,full_20_method_8_dataset_panel=False,
        parent_manifest_sha256=cfg['parent_manifest_sha256'])
    dump(out/'delivery_validation.json',validation)
    navs=['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Experimental_Results_Overview.md','docs/RP1_Benchmark_Method_Registry.md']
    for name in navs:
        p=ROOT/name;text=p.read_text();prefix='../' if name.startswith('docs/') else ''
        card=('<!-- scientific-grid-extension-v2-current -->\n'
            '**最新交付（2026-10-22）：**第二批科学数据方法扩展完成：EuroSAT新增AK、NSHGW、GAHSW、PKF，形成10方法×4预算主表；'
            'PDEBench接入RCV、Dataset-DWT，并在固定时间支持位置上重跑QIM／二维DWT，形成独立4方法对照。'
            '另外完成两数据集QIM／WATERMILL相近RMSE的新密钥验证。合并84行分组索引、252份验证结果；本批252份记录及64,368次负例检测全部复算，104项测试通过。'
            f' [报告]({prefix}results/rp1_scientific_grid_extension_v2/report.md)；[分组主表]({prefix}results/rp1_scientific_grid_extension_v2/main_table.md)。'
            '原20方法×6数据集面板保持不变，尚非完整20×8；下方旧批次卡片仅保留历史范围。\n'
            '<!-- /scientific-grid-extension-v2-current -->')
        if '<!-- scientific-grid-extension-v2-current -->' in text:
            text=re.sub(r'<!-- scientific-grid-extension-v2-current -->.*?<!-- /scientific-grid-extension-v2-current -->',card,text,flags=re.S)
        else:
            first,rest=text.split('\n',1);text=first+'\n\n'+card+'\n'+rest
        if name=='docs/RP1_Benchmark_Master_Plan.md':
            text=text.replace('版本：2.2。','版本：2.3。')
            text=text.replace('原20方法×6数据集统一面板，加上6方法在EuroSAT与PDEBench上的四档网格参数比较（48行主表）。',
                '原20方法×6数据集统一面板，加上EuroSAT10方法、PDEBench8种不同方法（空间与时间支持分表）及相近RMSE对照，共84行网格分组索引。')
            text=text.replace('不把当前六方法网格比较计为完整20×8面板。','不把当前分组网格比较计为完整20×8面板。')
        p.write_text(text)
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';d=run.read(p);d['version']='2.2'
    d['scientific_grid_extension2_executed']=dict(validation,report='results/rp1_scientific_grid_extension_v2/report.md')
    for row in d['datasets']:
        if row['id']=='D06':row['status']='ten_method_spatial_and_matched_rmse_complete'
        if row['id']=='D07':row['status']='eight_distinct_methods_separate_spatial_temporal_panels_complete'
        if row['id'] in ('D06','D07'):row['evidence']='results/rp1_scientific_grid_extension_v2/report.md'
    d['next_work']='Use grouped evidence to select remaining compatible coverage and independent data/model confirmation; no validation retuning; priorities unchanged.'
    dump(p,d)
    p=ROOT/'configs/project_layout.json';d=run.read(p)
    entry=dict(id='rp1_scientific_grid_extension_v2',implementation='src/watermark/benchmark/scientific_grid_extension2.py',
        entry='scripts/rp1/scientific_grid_extension_v2.py',verifier='scripts/rp1/verify_scientific_grid_extension_v2.py',
        protocol='configs/rp1/scientific_grid_extension_v2/protocol.json',report='results/rp1_scientific_grid_extension_v2/report.md',
        main_table='results/rp1_scientific_grid_extension_v2/main_table.csv',results='results/rp1_scientific_grid_extension_v2',
        acceptance='results/rp1_scientific_grid_extension_v2/delivery_validation.json',
        datasets=['D06','D07'],eurosat_methods=10,pde_distinct_methods=8,pde_temporal_panel_methods=4,
        comparison_rows=84,validation_artifacts=252,new_records=252,full_20_method_8_dataset_panel=False)
    d['benchmark_framework']['scientific_grid_extension_v2']=entry
    d['current_experiments']=[x for x in d['current_experiments'] if x['id']!=entry['id']]+[entry];dump(p,d)
    assert sha256(receipt)==run.read(run.base.OUT/'execution_lock.json')['priority_receipt_sha256']
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json','final_audit.json')]
    files += [ROOT/p for p in navs]+[ROOT/'configs/project_layout.json',ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json',run.PROTOCOL,
        ROOT/'docs/RP1_Scientific_Grid_Extension_Protocol_v2.md',ROOT/'src/watermark/benchmark/scientific_grid_extension2.py',
        ROOT/'tests/test_scientific_grid_extension2.py',ROOT/'scripts/rp1/scientific_grid_extension_v2.py',
        ROOT/'scripts/rp1/verify_scientific_grid_extension_v2.py',ROOT/'scripts/rp1/report_scientific_grid_extension_v2.py',
        ROOT/'scripts/rp1/diagnose_scientific_grid_extension_v2.py',Path(__file__)]
    dump(out/'manifest.json',dict(files={str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(files))},
        parent_manifest_sha256=cfg['parent_manifest_sha256'],historical_navigation_hashes_remain_snapshots=True))
    print(validation,flush=True)


if __name__=='__main__':finalize()
