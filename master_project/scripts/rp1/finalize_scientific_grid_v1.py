"""Finalize a reviewable bounded pilot, without inflating all-method coverage."""
import csv
import json
from pathlib import Path
import re
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/rp1')]
import scientific_grid_v1 as run
from watermark.benchmark.common import dump,sha256

def update_navigation(summary):
    marker='scientific-grid-v1-current'
    description=('新增科学网格首轮比较已完成：EuroSAT 600幅13波段影像、PDEBench 16条轨迹／128个完整速度场；'
        'QIM与二维DWT适配共2方法×2数据集×4档参数，16行主表、48份验证结果，112份开发／校准／验证记录全部复算，76项测试通过。'
        '原20方法×6数据集面板保留；新增两数据集尚未覆盖全部20方法。两候选并列推进，未改变优先级决定。')
    for path in ['README.md','docs/README.md','docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Experimental_Results_Overview.md',
                 'docs/RP1_Benchmark_Method_Registry.md']:
        p=ROOT/path;s=p.read_text();prefix='' if path=='README.md' else '../'
        card=(f'<!-- {marker} -->\n**当前交付（2026-10-22）：**{description}'
            f' [报告]({prefix}results/rp1_scientific_grid_v1/report.md)；'
            f'[参数比较主表]({prefix}results/rp1_scientific_grid_v1/main_table.csv)；'
            f'[协议]({"docs/" if path=="README.md" else ""}RP1_Scientific_Grid_Protocol_v1.md)。\n<!-- /{marker} -->\n')
        pattern=rf'<!-- {marker} -->.*?<!-- /{marker} -->\n'
        if re.search(pattern,s,re.S):s=re.sub(pattern,lambda m:card,s,flags=re.S)
        else:
            heading=re.search(r'^# .*\n',s,re.M);i=heading.end() if heading else 0
            s=s[:i]+'\n'+card+s[i:]
        if path=='docs/RP1_Benchmark_Master_Plan.md':
            s=s.replace('版本：2.0。','版本：2.1。')
            s=re.sub(r'\*\*当前优先级是覆盖扩展：\*\*[^\n]+',
                '**当前执行范围：**原20方法×6数据集统一面板，加上QIM／二维DWT在EuroSAT与PDEBench上的四档网格参数实验。'
                '后续扩展应补齐新增网格上的兼容方法，并按输入结构继续接入剩余方法；不把首轮两方法试验计为完整20×8面板。'
                '约束、标签、原始参考访问条件继续分组，EuroSAT与PDEBench无先后优先级决定。',s,count=1)
        if path=='docs/RP1_Experimental_Results_Overview.md':s=s.replace('结果版本1.43。','结果版本1.44。')
        if path=='README.md':
            s=re.sub(r'当前主线：[^\n]+',
                '当前主线：RP1在通用应用数据和科学数据上比较数值型水印方法的检测、数据质量、任务性能和成本。'
                '**当前指导文档为[Benchmark总体研究与实施规划](docs/RP1_Benchmark_Master_Plan.md)。** '
                '已完成20方法×6数据集主表，以及QIM／二维DWT在EuroSAT／PDEBench上的四档参数试验；'
                '完整33方法覆盖与攻击实验仍待扩展。系统开发暂缓，RP2保持终止。',s,count=1)
        p.write_text(s)
    entry=dict(id='rp1_scientific_grid_v1',implementation='src/watermark/benchmark/scientific_grid.py',
        entry='scripts/rp1/scientific_grid_v1.py',preparation='scripts/rp1/prepare_scientific_grid_v1.py',
        verifier='scripts/rp1/verify_scientific_grid_v1.py',protocol='configs/rp1/scientific_grid_v1/protocol.json',
        report='results/rp1_scientific_grid_v1/report.md',main_table='results/rp1_scientific_grid_v1/main_table.csv',
        results='results/rp1_scientific_grid_v1',acceptance='results/rp1_scientific_grid_v1/delivery_validation.json',
        datasets=['D06','D07'],methods=['QIM','NearLossless-DWT'],method_ids=['N02','S10'],parameter_levels=4,
        comparison_rows=16,validation_artifacts=48,total_records=112,full_20_method_8_dataset_panel=False)
    p=ROOT/'configs/project_layout.json';j=run.read(p)
    j['benchmark_framework']['scientific_grid_v1']=entry
    j['benchmark_framework']['scope']='20-method six-dataset common panel plus two-method EuroSAT/PDEBench grid pilot; not a full20x8 panel'
    j['benchmark_framework']['grid_pilot_datasets']=['D06','D07']
    j['current_experiments']=[x for x in j['current_experiments'] if x['id']!=entry['id']]+[entry]
    dump(p,j)
    p=ROOT/'configs/rp1/benchmark_redesign_v1/stage2_candidates.json';j=run.read(p);j['version']='2.0'
    j['scientific_grid_executed']=entry
    for d in j['datasets']:
        if d['id'] in ['D06','D07']:
            d['status']='two_method_four_level_grid_pilot_complete'
            d['evidence']=entry['report']
            d['executed_task']='fixed_input_multiclass' if d['id']=='D06' else 'fixed_POD_reconstruction_common_hidden_positions'
            d['planned_rollout_not_yet_executed']=d['id']=='D07'
    dump(p,j)

def finalize():
    cfg=run.locked();out=run.OUT
    reports=[run.read(out/f'{d}_verification.json') for d in cfg['datasets']]
    assert all(r['passed'] and r['cases']==56 for r in reports)
    main=run.read(out/'main_table.json');assert len(main)==16
    cases=[r for phase in run.PHASES for r in run.records(phase)]
    assert len(cases)==112 and all(r['status']=='evaluated' for r in cases)
    assert all(r['quality']['max_abs']<=r['budget']+1e-12 and r['protected_values_preserved'] for r in cases)
    tests=(ROOT/'artifacts/scientific_grid_v1_tests.log').read_text()
    assert re.search(r'76 passed',tests)
    shutil.copyfile(ROOT/'artifacts/scientific_grid_v1_tests.log',out/'tests.log')
    lock=run.read(out/'execution_lock.json')
    assert sha256(ROOT/'results/rp1_method_extension_v2/manifest.json')==lock['previous_manifest_sha256']
    previous=run.read(ROOT/'results/rp1_method_extension_v2/manifest.json')
    preserved=0
    for category in ['artifacts','protocol','postprocessing_code']:
        for path,h in previous[category].items():
            assert sha256(ROOT/path)==h,path
            preserved+=1
    assert sha256(ROOT/'configs/rp1/benchmark_redesign_v1/scientific_priority_decision.json')==lock['priority_receipt_sha256']
    # Check geographic isolation and the raw-to-processed EuroSAT mapping.
    sys.path.insert(0,str(ROOT/'artifacts/scientific_precheck_deps'))
    import tifffile
    data=run.read(out/'D06_data.json');samples=data['samples']
    with np.load(ROOT/'data/processed/benchmark/scientific_grid_v1/D06.npz') as z:
        values,ids,labels,splits=z['values'],z['ids'],z['labels'],z['split']
        for i,r in enumerate(samples):
            assert sha256(ROOT/r['path'])==r['sha256']
            assert np.array_equal(tifffile.imread(ROOT/r['path']),values[i])
            assert ids[i]==r['id'] and labels[i]==r['label'] and splits[i]==r['split']
    for a in run.PHASES+['train']:
        for b in run.PHASES+['train']:
            if a!=b:assert not {r['group'] for r in samples if r['split']==a}&{r['group'] for r in samples if r['split']==b}
    for i,a in enumerate(samples):
        for b in samples[:i]:
            if a['split']!=b['split'] and a['crs']==b['crs']:
                assert np.hypot(a['x']-b['x'],a['y']-b['y'])>=2000
    validation=run.records('validation')
    unique_pde_frames=set();source_seeds=[]
    for phase in ['train',*run.PHASES]:
        d=run.read(out/f'D07_{phase}_data.json')
        source_seeds.extend(int(s.split(':',1)[1]) for s in d['attributes']['config'].splitlines() if s.startswith('seed:'))
        with np.load(ROOT/f'data/processed/benchmark/scientific_grid_v1/D07_{phase}.npz') as z:
            a=z['values']
            for trajectory in a:
                for frame in trajectory:
                    h=run.array_sha(frame);assert h not in unique_pde_frames
                    unique_pde_frames.add(h)
    assert source_seeds==[0,1,2,3] and len(unique_pde_frames)==128
    summary=dict(accepted=True,grid_datasets=2,methods_in_grid_pilot=2,parameter_levels=4,
        comparison_rows=16,development_records=16,calibration_records=48,validation_records=48,
        all_records=112,replayed_records=sum(r['cases'] for r in reports),
        negative_detector_calls_replayed=sum(r['negative_detector_calls_replayed'] for r in reports),
        tasks_recomputed=sum(r['task_outputs_recomputed'] for r in reports),tests_passed=76,
        eurosat_images=len(samples),eurosat_splits=data['counts'],eurosat_raw_files_verified=len(samples),
        pde_source_files=4,pde_trajectories=16,pde_full_velocity_frames=128,
        pde_source_seeds=source_seeds,pde_unique_full_frame_hashes=len(unique_pde_frames),
        detection_pass_instances=sum(r['detection']['detection_checks_pass'] for r in validation),
        parameter_selection_uses_validation=False,source_and_native_precision_verified=True,
        model_training_only_refits_verified=True,previous_evidence_files_preserved=preserved,
        old_20_method_6_dataset_panel_unchanged=True,full_20_method_8_dataset_panel=False,
        dataset_priority_receipt_unchanged=True,universal_scientific_usability_claim=False,
        scope='20 methods x 6 old datasets plus 2 methods x 2 new grid datasets at four levels; different comparison scopes kept explicit')
    dump(out/'delivery_validation.json',summary)
    update_navigation(summary)
    for did in cfg['datasets']:
        assert (out/f'{did}_tradeoff.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        assert (out/f'{did}_tradeoff.pdf').read_bytes().startswith(b'%PDF')
    links=0
    for p in [out/'report.md',ROOT/'docs/RP1_Scientific_Grid_Protocol_v1.md']:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in link or link.startswith('#'):continue
            assert (p.parent/link.split('#')[0]).exists(),link
            links+=1
    summary['local_links_verified']=links;summary['png_and_pdf_exports_verified']=True
    dump(out/'delivery_validation.json',summary)
    # Include all finished result artifacts; logs from still-running CLI wrappers are not evidence.
    paths=[p for p in out.rglob('*') if p.is_file() and p.name not in {'manifest.json','final_audit.json'} and (p.suffix!='.log' or p.name=='tests.log')]
    paths+=list((ROOT/'configs/rp1/scientific_grid_v1').glob('*.json'))
    paths += [ROOT/p for p in ['src/watermark/benchmark/scientific_grid.py','scripts/rp1/prepare_scientific_grid_v1.py',
        'scripts/rp1/scientific_grid_v1.py','scripts/rp1/verify_scientific_grid_v1.py','scripts/rp1/report_scientific_grid_v1.py',
        'scripts/rp1/finalize_scientific_grid_v1.py','scripts/rp1/diagnose_scientific_grid_v1.py',
        'tests/test_scientific_grid_v1.py','docs/RP1_Scientific_Grid_Protocol_v1.md',
        'docs/RP1_Benchmark_Master_Plan.md','docs/RP1_Experimental_Results_Overview.md','docs/README.md','README.md',
        'docs/RP1_Benchmark_Method_Registry.md',
        'configs/project_layout.json','configs/rp1/benchmark_redesign_v1/stage2_candidates.json']]
    manifest={str(p.relative_to(ROOT)):sha256(p) for p in sorted(set(paths))}
    dump(out/'manifest.json',dict(files=manifest,scope=summary['scope']))
    for p,h in manifest.items():assert sha256(ROOT/p)==h,p
    dump(out/'final_audit.json',dict(passed=True,manifest_sha256=sha256(out/'manifest.json'),verified_file_count=len(manifest)))
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':finalize()
