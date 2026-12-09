"""Complete registered scientific diagnostics using saved validation artifacts only.

Commands: freeze, run. No watermarking, model training, inference or attacks.
"""
from collections import Counter
from pathlib import Path
import argparse
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp1 import evaluation_revision_v1 as u

OUT = ROOT / 'results/rp1_scientific_coverage_v1'
REPORT = ROOT / 'reports/rp1_scientific_coverage_v1'
CFG = ROOT / 'configs/rp1/scientific_coverage_v1/protocol.json'
INDEX = ROOT / 'reports/rp1_parameter_anomaly_v1/use_impact_main_table.csv'
OLD = ROOT / 'results/rp1_scientific_expansion_v3/ptbxl/signal_diagnostics.json'
EXT = ROOT / 'reports/rp1_evaluation_revision_v1/scientific_use_extension.csv'
ART = ROOT / 'results/rp1_evaluation_revision_v1/scientific_artifacts.json'
RECEIPT = ROOT / 'results/rp1_evaluation_revision_v1/scientific_receipt.json'
DATA = ROOT / 'data/derived/scientific_expansion_v3/D20/prepared.npz'
DOMAINS = {
    'D04': ('OISST', 'MHW事件、DHW累计量及热应激等级', '既有事件目录与阈值/时间协议；不外推到未验证海域和用途'),
    'D07': ('PDEBench', '固定POD重建；速度、散度、旋度、速度平方代理量', '64×64抽样网格、内部差分；不是完整PDE残差或物理守恒验证'),
    'D18': ('ERA5', '固定温度预测；温度时间增量、相邻网格差值、气压变化', '原生场诊断为相对原数据的总变化，含数据表示；不解释为纯水印误差或物理梯度'),
    'D19': ('CAMELS-US', '下一日流量预测；逐流域误差及窗口流量统计', '32日窗口；阈值取自原始训练集；不声称全年径流或连续洪水持续时间验证'),
    'D20': ('PTB-XL', '固定多标签分类；波形、时间差分、导联关系', '100Hz、12导联；仅信号诊断，无临床容差或临床可用性结论'),
}


def eligible(row):
    return row['dataset'] in DOMAINS and row['group'] != 'zero_watermark' and bool(row['normalized_records'])


def candidate_hash(record, path):
    return record['artifacts'].get(u.rel(path), record['artifacts'].get(path.name))


def freeze():
    assert not CFG.exists(), 'Protocol already frozen; do not overwrite'
    table, old = u.rows(INDEX), u.read(OLD)
    u.read(ART); u.read(RECEIPT); u.rows(EXT)
    u.evidence(DATA); u.read(DATA.parent / 'metadata.json'); u.evidence(Path(__file__))
    oldkeys = {(r['method'], r['repeat']) for r in old['rows']}
    items = []
    for row in table:
        if not eligible(row):
            continue
        for p, r, n in u.triples(row):
            entry = dict(dataset=row['dataset'], method=row['method'], repeat=n['repeat'], record=p,
                         record_sha256=u.sha(ROOT/p), control_record=n['control_record'])
            if row['dataset'] == 'D20':
                cp = (ROOT/p).parent / 'candidate.npz'
                actual = u.sha(cp)
                assert candidate_hash(r, cp) == actual, cp
                u.evidence(cp); u.control(ROOT/n['control_record'])
                entry.update(candidate=u.rel(cp), candidate_sha256=actual,
                             action='reuse' if (row['method'], n['repeat']) in oldkeys else 'compute')
                if entry['action'] == 'reuse':
                    assert old['input_sha256'][p] == entry['record_sha256']
                    assert old['input_sha256'][u.rel(cp)] == actual
            items.append(entry)
    counts = Counter(x['action'] for x in items if x['dataset'] == 'D20')
    assert counts == dict(reuse=48, compute=45), counts
    assert len(items) == 453
    u.write(CFG, dict(scope=list(DOMAINS), input_table=u.rel(INDEX), records=items,
        counts=dict(counts), sources=u.SOURCES, implementation_sha256=u.sha(Path(__file__)),
        metric_protocol='Reuse legacy definitions; float64; waveform delta=watermarked-represented; '
        'time derivative=within-record first difference/0.01s; limb residual=I+III-II. '
        'Report support and full eligible validation separately; outside support stays raw. '
        'Reuse existing three credential artifacts, without additional repetitions.',
        application_threshold=None, clinical_threshold=None,
        comparison='Keep support IDs, support size, message, detector access and original condition groups; no pooled ranking.',
        new_embeddings=0, new_models=0, new_inference=0, new_attacks=0))
    print(u.js(dict(frozen=u.rel(CFG), **counts)), flush=True)


def residual(x):
    return x[:, :, 0] + x[:, :, 2] - x[:, :, 1]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def signal_metrics(raw, represented, marked, phase_n, full_raw_residual_ss):
    assert raw.shape == represented.shape == marked.shape
    assert raw.ndim == 3 and raw.shape[1:] == (1000, 12)
    assert np.isfinite(marked).all()
    delta = marked - represented
    dd = np.diff(delta, axis=1) / .01
    e = residual(marked)
    re = residual(raw)
    support_e = rms(e)
    full_ss = full_raw_residual_ss - float(np.sum(re * re)) + float(np.sum(e * e))
    assert full_ss >= 0
    return dict(support_records=len(raw), eligible_phase_records=phase_n,
        changed_records=int(np.any(delta != 0, axis=(1, 2)).sum()),
        support_watermark_rmse_mV=rms(delta), support_total_rmse_mV=rms(marked-raw),
        support_derivative_change_rmse_mV_per_second=rms(dd),
        full_phase_watermark_rmse_mV=float(np.sqrt(np.sum(delta*delta)/(phase_n*1000*12))),
        full_phase_derivative_change_rmse_mV_per_second=float(np.sqrt(np.sum(dd*dd)/(phase_n*999*12))),
        support_einthoven_rmse_mV=support_e,
        support_einthoven_rmse_delta_vs_raw_mV=support_e-rms(re),
        full_phase_einthoven_rmse_mV=float(np.sqrt(full_ss/(phase_n*1000))))


def run():
    cfg = u.read(CFG)
    assert u.sha(Path(__file__)) == cfg['implementation_sha256']
    for path, digest in cfg['sources'].items():
        assert u.sha(ROOT/path) == digest, path
    table, old = u.rows(INDEX), u.read(OLD)
    legacy = {(r['method'], r['repeat']): r for r in old['rows']}
    with np.load(DATA, allow_pickle=False) as a:
        values = a['values']; ids = np.flatnonzero((a['split'] == 3) & a['eligible'])
        assert a['field_names'][:3].tolist() == ['I', 'II', 'III']
    meta = u.read(DATA.parent/'metadata.json')
    assert meta['sample_interval_seconds'] == .01 and set(meta['units']) == {'mV'}
    assert len(ids) == 2158
    e = residual(values[ids].astype(float))
    full_e_ss = float(np.sum(e*e)); del e
    outputs, baselines, parity = [], {}, []
    for row in table:
        if row['dataset'] != 'D20' or not eligible(row):
            continue
        for p, r, n in u.triples(row):
            key = (row['method'], n['repeat'])
            cr, ca = u.control(ROOT/n['control_record'])
            indices = ca['indices']; rep = ca['represented'].astype(float)
            assert len(np.unique(indices)) == len(indices)
            assert np.isin(indices, ids).all()
            raw = values[indices].astype(float)
            control_key = n['control_record']
            baselines.setdefault(control_key, dict(indices=indices.tolist(), support_records=len(indices),
                raw_einthoven_rmse_mV=rms(residual(raw)), represented_einthoven_rmse_mV=rms(residual(rep)),
                representation_rmse_mV=rms(rep-raw), raw_waveform_rms_mV=rms(raw)))
            if key in legacy:
                d = dict(legacy[key]); action = 'reused_existing_diagnostics'
                # One historical artifact is independently recomputed as a definition parity check.
                if not parity:
                    ca2 = u.npload((ROOT/p).parent/'candidate.npz', r)
                    assert np.array_equal(indices, ca2['indices'])
                    check = signal_metrics(raw, rep, ca2['values'].astype(float), len(ids), full_e_ss)
                    for k, v in check.items():
                        assert np.isclose(v, d[k], rtol=1e-11, atol=1e-13), (k, v, d[k])
                    parity.append(p)
            else:
                ca2 = u.npload((ROOT/p).parent/'candidate.npz', r)
                assert np.array_equal(indices, ca2['indices'])
                d = signal_metrics(raw, rep, ca2['values'].astype(float), len(ids), full_e_ss)
                d.update(method=row['method'], repeat=n['repeat'], detection_pass=n['detection_pass'])
                action = 'new_diagnostics_saved_candidate'
            assert d['support_records'] == len(indices) == n['support_samples']
            assert d['detection_pass'] == n['detection_pass']
            d.update(record=p, control_record=control_key, provenance=action,
                candidate_sha256=candidate_hash(r, (ROOT/p).parent/'candidate.npz'),
                current_comparison_group=row['current_comparison_group'],
                information_bits=n['information_bits'], coded_bits=n.get('coded_bits'),
                side_bytes=n['side_bytes'], original_required=n['original_required'],
                field_check=n['declared_field_check'], budget_check=n['declared_embedding_budget_check'],
                full_message=n['full_message_recovered'],
                task_scopes=n['scopes'], scientific_application_verdict='no_application_or_clinical_tolerance_supplied')
            outputs.append(d)
        print('PTB-XL', row['method'], action, flush=True)
    assert len(outputs) == 93
    u.write(OUT/'ptbxl_diagnostics.json', dict(rows=outputs, control_baselines=baselines,
        full_raw_einthoven_rmse_mV=float(np.sqrt(full_e_ss/(len(ids)*1000))),
        legacy_definition_parity_records=parity, protocol_sha256=u.sha(CFG)))
    u.csvwrite(REPORT/'ptbxl_diagnostics.csv', outputs)
    # Reconcile previously computed PDEBench/CAMELS results against current records.
    extension = {(r['dataset'], r['method']): r for r in u.rows(EXT)}
    artifacts = {r['record']: r for r in u.read(ART)}
    receipt = u.read(RECEIPT)
    detail, coverage, ptb_summary = [], [], []
    common = ['dataset','dataset_name','method','group','status','detection_pass','full_message_recovered',
              'information_bits','side_bytes','original_required','support_samples','full_scored_samples',
              'field_check_pass','budget_check_pass','primary_metric','full_watermark_primary_degradation',
              'affected_watermark_primary_degradation','current_comparison_group','current_condition_key',
              'records','normalized_records']
    for row in table:
        did = row['dataset']
        if did not in DOMAINS:
            continue
        entry = {k: row.get(k, '') for k in common}
        entry.update(scientific_metrics=DOMAINS[did][1], scope_limit=DOMAINS[did][2])
        if row['group'] == 'zero_watermark':
            entry['coverage_status'] = 'zero_watermark_no_modified_data_separate_verification'
        elif not eligible(row):
            entry['coverage_status'] = 'incompatible_not_missing_evaluation'
        else:
            entry['coverage_status'] = 'registered_metrics_complete_3_saved_candidates'
            if did == 'D20':
                rr = [x for x in outputs if x['method'] == row['method']]
                signalkeys = [k for k in legacy[next(iter(legacy))] if k not in ('method','repeat','detection_pass')]
                entry['scientific_results'] = {k: [x[k] for x in rr] for k in signalkeys}
                entry['scientific_source'] = u.rel(REPORT/'ptbxl_diagnostics.csv')
                ptb_summary.append(dict(entry))
            elif did in ('D07','D19'):
                ext = extension[(did, row['method'])]
                entry['scientific_results'] = {s: u.parse(ext[s]) for s in ('full_validation','embedding_support')}
                entry['scientific_source'] = u.rel(EXT)
            else:
                entry['scientific_results'] = []
                entry['scientific_source'] = 'saved_records_and_normalized_records'
            for p, r, n in u.triples(row):
                if did in ('D07','D19'):
                    a = artifacts[p]
                    assert a['method'] == row['method'] and a['repeat'] == n['repeat']
                    assert receipt['sources'][p] == u.sha(ROOT/p)
                    assert a['candidate_sha256'] == candidate_hash(r, (ROOT/p).parent/'candidate.npz')
                    assert a['control_record'] == n['control_record']
                constraints = r.get('task_constraints', r.get('task', {}).get('task_constraints', {}))
                if did == 'D04':
                    assert 'event_catalog' in constraints
                if did == 'D18':
                    assert 'temperature_temporal_increment_change_rmse_K' in constraints
                evidence = dict(dataset=did, method=row['method'], repeat=n['repeat'], record=p,
                    record_sha256=n['record_sha256'], control_record=n['control_record'],
                    task_scopes=n['scopes'], native_task_metrics=n['native_task_metrics'],
                    native_task_constraints=constraints, scientific_source=entry['scientific_source'])
                detail.append(evidence)
                if did in ('D04','D18'):
                    entry['scientific_results'].append(dict(repeat=n['repeat'], metrics=n['native_task_metrics'], constraints=constraints))
        coverage.append(entry)
        row.update(science_coverage_status=entry['coverage_status'], science_coverage_report=u.rel(REPORT/'report.md'),
                   science_coverage_metrics=entry['scientific_metrics'], science_coverage_scope=entry['scope_limit'])
    u.csvwrite(REPORT/'ptbxl_method_summary.csv', ptb_summary)
    u.csvwrite(REPORT/'scientific_method_coverage.csv', coverage)
    u.write(OUT/'scientific_evidence.json', detail)
    u.csvwrite(REPORT/'use_impact_main_table.csv', table)
    compact = u.rows(ROOT/'reports/rp1_parameter_anomaly_v1/applicability_main_table.csv')
    cmap = {(r['dataset'], r['method']): r for r in coverage}
    for r in compact:
        if (r['dataset'], r['method']) in cmap:
            e = cmap[r['dataset'], r['method']]
            r.update(science_coverage_status=e['coverage_status'], science_coverage_report=u.rel(REPORT/'report.md'),
                     science_coverage_scope=e['scope_limit'])
    u.csvwrite(REPORT/'applicability_main_table.csv', compact)
    summary = []
    for did, (name, metrics, limit) in DOMAINS.items():
        cr = [r for r in coverage if r['dataset'] == did]
        counts = Counter(r['coverage_status'] for r in cr)
        summary.append(dict(dataset=did, name=name, compatible_evaluated=counts['registered_metrics_complete_3_saved_candidates'],
            incompatible=counts['incompatible_not_missing_evaluation'], zero_separate=counts['zero_watermark_no_modified_data_separate_verification'],
            metrics=metrics, limit=limit))
    u.csvwrite(REPORT/'dataset_coverage.csv', summary)
    u.write(OUT/'execution_receipt.json', dict(protocol_sha256=u.sha(CFG), sources=u.SOURCES,
        old_diagnostics_reused=48, new_diagnostics=45, scientific_combinations=151,
        scientific_records=len(detail), coverage_rows=len(coverage), unified_rows=len(table),
        legacy_definition_parity_records=parity, new_embeddings=0, new_models=0, new_inference=0, new_attacks=0,
        other_scientific_reuse='Source record hashes and recorded candidate fingerprints checked; no redundant rereading of large unchanged arrays'))
    print(u.js(dict(summary=summary, diagnostics=len(outputs), coverage=len(coverage), evidence=len(detail))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('command', choices=['freeze','run'])
    globals()[p.parse_args().command]()
