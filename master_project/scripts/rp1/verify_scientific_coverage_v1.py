"""Independent numerical and coverage checks for the scientific coverage batch."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp1 import scientific_coverage_v1 as b
u = b.u


def run():
    cfg = u.read(b.CFG)
    for p, h in cfg['sources'].items():
        assert u.sha(ROOT/p) == h, p
    original, updated = u.rows(b.INDEX), u.rows(b.REPORT/'use_impact_main_table.csv')
    assert len(original) == len(updated) == 819
    for a, z in zip(original, updated):
        for k, v in a.items():
            assert z[k] == v, (a['dataset'], a['method'], k)
    compact_old = u.rows(ROOT/'reports/rp1_parameter_anomaly_v1/applicability_main_table.csv')
    compact_new = u.rows(b.REPORT/'applicability_main_table.csv')
    assert len(compact_old) == len(compact_new) == 819
    for a, z in zip(compact_old, compact_new):
        for k, v in a.items():
            assert z[k] == v
    result = u.read(b.OUT/'ptbxl_diagnostics.json')
    rr = result['rows']
    assert len(rr) == 93
    assert set(Counter(x['method'] for x in rr).values()) == {3}
    assert all(set(x['repeat'] for x in rr if x['method']==m) == {0,1,2} for m in {x['method'] for x in rr})
    assert not {'WGTD','TAB-DRW'} & {x['method'] for x in rr}
    legacy = {(x['method'],x['repeat']):x for x in u.read(b.OLD)['rows']}
    counts = Counter()
    for d in rr:
        counts[d['provenance']] += 1
        # The full phase must use the full denominator, without concealing support size.
        factor = np.sqrt(d['support_records']/d['eligible_phase_records'])
        np.testing.assert_allclose(d['full_phase_watermark_rmse_mV'], d['support_watermark_rmse_mV']*factor, atol=1e-15)
        np.testing.assert_allclose(d['full_phase_derivative_change_rmse_mV_per_second'],
                                   d['support_derivative_change_rmse_mV_per_second']*factor, atol=1e-13)
        if d['provenance'] == 'reused_existing_diagnostics':
            for k,v in legacy[(d['method'],d['repeat'])].items():
                assert d[k] == v
            continue
        path = ROOT/d['record']; record = u.read(path)
        a = u.npload(path.parent/'candidate.npz', record)
        _, c = u.control(ROOT/d['control_record'])
        delta = a['values'].astype(float)-c['represented'].astype(float)
        # Independent per-lead aggregation and differences of marked/reference slopes.
        per_lead_mse = np.mean(delta**2, axis=(0,1))
        np.testing.assert_allclose(np.sqrt(per_lead_mse.mean()), d['support_watermark_rmse_mV'], rtol=1e-11, atol=1e-15)
        marked = a['values'].astype(float); rep = c['represented'].astype(float)
        slopes = ((marked[:,1:]-marked[:,:-1])-(rep[:,1:]-rep[:,:-1]))*100
        np.testing.assert_allclose(np.sqrt(np.mean(slopes**2)), d['support_derivative_change_rmse_mV_per_second'], rtol=1e-11, atol=1e-13)
        lead_error = marked @ np.array([1.,-1.,1.]+[0.]*9)
        np.testing.assert_allclose(np.linalg.norm(lead_error.ravel())/np.sqrt(lead_error.size), d['support_einthoven_rmse_mV'], rtol=1e-11, atol=1e-14)
        assert int(np.count_nonzero(np.max(abs(delta),axis=(1,2)))) == d['changed_records']
    assert counts == dict(reused_existing_diagnostics=48,new_diagnostics_saved_candidate=45)
    # Analytic signals distinguish amplitude, temporal changes and lead relations.
    z = np.zeros((1,1000,12)); constant = np.full_like(z,.001)
    a = b.signal_metrics(z,z,constant,1,0)
    np.testing.assert_allclose(a['support_watermark_rmse_mV'], .001)
    assert a['support_derivative_change_rmse_mV_per_second'] == 0
    np.testing.assert_allclose(a['support_einthoven_rmse_mV'], .001)
    preserved = z.copy(); preserved[:,:,0]=.001; preserved[:,:,2]=.002; preserved[:,:,1]=.003
    a = b.signal_metrics(z,z,preserved,1,0)
    assert a['support_einthoven_rmse_mV'] < 1e-15 and a['support_watermark_rmse_mV'] > 0
    alternating = z.copy(); alternating[:,::2,3]=.001; alternating[:,1::2,3]=-.001
    a = b.signal_metrics(z,z,alternating,1,0)
    np.testing.assert_allclose(a['support_derivative_change_rmse_mV_per_second'], .2/np.sqrt(12))
    assert a['support_einthoven_rmse_mV'] == 0
    coverage = u.rows(b.REPORT/'scientific_method_coverage.csv')
    assert len(coverage) == 195
    states = Counter(x['coverage_status'] for x in coverage)
    assert states == {'registered_metrics_complete_3_saved_candidates':151,
                      'incompatible_not_missing_evaluation':19,
                      'zero_watermark_no_modified_data_separate_verification':25}
    details = u.read(b.OUT/'scientific_evidence.json')
    assert len(details) == 453
    assert Counter(x['dataset'] for x in details) == {'D04':93,'D07':90,'D18':87,'D19':90,'D20':93}
    for x in details:
        assert u.sha(ROOT/x['record']) == x['record_sha256']
    for p, h in cfg['sources'].items():
        assert u.sha(ROOT/p) == h, p
    report = dict(status='pass', preserved_master_rows=819, preserved_compact_rows=819,
        reused_diagnostics_exactly_preserved=48, independently_checked_new_diagnostics=45,
        analytic_signal_cases=3, historical_definition_parity=len(result['legacy_definition_parity_records']),
        coverage_states=dict(states), scientific_evidence_records=453, frozen_sources_unchanged=len(cfg['sources']),
        verifier_sha256=u.sha(Path(__file__)), sources=u.SOURCES)
    u.write(b.OUT/'verification.json',report)
    print(u.js({k:v for k,v in report.items() if k!='sources'}))


if __name__ == '__main__':
    run()
