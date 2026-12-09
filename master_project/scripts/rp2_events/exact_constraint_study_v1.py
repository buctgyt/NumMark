"""Bounded exact study; preserve all previous outputs and requirements."""
import hashlib
import hmac
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import feasibility_diagnosis_v1 as f
import exact_constraint_core as core

a, r, n, b = f.a, f.r, f.n, f.b
OUT = r.ROOT / 'results/rp2_events_exact_constraint_study_v1'
REG = r.ROOT / 'configs/rp2_events/exact_constraint_study_v1.json'


def annual(year, mm):
    rows = []
    sel = n.YEARS == year
    x = n.PACK[sel]
    allowed = np.array([v.T.ravel() for v in mm['local']])
    old = {v['case']: v for v in b.rows(f.OUT / 'parity_results.csv') if int(v['year']) == year}
    for case in a.CASES:
        key = f.key_for(case, year)
        groups, order = f.maps(x.size, key)
        original = f.p.parities(x.T.ravel(), groups, 240)
        payload = bytes.fromhex(case['payload_hex'])
        uncoded, coded = n.w.frame(payload)
        target, lower_bound = core.majority_target(original, uncoded)
        packed, log = f.p.embed(x.T.ravel(), groups, order, allowed, target)
        assert not log['infeasible_groups'] and log['changed'] == lower_bound
        folder = OUT / 'annual' / str(year) / case['id']
        back = r.save_host(folder / 'host.nc', packed.reshape(x.T.shape).T, n.DATES[sel], n.C, n.Q)
        z = n.PACK.copy(); z[sel] = back
        dec = f.decode(back, key, groups)
        original_dec = f.decode(x, key, groups)
        metrics, events = r.scientific(z, a.REFERENCE, a.CL, a.DC, n.DATES, a.TROP, n.Q)
        recovered = np.asarray(dec['coded_bits'])
        agreement = (recovered.reshape(80, 3) == uncoded[:, None]).sum(axis=1)
        delta = back.astype(np.int64) - x.astype(np.int64)
        changed = delta != 0
        row = dict(year=year, case=case['id'], changed=int(changed.sum()),
                   decoder_specific_lower_bound=lower_bound,
                   full_codeword_changes=int(old[case['id']]['changed']),
                   uncorrected_coded_positions=int(np.count_nonzero(recovered != coded)),
                   frame_bits_with_only_two_correct_votes=int(np.count_nonzero(agreement == 2)),
                   worst_case_additional_coded_flip_tolerance=0 if np.any(agreement == 2) else 1,
                   RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*n.Q),
                   input_conditions_pass=bool(np.all(abs(delta[changed]) == 1) and np.all(abs(delta[changed]) < n.ERR[sel][changed])),
                   detector_accept=dec['accept'], Original_accept=original_dec['accept'],
                   safe_group_coverage=log['independent_dry_matrix_rank'],
                   decoder_aux_bytes=0, **r.evaluate(dec, payload), **metrics,
                   host_path=str((folder / 'host.nc').relative_to(r.ROOT)), host_sha256=b.sha(folder / 'host.nc'))
        assert dec['accept'] and row['payload_recovered'] and metrics['all_target_states_preserved']
        for name, value in [('summary', row), ('embedding', log), ('detection', dec), ('events', events)]:
            b.dump(folder / (name + '.json'), value)
        rows.append(row)
        print('annual', year, case['id'], 'changes', row['changed'], 'full codeword', row['full_codeword_changes'], flush=True)
    return rows


def select_blocks(year, mm, cfg):
    days = np.flatnonzero(n.YEARS == year)
    size = cfg['block_days']
    point_gap = np.any(mm['point'] & ~mm['single'], axis=0)
    conservative_gap = np.any(mm['single'] & ~mm['local'], axis=0)
    both_local = np.all(mm['local'], axis=0)
    selected = []
    for stratum, eligible in [('coupled', point_gap), ('conservative', conservative_gap), ('ordinary', both_local)]:
        found = []
        for j in np.flatnonzero(a.TROP):
            for t in np.flatnonzero(eligible[:len(days)-size+1, j]):
                if stratum == 'ordinary' and not both_local[t:t+size, j].all():
                    continue
                found.append((int(t), int(j)))
                break
        for index, (t, j) in enumerate(sorted(found)[:cfg['cells_per_stratum_year']]):
            selected.append(dict(id=f'{year}_{stratum}_{index:02d}', year=year, stratum=stratum,
                                 start_index=int(days[t]), cell=j, days=size,
                                 start_date=str(n.DATES[days[t]]), end_date=str(n.DATES[days[t+size-1]]),
                                 latitude=float(n.C['lat'][j]), longitude=float(n.C['lon'][j]),
                                 eligible_cells_in_stratum=len(found)))
    return selected


def block_model(spec, mm):
    t, j, size = spec['start_index'], spec['cell'], spec['days']
    days = np.arange(t, t+size)
    c = a.CONSTRAINTS
    ends = np.arange(max(83, t), min(len(n.DATES), t+size+83))
    active = c.hotspot[days, j] >= 1
    matrix = ((ends[:, None] >= days) & (ends[:, None] < days+84) & active).astype(np.int64)
    # Convert float-reference bins to exact integer count bounds by testing
    # the finite attainable range. No fitted tolerance or changed bin boundary.
    candidates = np.arange(-size, size+1)
    shifted = c.sums[ends, j, None] + n.Q * candidates
    good = (shifted >= c.lower[ends, j, None]) & (shifted < c.upper[ends, j, None])
    lower = np.array([candidates[v].min() for v in good])
    upper = np.array([candidates[v].max() for v in good])
    rel = days - np.flatnonzero(n.YEARS == spec['year'])[0]
    return dict(point=mm['point'][:, rel, j], local=mm['local'][:, rel, j],
                physical=mm['physical'][:, rel, j], matrix=matrix, lower=lower, upper=upper,
                ends=ends, sums=c.sums[ends, j], lower_C=c.lower[ends, j], upper_C=c.upper[ends, j],
                active=active, scale=n.Q)


def analyze_block(spec, mm):
    model = block_model(spec, mm)
    edits = core.assignments(spec['days'])
    point, joint = core.masks(edits, model['point'], model['matrix'], model['lower'], model['upper'])
    local, _ = core.masks(edits, model['local'], model['matrix'], model['lower'], model['upper'])
    physical, _ = core.masks(edits, model['physical'], model['matrix'], model['lower'], model['upper'])
    assert np.all(~local | joint) and np.all(~joint | point)
    folder = OUT / 'blocks' / spec['id']; folder.mkdir(parents=True)
    np.savez_compressed(folder / 'model.npz', **model)
    b.dump(folder / 'spec.json', spec)
    summaries, examples, rows = [], [], []
    for mapping, groups in [('identity8', np.arange(spec['days'])), ('partition4', np.arange(spec['days'])//2)]:
        joint_cost, joint_choice = core.profiles(edits, groups, joint)
        local_cost, _ = core.profiles(edits, groups, local)
        physical_cost, _ = core.profiles(edits, groups, physical)
        bound = spec['days'] + 1
        counters = dict(exact_feasible=0, local_feasible=0, single_pass_feasible=0,
                        retry_feasible=0, portfolio_feasible=0, local_missed=0,
                        retry_missed=0, portfolio_missed=0, exact_more_cost_than_physical=0,
                        local_cost_gap=0, portfolio_cost_gap=0)
        first = set()
        for target in range(len(joint_cost)):
            single, _ = core.greedy(target, groups, model['point'], model['matrix'], model['lower'], model['upper'], retry=False)
            retry, passes = core.greedy(target, groups, model['point'], model['matrix'], model['lower'], model['upper'])
            variants = [core.greedy(target, groups, model['point'], model['matrix'], model['lower'], model['upper'], rev, plus)[0]
                        for rev in (False, True) for plus in (False, True)]
            feasible_variants = [v for v in variants if v is not None]
            portfolio = min(feasible_variants, key=np.count_nonzero) if feasible_variants else None
            ec, lc, pc = map(int, (joint_cost[target], local_cost[target], physical_cost[target]))
            assert all(v is None or ec <= np.count_nonzero(v) for v in [single, retry, portfolio])
            counts = dict(exact_feasible=ec<bound, local_feasible=lc<bound, single_pass_feasible=single is not None,
                          retry_feasible=retry is not None, portfolio_feasible=portfolio is not None,
                          local_missed=ec<bound and lc==bound, retry_missed=ec<bound and retry is None,
                          portfolio_missed=ec<bound and portfolio is None,
                          exact_more_cost_than_physical=ec<bound and ec>pc,
                          local_cost_gap=lc<bound and lc>ec,
                          portfolio_cost_gap=portfolio is not None and np.count_nonzero(portfolio)>ec)
            for key, value in counts.items(): counters[key] += int(value)
            row = dict(block=spec['id'], mapping=mapping, syndrome=target,
                       exact_cost=ec if ec<bound else -1, local_cost=lc if lc<bound else -1,
                       physical_cost=pc if pc<bound else -1,
                       single_pass_cost=-1 if single is None else int(np.count_nonzero(single)),
                       retry_cost=-1 if retry is None else int(np.count_nonzero(retry)),
                       portfolio_cost=-1 if portfolio is None else int(np.count_nonzero(portfolio)), retry_passes=passes)
            rows.append(row)
            for kind in ['local_missed', 'retry_missed', 'portfolio_missed', 'exact_more_cost_than_physical']:
                if counts[kind] and kind not in first:
                    first.add(kind)
                    examples.append(dict(**row, kind=kind, edits=edits[joint_choice[target]].tolist()))
        summaries.append(dict(**spec, mapping=mapping, targets=len(joint_cost), **counters,
                              enumerated_assignments=len(edits), exact_feasible_assignments=int(joint.sum())))
    b.dump(folder / 'examples.json', examples)
    return summaries, rows, examples


def generate():
    if (OUT / 'start.json').exists(): raise RuntimeError('Started experiment is immutable; use new version')
    OUT.mkdir(exist_ok=True)
    a.initialize(); cfg = b.read(REG)
    paths = [REG, r.Path(__file__), r.Path(core.__file__), r.Path(f.__file__), r.Path(f.p.__file__),
             r.Path(r.__file__), r.Path(a.__file__), r.ROOT/'scripts/rp2_events/constraints.py',
             r.ROOT/'src/watermark/payload.py', f.OUT/'completion.json', f.OUT/'parity_results.csv',
             b.REF/'original_packed.npy', b.REF/'dates.npy', b.REF/'coordinates.npz',
             b.REF/'mhw_climatology.npz', b.REF/'dhw_climatology.npz', n.OUT/'err_packed.npy']
    b.dump(OUT/'start.json', dict(config=cfg, hashes={str(v.relative_to(r.ROOT)):b.sha(v) for v in paths},
                                started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
    annual_rows, summary, allrows, specs, examples = [], [], [], [], []
    for year in cfg['years']:
        mm = f.masks(year)
        annual_rows.extend(annual(year, mm))
        b.savecsv(OUT/'annual_results.csv', annual_rows)
        selected = select_blocks(year, mm, cfg); specs.extend(selected)
        b.dump(OUT/'selected_blocks.json', specs)
        for spec in selected:
            sums, rows, ex = analyze_block(spec, mm)
            summary.extend(sums); allrows.extend(rows); examples.extend(ex)
            print('block', spec['id'], 'exact/local/retry/portfolio',
                  [(v['exact_feasible'],v['local_feasible'],v['retry_feasible'],v['portfolio_feasible']) for v in sums], flush=True)
    b.savecsv(OUT/'block_summary.csv', summary); b.savecsv(OUT/'syndrome_results.csv', allrows)
    b.dump(OUT/'examples.json', examples)
    b.dump(OUT/'generation.json', dict(status='COMPLETE', annual_hosts=len(annual_rows), blocks=len(specs),
                                     syndrome_cases=len(allrows), annual_results_sha256=b.sha(OUT/'annual_results.csv')))


def init_nulls():
    global HOSTS, CFG
    CFG = b.read(REG); n.setup(); HOSTS = {}
    for year in CFG['years']:
        hosts = [('Original', n.PACK[n.YEARS == year])]
        for row in b.rows(OUT/'annual_results.csv'):
            if int(row['year']) == year:
                path = r.ROOT/row['host_path']; assert b.sha(path) == row['host_sha256']
                hosts.append((row['case'], n.read_packed(path)))
        HOSTS[year] = hosts


def null_family(index):
    root = hmac.new(n.ROOTKEY, CFG['null_domain'].format(index=index).encode(), hashlib.sha256).digest()
    rows = []
    for year, hosts in HOSTS.items():
        key = n.hostkey(root, {'method':'QIM'}, year)
        groups, _ = f.maps(hosts[0][1].size, key)
        for name, packed in hosts:
            dec = f.decode(packed, key, groups)
            rows.append(dict(family=index, year=year, host=name, accept=dec['accept'], payload_hex=dec['payload_hex']))
    return rows


def detect():
    if (OUT/'detection.json').exists(): raise RuntimeError('Completed detection exists')
    cfg = b.read(REG); count = cfg['wrong_key_families']; rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=init_nulls) as pool:
        for i, rr in enumerate(pool.map(null_family, range(count))):
            rows.extend(rr)
            if (i+1)%25 == 0: print('wrong-key families', i+1, '/', count, flush=True)
    false = sum(any(v['accept'] for v in rows if v['family']==i) for i in range(count))
    b.savecsv(OUT/'wrong_keys.csv', rows)
    b.dump(OUT/'detection.json', dict(status='COMPLETE', families=count, false_families=false,
        conditional_upper95=b.cp_upper(false, count), host_rows=len(rows),
        Original_correct_key_false_accepts=sum(v['Original_accept']=='True' for v in b.rows(OUT/'annual_results.csv')),
        annual_results_sha256=b.sha(OUT/'annual_results.csv'), comparison='clean saved files only, not robustness equivalence'))


if __name__ == '__main__':
    parser = r.argparse.ArgumentParser(); parser.add_argument('stage', choices=['generate', 'detect'])
    stage = parser.parse_args().stage
    generate() if stage == 'generate' else detect()
