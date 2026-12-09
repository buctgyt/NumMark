"""Task ablation, matched-bit-margin edit reduction, and held-out null checks."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import time
import numpy as np
import run_pilot_v1 as r
from reduce_changes import reduce

REG = r.ROOT/"configs/rp2_events/ablation_reduction_v1.json"
OUT = r.ROOT/"results/rp2_events_ablation_reduction_v1"
b, n = r.b, r.native


def initialize():
    global CFG, CASES, FLOOR, CL, DC, TROP, REFERENCE, CONSTRAINTS
    CFG = b.read(REG)
    CASES = b.read(r.ROOT/CFG["case_source"])["cases"]
    FLOOR = b.read(r.ROOT/CFG["threshold_source"])["threshold"]
    n.setup()
    CL = dict(np.load(b.REF/"mhw_climatology.npz"))
    DC = dict(np.load(b.REF/"dhw_climatology.npz"))
    TROP = np.isin(n.C["region_id"], [2, 3])
    om, oc, oe = r.science.mhw_events(n.DATES, n.X, CL["seasonal"], CL["threshold"])
    _, od, ol, ol7 = r.science.dhw_metrics(n.X, DC["mmm"])
    REFERENCE = om, oc, oe, od, ol, ol7
    _, _, doy = r.science.calendar(n.DATES)
    CONSTRAINTS = r.EventConstraints(n.PACK, n.Q, n.ERR, CL["seasonal"][doy], CL["threshold"][doy], DC["mmm"], TROP)


def case_key(case, year):
    if case["id"] == "rp1_reference":
        key = n.w.manifest_key(n.ROOTKEY, case["key_id"])
    else:
        key = hmac.new(n.ROOTKEY, f"RP2-events-pilot-v1/embed/{case['key_id']}".encode(), hashlib.sha256).digest()
    return n.hostkey(key, {"method": "QIM"}, year)


def evaluate_save(year, case, group, method, tasks, codes, key, maps, target, log, seconds):
    folder = OUT/group/str(year)/case["id"]/method
    selected = n.YEARS == year
    back = r.save_host(folder/"host.nc", codes, n.DATES[selected], n.C, n.Q)
    output = n.PACK.copy()
    output[selected] = back
    delta = back.astype(np.int64)-n.PACK[selected].astype(np.int64)
    changed = delta != 0
    err = n.ERR[selected]
    input_ok = bool(np.all((err[changed] > 0) & (abs(delta[changed]) < err[changed])))
    dec = r.decode(back, key, n.Q, CFG["strength_C"], FLOOR, maps)
    payload = bytes.fromhex(case["payload_hex"])
    truth = n.w.frame(payload)[1]
    signed = np.asarray(dec["coded_scores"])*(2*truth.astype(float)-1)
    ev = r.evaluate(dec, payload)
    metrics, events = r.scientific(output, REFERENCE, CL, DC, n.DATES, TROP, n.Q)
    row = dict(year=year, case=case["id"], group=group, method=method, tasks=','.join(tasks),
        changed=int(changed.sum()), annual_values=int(delta.size), RMS_C=float(np.sqrt(np.mean(delta.astype(float)**2))*n.Q),
        max_change_C=float(abs(delta).max()*n.Q), input_conditions_pass=input_ok, roundtrip_exact=True,
        detector_accept=dec["accept"], score=dec["score"], min_signed_bit_score=float(signed.min()),
        min_score_difference_from_full_QIM=float((signed-target).min()),
        matched_bit_margin=bool(np.all(signed >= target-1e-10)), embedding_seconds=seconds,
        **ev, **metrics, host_path=str((folder/"host.nc").relative_to(r.ROOT)), host_sha256=b.sha(folder/"host.nc"))
    row["all_joint_requirements"] = bool(input_ok and dec["accept"] and ev["payload_recovered"] and
        row["matched_bit_margin"] and metrics["all_target_states_preserved"])
    b.dump(folder/"summary.json", row)
    b.dump(folder/"embedding.json", log)
    b.dump(folder/"detection.json", dec)
    b.dump(folder/"events.json", events)
    return row


def generate():
    initialize()
    OUT.mkdir(exist_ok=True)
    if (OUT/"generation.json").exists():
        raise RuntimeError("Completed generation is immutable")
    paths = [REG, r.ROOT/CFG["threshold_source"], r.Path(__file__), r.Path(__file__).with_name("reduce_changes.py"),
             r.Path(__file__).with_name("constraints.py"), r.Path(r.__file__), b.REF/"original_packed.npy",
             b.REF/"coordinates.npz", b.REF/"dates.npy", b.REF/"mhw_climatology.npz", b.REF/"dhw_climatology.npz", n.OUT/"err_packed.npy"]
    b.dump(OUT/"start.json", dict(config=CFG, config_sha256=b.sha(REG), threshold=FLOOR,
        input_and_source_hashes={str(p.relative_to(r.ROOT)): b.sha(p) for p in paths},
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), independent_confirmation=False))
    rows, sources = [], []
    for year in CFG["years"]:
        selected = n.YEARS == year
        old = r.ROOT/CFG["source_directories"][str(year)]
        for case in CASES:
            key = case_key(case, year)
            maps = n.w.ScalarMethod("QIM").prepare(n.PACK[selected].size, key)._maps
            path = old/case["id"]/"QIM"/f"{year}.nc"
            expected = b.read(path.parent/"summary.json")["host_sha256"]
            assert b.sha(path) == expected
            sources.append(dict(path=str(path.relative_to(r.ROOT)), sha256=expected))
            proposal = n.PACK.copy(); proposal[selected] = n.read_packed(path)
            baseline_dec = r.decode(proposal[selected], key, n.Q, CFG["strength_C"], FLOOR, maps)
            bits = n.w.frame(bytes.fromhex(case["payload_hex"]))[1]
            signs = 2*bits.astype(float)-1
            target = signs*np.asarray(baseline_dec["coded_scores"])
            assert np.all(target > 0)
            original_dec = r.decode(n.PACK[selected], key, n.Q, CFG["strength_C"], FLOOR, maps)
            assert not original_dec["accept"]
            b.dump(OUT/"targets"/str(year)/f"{case['id']}.json", dict(full_QIM_signed_scores=target.tolist(), Original=original_dec))
            for method, tasks in CFG["ablation_tasks"].items():
                CONSTRAINTS.tasks = tuple(tasks)
                start = time.monotonic()
                output, log = CONSTRAINTS.apply(proposal, "window")
                seconds = time.monotonic()-start
                if method == "none":
                    np.testing.assert_array_equal(output, proposal)
                if method == "both":
                    peer = old/case["id"]/"Window-safe-QIM"/f"{year}.nc"
                    np.testing.assert_array_equal(output[selected], n.read_packed(peer))
                row = evaluate_save(year, case, "ablation", method, tasks, output[selected], key, maps, target, log, seconds)
                rows.append(row)
                b.savecsv(OUT/"results.csv", rows)
                print(year, case['id'], "ablation", method, "MHW/DHW", row['MHW_membership_changes'], row['DHW_daily_level_changes'], flush=True)
            for method, config in CFG["reduction_methods"].items():
                CONSTRAINTS.tasks = tuple(config["tasks"])
                start = time.monotonic()
                output, log = reduce(CONSTRAINTS, selected, maps, signs, target, CFG["strength_C"], config["strategy"], n.w.lattice_scores)
                seconds = time.monotonic()-start
                row = evaluate_save(year, case, "reduction", method, config["tasks"], output, key, maps, target, log, seconds)
                row["unmet_bits"] = len(log["unmet_bits"])
                rows.append(row)
                b.savecsv(OUT/"results.csv", rows)
                print(year, case['id'], "reduction", method, "changes", row['changed'], "matched margin", row['matched_bit_margin'],
                      "MHW/DHW", row['MHW_membership_changes'], row['DHW_daily_level_changes'], flush=True)
    b.dump(OUT/"generation.json", dict(status="COMPLETE", rows=len(rows), sources=sources, results_sha256=b.sha(OUT/"results.csv"),
        payload_recoveries=sum(row['payload_recovered'] for row in rows), independent_confirmation=False))


def init_nulls():
    global CFG, FLOOR, HOSTS
    CFG = b.read(REG)
    FLOOR = b.read(r.ROOT/CFG["threshold_source"])["threshold"]
    n.setup()
    records = b.rows(OUT/"results.csv")
    HOSTS = {}
    for year in CFG["years"]:
        original = np.ascontiguousarray(n.PACK[n.YEARS==year].T).ravel()
        hosts = []
        for row in records:
            if int(row["year"]) != year:
                continue
            path = r.ROOT/row['host_path']
            assert b.sha(path) == row['host_sha256']
            z = np.ascontiguousarray(n.read_packed(path).T).ravel()
            ids = np.flatnonzero(z != original)
            hosts.append((row["group"], row["case"], row["method"], ids, z[ids].astype(float)*n.Q))
        HOSTS[year] = original.astype(float)*n.Q, hosts


def null_family(i):
    root_key = hmac.new(n.ROOTKEY, CFG['wrong_key_domain'].format(index=i).encode(), hashlib.sha256).digest()
    rows = []
    for year, (original, hosts) in HOSTS.items():
        key = n.hostkey(root_key, {"method": "QIM"}, year)
        bits, aux = n.w.ScalarMethod("QIM").prepare(original.size, key)._maps
        q = CFG['strength_C']; d = 2*q*aux
        raw = n.w.lattice_scores(original, q, d)
        sums = np.bincount(bits, weights=raw, minlength=240)
        counts = np.bincount(bits, minlength=240)
        for group, case, method, ids, values in [("Original", "Original", "Original", np.array([], int), np.array([]))]+hosts:
            delta = n.w.lattice_scores(values, q, d[ids])-raw[ids]
            scores = (sums+np.bincount(bits[ids], weights=delta, minlength=240))/counts
            dec = r.result(scores)
            rows.append(dict(family=i, year=year, group=group, case=case, method=method, crc_pass=dec['crc_pass'], score=dec['score'],
                             accept=bool(dec['crc_pass'] and dec['score']>=FLOOR)))
    return rows


def validate_detection():
    OUT.mkdir(exist_ok=True)
    if (OUT/"detection.json").exists():
        raise RuntimeError("Completed detection results exist")
    cfg = b.read(REG)
    assert b.sha(OUT/"results.csv") == b.read(OUT/"generation.json")['results_sha256']
    rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=init_nulls) as pool:
        for i, rr in enumerate(pool.map(null_family, range(cfg["wrong_key_families"]))):
            rows.extend(rr)
            if (i+1)%10 == 0:
                print("joint wrong-key families", i+1, '/', cfg['wrong_key_families'], flush=True)
    b.savecsv(OUT/"wrong_keys.csv", rows)
    count = cfg["wrong_key_families"]
    false = sum(any(row['accept'] for row in rows if row['family']==i) for i in range(count))
    b.dump(OUT/"detection.json", dict(status="COMPLETE", families=count, false_families=false, conditional_upper95=b.cp_upper(false,count),
        threshold=b.read(r.ROOT/cfg['threshold_source'])['threshold'], negative_host_rows=len(rows),
        scope=cfg['family_scope'], unknown_message_detection=True, candidates_sha256=b.sha(OUT/"results.csv")))


if __name__ == "__main__":
    parser = r.argparse.ArgumentParser()
    parser.add_argument("stage", choices=["generate", "detect"])
    args = parser.parse_args()
    generate() if args.stage == "generate" else validate_detection()
