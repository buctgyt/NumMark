"""Negative-only threshold calibration, then disjoint held-out key families."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import hmac
import numpy as np
import run_pilot_v1 as r

REG = r.ROOT/"configs/rp2_events/detection_v1.json"
OUT = r.OUT/"calibrated_detection_v1"


def initialize():
    global CFG, PLAN, HOSTS, ROOTKEY, SCALE
    CFG, PLAN = r.b.read(r.REG), r.b.read(REG)
    r.native.setup()
    ROOTKEY, SCALE = r.native.ROOTKEY, r.native.Q
    sl = r.native.YEARS == CFG["embedding_year"]
    host_name = f"{CFG['embedding_year']}.nc"
    HOSTS = [("Original", "Original", r.native.PACK[sl])]
    for case in CFG["cases"]:
        for method in CFG["methods"]:
            p = r.OUT/case["id"]/method
            assert r.b.sha(p/host_name) == r.b.read(p/"summary.json")["host_sha256"]
            HOSTS.append((case["id"], method, r.native.read_packed(p/host_name)))


def family(arg):
    stage, i = arg
    domain = PLAN["key_domain"].replace("{calibration|validation}", stage).format(stage=stage, index=i)
    key = hmac.new(ROOTKEY, domain.encode(), hashlib.sha256).digest()
    maps = r.native.w.ScalarMethod("QIM").prepare(HOSTS[0][2].size, key)._maps
    rows = []
    for case, method, host in HOSTS:
        d = r.decode(host, key, SCALE, CFG["qim_strength_C"], 0., maps)
        rows.append(dict(stage=stage, family=i, case=case, method=method, score=d["score"], crc_pass=d["crc_pass"]))
    return rows


def run():
    initialize()
    OUT.mkdir(exist_ok=True)
    if (OUT/"summary.json").exists():
        raise RuntimeError("Completed detection experiment already exists")
    r.b.dump(OUT/"start.json", dict(plan=r.b.read(REG), config_sha256=r.b.sha(REG),
                                  candidates_sha256=r.b.sha(r.OUT/"results.csv"), script_sha256=r.b.sha(__file__)))
    original = [r.b.read(r.OUT/case["id"]/"Original_detection.json") for case in CFG["cases"]]
    allrows = []
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        cal = []
        for i, rows in enumerate(pool.map(family, [("calibration", i) for i in range(PLAN["calibration_families"])])):
            cal.extend(rows)
            print("calibration", i+1, "/", PLAN["calibration_families"], flush=True)
        if PLAN.get("frozen_threshold_path"):
            threshold_path = r.ROOT/PLAN["frozen_threshold_path"]
            threshold = float(r.b.read(threshold_path)["threshold"])
            threshold_record = dict(threshold=threshold, source="frozen_previous_development_threshold",
                                    source_path=PLAN["frozen_threshold_path"], source_sha256=r.b.sha(threshold_path), positive_scores_used=False)
        else:
            threshold = float(np.nextafter(max(d["score"] for d in original+cal), np.inf))
            threshold_record = dict(threshold=threshold, source="negative_only", positive_scores_used=False)
        r.b.dump(OUT/"threshold.json", threshold_record)
        allrows.extend(cal)
        for i, rows in enumerate(pool.map(family, [("validation", i) for i in range(PLAN["validation_families"])])):
            allrows.extend(rows)
            if (i+1) % 10 == 0:
                print("validation", i+1, "/", PLAN["validation_families"], flush=True)
    for row in allrows:
        row["accept"] = bool(row["crc_pass"] and row["score"] >= threshold)
    r.b.savecsv(OUT/"null_results.csv", allrows)
    positives = []
    for case in CFG["cases"]:
        original_dec = r.b.read(r.OUT/case["id"]/"Original_detection.json")
        for method in CFG["methods"]:
            folder = r.OUT/case["id"]/method
            dec, metrics = r.b.read(folder/"detection.json"), r.b.read(folder/"summary.json")
            accept = bool(dec["crc_pass"] and dec["score"] >= threshold)
            orig_accept = bool(original_dec["crc_pass"] and original_dec["score"] >= threshold)
            positives.append(dict(case=case["id"], method=method, accept=accept, Original_accept=orig_accept,
                payload_recovered=metrics["payload_recovered"], coded_BER=metrics["coded_BER"], score=dec["score"],
                target_states_preserved=metrics["all_target_states_preserved"],
                saved_input_conditions_pass=metrics["input_conditions_pass"],
                joint_positive_pass=bool(accept and not orig_accept and metrics["payload_recovered"] and
                                         metrics["input_conditions_pass"] and metrics["all_target_states_preserved"])))
    count = PLAN["validation_families"]
    null = [d for d in allrows if d["stage"] == "validation"]
    false = sum(any(d["accept"] for d in null if d["family"] == i) for i in range(count))
    r.b.savecsv(OUT/"positive_results.csv", positives)
    r.b.dump(OUT/"summary.json", dict(status="COMPLETE", threshold=threshold,
        calibration_families=PLAN["calibration_families"], validation_families=count, false_families=false,
        conditional_upper95=r.b.cp_upper(false, count), conditional_target_met=r.b.cp_upper(false, count)<=PLAN["conditional_upper95_target"],
        positive_recoveries=sum(d["accept"] and d["payload_recovered"] for d in positives),
        positive_and_states_pass=sum(d["joint_positive_pass"] for d in positives),
        Original_correct_key_accepts=sum(d["Original_accept"] for d in positives),
        simple_control_all_pass=all(d["joint_positive_pass"] for d in positives if d["method"]=="Local-safe-QIM"),
        independent_scientific_confirmation=False, algorithmic_advantage_established=False,
        fixed_candidates_unchanged=r.b.sha(r.OUT/"results.csv")==r.b.read(OUT/"start.json")["candidates_sha256"],
        scope=PLAN["claims"], config_sha256=r.b.sha(REG)))
    print("COMPLETE", "threshold", threshold, "false families", false, flush=True)


if __name__ == "__main__":
    parser = r.argparse.ArgumentParser()
    parser.add_argument("--candidate-config", type=r.Path, default=r.REG)
    parser.add_argument("--candidate-output", type=r.Path, default=r.OUT)
    parser.add_argument("--detection-config", type=r.Path, default=REG)
    args = parser.parse_args()
    r.REG, r.OUT, REG = args.candidate_config.resolve(), args.candidate_output.resolve(), args.detection_config.resolve()
    OUT = r.OUT/"calibrated_detection_v1"
    run()
