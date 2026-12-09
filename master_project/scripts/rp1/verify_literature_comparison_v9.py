"""Replay saved artifacts and decisions, separate from experiment generation.

Uses shared adapters for reproducibility; independent core formula checks live in
tests/test_literature_adapters_v8.py. This is not an external independent review.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rp1 import literature_comparison_v9 as run
from watermark.benchmark import zero_numeric_v8 as zero
from watermark.benchmark.detection_protocol import upper_binomial


def main():
    run.check_frozen()
    checked = replays = task_replays = 0
    pending = []
    for name, datasets in run.PANEL.items():
        for did in datasets:
            paths = [run.OUT/"execution"/did/name/phase/f"r{k}"/"record.json"
                     for phase, count in run.REPEATS.items() for k in range(count)]
            if not all(p.exists() for p in paths):
                pending.append([name, did]); continue
            fingerprint = {str(p.relative_to(ROOT)): run.sha(p) for p in paths}
            fingerprint["verifier"] = run.sha(Path(__file__))
            fingerprint["control"] = run.sha(run.OUT/"controls"/did/"validation"/"arrays.npz")
            receipt = run.OUT/"verification_receipts"/did/(name+".json")
            if receipt.exists() and run.read(receipt)["fingerprint"] == fingerprint:
                # Recheck artifact hashes even when expensive replay receipt is reusable.
                for p in paths:
                    for rel, h in run.read(p)["artifacts"].items():
                        assert run.sha(p.parent/rel) == h
                checked += 7; replays += 1; task_replays += 1
                print("REUSE_REPLAY", did, name, flush=True); continue
            cal = [run.read(run.OUT/"execution"/did/name/"calibration"/f"r{k}"/"record.json") for k in range(3)]
            null_max = max(s for c in cal for s in [c["unmarked"]["score"], c["other_data"]["score"]]
                           + [n["score"] for n in c["null_trials"]])
            threshold = float(np.nextafter(null_max, np.inf))
            for phase, count in run.REPEATS.items():
                for repeat in range(count):
                    folder = run.OUT/"execution"/did/name/phase/f"r{repeat}"
                    r = run.read(folder/"record.json")
                    expected_protocol = run.ROOT/"configs/rp1/literature_adaptation_v8/protocol.json" if folder.parent.parent.is_symlink() else run.CFG/"protocol.json"
                    assert r["protocol_sha256"] == run.sha(expected_protocol)
                    for p, h in r["artifacts"].items():
                        assert run.sha(folder/p) == h
                    checked += 1
            for repeat in range(3):
                folder = run.OUT/"execution"/did/name/"validation"/f"r{repeat}"
                r = run.read(folder/"record.json")
                a, m, rep, idx, neg, raw, ticks, represented, x, *_ = run.context(did, "validation")
                with np.load(folder/"candidate.npz", allow_pickle=False) as f:
                    saved = f["values"]
                    np.testing.assert_array_equal(f["indices"], idx)
                d = rep.encode(saved).reshape(x.shape)
                key, payload = bytes.fromhex(r["key_hex"]), bytes.fromhex(r["payload_hex"])
                side = run.read(folder/"side.json")
                method = run.instance(name, did, "validation")
                for source, xx in [("positive", d), ("unmarked", x), ("other_data", rep.encode(a["values"][neg]).reshape(x.shape))]:
                    fresh = run.clean(method.detect(xx, key, payload, side))
                    assert fresh == r[source], (did, name, repeat, source)
                assert r["validation"]["threshold"] == threshold
                false = sum(any(t["score"] >= threshold for t in r["null_trials"] if t["family"] == k) for k in range(59))
                expected = (r["positive"]["score"] >= threshold and r["unmarked"]["score"] < threshold and
                            r["other_data"]["score"] < threshold and upper_binomial(false, 59) <= .05)
                assert r["validation"]["detection_checks_pass"] == expected
                assert np.count_nonzero(saved != represented) == r["changed_cells"]
                assert np.max(abs(d-x)) == r["max_tick_change"]
                if repeat == 0:
                    proposal, newside, _ = method.embed(x, key, payload)
                    replay = rep.decode(rep.project(proposal.reshape(ticks.shape), ticks, 10)).astype(raw.dtype)
                    np.testing.assert_array_equal(replay, saved)
                    assert run.clean(newside) == side
                    replays += 1
                    values = a["values"].copy()
                    values[idx] = saved
                    task = run.old.evaluate(did, values, "validation")
                    np.testing.assert_array_equal(task["prediction"], np.load(folder/"prediction.npz")["prediction"])
                    assert run.clean(task["metrics"]) == r["task_metrics"]
                    task_replays += 1
            run.write(receipt, dict(fingerprint=fingerprint, artifact_records=7, validation_three_input_replays=3, embedding_replays=1, task_replays=1))
            print("REPLAY_OK", did, name, flush=True)
    zero_checked = 0
    for p in sorted((run.OUT/"zero").glob("*/*/*/*/record.json")):
        r = run.read(p); folder = p.parent
        for path, h in r["artifacts"].items():
            assert run.sha(folder/path) == h
        a = np.load(folder/"inputs.npz", allow_pickle=False)
        x, ids, other = a["values"], a["row_ids"], a["other"]
        key = bytes.fromhex(r["key_hex"])
        cert = run.read(folder/"certificate.json")
        h = run.read(folder/"registry_entry.json")["expected_certificate_hash"]
        assert zero.content_hash(x, ids) == r["original_value_hash"]
        results = {c["case"]: c for c in r["outcomes"]}
        for label, values, rowids in [("self", x, ids), ("reorder", x[::-1], ids[::-1]),
            ("different_values_same_ids", other, ids), ("transpose_collision_whitebox", zero.transpose_collision(x, ids, key), ids)]:
            fresh = zero.verify(values, rowids, key, cert, h)
            assert all(results[label][k] == v for k, v in fresh.items())
        zero_checked += 1
    output = dict(status="pending" if pending else "verified_by_local_replay", pending_combinations=pending, artifact_records_checked=checked,
                  validation_detector_records_replayed=replays*3, embedding_replays=replays,
                  task_replays=task_replays, zero_registration_records_replayed=zero_checked,
                  frozen_source_hashes_checked=True, extra_independent_experiments=0,
                  limits="Shared adapter replay plus separate unit invariants; no external reviewer; does not certify scientific usability.")
    run.write(run.OUT/"verification.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
