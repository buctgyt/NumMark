"""Independent process-parallel full replay of frozen v2 artifacts.

Read-only workers never rerun parameter selection or write candidate files.
The worker count changes scheduling only, not keys, thresholds or numerics.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uci_constraints_v2 as run
import numpy as np

_data = None
_task = None


def replay(item):
    global _data, _task
    cfg, record, thresholds = item
    if _data is None:
        _data = run.load_dataset(cfg["dataset"])
    r = record
    try:
        phase = r["phase"]
        point = next(p for p in cfg["methods"] if p["name"] == r["method"])
        mask, selected, method, label, key = run.case_context(cfg, _data, phase, point, r["repeat"])
        folder = run.OUT / r["folder"]
        saved = _data.read_candidate(folder / "candidate.csv")
        assert run.sha256(folder / "candidate.csv") == r["candidate_sha256"]
        assert np.array_equal(saved[~mask], _data.values[~mask])
        payload = bytes.fromhex(cfg["message_hex"])
        proposal, side, embedding = method.embed(selected.values, key, payload)
        assert side == run.read(folder / "side.json")
        assert embedding == r["embedding"]
        if r["variant"] == "projected":
            proposal, diag = run.project_integer_fields(selected.values, proposal, selected.metadata["column_ids"],
                                                        cfg["dataset"]["value_constraints"], cfg["max_abs"])
            assert diag == r["projection"]
        assert np.array_equal(np.rint(proposal), saved[mask])
        assert run.quality(selected.values, saved[mask]) == r["quality"]
        assert run.check_constraints(saved[mask], selected.metadata["column_ids"], cfg["dataset"]["value_constraints"]) == r["input_validity"]
        positive = run.detect_case(method, selected.values, saved[mask], side, key, payload)
        unmarked = run.detect_case(method, selected.values, selected.values, side, key, payload)
        assert positive == r["positive"] and unmarked == r["unmarked_control"]
        n = 0
        if phase != "development":
            n = cfg["calibration_families_per_repeat"] if phase == "calibration" else cfg["validation_families_per_repeat"]
            trials = run.key_trials(method, selected.values, saved[mask], side, payload, run.root_key(cfg), label + "/null", n)
            assert trials == run.read(folder / "null_trials.json")
            if "detection" in r:
                threshold = thresholds[run.method_id(point, r["variant"])]["threshold"]
                assert run.summarize_validation(positive, unmarked, trials, threshold,
                    cfg["conditional_false_rate_target"], cfg["confidence"]) == r["detection"]
        if phase == "training_utility":
            if _task is None:
                _task = run.Task(cfg["dataset"]["task"], _data)
            metrics, arrays = _task.evaluate(saved)
            assert metrics == r["task"]
            with np.load(folder / "task_arrays.npz") as f:
                assert set(f.files) == set(arrays)
                assert all(np.array_equal(f[k], arrays[k]) for k in arrays)
        return {"case": r["folder"], "verified": True, "null_trials_replayed": 2 * n,
                "task_arrays_recomputed": phase == "training_utility"}
    except Exception as exc:
        return {"case": r["folder"], "verified": False, "error": repr(exc)}


def case_hashes(record):
    folder = run.OUT / record["folder"]
    return {str(p.relative_to(run.OUT)): run.sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


def main(workers, cache_only=False):
    started = time.monotonic()
    cfg = run.locked_config()
    if not cache_only:
        assert all(run.sha256(run.OUT / p) == h for p, h in run.read(run.OUT / "manifest.json").items())
    lock = run.read(run.OUT / "threshold_lock.json")
    assert run.sha256(run.OUT / "thresholds.json") == lock["sha256"] and lock["frozen_before_validation"]
    assert all(run.sha256(run.OUT / p) == h for p, h in lock["calibration_files"].items())
    thresholds = run.read(run.OUT / "thresholds.json")
    for entry in thresholds.values():
        cal = [dict(run.read(run.OUT / p / "record.json"), null_trials=run.read(run.OUT / p / "null_trials.json"))
               for p in entry["calibration_records"]]
        assert run.freeze_threshold(cal) == entry["threshold"]
    phases = ("development", "calibration") if cache_only else cfg["phases"]
    records = [r for phase in phases for r in run.read(run.OUT / phase / "summary.json")["records"]]
    assert len(records) == (32 if cache_only else 80)
    assert all(r == run.read(run.OUT / r["folder"] / "record.json") for r in records)
    cache_path = run.ROOT / "reports/rp1_uci_constraints_v2/calibration_replay_cache.json"
    identity = {"execution_lock": run.sha256(run.OUT / "execution_lock.json"),
                "threshold_lock": run.sha256(run.OUT / "threshold_lock.json"), "verifier": run.sha256(__file__)}
    cached = {}
    if not cache_only and cache_path.exists():
        cache = run.read(cache_path)
        if cache["identity"] == identity:
            cached = cache["cases"]
    answers = []
    pending = []
    reused = 0
    for r in records:
        previous = cached.get(r["folder"])
        if previous and previous["answer"]["verified"] and previous["files"] == case_hashes(r):
            answers.append(previous["answer"])
            reused += 1
        else:
            pending.append(r)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(replay, (cfg, r, thresholds)) for r in pending]
        for future in as_completed(futures):
            answer = future.result()
            answers.append(answer)
            print(json.dumps(answer), flush=True)
    failed = [r for r in answers if not r["verified"]]
    if cache_only:
        by_case = {r["case"]: r for r in answers}
        run.dump(cache_path, {"identity": identity, "cases": {r["folder"]:
            {"answer": by_case[r["folder"]], "files": case_hashes(r)} for r in records}})
        if failed:
            raise SystemExit(1)
        return
    result = {"verified": not failed, "cases": len(answers), "full_null_trial_replay": True,
              "null_trials_replayed": sum(r.get("null_trials_replayed", 0) for r in answers),
              "embedding_replay": True, "protected_fields_and_unselected_rows": True,
              "task_arrays_recomputed": sum(r.get("task_arrays_recomputed", False) for r in answers),
              "thresholds_recomputed_and_locked": True, "mismatches": failed,
              "workers": workers, "elapsed_seconds": time.monotonic() - started,
              "previously_replayed_cases_reused_after_hash_check": reused,
              "verifier_sha256": run.sha256(__file__)}
    run.dump(run.OUT / "verification.json", result)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-calibration-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("Use 1..8 read-only verification workers")
    main(args.workers, args.cache_calibration_only)
