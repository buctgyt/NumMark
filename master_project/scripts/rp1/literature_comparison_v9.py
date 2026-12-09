"""Formal coverage extension. Reuses frozen v8 artifacts through read-only links."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import csv
import hashlib
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from scripts.rp1 import domain_expansion_v5 as old
from watermark.benchmark import literature_adapters_v8 as methods
from watermark.benchmark import zero_numeric_v8 as zero
from watermark.benchmark.detection_protocol import upper_binomial

OUT = ROOT/"results/rp1_literature_comparison_v9"
PREVIOUS = ROOT/"results/rp1_literature_adaptation_v8"
from scripts.rp1 import literature_adaptation_v8 as priorrun
CFG = ROOT/"configs/rp1/literature_comparison_v9"
PANEL = {"SelfID": list(old.IDS), "MomentCorr": list(old.IDS),
         "SensorStream": ["D04", "D09", "D10", "D14", "D15", "D16", "D19", "D20"],
         "ECGMetadata": ["D20"]}
PHASES = {"development": 1, "calibration": 2, "validation": 3}
REPEATS = {"development": 1, "calibration": 3, "validation": 3}
NULLS = {"development": 0, "calibration": 39, "validation": 59}
DATASETS = sorted(set(sum(PANEL.values(), [])))


def clean(o):
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.generic):
        return clean(o.item())
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()


def seed(*parts):
    return methods.digest("rp1-literature-v8", *parts)


@lru_cache(None)
def context(did, phase):
    a, m, rep, fit, original_idx, *tail = old.context(did, phase)
    limit = 32 if did == "D20" or a["values"].ndim == 4 else (64 if a["values"].ndim == 3 else 512)
    limit = min(limit, len(original_idx)//2)
    if limit < (1 if a["values"].ndim == 4 else 16):
        raise ValueError("Insufficient disjoint input samples")
    idx = original_idx[:limit]
    negatives = original_idx[limit:limit*2]
    if len(negatives) != len(idx):
        raise ValueError(f"No disjoint equal-size other-data control: {did}/{phase}")
    raw = a["values"][idx]
    ticks = rep.encode(raw)
    represented = rep.decode(ticks).astype(raw.dtype)
    x = ticks.reshape(-1, raw.shape[-1])
    if raw.ndim >= 3:
        seq = raw.shape[-2]
        segments = [(i*seq, (i+1)*seq) for i in range(raw.size//(seq*raw.shape[-1]))]
    else:
        # Never connect stations or cross a missing timestamp.
        starts = [0]
        for k in range(1, len(idx)):
            boundary = ("entity" in a and a["entity"][idx[k]] != a["entity"][idx[k-1]])
            if "sample_index" in a:
                boundary = boundary or a["sample_index"][idx[k]] != a["sample_index"][idx[k-1]]+1
            if did == "D16":
                boundary = boundary or idx[k] != idx[k-1]+1
            if boundary:
                starts.append(k)
        starts.append(len(idx))
        segments = list(zip(starts[:-1], starts[1:]))
    center = (fit[0]+fit[1])/2  # frozen training-range midpoint; no test fitting
    scale = rep.std/rep.quantum
    return a, m, rep, idx, negatives, raw, ticks, represented, x, segments, center, scale


def instance(name, did, phase):
    *_, segments, center, scale = context(did, phase)
    return methods.make(name, center=center, scale=scale, segments=segments)


def prepare():
    path = CFG/"protocol.json"
    if path.exists():
        check_frozen()
        print("REUSE_FROZEN_PROTOCOL", flush=True)
        return
    code = [Path(__file__), Path(methods.__file__), Path(zero.__file__),
            ROOT/"tests/test_literature_adapters_v8.py", ROOT/"configs/rp1/literature_adaptation_v8/method_contracts.json",
            ROOT/"configs/rp1/numerical_scope_v3/method_scope.json"]
    code += [ROOT/"scripts/rp1/literature_adaptation_v8.py"]
    code += [ROOT/"scripts/rp1"/p for p in ["domain_expansion_v5.py", "legacy_uniform_v4.py",
             "scientific_expansion_v3.py", "prepare_legacy_tables_v4.py", "prepare_legacy_series_v4.py",
             "prepare_legacy_grids_v4.py", "prepare_camels_v3.py", "prepare_ptbxl_v3.py"]]
    inputs = {}
    for did in DATASETS:
        for p in old.directory(did).iterdir():
            if p.suffix in (".npz", ".json"):
                inputs[str(p.relative_to(ROOT))] = sha(p)
    protocol = dict(version="literature-comparison-v9", date="2026-10-23", panel=PANEL,
                    repeats=REPEATS, null_families=NULLS, budget_ticks=10, physical_budget_sd_fraction=.01,
                    support="up to512 table rows,64 temporal windows,32 ECG/grid blocks, at most half phase; PDE uses2 complete trajectories with2 other-data controls",
                    comparison="formal grouped comparison; v8 same-profile artifacts reused; old21 retain historical support/null protocols and are not pooled for rankings",
                    calibration="nextafter(max calibration unmarked, other-data and wrong-key/message scores); validation never selects threshold",
                    task="existing frozen models and scientific definitions; all-phase and directly affected prediction change reported",
                    code_sha256={str(p.relative_to(ROOT)): sha(p) for p in code}, input_sha256=inputs,
                    zero=dict(method="Camara2014-adapted", reference="CanonicalHash", datasets=["D08", "D10", "D19"],
                              purpose="fragile integrity authentication, not robust ownership", groups="key-sorted square blocks <=4 columns; exact rational determinants",
                              registry="frozen certificate hash stored outside method; local trusted-registry emulation, not deployed CA",
                              phi_mark="mechanism_material_pending", tin="historical boundary evidence only"),
                    old_v5_sha256=sha(ROOT/"results/rp1_domain_expansion_v5/current_main_table.csv"))
    protocol["reuse_protocol_sha256"] = sha(ROOT/"configs/rp1/literature_adaptation_v8/protocol.json")
    protocol["reuse_verification_sha256"] = sha(PREVIOUS/"verification.json")
    write(path, protocol)
    for name, datasets in priorrun.PANEL.items():
        for did in datasets:
            link = OUT/"execution"/did/name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(PREVIOUS/"execution"/did/name, target_is_directory=True)
    for did in priorrun.DATASETS:
        link = OUT/"controls"/did
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(PREVIOUS/"controls"/did, target_is_directory=True)
    for did in DATASETS:
        for phase in PHASES:
            a, m, rep, idx, neg, raw, ticks, represented, x, segments, center, scale = context(did, phase)
            p = OUT/"controls"/did/phase
            p.mkdir(parents=True, exist_ok=True)
            if (p/"record.json").exists():
                previous = read(p/"record.json")
                assert previous["indices"] == idx.tolist()
                assert previous["negative_indices"] == neg.tolist()
                assert sha(p/"arrays.npz") == previous["arrays_sha256"]
                print("CONTROL_REUSED", did, phase, flush=True)
                continue
            original = old.evaluate(did, a["values"], phase)
            values = a["values"].copy()
            values[idx] = represented
            baseline = old.evaluate(did, values, phase)
            np.savez_compressed(p/"arrays.npz", indices=idx, negative_indices=neg, represented=represented,
                                original_prediction=original["prediction"], represented_prediction=baseline["prediction"])
            write(p/"record.json", dict(dataset=did, phase=phase, indices=idx, negative_indices=neg,
                shape=raw.shape, representation=rep.to_dict(), original_metrics=original["metrics"],
                represented_metrics=baseline["metrics"], original_constraints=original.get("task_constraints", {}),
                represented_constraints=baseline.get("task_constraints", {}),
                arrays_sha256=sha(p/"arrays.npz"), source_sha256=sha(old.directory(did)/"prepared.npz")))
            print("CONTROL_READY", did, phase, raw.shape, flush=True)
    write(OUT/"prepared.json", dict(protocol_sha256=sha(path), controls=len(DATASETS)*3))


def check_frozen():
    priorrun.check_frozen()
    p = read(CFG/"protocol.json")
    assert p["reuse_protocol_sha256"] == sha(ROOT/"configs/rp1/literature_adaptation_v8/protocol.json")
    for path, h in p["code_sha256"].items():
        if sha(ROOT/path) != h:
            raise ValueError("Frozen code changed: "+path)
    for path, h in p["input_sha256"].items():
        if sha(ROOT/path) != h:
            raise ValueError("Frozen input changed: "+path)
    scope = read(ROOT/"configs/rp1/numerical_scope_v3/method_scope.json")
    assert set(PANEL) <= set(scope["new_batch_implementation_allowlist"])
    assert "Camara2014-adapted" in scope["zero_watermark_allowlist"]
    return p


def run_one(name, did, phase, repeat):
    folder = OUT/"execution"/did/name/phase/f"r{repeat}"
    if (folder/"record.json").exists():
        record = read(folder/"record.json")
        for path, h in record["artifacts"].items():
            assert sha(folder/path) == h
        return record
    start = time.monotonic()
    a, m, rep, idx, neg, raw, ticks, represented, x, segments, center, scale = context(did, phase)
    method = instance(name, did, phase)
    key = seed(did, name, phase, repeat, "key")
    payload = seed(did, name, phase, repeat, "message")[:method.information_bits//8]
    t = time.monotonic()
    proposal, side, diag = method.embed(x, key, payload)
    embed_seconds = time.monotonic()-t
    projected = rep.project(proposal.reshape(ticks.shape), ticks, 10)
    candidate = rep.decode(projected).astype(raw.dtype)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder/"candidate.npz", indices=idx, values=candidate)
    write(folder/"side.json", side)
    # Read back both publication and detector auxiliary information.
    candidate = np.load(folder/"candidate.npz", allow_pickle=False)["values"]
    side = read(folder/"side.json")
    decoded = rep.encode(candidate).reshape(x.shape)
    t = time.monotonic()
    positive = method.detect(decoded, key, payload, side)
    control = method.detect(x, key, payload, side)
    otherx = rep.encode(a["values"][neg]).reshape(x.shape)
    other = method.detect(otherx, key, payload, side)
    detect_seconds = time.monotonic()-t
    trials = []
    for k in range(NULLS[phase]):
        badkey = seed(did, name, phase, repeat, "null-key", k)
        badpayload = seed(did, name, phase, repeat, "null-message", k)[:len(payload)] if name == "SelfID" else payload
        for source, xx in [("unmarked", x), ("marked", decoded)]:
            result = method.detect(xx, badkey, badpayload, side)
            trials.append(dict(family=k, input=source, score=result["score"]))
    values = a["values"].copy()
    values[idx] = candidate
    t = time.monotonic()
    task = old.evaluate(did, values, phase)
    task_seconds = time.monotonic()-t
    with np.load(OUT/"controls"/did/phase/"arrays.npz", allow_pickle=False) as f:
        baseline = f["represented_prediction"]
    prediction = np.asarray(task["prediction"])
    np.savez_compressed(folder/"prediction.npz", prediction=prediction)
    # For raw lagged tasks a changed row can affect multiple output times.
    if did in ("D09", "D10"):
        target_rows = a["task_target_indices"]
        inputs = a["task_input_indices"]
        phase_mask = a["split"][target_rows] == PHASES[phase]
        affected = np.isin(inputs[phase_mask], idx).any(axis=1)
    elif did == "D16":
        score_idx = np.flatnonzero((a["split"] == PHASES[phase]) & a["eligible"])
        affected = np.isin(score_idx[:, None]-np.arange(6)[None, :], idx).any(axis=1)
    else:
        score_idx = np.flatnonzero((a["split"] == PHASES[phase]) & a.get("eligible", np.ones(len(a["split"]), bool)))
        affected = np.isin(score_idx, idx)
    if len(affected) != len(prediction):
        raise ValueError("Task scoring alignment mismatch")
    delta_prediction = prediction-baseline
    flat = candidate.reshape(-1, candidate.shape[-1])
    ints, lower, upper = old.training(did)[2:]
    diff = decoded-x
    bound = np.minimum(10, np.floor(.01*rep.std/rep.quantum+1e-10))
    record = dict(dataset=did, method=name, phase=phase, repeat=repeat, status="evaluated_including_failures",
        key_hex=key.hex(), payload_hex=payload.hex(), protocol_sha256=sha(CFG/"protocol.json"),
        positive=positive, unmarked=control, other_data=other, null_trials=trials, null_kind=method.null_kind,
        information_bits=method.information_bits, side_bytes=(folder/"side.json").stat().st_size,
        diagnostics=diag, embed_seconds=embed_seconds, detection_three_inputs_seconds=detect_seconds,
        task_seconds=task_seconds, task_metrics=task["metrics"], task_constraints=task.get("task_constraints", {}),
        task_scope="fixed model/definition; existing entire phase plus affected prediction-change view; no retraining",
        affected_scored_samples=int(affected.sum()), total_scored_samples=len(prediction),
        all_prediction_change_rmse=float(np.sqrt(np.mean(delta_prediction**2))),
        affected_prediction_change_rmse=float(np.sqrt(np.mean(delta_prediction[affected]**2))) if affected.any() else None,
        prediction_change_max=float(abs(delta_prediction).max()), support_samples=len(idx), support_cells=raw.size,
        changed_cells=int(np.count_nonzero(candidate != represented)),
        watermark_normalized_rmse=float(np.sqrt(np.mean(((candidate-represented)/np.where(rep.std > 0, rep.std, 1))**2))),
        budget_pass=bool(np.all(abs(diff) <= bound+1e-9)),
        field_constraints_pass=bool(np.isfinite(flat).all() and (flat >= lower).all() and (flat <= upper).all()
                                    and (not ints or np.array_equal(flat[:, ints], np.rint(flat[:, ints])))),
        projection_changed_cells=int(np.count_nonzero(projected.reshape(x.shape) != proposal)),
        max_tick_change=float(abs(diff).max()), seconds=time.monotonic()-start,
        artifacts={p.name: sha(p) for p in folder.iterdir() if p.suffix in (".npz", ".json")})
    if phase == "validation":
        cal = [read(OUT/"execution"/did/name/"calibration"/f"r{j}"/"record.json") for j in range(3)]
        threshold = float(np.nextafter(max([s for c in cal for s in
            [c["unmarked"]["score"], c["other_data"]["score"]]+[t["score"] for t in c["null_trials"]]]), np.inf))
        false = sum(any(t["score"] >= threshold for t in trials if t["family"] == k) for k in range(NULLS[phase]))
        upper_rate = upper_binomial(false, NULLS[phase])
        record["validation"] = dict(threshold=threshold, positive_accepted=positive["score"] >= threshold,
            unmarked_accepted=control["score"] >= threshold, other_data_accepted=other["score"] >= threshold,
            false_families=false, families=NULLS[phase], conditional_upper95=upper_rate,
            detection_checks_pass=positive["score"] >= threshold and control["score"] < threshold and
                other["score"] < threshold and upper_rate <= .05,
            scope="per-artifact pseudorandom key/message families; no population FPR or simultaneous guarantee")
    write(folder/"record.json", record)
    print("EVALUATED", did, name, phase, repeat, positive["score"], flush=True)
    return record


def combination(pair):
    name, did = pair
    for phase, count in REPEATS.items():
        for repeat in range(count):
            run_one(name, did, phase, repeat)
    return name, did


def zero_run():
    for did in ["D08", "D10", "D19"]:
        for phase in ["calibration", "validation"]:
            a, _, rep, idx, neg, raw, *_ = context(did, phase)
            # Zero WM operates on original floats, not rounded embedding controls.
            flat = raw.reshape(-1, raw.shape[-1])
            other = a["values"][neg].reshape(flat.shape)
            for r in range(3):
                x = flat[r*64:(r+1)*64].copy()
                different = other[r*64:(r+1)*64].copy()
                ids = np.array([f"record-{i}" for i in range(len(x))])
                key = seed("zero", did, phase, r)
                for name in ["Camara2014-adapted", "CanonicalHash"]:
                    folder = OUT/"zero"/did/name/phase/f"r{r}"
                    if (folder/"record.json").exists():
                        continue
                    folder.mkdir(parents=True, exist_ok=True)
                    start = time.monotonic()
                    cert = zero.register(name, x, ids, key, "benchmark-owner", "2026-10-23T00:00:00Z")
                    write(folder/"certificate.json", cert)
                    expected = cert["certificate_sha256"]
                    write(folder/"registry_entry.json", dict(expected_certificate_hash=expected, trust="local frozen experiment only"))
                    original_hash = zero.content_hash(x, ids)
                    altered = x.copy()
                    altered[0, 0] += rep.quantum[0]
                    reordered_ids = ids[::-1]
                    collision = zero.transpose_collision(x, ids, key)
                    cases = [("self", x, ids), ("reorder", x[::-1], reordered_ids),
                             ("single_cell_change", altered, ids), ("different_values_same_ids", different, ids),
                             ("transpose_collision_whitebox", collision, ids),
                             ("rounding", np.round(x/rep.quantum)*rep.quantum, ids),
                             ("delete_row", x[:-1], ids[:-1])]
                    outcomes = []
                    for label, data, rowids in cases:
                        result = zero.verify(data, rowids, key, read(folder/"certificate.json"), expected)
                        outcomes.append(dict(case=label, content_changed=zero.content_hash(data, rowids) != original_hash, **result))
                    forged = dict(cert, owner="forged-owner")
                    outcomes.append(dict(case="certificate_tampering", content_changed=False,
                                         **zero.verify(x, ids, key, forged, expected)))
                    assert zero.content_hash(x, ids) == original_hash
                    np.savez_compressed(folder/"inputs.npz", values=x, other=different, row_ids=ids)
                    write(folder/"record.json", dict(dataset=did, phase=phase, repeat=r, method=name,
                        zero_modified_cells=0, original_value_hash=original_hash, records=len(x), columns=x.shape[1],
                        protocol_sha256=sha(CFG/"protocol.json"), key_hex=key.hex(), outcomes=outcomes,
                        certificate_bytes=(folder/"certificate.json").stat().st_size, seconds=time.monotonic()-start,
                        task_result="unchanged inputs; reuse original frozen task result, no duplicate task run",
                        registry_trust="Emulated frozen registry; no operational CA or ownership proof",
                        artifacts={p.name: sha(p) for p in folder.iterdir()}))
                    print("ZERO_REGISTERED", did, name, phase, r, flush=True)


def review():
    check_frozen()
    rows = []
    for name, datasets in PANEL.items():
        for did in datasets:
            rs = [read(OUT/"execution"/did/name/"validation"/f"r{j}"/"record.json") for j in range(3)]
            for r in rs:
                folder = OUT/"execution"/did/name/"validation"/f"r{r['repeat']}"
                for path, h in r["artifacts"].items():
                    assert sha(folder/path) == h
            rows.append(dict(dataset=did, method=name, repeats=3,
                detection_pass=sum(r["validation"]["detection_checks_pass"] for r in rs),
                payload_recovered=sum(r["positive"]["payload_match"] is True for r in rs) if name != "MomentCorr" else None,
                information_bits=rs[0]["information_bits"], support_samples=rs[0]["support_samples"],
                support_cells=rs[0]["support_cells"], all_constraints_pass=all(r["field_constraints_pass"] for r in rs),
                all_budgets_pass=all(r["budget_pass"] for r in rs),
                mean_normalized_rmse=float(np.mean([r["watermark_normalized_rmse"] for r in rs])),
                affected_prediction_change_rmse=None if did == "D04" else float(np.mean([r["affected_prediction_change_rmse"] or 0 for r in rs])),
                mean_changed_cells=float(np.mean([r["changed_cells"] for r in rs])),
                mean_side_bytes=float(np.mean([r["side_bytes"] for r in rs])),
                mean_embed_seconds=float(np.mean([r["embed_seconds"] for r in rs]))))
    write(OUT/"main_table.json", rows)
    with (OUT/"main_table.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    zr = [read(p) for p in sorted((OUT/"zero").glob("*/*/*/*/record.json"))]
    write(OUT/"zero_main_table.json", zr)
    p = read(CFG/"protocol.json")
    assert sha(ROOT/"results/rp1_domain_expansion_v5/current_main_table.csv") == p["old_v5_sha256"]
    summary = dict(adapted_embedding_methods=4, datasets=len(DATASETS), combinations=len(rows),
                   embeddings=len(rows)*7, validation_records=len(rows)*3,
                   validation_detection_pass=sum(r["detection_pass"] for r in rows),
                   zero_method_adaptations=1, zero_exact_hash_references=1, zero_registration_records=len(zr),
                   zero_validation_records=sum(r["phase"] == "validation" for r in zr),
                   old_results_unchanged=True, new_combinations=37, reused_combinations=12, new_embeddings=259, new_validation_records=111, scope="49 compatible combinations of4 methods across20 numerical datasets;31 structurally incompatible combinations")
    write(OUT/"summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "zero", "review"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "review":
        review()
    elif args.command == "zero":
        check_frozen(); zero_run()
    else:
        check_frozen()
        assert (OUT/"prepared.json").exists()
        pairs = [(name, did) for name, datasets in PANEL.items() for did in datasets]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(combination, pair) for pair in pairs]):
                print("COMBINATION_DONE", future.result(), flush=True)
