"""Behavioral checks for leakage, persistence, failure isolation and scoring."""
import copy
import csv
import json

import numpy as np
import pytest

from watermark.benchmark.common import Incompatible
from watermark.benchmark.datasets import load_dataset
from watermark.benchmark.methods import Method, evaluate_claim
from watermark.benchmark.runner import preflight, read_config, run, subset_for_embedding, verify
from watermark.benchmark.tasks import Task, binary_metrics


def table(tmp_path, scenario="T"):
    rng = np.random.default_rng(3)
    x = rng.integers(1, 30, (80, 6)).astype(float)
    labels = (x[:, 0] > 15).astype(int)
    split = np.array(["train"] * 48 + ["development"] * 8 + ["calibration"] * 8 + ["test"] * 16)
    path = tmp_path / "table.npz"
    np.savez(path, values=x, labels=labels, split=split, row_ids=np.arange(80).astype(str))
    return {"id": "table", "kind": "npz", "path": str(path), "domain": "general",
            "task": {"kind": "binary_classification", "scenario": scenario},
            "methods": [{"id": "qim", "name": "QIM", "parameters": {"strength": .25}}]}


def config(tmp_path, entries):
    cfg = {"schema_version": 1, "protocol_mode": "engineering", "seed": 31,
           "message_hex": "0102030405060708", "null_calibration_families": 2, "null_test_families": 2,
           "matched_noise_control": True, "output_dir": str(tmp_path / "output"), "datasets": entries}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    return cfg, p


def test_training_uses_common_untouched_test(tmp_path):
    entry = table(tmp_path)
    data = load_dataset(entry)
    task = Task(entry["task"], data)
    candidate = data.values.copy()
    candidate[~task.train] += 10000
    metrics, _ = task.evaluate(candidate)
    assert metrics["candidate"] == metrics["original"]
    subset, rows = subset_for_embedding(data, task)
    assert subset.values.shape[0] == 48
    assert set(subset.metadata["split"]) == {"train"}
    np.testing.assert_equal(task.mean, data.values[task.train].mean(axis=0))


def test_inference_keeps_model_fixed(tmp_path):
    entry = table(tmp_path, "I")
    data = load_dataset(entry)
    task = Task(entry["task"], data)
    candidate = data.values.copy()
    candidate[task.train] += 1000
    metrics, _ = task.evaluate(candidate)
    assert metrics["candidate"] == metrics["original"]
    assert np.array_equal(task.embedding_rows(), task.test)


def test_csv_protects_identifiers_labels_and_category(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("id,x,label,split,category\na,1.1,0,train,001\nb,2.2,1,test,002\n")
    entry = {"id": "csv", "kind": "csv", "path": str(path), "columns": ["x"],
             "id_column": "id", "label_column": "label", "split_column": "split", "protected_columns": ["category"]}
    data = load_dataset(entry)
    target = tmp_path / "saved.csv"
    data.save(data.values + .01, target)
    np.testing.assert_allclose(data.read_candidate(target), data.values + .01)
    assert "001" in target.read_text()
    target.write_text(target.read_text().replace(",001\n", ",evil\n"))
    with pytest.raises(ValueError, match="Protected"):
        data.read_candidate(target)
    entry["columns"] = ["label"]
    with pytest.raises(ValueError, match="protected"):
        load_dataset(entry)


def test_serialization_loss_not_hidden(tmp_path):
    entry = table(tmp_path)
    entry["encoding"] = {"dtype": "int16", "scale": 1.}
    data = load_dataset(entry)
    target = tmp_path / "saved.npz"
    data.save(data.values + .2, target)
    np.testing.assert_array_equal(data.read_candidate(target), data.values)
    with pytest.raises(ValueError, match="overflow"):
        data.save(data.values + 1e7, tmp_path / "overflow.npz")


def test_message_comparison_separate_and_blind_access_rejected(tmp_path):
    entry = table(tmp_path)
    data = load_dataset(entry)
    method = Method("QIM", {"strength": .25}, data, 8)
    key, message = b"k" * 32, bytes.fromhex("0102030405060708")
    marked, side, _ = method.embed(data.values.copy(), key, message)
    decoded = method.detect(marked, key, side)
    assert evaluate_claim(decoded, message)["payload_match"]
    assert not evaluate_claim(decoded, b"\xff" * 8)["payload_match"]
    with pytest.raises(ValueError, match="Blind"):
        method.detect(marked, key, side, original=data.values)


def test_short_qim_and_hgw_scope_fail_explicitly(tmp_path):
    entry = table(tmp_path)
    data = load_dataset(entry)
    with pytest.raises(Incompatible, match="64 information bits"):
        Method("QIM", {"strength": .1}, data, 2)
    with pytest.raises(Incompatible, match="restricted"):
        Method("HGW", {"quantum": .01}, data, 8)
    with pytest.raises(ValueError, match="Unknown"):
        Method("QIM", {"strength": .1, "typo": 3}, data, 8)


def test_ak_row_identity_survives_reorder(tmp_path):
    from dataclasses import replace
    entry = table(tmp_path)
    data = load_dataset(entry)
    method = Method("AK", {"quantum": 1, "gamma": 1}, data, 8)
    key = b"k" * 32
    marked, _, _ = method.embed(data.values.copy(), key, b"unused00")
    permutation = np.random.default_rng(4).permutation(len(marked))
    meta = dict(data.metadata, row_ids=data.metadata["row_ids"][permutation])
    reordered = replace(data, values=data.values[permutation], metadata=meta)
    other = Method("AK", {"quantum": 1, "gamma": 1}, reordered, 8)
    assert other.detect(marked[permutation], key, {})["matches"] == len(marked)


def test_failure_isolation_detection_failure_and_verification(tmp_path):
    entry = table(tmp_path)
    entry["encoding"] = {"dtype": "int16", "scale": 1.}
    # Serialization destroys this sub-quantum watermark: still score the task.
    entry["methods"][0]["parameters"]["strength"] = .01
    entry["methods"].insert(0, {"id": "hgw", "name": "HGW", "parameters": {"quantum": 1.}})
    _, p = config(tmp_path, [entry])
    summary = run(p)
    assert summary["counts"] == {"incompatible": 1, "completed_detection_failed": 1}
    row = summary["records"][1]
    assert "task" in row and row["task"]["candidate"] == row["task"]["original"]
    detection = row["detection"]
    cal_keys = {x["key_sha256"] for x in detection["calibration"]}
    test_keys = {x["key_sha256"] for x in detection["validation"]}
    assert cal_keys.isdisjoint(test_keys)
    assert detection["threshold"] > max(x["score"] for x in detection["calibration"])
    replay = verify(tmp_path / "output", full_detection=True)
    assert replay["verified"] and replay["full_detection_recomputed"]
    with pytest.raises(FileExistsError):
        run(p)
    artifact = tmp_path / "output" / row["candidate_file"]
    with artifact.open("ab") as f:
        f.write(b"tamper")
    assert not verify(tmp_path / "output")["verified"]


def test_missing_input_is_reported_and_other_dataset_runs(tmp_path):
    entry = table(tmp_path)
    missing = copy.deepcopy(entry)
    missing.update(id="missing", path=str(tmp_path / "absent.npz"))
    cfg, p = config(tmp_path, [missing, entry])
    checks = preflight(cfg)["checks"]
    assert checks[0]["status"] == "blocked_missing_dependency"
    assert checks[1]["status"] == "ready_for_engineering_run"
    result = run(p)
    assert result["records"][0]["status"] == "blocked_missing_dependency"
    assert result["records"][1]["status"].startswith("completed")


def test_fixed_pod_scores_same_positions(tmp_path):
    n, t = 6, 20
    basis = np.column_stack([np.ones(n), np.arange(n)])
    x = basis @ np.vstack([np.linspace(0, 1, t), np.linspace(1, 2, t)])
    path, ref = tmp_path / "pod.npz", tmp_path / "ref.npz"
    np.savez(path, values=x, row_ids=np.arange(n).astype(str))
    mask = np.zeros_like(x, bool)
    mask[4:] = True
    np.savez(ref, basis=basis, mean=np.zeros(n), truth=x, sensors=np.array([0, 1]),
             score_mask=mask, cell_ids=np.arange(n).astype(str), column_ids=np.arange(t).astype(str))
    entry = {"id": "pod", "kind": "npz", "path": str(path)}
    task = Task({"kind": "fixed_pod", "reference_path": str(ref)}, load_dataset(entry))
    candidate = x.copy()
    candidate[4:] += 100  # Not observed by the fixed model, cannot affect its input.
    result, arrays = task.evaluate(candidate)
    assert result["output_change"]["max_abs"] == 0
    assert arrays["candidate_prediction"].size == mask.sum()
    candidate[0] += 1
    result, _ = task.evaluate(candidate)
    assert result["output_change"]["rmse"] > 0


def test_daily_reference_alignment_and_history(tmp_path):
    dates = np.arange(np.datetime64("2014-01-01"), np.datetime64("2014-05-01"))
    values = np.full((2, len(dates)), 25.)
    values[0, 100:110] = 28
    path, ref = tmp_path / "daily.npz", tmp_path / "ref.npz"
    np.savez(path, values=values, row_ids=np.array(["a", "b"]), dates=dates)
    np.savez(ref, seasonal=np.full((366, 2), 25.), threshold=np.full((366, 2), 27.),
             mmm=np.array([26., 26.]), cell_ids=np.array(["a", "b"]))
    data = load_dataset({"id": "daily", "kind": "npz", "path": str(path), "domain": "sst", "axes": ["cell", "time"]})
    config = {"kind": "mhw_dhw", "reference_path": str(ref), "score_start": "2014-04-01", "score_end": "2014-04-30"}
    task = Task(config, data)
    result, _ = task.evaluate(values)
    assert result["membership_changed"] == 0 and result["dhw_change"]["max_abs"] == 0
    candidate = values.copy()
    candidate[0, 100:110] = 26.9
    result, _ = task.evaluate(candidate)
    assert result["membership_changed"] == 10
    assert result["event_catalog_change"]["disappeared"] == 1
    config["score_start"] = "2014-01-01"
    with pytest.raises(ValueError, match="preceding"):
        Task(config, data)


def test_auc_and_average_precision_ties():
    scores = binary_metrics(np.array([0, 1, 0, 1]), np.array([.5, .5, .5, .5]))
    assert scores["roc_auc"] == .5 and scores["average_precision"] == .5
    scores = binary_metrics(np.array([0, 1, 0, 1]), np.array([.1, .9, .2, .8]))
    assert scores["roc_auc"] == 1 and scores["average_precision"] == 1


def test_regression_target_does_not_change(tmp_path):
    entry = table(tmp_path)
    data = load_dataset(entry)
    task = Task({"kind": "regression", "scenario": "T"}, data)
    candidate = data.values.copy()
    candidate[task.train, 0] += 2
    metrics, arrays = task.evaluate(candidate)
    np.testing.assert_array_equal(arrays["original_truth"], arrays["candidate_truth"])
    assert metrics["scenario"] == "T" and "r2" in metrics["candidate"]


def test_detector_error_does_not_suppress_task(tmp_path, monkeypatch):
    entry = table(tmp_path)
    _, path = config(tmp_path, [entry])

    def broken(*args, **kwargs):
        raise RuntimeError("injected decoder error")

    monkeypatch.setattr(Method, "detect", broken)
    result = run(path)["records"][0]
    assert result["status"] == "execution_error"
    assert result["task"]["task"] == "binary_classification"
    assert result["evaluation_failures"][0]["failed_stage"] == "detection"


def test_formal_mode_and_unknown_budget_rejected(tmp_path):
    cfg, path = config(tmp_path, [table(tmp_path)])
    cfg["protocol_mode"] = "formal"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="formal protocol"):
        read_config(path)
    cfg["protocol_mode"] = "engineering"
    cfg["datasets"][0]["methods"][0]["budget"] = {"RMS_typo": 1}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="budgets"):
        read_config(path)


def test_npz_metadata_tamper_and_nonfinite_values_rejected(tmp_path):
    entry = table(tmp_path)
    data = load_dataset(entry)
    changed = dict(data.raw)
    changed["labels"] = 1 - changed["labels"]
    path = tmp_path / "tampered.npz"
    np.savez(path, **changed)
    with pytest.raises(ValueError, match="Protected metadata"):
        data.read_candidate(path)
    changed["values"] = changed["values"].copy()
    changed["values"][0, 0] = np.nan
    np.savez(path, **changed)
    with pytest.raises(Incompatible, match="finite"):
        load_dataset(entry, source_override=path)


def test_budget_uses_modified_rows_not_untouched_test(tmp_path):
    entry = table(tmp_path)
    entry["methods"] = [{"id": "ak", "name": "AK", "parameters": {"quantum": 1., "gamma": 1},
                         "budget": {"rmse": 0.}}]
    _, path = config(tmp_path, [entry])
    result = run(path)["records"][0]
    assert result["status"] == "completed_budget_exceeded"
    assert result["quality_embedding_rows"]["rmse"] > result["quality"]["rmse"]


def test_protected_context_and_training_only_category_vocabulary(tmp_path):
    path = tmp_path / "context.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "amount", "age", "category", "label", "split"])
        for i in range(20):
            writer.writerow([i, 10 + i, 30 + i, "train_code" if i < 12 else "unseen_code",
                             i % 2, "train" if i < 12 else "test"])
    entry = {"id": "context", "kind": "csv", "path": str(path), "columns": ["amount"],
             "id_column": "id", "label_column": "label", "split_column": "split",
             "task_context": {"numeric": ["age"], "categorical": ["category"]}}
    data = load_dataset(entry)
    task = Task({"kind": "binary_classification", "scenario": "T"}, data)
    assert task.category_vocabulary == {"category": ["train_code"]}
    assert "category=<UNKNOWN>" in task.feature_names
    assert np.all(task.one_hot[task.test, -1] == 1)
    assert task.mean[1] == np.mean(np.arange(30, 42))
    candidate = data.values.copy()
    candidate[~task.train] += 1000
    metrics, _ = task.evaluate(candidate)
    assert metrics["original"] == metrics["candidate"]
    entry["task_context"]["numeric"] = ["label"]
    with pytest.raises(ValueError, match="not labels"):
        load_dataset(entry)


def test_value_constraints_do_not_clip_or_reclassify_existing_negatives():
    from watermark.benchmark.input_checks import check_constraints, field_quality
    original = np.array([[0., -10.], [1., -20.]])
    candidate = np.array([[-1., -9.], [1., -20.]])
    report = check_constraints(candidate, ["payment", "bill"], {"payment": {"min": 0}, "bill": {"integer": True}})
    assert not report["valid"] and report["violating_values"] == 1
    assert report["details"][1]["violating_values"] == 0
    assert candidate[0, 0] == -1
    assert len(field_quality(original, candidate, ["payment", "bill"])) == 2


def test_duplicate_predictors_with_conflicting_labels_share_split():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts/rp1/prepare_uci_oisst_pilot.py"
    spec = importlib.util.spec_from_file_location("prepare_uci_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = np.arange(200).reshape(100, 2)
    x[1] = x[0]
    y = np.arange(100) % 2
    split, group_ids, groups = module.grouped_split(x, y, 12)
    assert group_ids[0] == group_ids[1] and split[0] == split[1]
    assert all(len(np.unique(split[ix])) == 1 for ix in groups.values())
    again = module.grouped_split(x, y, 12)
    np.testing.assert_equal(split, again[0])
