"""S2 identity, dependency, context, resource and recovery regression tests."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.system import replay
from watermark.system.common import atomic_json, read_json, sha256, source_ref
from watermark.system.replay_support import (ReplayError, engineering_json, exact_array, exact_json,
                                            materialize_difference, validate_daily, write_dataset)


def test_daily_requires_real_continuous_dates_and_full_context():
    dates = np.arange("2023-10-09", "2025-02-01", dtype="datetime64[D]")
    q = np.zeros((len(dates), 2), np.int16)
    mask = validate_daily(dates, q, .01, "degree_Celsius", 2024)
    assert mask.sum() == 366
    with pytest.raises(ReplayError, match="insufficient_context"):
        validate_daily(dates[1:], q[1:], .01, "degree_Celsius", 2024)
    with pytest.raises(ReplayError, match="noncontinuous_dates"):
        validate_daily(dates[::2], q[::2], .01, "degree_Celsius", 2024)
    with pytest.raises(ReplayError, match="unknown_units"):
        validate_daily(dates, q, .01, "unknown", 2024)
    with pytest.raises(ReplayError, match="invalid_native_encoding"):
        validate_daily(dates, q.astype(float), .01, "degree_Celsius", 2024)
    q[100, 0] = -32768
    with pytest.raises(ReplayError, match="missing_native_values"):
        validate_daily(dates, q, .01, "degree_Celsius", 2024)


def test_engineering_comparison_preserves_undefined_duration_and_rejects_small_changes():
    assert exact_array(np.array([1., np.nan]), np.array([1., np.nan]), "duration")["status"] == "exact"
    with pytest.raises(ReplayError, match="replay_mismatch"):
        exact_array(np.array([1., 0.]), np.array([1., np.nan]), "duration")
    with pytest.raises(ReplayError, match="replay_mismatch"):
        exact_json({"value": 1.+1e-12}, {"value": 1.}, "engineering")


def test_sourced_float_tolerance_never_applies_to_counts_or_arrays():
    result = engineering_json({"value": 1.+1e-12}, {"value": 1.}, "scalar", absolute_tolerance=1e-10)
    assert result["status"] == "within_registered_engineering_tolerance"
    assert result["max_absolute_error"] > 0
    assert result["scientific_acceptance_rule"] is False
    with pytest.raises(ReplayError):
        engineering_json({"count": 2}, {"count": 1}, "count", absolute_tolerance=10.)
    with pytest.raises(ReplayError):
        engineering_json({"value": 1.+1e-8}, {"value": 1.}, "scalar", absolute_tolerance=1e-10)
    with pytest.raises(ReplayError):
        exact_array(np.array([1.+1e-12]), np.array([1.]), "coefficients")


def test_difference_cannot_materialize_against_another_original(tmp_path):
    q = np.zeros((2, 3), np.int16)
    np.savez(tmp_path/"candidate.npz", indices=np.array([1], np.uint32),
             delta=np.array([1], np.int32), shape=np.array(q.shape),
             original_sha256="0"*64, marked_sha256="1"*64)
    with pytest.raises(ReplayError, match="original_identity_mismatch"):
        materialize_difference(ROOT, tmp_path, q)


def test_materialized_artifact_registers_file_and_array_hashes(tmp_path):
    q = np.zeros((2, 3), np.int16)
    np.save(tmp_path/"candidate.npy", q)
    case = {"dataset": "fixture", "product_version": "registered fixture", "year": 2024,
            "units": "degree_Celsius",
            "dependencies": [], "protocols": [], "array_layout": "[cell, day]"}
    write_dataset(tmp_path, case, original=q, candidate=q,
                  dates=np.arange("2024-01-01", "2024-01-04", dtype="datetime64[D]"),
                  coordinates={"indices": np.array([0, 1])}, score=np.ones(3, bool),
                  scale=.01, branch="daily")
    artifact = read_json(tmp_path/"artifact.json")
    assert artifact["file_hashes"]["candidate.npy"] == sha256(tmp_path/"candidate.npy")
    assert artifact["array_hashes"]["candidate"] != artifact["file_hashes"]["candidate.npy"]


def test_cuda_is_mandatory_and_disk_shortage_is_explicit(tmp_path, monkeypatch):
    case = {"resources": {"minimum_free_disk_bytes": 1024, "cuda": False}}
    monkeypatch.setattr(replay.shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
    with pytest.raises(ReplayError, match="insufficient_storage"):
        replay.resource_check(case, tmp_path, "cuda:2")
    case["resources"].update(minimum_free_disk_bytes=0, cuda=True)
    with pytest.raises(ReplayError, match="cuda_required"):
        replay.resource_check(case, tmp_path, "cpu")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)))
    with pytest.raises(ReplayError, match="cuda_unavailable"):
        replay.resource_check(case, tmp_path, "cuda:0")


def make_fixture(root, monkeypatch, *, fail_once=False):
    (root/"scripts/system").mkdir(parents=True)
    (root/"scripts/system/watermark_system.py").write_text("# frozen test entry\n")
    (root/"payload.bin").write_bytes(b"native input")
    case = {
        "id": "case0", "adapter": "test_adapter", "units": "degree_Celsius",
        "method": "AK", "dataset": "daily_fixture", "tasks": ["daily_mhw"],
        "comparison_group": "fixture", "historical_experiment_id": "old:fixture",
        "prior_use": "historical input", "protocols": [],
        "resources": {"minimum_free_disk_bytes": 0, "cuda": False},
        "dependencies": [source_ref(root, "payload.bin")],
    }
    atomic_json(root/"configs/system/replay_v1.json", {"schema_version": "1.0", "cases": [case]})
    calls = []

    def compute(root, registered, out, device):
        calls.append(str(out))
        if fail_once and len(calls) == 1:
            raise ReplayError("insufficient_context", "fixture interruption before computation")
        atomic_json(out/"metrics.json", {"measurement": 1})
        return {"artifact_id": "native:fixture", "checks": [{"name": "metric", "status": "exact"}]}

    monkeypatch.setitem(replay.ADAPTERS, "test_adapter", "test.system_adapter")
    original_import = replay.importlib.import_module
    monkeypatch.setattr(replay.importlib, "import_module",
                        lambda name: SimpleNamespace(run=compute)
                        if name == "test.system_adapter" else original_import(name))
    # Restore process temp settings after a fixture directory is removed.
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    monkeypatch.setenv("TMPDIR", str(root))
    return calls, case


def test_completed_replay_resumes_without_recomputing(tmp_path, monkeypatch):
    calls, _ = make_fixture(tmp_path, monkeypatch)
    result = replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert result["status"] == "completed" and len(calls) == 1
    candidate = Path(calls[0])/"metrics.json"
    before = sha256(candidate)
    resumed = replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert len(calls) == 1 and sha256(candidate) == before
    assert resumed["cases"][0]["resume"] == "verified_without_recomputation"
    assert result["new_independent_experiments"] == 0


def test_failed_attempt_is_retained_and_new_attempt_can_resume(tmp_path, monkeypatch):
    calls, _ = make_fixture(tmp_path, monkeypatch, fail_once=True)
    first = replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert first["status"] == "incomplete"
    failed = Path(calls[0])/"failure.json"
    before = sha256(failed)
    second = replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert second["status"] == "completed"
    assert second["cases"][0]["attempt_number"] == 2
    assert len(calls) == 2 and sha256(failed) == before


@pytest.mark.parametrize("what,reason", [
    ("input", "source_hash_changed"), ("output", "completed_output_changed"),
    ("manifest", "completed_manifest_changed"), ("code", "run_identity_changed")])
def test_resume_rejects_changed_inputs_outputs_or_execution_code(tmp_path, monkeypatch, what, reason):
    calls, _ = make_fixture(tmp_path, monkeypatch)
    replay.evaluate(tmp_path, case_id="all", run_id="run0")
    target = {"input": tmp_path/"payload.bin", "output": Path(calls[0])/"metrics.json",
              "manifest": Path(calls[0])/"manifest.json",
              "code": tmp_path/"scripts/system/watermark_system.py"}[what]
    target.write_text("changed")
    with pytest.raises(ReplayError, match=reason):
        replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert len(calls) == 1


def test_missing_dependency_is_a_failed_attempt_not_an_empty_success(tmp_path, monkeypatch):
    calls, _ = make_fixture(tmp_path, monkeypatch)
    (tmp_path/"payload.bin").unlink()
    result = replay.evaluate(tmp_path, case_id="all", run_id="run0")
    assert result["status"] == "incomplete" and not calls
    assert result["cases"][0]["reason_code"] == "missing_source"


def test_unknown_inputs_and_path_traversal_rejected(tmp_path, monkeypatch):
    make_fixture(tmp_path, monkeypatch)
    with pytest.raises(ReplayError, match="unregistered_input"):
        replay.evaluate(tmp_path, case_id="some_new_file.nc", run_id="run0")
    with pytest.raises(ReplayError, match="invalid_run_id"):
        replay.evaluate(tmp_path, case_id="all", run_id="../../old_results")


def test_shared_resource_lock_rejects_concurrent_use(tmp_path):
    path = tmp_path/"cuda_2.lock"
    with replay.lock(path):
        with pytest.raises(ReplayError, match="resource_busy"):
            with replay.lock(path):
                pass


def test_frozen_replay_scope_is_three_cases_not_all_methods():
    cases = replay.available_cases(ROOT)
    assert {c["method"] for c in cases} == {"AK", "QIM", "MUSE"}
    assert len(cases) == 3
    weekly = next(c for c in cases if c["method"] == "QIM")
    assert weekly["resources"]["cuda"] is True
