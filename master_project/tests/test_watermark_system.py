"""Meaningful S0/S1 regression checks; no scientific models or keys are loaded."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from watermark.system.common import CatalogError, canonical, digest, read_json, sha256
from watermark.system.contracts import aggregate_requirements, record, schema_document, validate
from watermark.system.evidence import (check_batch, historical_counts, import_batch,
                                      iter_records)
from watermark.system.registry import build_registry, check_compatibility
from watermark.system.report import comparison_rows


def put_json(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def put_csv(root, name, rows):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def observation_fixture(root, *, name="v13", artifact="results/draw0", task=False):
    batch = dict(id=name, directory=f"results/{name}", protocol=f"configs/{name}.json",
                 branch="observational", tables=["all_trials.csv"], documents=[])
    put_json(root, batch["protocol"], {"version": name, "threshold": 1})
    put_json(root, f"{artifact}/metadata.json", {
        "packed_sha256": "a" * 64, "files_sha256": {"candidate.npz": "b" * 64}})
    row = dict(method="AK", dataset="daily_2024", point="ak_0", repeat="0",
               artifact_path=artifact, detected="False", observed_gate="False",
               status="computed", null_families="20", null_accepted="1",
               detail="quoted,\nmultiline scientific evidence", blank="")
    put_csv(root, f"results/{name}/all_trials.csv", [row])
    if task:
        batch["tables"].append("purpose_comparison.csv")
        purpose = {**row, "batch": name, "task": "MHW_membership",
                   "comparison_group": "presence", "information_bits": "0",
                   "requirement": "research only", "joint_requirement_met": "False"}
        put_csv(root, f"results/{name}/purpose_comparison.csv", [purpose])
    return batch


def test_requirement_failure_dominates_gap_and_na_never_passes():
    result = aggregate_requirements([
        {"id": "detection", "status": "not_met"},
        {"id": "science", "status": "insufficient_evidence"},
        {"id": "DHW", "status": "not_applicable"}])
    assert result == {"status": "not_met", "failures": ["detection"], "gaps": ["science"]}
    assert aggregate_requirements([{"id": "DHW", "status": "not_applicable"}])["status"] == "not_applicable"
    assert aggregate_requirements([])["status"] == "insufficient_evidence"
    assert aggregate_requirements([{"id": "x", "status": "met"}],
                                  business=True, confirmed=False)["status"] == "not_evaluated"
    with pytest.raises(CatalogError):
        aggregate_requirements([{"id": "x", "status": "whatever"}])


def test_contract_rejects_missing_fields_and_unknown_versions():
    with pytest.raises(CatalogError):
        record("ArtifactRef", "x", branch="daily")
    value = record("ArtifactRef", "x", branch="daily", locations=[], array_hashes={},
                   file_hashes={}, parents=[], dependencies=[], verification_scope="metadata")
    value["schema_version"] = "future"
    with pytest.raises(CatalogError):
        validate(value)


def test_published_schema_matches_runtime_contracts():
    assert read_json(ROOT / "configs/system/contracts_v1.schema.json") == schema_document()


def test_all_33_identities_and_three_independent_capability_levels():
    config = read_json(ROOT / "configs/system/catalog_v1.json")
    registry = build_registry(ROOT, config)
    assert registry["method_counts"] == {
        "observational": 23, "generative": 4, "zero_watermark": 1, "pending": 5}
    assert len({m["literature_id"] for m in registry["methods"]}) == 33
    methods = {m["id"]: m for m in registry["methods"]}
    assert methods["TableMark"]["configuration_capabilities"][0]["codeword_bits"] == "16"
    assert methods["TIN"]["system_support"]["embed"] == "not_implemented"
    assert methods["AK"]["system_support"]["evaluate_registered_input"] == "not_implemented"
    assert check_compatibility(registry, "AK", "inspect", "daily_2024", "daily_mhw")["compatible"]
    assert not check_compatibility(registry, "MUSE", "import_results", "daily_2024")["compatible"]
    assert not check_compatibility(registry, "AK", "inspect", "weekly_2022", "daily_mhw")["compatible"]
    assert not check_compatibility(registry, "AK", "evaluate", "daily_2024")["compatible"]
    assert not check_compatibility(registry, "AK", "inspect", "unknown.nc")["compatible"]


def test_import_is_idempotent_and_preserves_failed_rows_and_csv_values(tmp_path):
    batch = observation_fixture(tmp_path)
    store = tmp_path / "catalog"
    config = {"batches": [batch]}
    assert import_batch(tmp_path, store, batch, config)["added_rows"] == 1
    imported = list(iter_records(store))
    assert imported[0]["raw"]["detected"] == "False"
    assert imported[0]["raw"]["blank"] == ""
    assert imported[0]["raw"]["detail"] == "quoted,\nmultiline scientific evidence"
    assert imported[0]["run_status"] == "imported"
    assert imported[0]["denominator"]["null_families"] == "20"
    before = sha256(store / "batches/v13/manifest.json")
    assert import_batch(tmp_path, store, batch, config)["added_rows"] == 0
    assert before == sha256(store / "batches/v13/manifest.json")
    assert historical_counts(store)["observational_draw_references"] == 1


@pytest.mark.parametrize("mutated", ["results/v13/all_trials.csv", "configs/v13.json",
                                    "results/draw0/metadata.json"])
def test_changed_source_cannot_reuse_same_catalog(tmp_path, mutated):
    batch = observation_fixture(tmp_path)
    store = tmp_path / "catalog"
    import_batch(tmp_path, store, batch, {"batches": [batch]})
    before = sha256(store / "batches/v13/records.jsonl")
    with (tmp_path / mutated).open("a") as handle:
        handle.write("\n")
    with pytest.raises(CatalogError, match="source_or_catalog_changed"):
        import_batch(tmp_path, store, batch, {"batches": [batch]})
    assert before == sha256(store / "batches/v13/records.jsonl")


def test_catalog_corruption_is_detected(tmp_path):
    batch = observation_fixture(tmp_path)
    store = tmp_path / "catalog"
    import_batch(tmp_path, store, batch, {"batches": [batch]})
    (store / "batches/v13/records.jsonl").write_text("", encoding="utf-8")
    assert check_batch(tmp_path, store / "batches/v13")["status"] == "failed"
    with pytest.raises(CatalogError):
        import_batch(tmp_path, store, batch, {"batches": [batch]})


def test_missing_source_and_failed_import_are_not_published(tmp_path):
    batch = observation_fixture(tmp_path)
    batch["tables"].append("missing.csv")
    store = tmp_path / "catalog"
    with pytest.raises(CatalogError, match="missing_source"):
        import_batch(tmp_path, store, batch, {"batches": [batch]})
    assert not (store / "batches/v13").exists()
    assert not list((store / "batches").glob(".v13-*"))


def test_v14_references_do_not_duplicate_v13_and_distinct_draws_are_not_content_deduped(tmp_path):
    a = observation_fixture(tmp_path, task=True)
    b = observation_fixture(tmp_path, name="v14", task=True)
    config = {"batches": [a, b]}
    store = tmp_path / "catalog"
    import_batch(tmp_path, store, a, config)
    import_batch(tmp_path, store, b, config)
    assert historical_counts(store)["observational_draw_references"] == 1
    assert len(list(iter_records(store))) == 4
    compared = comparison_rows(store, branch="observational")
    assert len(compared) == 1 and compared[0]["historical_artifact_references"] == 1
    c = observation_fixture(tmp_path, name="other", artifact="results/draw1")
    import_batch(tmp_path, store, c, {"batches": [c]})
    assert historical_counts(store)["observational_draw_references"] == 2


def test_report_keeps_detection_failure_and_evidence_gap_when_science_has_no_threshold(tmp_path):
    batch = observation_fixture(tmp_path, task=True)
    name = "results/v13/purpose_comparison.csv"
    with (tmp_path / name).open() as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(constraint_status="insufficient", joint_requirement_met="",
                   requirement="continuous measurement; no operational threshold")
    put_csv(tmp_path, name, rows)
    store = tmp_path / "catalog"
    import_batch(tmp_path, store, batch, {"batches": [batch]})
    result = comparison_rows(store, branch="observational")[0]
    assert result["known_failure_rows"] == 1
    assert result["insufficient_evidence_rows"] == 1
    assert result["source_joint_not_evaluated"] == 1
    assert result["business_status"] == "not_evaluated"


def generation_fixture(root, *, shared_rows=1, wrong_array=False, wrong_source_hash=False,
                       wrong_science=False):
    previous = dict(id="v15", directory="results/v15", protocol="configs/v15.json")
    batch = dict(id="v16", directory="results/v16", protocol="configs/v16.json",
                 branch="generative", tables=["purpose_requirements.csv"],
                 documents=["selection.json"])
    put_json(root, previous["protocol"], {"version": 15})
    protocol = put_json(root, batch["protocol"], {"version": 16})
    source = "results/v15/runs/TimeWak/site-1/h8/test/r0000/result.json"
    detection = dict(marked_array_sha256="c"*64, unmarked_array_sha256="d"*64,
                     native_retained=False)
    put_json(root, source, detection)
    item = dict(source_result=source, source_result_sha256=sha256(root / source),
                marked_array_sha256="c"*64, unmarked_array_sha256="d"*64)
    if wrong_source_hash:
        item["source_result_sha256"] = "0"*64
    put_json(root, "results/v16/selection.json", {"records": [item]})
    science = "results/v16/science.json"
    put_json(root, science, {**item, "protocol_sha256": sha256(protocol),
                            "marked_array_sha256": ("f" if wrong_science else "c")*64})
    rows = [dict(method="TimeWak", site=str(i), variant="shared", index="0",
                 source_result=source, science_result=science,
                 source_array_sha256=("a" if wrong_array else "c")*64)
            for i in range(shared_rows)]
    put_csv(root, "results/v16/purpose_requirements.csv", rows)
    return batch, {"batches": [previous, batch]}


def test_timewak_sites_and_registry_variants_share_one_pair(tmp_path):
    batch, config = generation_fixture(tmp_path, shared_rows=8)
    store = tmp_path / "catalog"
    import_batch(tmp_path, store, batch, config)
    assert len(list(iter_records(store))) == 8
    assert historical_counts(store)["generative_pair_references"] == 1
    assert historical_counts(store)["new_experiments"] == 0


@pytest.mark.parametrize("wrong", ["wrong_array", "wrong_source_hash", "wrong_science"])
def test_cross_artifact_or_source_hash_mismatch_rejected(tmp_path, wrong):
    batch, config = generation_fixture(tmp_path, **{wrong: True})
    store = tmp_path / "catalog"
    with pytest.raises(CatalogError):
        import_batch(tmp_path, store, batch, config)
    assert not (store / "batches/v16").exists()


def test_source_paths_cannot_escape_repository(tmp_path):
    batch = observation_fixture(tmp_path)
    batch["protocol"] = "../outside.json"
    with pytest.raises(CatalogError, match="outside_project"):
        import_batch(tmp_path, tmp_path / "catalog", batch, {"batches": [batch]})
