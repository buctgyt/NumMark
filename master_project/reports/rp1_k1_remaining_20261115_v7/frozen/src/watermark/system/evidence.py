"""Immutable evidence imports with original rows, protocols and repeat identity.

Import verifies source bytes and recorded cross-document array identities. It
does not recompute native arrays or run a scientific/detection algorithm.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .common import (CatalogError, atomic_json, canonical, csv_rows, digest, inside,
                     read_json, sha256, verify_sources)
from .contracts import record


class SourceReader:
    def __init__(self, root: Path, stage: Path):
        self.root, self.stage = root, stage
        self.refs = {}
        self.cache = {}

    def read(self, name: str, *, expected=None, snapshot=False) -> bytes:
        if name not in self.cache:
            path = inside(self.root, name)
            if not path.is_file():
                raise CatalogError(f"missing_source: {name}")
            data = path.read_bytes()
            self.cache[name] = data
            self.refs[name] = {"path": name, "sha256": digest(data), "bytes": len(data)}
        data = self.cache[name]
        if expected and self.refs[name]["sha256"] != expected:
            raise CatalogError(f"source_hash_mismatch: {name}")
        if snapshot:
            destination = self.stage / "raw" / self.refs[name]["sha256"]
            if not destination.exists():
                destination.write_bytes(data)
            self.refs[name]["snapshot"] = str(destination.relative_to(self.stage))
        return data

    def json(self, name: str, *, expected=None, snapshot=False):
        return json.loads(self.read(name, expected=expected, snapshot=snapshot))


def evidence_status(raw: dict) -> str:
    """Only translate explicit original outcomes; never infer a new threshold."""
    if raw.get("joint_requirement_met") == "True":
        return "met"
    if raw.get("joint_requirement_met") == "False":
        # Keep known failures even if another necessary condition is unknown.
        known_failure = (raw.get("detected") == "False" or
                         raw.get("constraint_status") == "not_met")
        if raw.get("constraint_status") == "insufficient" and not known_failure:
            return "insufficient_evidence"
        return "not_met"
    return "not_evaluated"


def make_evidence(batch: dict, name: str, row_number: int, raw: dict, reader: SourceReader,
                  protocols: list[dict], *, artifact=None, experiment=None) -> dict:
    source = reader.refs[name]
    key = f"{name}#row={row_number}"
    # Source row is a data-row ordinal, not a physical line number (CSV can quote newlines).
    identifier = digest(canonical([key, source["sha256"]]))
    method = raw.get("method") or batch.get("method")
    numerator = {k: v for k, v in raw.items()
                 if k in ("k", "detected", "positive", "negative_accepted",
                          "scientific_met", "observed_joint_met")}
    denominator = {k: v for k, v in raw.items()
                   if k in ("n", "repeats", "null_families", "MHW_values", "DHW_values",
                            "scored_cells", "valid_tables", "n_tables")}
    intervals = {k: v for k, v in raw.items()
                 if any(part in k for part in ("CP95", "CI95", "upper95", "interval",
                                               "uncertainty"))}
    # Units/metrics are not guessed from names. Exact original columns and the
    # original protocol remain the authority until S2 typed metric adapters.
    return record(
        "EvaluationRecord", identifier, source_key=key, source_file=name,
        source_sha256=source["sha256"], source_row=row_number, source_protocols=protocols,
        table=Path(name).name, method=method, branch=batch["branch"],
        artifact_id=artifact, experiment_id=experiment, support_set_id=None,
        value=raw.copy(), units={"status": "original_columns_and_protocol"},
        numerator=numerator, denominator=denominator,
        independent_unit=("source_result pair; shared across sites/variants/tasks"
                          if batch["branch"] == "generative" else
                          "source-defined; imported row is not an independent repeat"),
        interval=intervals, run_status="imported", requirement_status=evidence_status(raw),
        raw=raw, sources=[source],
        gaps=["Typed metric units/support sets not yet resolved; original protocol retained"],
    )


def observation_identity(raw: dict, reader: SourceReader, artifacts: dict):
    name = raw.get("artifact_path")
    if not name:
        return None, None
    metadata_path = f"{name}/metadata.json"
    metadata = reader.json(metadata_path)
    packed = metadata.get("packed_sha256")
    if not packed:
        raise CatalogError(f"missing_native_array_identity: {metadata_path}")
    artifact_id = f"observational:packed:{packed}"
    candidate = f"{name}/candidate.npz"
    if artifact_id not in artifacts:
        artifacts[artifact_id] = record(
            "ArtifactRef", artifact_id, branch="observational", locations=[],
            array_hashes={"packed_sha256": packed}, file_hashes={},
            parents=[], dependencies=[],
            verification_scope="metadata bytes checked; native payload hashes recorded, not recomputed",
            gaps=["Native materialization/readback deferred to S2"],
        )
    artifact = artifacts[artifact_id]
    if candidate not in artifact["locations"]:
        artifact["locations"].append(candidate)
        artifact["file_hashes"][candidate] = metadata.get("files_sha256", {}).get("candidate.npz")
        artifact["dependencies"].append(reader.refs[metadata_path])
    return artifact_id, f"observational:{name}"


def generation_identity(name: str, reader: SourceReader, artifacts: dict, *,
                        expected=None, marked=None, unmarked=None):
    source = reader.json(name, expected=expected)
    for key, value in (("marked_array_sha256", marked), ("unmarked_array_sha256", unmarked)):
        if value and source.get(key) != value:
            raise CatalogError(f"cross_artifact_join_rejected: {name}: {key}")
    pair = {k: source[k] for k in ("marked_array_sha256", "unmarked_array_sha256")}
    artifact_id = f"generative:marked:{pair['marked_array_sha256']}"
    if artifact_id not in artifacts:
        artifacts[artifact_id] = record(
            "ArtifactRef", artifact_id, branch="generative", locations=[name],
            array_hashes=pair,
            file_hashes=({"recorded_native_file": source["native_file_sha256"]}
                         if source.get("native_file_sha256") else {}),
            parents=[f"generative:unmarked:{pair['unmarked_array_sha256']}"],
            dependencies=[reader.refs[name]],
            verification_scope="result hash and cross-document array identities checked; no array replay",
            gaps=[] if source.get("native_retained") else [
                "Native arrays not retained; frozen recipe required for materialization"],
        )
    elif name not in artifacts[artifact_id]["locations"]:
        artifacts[artifact_id]["locations"].append(name)
        artifacts[artifact_id]["dependencies"].append(reader.refs[name])
    return artifact_id, f"generative:{name}"


def check_batch(root: Path, destination: Path, *, check_sources=True) -> dict:
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file():
        raise CatalogError(f"incomplete_import: {destination}")
    manifest = read_json(manifest_path)
    errors = []
    for name, expected in manifest["outputs"].items():
        path = inside(destination, name)
        if not path.is_file() or sha256(path) != expected:
            errors.append({"path": str(path), "reason": "catalog_output_changed"})
    if check_sources:
        errors.extend(verify_sources(root, manifest["sources"]))
    return {"status": "verified" if not errors else "failed", "errors": errors,
            "batch": manifest["batch"], "rows": manifest["row_count"],
            "verification_scope": manifest["verification_scope"]}


def import_batch(root: Path, store: Path, batch: dict, config: dict) -> dict:
    destination = store / "batches" / batch["id"]
    spec_digest = digest(canonical(batch))
    if destination.exists():
        verification = check_batch(root, destination)
        old = read_json(destination / "manifest.json")
        if old["import_spec_sha256"] != spec_digest:
            raise CatalogError("import_spec_changed; use a new versioned store")
        if verification["errors"]:
            raise CatalogError(f"source_or_catalog_changed; use a new versioned store: "
                               f"{verification['errors'][:3]}")
        return {**verification, "status": "unchanged", "added_rows": 0}

    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{batch['id']}-", dir=destination.parent))
    (stage / "raw").mkdir()
    reader = SourceReader(root, stage)
    artifacts, experiment_ids, counts = {}, set(), Counter()
    try:
        reader.read(batch["protocol"], snapshot=True)
        protocols = [reader.refs[batch["protocol"]]]
        if batch["id"] in ("v14", "v16"):
            # v14 explicitly contains v13 rows; v16 links v15 detection.
            parent = next(b for b in config["batches"]
                          if b["id"] == ("v13" if batch["id"] == "v14" else "v15"))
            reader.read(parent["protocol"], snapshot=True)
            protocols.append(reader.refs[parent["protocol"]])
        for name in batch["documents"]:
            reader.read(f"{batch['directory']}/{name}", snapshot=True)

        selection = {}
        if batch["id"] == "v16":
            selection_path = f"{batch['directory']}/selection.json"
            selected = reader.json(selection_path)["records"]
            for item in selected:
                name = item["source_result"]
                identity = generation_identity(
                    name, reader, artifacts, expected=item["source_result_sha256"],
                    marked=item["marked_array_sha256"], unmarked=item["unmarked_array_sha256"])
                if name in selection:
                    raise CatalogError(f"duplicate_selected_pair: {name}")
                selection[name] = (item, identity)
                experiment_ids.add(identity[1])

        with (stage / "records.jsonl").open("w", encoding="utf-8") as handle:
            def append(name, number, raw, identity=(None, None)):
                entry = make_evidence(batch, name, number, raw, reader, protocols,
                                      artifact=identity[0], experiment=identity[1])
                handle.write(canonical(entry).decode("utf-8") + "\n")
                counts[Path(name).name] += 1

            for table in batch["tables"]:
                name = f"{batch['directory']}/{table}"
                reader.read(name, snapshot=True)
                # Parse the exact saved bytes, avoiding a hash/read race.
                snapshot = stage / reader.refs[name]["snapshot"]
                for number, raw in enumerate(csv_rows(snapshot), 1):
                    identity = (None, None)
                    if raw.get("artifact_path"):
                        identity = observation_identity(raw, reader, artifacts)
                    if batch["id"] == "v15" and table == "test_scores.csv":
                        result = (f"{batch['directory']}/runs/{raw['method']}/site{raw['site']}/"
                                  f"{raw['setting']}/test/r{int(raw['index']):04d}/result.json")
                        identity = generation_identity(result, reader, artifacts)
                        experiment_ids.add(identity[1])
                    if batch["id"] == "v16" and raw.get("source_result"):
                        result = raw["source_result"]
                        if result not in selection:
                            raise CatalogError(f"unregistered_generation_pair: {result}")
                        item, identity = selection[result]
                        if raw.get("source_array_sha256") and (
                                raw["source_array_sha256"] != item["marked_array_sha256"]):
                            raise CatalogError(f"cross_artifact_join_rejected: {name}:{number}")
                        science_path = raw.get("science_result")
                        if science_path:
                            science = reader.json(science_path)
                            for key in ("source_result", "source_result_sha256",
                                        "marked_array_sha256", "unmarked_array_sha256"):
                                if science.get(key) != item[key]:
                                    raise CatalogError(f"science_identity_mismatch: {science_path}:{key}")
                            if science.get("protocol_sha256") != protocols[0]["sha256"]:
                                raise CatalogError(f"science_protocol_mismatch: {science_path}")
                    if table == "all_trials.csv" and identity[1]:
                        experiment_ids.add(identity[1])
                    append(name, number, raw, identity)
            if batch["id"] == "v15":
                # TableMark's CSVs are aggregates; its 512 per-pair JSON records
                # retain both registries and all negative outcomes.
                files = sorted((root / batch["directory"] / "runs/TableMark").glob(
                    "site*/gap*/test/r*/result.json"))
                if not files:
                    raise CatalogError("missing_TableMark_individual_results")
                for path in files:
                    name = str(path.relative_to(root))
                    raw = reader.json(name, snapshot=True)
                    identity = generation_identity(name, reader, artifacts)
                    experiment_ids.add(identity[1])
                    append(name, 1, raw, identity)

        atomic_json(stage / "artifacts.json", list(artifacts.values()))
        atomic_json(stage / "experiment_ids.json", sorted(experiment_ids))
        run = record(
            "RunSpec", f"import:{batch['id']}:{spec_digest[:12]}", operation="import_results",
            input_versions={r["path"]: r["sha256"] for r in protocols},
            config_sha256=spec_digest, key_id=None, message_digest=None,
            randomness={"new_random_draws": 0}, comparison_group=None,
            stage="historical_import", history=[{"source_batch": batch["id"]}],
            run_status="completed", sources=protocols,
            gaps=["Import success is not detection/scientific acceptance"],
        )
        atomic_json(stage / "run.json", run)
        # Reject concurrent source edits; never publish a mixed snapshot.
        errors = verify_sources(root, list(reader.refs.values()))
        if errors:
            raise CatalogError(f"source_changed_during_import: {errors[:3]}")
        outputs = {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob("*"))
                   if p.is_file()}
        manifest = {
            "schema_version": "1.0", "batch": batch["id"], "import_spec_sha256": spec_digest,
            "row_count": sum(counts.values()), "tables": dict(counts),
            "sources": list(reader.refs.values()), "outputs": outputs,
            "historical_experiment_references": len(experiment_ids), "new_experiments": 0,
            "artifact_contents": len(artifacts),
            "verification_scope": "source bytes, source snapshots, and cross-document identities; "
                                  "native payloads and scientific metrics not recomputed",
        }
        atomic_json(stage / "manifest.json", manifest)
        # Atomic directory publication: a failed import cannot look completed.
        stage.rename(destination)
        return {"status": "imported", "batch": batch["id"],
                "added_rows": manifest["row_count"], "new_experiments": 0}
    finally:
        if stage.exists():
            shutil.rmtree(stage)  # only our unpublished temporary directory


def iter_records(store: Path, *, batch=None, method=None, table=None):
    directories = sorted((store / "batches").glob("*"))
    for directory in directories:
        if directory.name.startswith(".") or (batch and directory.name != batch):
            continue
        if not (directory / "manifest.json").is_file():
            continue
        with (directory / "records.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                entry = json.loads(line)
                if method and entry["method"] != method:
                    continue
                if table and entry["table"] != table:
                    continue
                yield entry


def historical_counts(store: Path) -> dict:
    ids = set()
    per_batch = {}
    for directory in sorted((store / "batches").glob("*")):
        if not (directory / "manifest.json").exists():
            continue
        refs = set(read_json(directory / "experiment_ids.json"))
        per_batch[directory.name] = len(refs)
        ids.update(refs)
    return {"batch_references_not_additive": per_batch,
            "observational_draw_references": sum(x.startswith("observational:") for x in ids),
            "generative_pair_references": sum(x.startswith("generative:") for x in ids),
            "new_experiments": 0,
            "interpretation": "Historical draw references, not a pooled statistical sample size; "
                              "no duplication by imported row, task, site, or registry variant"}
