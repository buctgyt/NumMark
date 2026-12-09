"""S0 contract checks and requirement aggregation, independent of algorithms.

Unknown historical metadata is explicit (null plus gaps), never inferred from a
passing engineering test. JSON Schema documents are exported from these types.
"""

from __future__ import annotations

import re

from .common import CatalogError

VERSION = "1.0"
STATUSES = ("met", "not_met", "insufficient_evidence", "not_applicable", "not_evaluated")
OPERATIONS = ("embed", "generate", "register_fingerprint", "detect",
              "verify_claim", "extract", "recover_original")

# Concrete minimum contracts for this iteration. Complex scientific metadata
# stays in versioned source documents until the S2 adapters validate it.
FIELDS = {
    "DatasetSpec": {
        "branch": "string", "product_version": "string", "units": ["string", "null"],
        "encoding": "object", "coordinates": "object", "time": "object",
        "mask": "object", "native_mapping": "object", "file_hashes": "object",
        "array_hashes": "object", "support_status": "string",
    },
    "ArtifactRef": {
        "branch": "string", "locations": "array", "array_hashes": "object",
        "file_hashes": "object", "parents": "array", "dependencies": "array",
        "verification_scope": "string",
    },
    "MethodSpec": {
        "literature_id": "string", "name": "string", "branch": "string",
        "literature": "object", "implementation_status": "string",
        "implementation_hashes": "object", "system_support": "object",
        "configuration_capabilities": "array", "adaptation_boundary": "string",
    },
    "TaskSpec": {
        "branch": "string", "definition_sources": "array", "input_structure": "string",
        "context": "object", "reference_or_model": "object", "scoring_support": "object",
        "units": "array", "resources": "object", "execution_status": "string",
    },
    "UseProfile": {
        "scenario": "string", "requirements": "array", "basis_types": "array",
        "origin_type": "string", "confirmation_status": "string",
        "proposer": ["string", "null"], "confirmed_date": ["string", "null"],
        "business_status": "string",
    },
    "RunSpec": {
        "operation": "string", "input_versions": "object", "config_sha256": "string",
        "key_id": ["string", "null"], "message_digest": ["string", "null"],
        "randomness": "object", "comparison_group": ["string", "null"],
        "stage": "string", "history": "array", "run_status": "string",
    },
    "EvaluationRecord": {
        "source_key": "string", "source_file": "string", "source_sha256": "string",
        "source_row": "integer", "source_protocols": "array", "table": "string",
        "method": ["string", "null"], "branch": "string",
        "artifact_id": ["string", "null"], "experiment_id": ["string", "null"],
        "support_set_id": ["string", "null"], "value": "object", "units": "object",
        "numerator": "object", "denominator": "object", "independent_unit": "string",
        "interval": "object", "run_status": "string", "requirement_status": "string",
        "raw": "object",
    },
}


def schema_document() -> dict:
    common = {"kind": {"type": "string"}, "id": {"type": "string", "minLength": 1},
              "schema_version": {"const": VERSION}, "sources": {"type": "array"},
              "gaps": {"type": "array"}}
    definitions = {}
    for kind, fields in FIELDS.items():
        props = {**common, **{k: {"type": t} for k, t in fields.items()}}
        props["kind"] = {"const": kind}
        definitions[kind] = {
            "type": "object", "required": list(props), "properties": props,
            "additionalProperties": False,
        }
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "urn:oisst:watermark-system:contracts:1.0",
            "oneOf": [{"$ref": f"#/$defs/{kind}"} for kind in FIELDS],
            "$defs": definitions}


def record(kind: str, identifier: str, *, sources=None, gaps=None, **fields) -> dict:
    result = dict(kind=kind, id=identifier, schema_version=VERSION,
                  sources=sources or [], gaps=gaps or [], **fields)
    validate(result)
    return result


def validate(value: dict) -> None:
    """Validate the fixed S0 shape (not a general-purpose JSON Schema engine)."""
    kind = value.get("kind")
    if kind not in FIELDS:
        raise CatalogError(f"unknown_contract: {kind}")
    schema = schema_document()["$defs"][kind]
    if set(value) != set(schema["required"]):
        raise CatalogError(f"contract_fields: {kind}: "
                           f"missing={set(schema['required']) - set(value)}, "
                           f"extra={set(value) - set(schema['required'])}")
    if value["schema_version"] != VERSION or not value["id"]:
        raise CatalogError(f"contract_version_or_id: {kind}")
    types = {"string": str, "object": dict, "array": list, "integer": int,
             "null": type(None)}
    for name, prop in schema["properties"].items():
        if "type" not in prop:
            continue
        allowed = prop["type"] if isinstance(prop["type"], list) else [prop["type"]]
        if not any(isinstance(value[name], types[t]) and
                   not (t == "integer" and isinstance(value[name], bool)) for t in allowed):
            raise CatalogError(f"contract_type: {kind}.{name}")
    if kind == "EvaluationRecord":
        if value["source_row"] < 1 or not re.fullmatch(r"[0-9a-f]{64}", value["source_sha256"]):
            raise CatalogError("invalid_evidence_identity")
        if value["requirement_status"] not in STATUSES:
            raise CatalogError("invalid_requirement_status")
    if kind == "RunSpec" and not re.fullmatch(r"[0-9a-f]{64}", value["config_sha256"]):
        raise CatalogError("invalid_config_hash")


def aggregate_requirements(requirements: list[dict], *, business=False,
                           confirmed=False) -> dict:
    """Failures take precedence; gaps remain visible; N/A never counts as pass."""
    if any(r.get("status") not in STATUSES for r in requirements):
        raise CatalogError("invalid_requirement_status")
    failures = [r["id"] for r in requirements if r["status"] == "not_met"]
    gaps = [r["id"] for r in requirements
            if r["status"] in ("insufficient_evidence", "not_evaluated")]
    applicable = [r for r in requirements if r["status"] != "not_applicable"]
    if business and not confirmed:
        status = "not_evaluated"
    elif failures:
        status = "not_met"
    elif gaps or not requirements:
        status = "insufficient_evidence"
    elif not applicable:
        status = "not_applicable"
    else:
        status = "met"
    return {"status": status, "failures": failures, "gaps": gaps}
