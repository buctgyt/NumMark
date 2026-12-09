"""Validation, explicit native identity and exact engineering replay checks."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

from .common import CatalogError, atomic_json, canonical, digest, read_json, sha256
from .contracts import record


class ReplayError(CatalogError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def require(condition, code, detail):
    if not condition:
        raise ReplayError(code, detail)


def array_hash(array):
    import numpy as np
    return digest(np.ascontiguousarray(array).tobytes())


def legacy(root: Path, name: str):
    """Import definitions only; never invoke a research script's main/run."""
    for folder in (root / "scripts/rp1", root / "src",
                   root / "downstream/sdeim_python/src"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return importlib.import_module(name)


def arrays(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as values:
        return {key: values[key].copy() for key in values.files}


def exact_array(actual, expected, label):
    import numpy as np
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape and actual.dtype == expected.dtype,
            "replay_mismatch", f"{label}: shape/dtype")
    same = (np.array_equal(actual, expected, equal_nan=True)
            if actual.dtype.kind in "fc" else np.array_equal(actual, expected))
    require(same, "replay_mismatch", label)
    return {"name": label, "status": "exact", "shape": list(actual.shape),
            "dtype": str(actual.dtype), "array_sha256": array_hash(actual)}


def exact_json(actual, expected, label):
    require(canonical(actual) == canonical(expected), "replay_mismatch", label)
    return {"name": label, "status": "exact"}


def engineering_json(actual, expected, label, *, absolute_tolerance):
    """Compare floats only under an explicitly registered engineering rule."""
    import math
    require(math.isfinite(absolute_tolerance) and absolute_tolerance >= 0,
            "invalid_engineering_tolerance", label)
    errors = []

    def compare(a, b, location):
        if isinstance(b, dict):
            require(isinstance(a, dict) and set(a) == set(b), "replay_mismatch", location)
            for key in b:
                compare(a[key], b[key], location+"."+key)
        elif isinstance(b, list):
            require(isinstance(a, list) and len(a) == len(b), "replay_mismatch", location)
            for i, (x, y) in enumerate(zip(a, b)):
                compare(x, y, f"{location}[{i}]")
        elif isinstance(b, float):
            require(isinstance(a, float) and math.isfinite(a) and math.isfinite(b),
                    "replay_mismatch", location)
            error = abs(a-b)
            require(error <= absolute_tolerance, "replay_mismatch",
                    f"{location}: difference {error} > {absolute_tolerance}")
            if error:
                errors.append({"field": location, "actual": a, "expected": b, "absolute_error": error})
        else:
            require(type(a) is type(b) and a == b, "replay_mismatch", location)
    compare(actual, expected, label)
    return {"name": label, "status": "within_registered_engineering_tolerance" if errors else "exact",
            "absolute_tolerance": absolute_tolerance, "relative_tolerance": 0,
            "max_absolute_error": max((e["absolute_error"] for e in errors), default=0),
            "nonexact_floats": errors, "scientific_acceptance_rule": False}


def scientific_units(units):
    require(units in ("degree_Celsius", "degC", "degCelsius", "degrees_C"),
            "unknown_units", str(units))


def validate_daily(dates, raw, scale, units, year, *, preceding=84, following=31):
    import numpy as np
    scientific_units(units)
    require(raw.dtype == np.int16 and raw.ndim == 2 and raw.shape[0] == len(dates),
            "invalid_native_encoding", "daily int16 [day, cell] required")
    require(np.isfinite(scale) and scale > 0, "invalid_scale", str(scale))
    dates = np.asarray(dates, dtype="datetime64[D]")
    require(not np.isnat(dates).any() and len(dates) > 0, "invalid_dates", "empty/NaT")
    require(np.all(np.diff(dates) == np.timedelta64(1, "D")),
            "noncontinuous_dates", "daily order/gaps")
    score = (dates >= np.datetime64(f"{year}-01-01")) & (dates < np.datetime64(f"{year+1}-01-01"))
    positions = np.flatnonzero(score)
    expected_days = int((np.datetime64(f"{year+1}-01-01") -
                         np.datetime64(f"{year}-01-01")) / np.timedelta64(1, "D"))
    require(len(positions) == expected_days, "insufficient_context", "full score year required")
    require(positions[0] >= preceding and len(dates)-positions[-1]-1 >= following,
            "insufficient_context", f"need {preceding} preceding / {following} following days")
    require(not np.any(raw == -32768), "missing_native_values", "fill values cannot be interpolated")
    return score


def materialize_difference(root, folder, original):
    """Use the original sparse-array reader after checking structure explicitly."""
    import numpy as np
    values = arrays(folder / "candidate.npz")
    require(set(values) == {"indices", "delta", "shape", "original_sha256", "marked_sha256"},
            "invalid_difference_record", str(folder))
    ix = values["indices"]
    require(ix.ndim == 1 and ix.dtype.kind in "ui" and values["delta"].shape == ix.shape,
            "invalid_difference_record", "indices/delta")
    require(np.all(ix < original.size) and np.all(np.diff(ix.astype(np.int64)) > 0),
            "invalid_difference_record", "unordered/duplicate/out-of-range indices")
    require(tuple(values["shape"]) == original.shape
            and str(values["original_sha256"]) == array_hash(original),
            "original_identity_mismatch", str(folder))
    result = legacy(root, "run_expanded_panel_v9").load_candidate(folder, original)
    require(array_hash(result) == read_json(folder / "metadata.json")["packed_sha256"],
            "artifact_identity_mismatch", str(folder))
    return result


def save_native(folder, name, raw):
    import numpy as np
    target = folder / f"{name}.npy"
    np.save(target, raw, allow_pickle=False)
    loaded = np.load(target, allow_pickle=False)
    check = exact_array(loaded, raw, f"{name}:save_readback")
    return loaded, check


def write_dataset(folder, case, *, original, candidate, dates, coordinates,
                  score, scale, branch, context=None):
    import numpy as np
    mapping = {"dates": dates, "score_mask": score, **coordinates}
    np.savez_compressed(folder / "mapping.npz", **mapping)
    identities = {name: array_hash(value) for name, value in mapping.items()}
    spec = record(
        "DatasetSpec", case["dataset"], branch=branch,
        product_version=case["product_version"], units=case["units"],
        encoding={"dtype": "int16", "scale_factor": scale, "add_offset": 0,
                  "save_format": "npy", "new_input_support": False},
        coordinates={"mapping_file": "mapping.npz", "array_hashes": identities,
                     "grid_flat_indices_preserved": branch != "generative"},
        time={"start": str(dates[0]), "end": str(dates[-1]), "score_year": case["year"],
              "scored_times": int(score.sum()), **(context or {})},
        mask={"source": "registered ocean indices / fixed sites",
              "mapping_file": "mapping.npz", "identity": identities},
        native_mapping={"array_layout": case["array_layout"],
                        "science": "float64(native) * exact source scale; no rounding/clipping",
                        "index_mapping": "mapping.npz"},
        file_hashes={d["path"]: d["sha256"] for d in case["dependencies"]},
        array_hashes={"original": array_hash(original), "candidate": array_hash(candidate)},
        support_status="registered_input_replay_only", sources=case["protocols"],
        gaps=["Arbitrary new input is not supported"],
    )
    atomic_json(folder / "dataset.json", spec)
    artifact = record(
        "ArtifactRef", f"{branch}:native:{array_hash(candidate)}", branch=branch,
        locations=["candidate.npy"], array_hashes=spec["array_hashes"],
        file_hashes={"candidate.npy": sha256(folder / "candidate.npy"),
                     "mapping.npz": sha256(folder / "mapping.npz")},
        parents=[f"{branch}:original:{array_hash(original)}"],
        dependencies=case["dependencies"], verification_scope="materialized native array saved/read back",
        gaps=["This is a native-array evaluation artifact, not a stage-B NetCDF release"],
    )
    atomic_json(folder / "artifact.json", artifact)
    return artifact["id"]


def support_id(value):
    return "support:" + digest(canonical(value))


def evaluation_records(folder, root, case, metrics, entries, artifact_id):
    from .common import sha256
    metric_path = folder / "metrics.json"
    atomic_json(metric_path, metrics)
    metric_hash = sha256(metric_path)
    result = []
    for entry in entries:
        support = entry["support"]
        identifier = f"{case['id']}:{entry['id']}"
        result.append(record(
            "EvaluationRecord", identifier, source_key=identifier,
            source_file=str(metric_path.relative_to(root)), source_sha256=metric_hash,
            source_row=1, source_protocols=case["protocols"], table="computed_metrics",
            method=case["method"], branch=case["branch"], artifact_id=artifact_id,
            experiment_id=case["historical_experiment_id"],
            support_set_id=support_id(support), value=entry["value"], units=entry["units"],
            numerator=entry.get("numerator", {}), denominator=entry.get("denominator", {}),
            independent_unit=case["independent_unit"], interval={"status": "not_estimated_for_replay"},
            run_status="computed", requirement_status="not_evaluated", raw=entry,
            sources=case["protocols"],
            gaps=["Engineering replay agreement is not scientific or business acceptance"],
        ))
    atomic_json(folder / "evaluations.json", result)
    return result


def task_card(folder, case, *, context, references, support, units, cuda=False):
    value = record(
        "TaskSpec", case["id"], branch=case["branch"],
        definition_sources=case["protocols"], input_structure=case["array_layout"],
        context=context, reference_or_model=references, scoring_support=support, units=units,
        resources={"cuda_required_for_neural_inference": cuda},
        execution_status="registered_input_replay", sources=case["protocols"],
        gaps=["The checked representative does not validate every method/configuration"],
    )
    atomic_json(folder / "task.json", value)
