"""CSV numeric-column and NPZ array adapters; protect all unselected fields."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import Incompatible, resolve, sha256


@dataclass
class Dataset:
    config: dict
    values: np.ndarray
    metadata: dict
    source: Path
    source_hash: str
    raw: object

    @property
    def suffix(self):
        return ".csv" if self.config["kind"] == "csv" else ".npz"

    def save(self, values, path):
        values = np.asarray(values, float)
        if values.shape != self.values.shape or not np.isfinite(values).all():
            raise ValueError("Candidate must preserve shape and finite support")
        encoding = self.config.get("encoding", {})
        scale = np.asarray(encoding.get("scale", 1.), float)
        offset = np.asarray(encoding.get("offset", 0.), float)
        dtype = np.dtype(encoding.get("dtype", "float64"))
        if dtype.kind not in "if" or np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError("Invalid serialization encoding")
        stored = (values - offset) / scale
        if dtype.kind == "i":
            stored = np.rint(stored)
            limits = np.iinfo(dtype)
            if np.any((stored < limits.min) | (stored > limits.max)):
                raise ValueError("Serialization overflow; no clipping")
        stored = stored.astype(dtype)
        if not np.isfinite(stored).all():
            raise ValueError("Serialization produced nonfinite values")
        path = Path(path)
        if self.config["kind"] == "npz":
            arrays = dict(self.raw)
            arrays[self.config.get("value_key", "values")] = stored
            with path.open("xb") as f:
                np.savez_compressed(f, **arrays)
        else:
            # CSV always contains physical values. Integer quantum is encoded
            # by explicit scale, not by silently changing the field's units.
            physical = stored.astype(float) * scale + offset
            fields, rows = self.raw
            with path.open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for row, numeric in zip(rows, physical):
                    out = dict(row)
                    for col, value in zip(self.config["columns"], numeric):
                        out[col] = format(float(value), ".17g")
                    writer.writerow(out)

    def read_candidate(self, path):
        candidate = load_dataset(self.config, source_override=path)
        if candidate.values.shape != self.values.shape:
            raise ValueError("Roundtrip shape mismatch")
        if self.config["kind"] == "npz":
            key = self.config.get("value_key", "values")
            if set(candidate.raw) != set(self.raw):
                raise ValueError("Roundtrip metadata keys changed")
            for k in self.raw:
                if k != key and not arrays_equal(candidate.raw[k], self.raw[k]):
                    raise ValueError(f"Protected metadata changed: {k}")
        else:
            fields, rows = self.raw
            other_fields, other_rows = candidate.raw
            protected = set(fields) - set(self.config["columns"])
            if fields != other_fields or len(rows) != len(other_rows):
                raise ValueError("CSV schema/record count changed")
            if any(a[c] != b[c] for a, b in zip(rows, other_rows) for c in protected):
                raise ValueError("Protected CSV column changed")
        return candidate.values


def arrays_equal(a, b):
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def load_dataset(config, source_override=None):
    path = Path(source_override) if source_override is not None else resolve(config["path"])
    kind = config["kind"]
    if kind == "npz":
        with np.load(path, allow_pickle=False) as f:
            raw = {k: f[k] for k in f.files}
        key = config.get("value_key", "values")
        encoding = config.get("encoding", {})
        scale = np.asarray(encoding.get("scale", 1.), float)
        offset = np.asarray(encoding.get("offset", 0.), float)
        if np.any(scale <= 0) or not np.isfinite(scale).all() or not np.isfinite(offset).all():
            raise ValueError("Invalid encoding scale/offset")
        values = raw[key].astype(float) * scale + offset
        metadata = {k: v for k, v in raw.items() if k != key}
    elif kind == "csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = list(reader)
        columns = config["columns"]
        reserved = {config.get(k) for k in ("label_column", "id_column", "split_column")}
        reserved.update(config.get("protected_columns", []))
        if not fields or len(set(fields)) != len(fields) or not rows:
            raise ValueError("Nonempty CSV with unique field names required")
        if not columns or len(set(columns)) != len(columns) or reserved.intersection(columns):
            raise ValueError("Editable columns overlap protected columns or are duplicated")
        values = np.asarray([[float(r[c]) for c in columns] for r in rows], float)
        metadata = {"column_ids": np.asarray(columns)}
        for option, name in (("id_column", "row_ids"), ("label_column", "labels"),
                             ("split_column", "split")):
            if option in config:
                metadata[name] = np.asarray([r[config[option]] for r in rows])
        context = config.get("task_context", {})
        names = context.get("numeric", []) + context.get("categorical", [])
        forbidden = set(columns) | {config.get(k) for k in ("id_column", "label_column", "split_column")}
        if len(set(names)) != len(names) or forbidden.intersection(names):
            raise ValueError("Task context must be protected predictors, not labels/IDs/editable columns")
        for kind, dtype in (("numeric", float), ("categorical", str)):
            cols = context.get(kind, [])
            if cols:
                metadata["task_" + kind] = np.asarray([[r[c] for c in cols] for r in rows], dtype=dtype)
                metadata["task_" + kind + "_names"] = np.asarray(cols)
        if "task_numeric" in metadata and not np.isfinite(metadata["task_numeric"]).all():
            raise ValueError("Nonfinite protected numeric predictor")
        raw = (fields, rows)
    else:
        raise Incompatible(f"Unimplemented dataset format: {kind}")
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise Incompatible("v1 requires a nonempty finite 2D numeric matrix; preselect valid cells explicitly")
    if "row_ids" not in metadata:
        if config.get("row_identity") != "position":
            raise ValueError("Provide row_ids or explicitly register positional identity")
        metadata["row_ids"] = np.arange(len(values)).astype(str)
    if len(metadata["row_ids"]) != len(values) or len(np.unique(metadata["row_ids"])) != len(values):
        raise ValueError("Unique aligned row identities required")
    if "column_ids" not in metadata:
        metadata["column_ids"] = np.arange(values.shape[1]).astype(str)
    if len(metadata["column_ids"]) != values.shape[1] or len(np.unique(metadata["column_ids"])) != values.shape[1]:
        raise ValueError("Unique aligned column identities required")
    for name in ("labels", "split"):
        if name in metadata and metadata[name].shape != (len(values),):
            raise ValueError(f"Unaligned {name}")
    values.setflags(write=False)
    return Dataset(config, values, metadata, path.resolve(), sha256(path), raw)
