"""Small standard-library IO layer. No scientific arrays or keys are loaded."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


class CatalogError(ValueError):
    """An actionable catalog, integrity, or compatibility error."""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise CatalogError(f"invalid_csv_header: {path}")
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise CatalogError(f"invalid_csv_row: {path}")
    return rows


def inside(root: Path, name: str) -> Path:
    """Require a repository-relative path and reject traversal/symlink escapes."""
    if Path(name).is_absolute():
        raise CatalogError(f"absolute_source_path: {name}")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise CatalogError(f"source_outside_project: {name}")
    return path


def source_ref(root: Path, name: str) -> dict:
    path = inside(root, name)
    if not path.is_file():
        raise CatalogError(f"missing_source: {name}")
    return {"path": name, "sha256": sha256(path), "bytes": path.stat().st_size}


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit destination directory: works when the host /tmp partition is full.
    fd, name = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True,
                      indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def verify_sources(root: Path, refs: list[dict]) -> list[dict]:
    errors = []
    for ref in refs:
        path = inside(root, ref["path"])
        if not path.is_file():
            errors.append({"path": ref["path"], "reason": "missing_source"})
        elif sha256(path) != ref["sha256"]:
            errors.append({"path": ref["path"], "reason": "source_hash_changed"})
    return errors
