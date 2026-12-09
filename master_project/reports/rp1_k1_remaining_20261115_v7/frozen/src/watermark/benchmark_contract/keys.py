"""Manifest-key derivation and non-secret audit records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from SciWaterBench.owb.keys import manifest_key


def read_hex_root(path: Path) -> bytes:
    raw = path.read_bytes().strip()
    try:
        value = bytes.fromhex(raw.decode("ascii"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("external root must be ASCII hexadecimal") from exc
    if len(value) != 32:
        raise ValueError("external root must decode to 256 bits")
    return value


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def key_derivation_artifact(manifest: dict, root: bytes, root_source: str) -> dict:
    panel = manifest["key_panel"]
    rows = []
    for key_id in panel["embedding_key_ids"] + panel["wrong_key_ids"]:
        key = manifest_key(root, key_id)
        rows.append({"key_id": key_id, "role": "embedding" if key_id.startswith("embed_") else "wrong_key",
                     "derived_key_sha256": digest(key)})
    return {
        "artifact_version": "1.37",
        "status": "DERIVATION_VERIFIED_NO_SECRET_MATERIAL",
        "algorithm": "HKDF-SHA256-RFC5869",
        "salt": "RFC5869 default zero salt (32 zero bytes)",
        "info_labels": "UTF-8 labels embed/<id> and wrong/<id>",
        "root_source": root_source,
        "root_sha256": digest(root),
        "manifest_derivation_text": panel["derivation"],
        "key_length_bits": panel["key_length_bits"],
        "keys": rows,
        "secret_material_recorded": False,
        "artifact_hash_scope": "canonical JSON before artifact_sha256 field is added",
        "embedding_detection_contract": "same derived key map is supplied to both registered benchmark call sites; native keyless methods retain their declared keyless behavior",
    }


def canonical_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()

