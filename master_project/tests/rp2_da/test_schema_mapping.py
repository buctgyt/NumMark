from __future__ import annotations

import json
from pathlib import Path

from src.watermark.rp2_da.io import CONFIG_NAMES, _read_declared_config
from src.watermark.rp2_da.schema_mapping import validate_runtime_mapping

ROOT = Path(__file__).parents[2]
CONFIG_ROOT = ROOT / "configs" / "rp2_da"


def test_runtime_config_mapping_is_unified() -> None:
    configs = {name: _read_declared_config(CONFIG_ROOT, name) for name in CONFIG_NAMES}
    report = validate_runtime_mapping(configs)
    assert report["status"] == "PASS", report
    assert report["component_schema_misapplication"] is False
    assert all(row["status"] == "PASS" for row in report["rows"])


def test_mapping_manifest_matches_runtime_documents() -> None:
    manifest = json.loads((ROOT / "schemas/rp2_da/config_binding_manifest.json").read_text())
    assert manifest["whole_file_schema"] == "schemas/rp2_da/runtime_config.schema.json"
    assert {row["config"] for row in manifest["bindings"]} == set(CONFIG_NAMES)
