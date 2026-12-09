"""Serialization/read-back metadata gate; no serialization is performed."""

from __future__ import annotations

from collections.abc import Mapping

from ..io import LoadedConfig
from .report import GateResult, pass_gate, reject_gate


def validate_serialization_metadata(config: LoadedConfig) -> GateResult:
    physical = config.method.get("physical_budget")
    if not isinstance(physical, Mapping):
        return reject_gate("serialization", "Physical/read-back metadata is missing.", ("dtype metadata", "read-back contract metadata"))
    checks = ("dtype metadata", "read-back contract metadata")
    if config.method.get("precision") != "float64" or physical.get("readback_precision") != "float64":
        return reject_gate("serialization", "RP2 construction/read-back precision is not float64.", checks)
    if config.method.get("result_creation") is not False:
        return reject_gate("serialization", "Result creation is not disabled.", checks)
    return pass_gate("serialization", "Float64 dtype and read-back contract metadata are present; actual serialization remains blocked.", checks, details={"precision": "float64", "serialization": "disabled"})


__all__ = ["validate_serialization_metadata"]
