"""Representation metadata gate; no POD, SVD or projection is performed."""

from __future__ import annotations

from collections.abc import Mapping

from ..io import LoadedConfig
from .report import GateResult, pass_gate, reject_gate


def validate_representation_metadata(config: LoadedConfig) -> GateResult:
    representation = config.method.get("representation")
    if not isinstance(representation, Mapping):
        return reject_gate("representation", "Representation metadata is missing.", ("evaluator identity", "threshold metadata", "certificate metadata"))
    checks = ("evaluator identity", "threshold metadata", "certificate metadata")
    required = ("spatial_basis_id", "temporal_basis_id", "evaluator_identity", "dominant_order_margin", "kernel_residual_tolerance", "gate_ids")
    missing = tuple(key for key in required if not representation.get(key))
    if missing:
        return reject_gate("representation", "Representation metadata is incomplete.", checks, details={"missing": missing})
    gates = tuple(representation.get("gate_ids", ()))
    if not {"Dproj", "Dsv", "Dspec"}.issubset(set(gates)):
        return reject_gate("representation", "Required representation gate identities are missing.", checks)
    if representation.get("evaluation_enabled") is not False:
        return reject_gate("representation", "Representation evaluation is not disabled.", checks)
    return pass_gate("representation", "Representation evaluator, thresholds and certificate references are declared; numerical evaluation remains blocked.", checks, details={"evaluator_identity": representation["evaluator_identity"], "evaluation": "disabled"})


__all__ = ["validate_representation_metadata"]
