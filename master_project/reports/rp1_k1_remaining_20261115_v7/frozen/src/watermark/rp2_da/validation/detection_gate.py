"""Detection metadata gate; no payload decoding or detection is performed."""

from __future__ import annotations

from collections.abc import Mapping

from ..io import LoadedConfig
from .report import GateResult, blocked_gate, pass_gate, reject_gate


def validate_detection_metadata(config: LoadedConfig) -> GateResult:
    payload = config.method.get("payload")
    if not isinstance(payload, Mapping):
        return reject_gate("detection", "Payload metadata is missing.", ("payload metadata",))
    checks = ("evaluator identity", "payload metadata", "detector configuration metadata")
    required = ("payload_id", "public_frame_id", "detector_semantics", "crc_name", "coded_bits", "repetition")
    missing = tuple(key for key in required if not payload.get(key))
    if missing:
        return reject_gate("detection", "Detection metadata is incomplete.", checks, details={"missing": missing})
    if config.method.get("detection") is not False:
        return reject_gate("detection", "Detection execution is not disabled.", checks)
    return pass_gate(
        "detection",
        "Payload and detector identities are declared; actual detection remains blocked.",
        checks,
        details={"payload_id": payload["payload_id"], "public_frame_id": payload["public_frame_id"], "execution": "disabled"},
    )


__all__ = ["validate_detection_metadata"]
