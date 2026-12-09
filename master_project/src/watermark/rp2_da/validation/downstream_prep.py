"""Downstream preparation gate; no training, prediction or JVP is performed."""

from __future__ import annotations

from collections.abc import Mapping

from ..io import LoadedConfig, WORKFLOW_ID
from .report import GateResult, pass_gate, reject_gate


def validate_downstream_metadata(config: LoadedConfig) -> GateResult:
    task = config.method.get("task_objective")
    if not isinstance(task, Mapping):
        return reject_gate("downstream_prep", "Task/teacher metadata is missing.", ("teacher scope", "workflow identity", "endpoint metadata"))
    checks = ("teacher scope", "workflow identity", "endpoint metadata")
    if config.method.get("workflow_id") != WORKFLOW_ID or config.experiment_lock.get("workflow_id") != WORKFLOW_ID:
        return reject_gate("downstream_prep", "Workflow identity mismatch.", checks)
    teacher_ids = tuple(task.get("teacher_ids", ()))
    if teacher_ids != ("teacher_90", "teacher_91", "teacher_92", "teacher_93", "teacher_94") or task.get("teacher_scope") != "Original Train full scope":
        return reject_gate("downstream_prep", "Teacher scope does not match the locked full-Train declaration.", checks)
    endpoint = config.method.get("primary_endpoint")
    if endpoint != "paired S-DEIM mean reconstruction-error equivalence":
        return reject_gate("downstream_prep", "Primary endpoint metadata mismatch.", checks)
    if config.method.get("lstm") is not False or config.phase1.get("allow_lstm") is not False:
        return reject_gate("downstream_prep", "Model execution is not disabled.", checks)
    return pass_gate("downstream_prep", "Teacher, workflow and endpoint metadata are consistent; training, prediction and JVP remain blocked.", checks, details={"workflow_id": WORKFLOW_ID, "teacher_count": 5, "execution": "disabled"})


__all__ = ["validate_downstream_metadata"]
