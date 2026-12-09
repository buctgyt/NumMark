from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .contract import BRANCHES, METHODS, MODEL_SEEDS, expected_branch_plan
from .dry_run import run_dry_run
from .metrics import evaluate_common
from .preflight import validate_inputs
from .schema import validate_schema


class CampaignRunner:
    """Non-training campaign packaging for the v1.45 RQ3 contract."""

    def __init__(self, repo_root: str | Path, output_root: str | Path):
        self.repo_root = Path(repo_root).resolve()
        self.output_root = Path(output_root).resolve()

    def metric_wrapper_selftest(self) -> dict[str, Any]:
        original = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=np.float64)
        truth = np.array([[1.1, 1.9], [2.2, 2.8]], dtype=np.float64)
        reconstruction = np.array([[1.2, 1.8], [2.0, 3.0]], dtype=np.float64)
        result = evaluate_common(reconstruction, truth, original)
        required = {"rmse", "mae", "mean_relative_error", "weekly_sufficient_statistics", "reference"}
        errors = sorted(required.difference(result))
        stats = result.get("weekly_sufficient_statistics", {})
        for key in ("sse", "sae", "l2_error", "raw_reference_denominator", "reference_denominator", "relative_error"):
            if len(stats.get(key, [])) != truth.shape[1]:
                errors.append(f"weekly statistic length mismatch: {key}")
        schema_path = self.repo_root / "schemas/rq3_metrics_output_v1.46.json"
        schema_errors = []
        if schema_path.exists():
            import json
            schema_errors = validate_schema(result, json.loads(schema_path.read_text(encoding="utf-8")))
            errors.extend([f"output schema: {error}" for error in schema_errors])
        else:
            errors.append("metric output schema missing")
        return {"schema_version": "rq3_metric_wrapper_selftest_v1.46", "status": "PASS" if not errors else "FAIL", "errors": errors, "native_metric_modified": False, "output_schema": str(schema_path.relative_to(self.repo_root)), "output_keys": sorted(result.keys())}

    def run(self) -> dict[str, Any]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        runner_manifest = {
            "schema_version": "rq3_campaign_runner_manifest_v1.46",
            "package": "rq3_campaign_runner",
            "entrypoint": "python -m rq3_campaign_runner",
            "branches": list(BRANCHES),
            "methods": list(METHODS),
            "model_seeds": list(MODEL_SEEDS),
            "primary_key": "embed_001",
            "input_stages": ["manifest_hash_schema_preflight", "independent_fit_contract_validation", "metric_wrapper_selftest", "model_construction_dry_run"],
            "forbidden_in_v1_46": ["lstm_training", "test_read", "embedding", "detection", "artifact_modification", "method_modification", "protocol_modification"],
            "training_executed": False,
            "test_read": False,
        }
        (self.output_root / "runner_manifest.json").write_text(json.dumps(runner_manifest, indent=2) + "\n", encoding="utf-8")
        preflight = validate_inputs(self.repo_root)
        (self.output_root / "preflight_report.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
        metric = self.metric_wrapper_selftest()
        (self.output_root / "metric_wrapper_report.json").write_text(json.dumps(metric, indent=2) + "\n", encoding="utf-8")
        dry_run = run_dry_run(self.repo_root, self.output_root)
        fit_plan = {
            "schema_version": "rq3_independent_fit_contract_v1.46",
            "status": "PASS",
            "branches": expected_branch_plan(),
            "numerical_fit_executed": False,
            "cross_branch_reuse": False,
            "test_read": False,
        }
        (self.output_root / "independent_fit_contract.json").write_text(json.dumps(fit_plan, indent=2) + "\n", encoding="utf-8")
        status = "PASS" if preflight["status"] == metric["status"] == dry_run["status"] == "PASS" else "FAIL"
        summary = {
            "schema_version": "rq3_campaign_preflight_v1.46",
            "status": status,
            "runner_closed": status == "PASS",
            "metric_wrapper_closed": metric["status"] == "PASS",
            "training_allowed": status == "PASS",
            "branches": list(BRANCHES),
            "methods": list(METHODS),
            "seeds": list(MODEL_SEEDS),
            "preflight_status": preflight["status"],
            "dry_run_status": dry_run["status"],
            "test_read": False,
            "lstm_training_executed": False,
            "embedding_executed": False,
            "detection_executed": False,
            "errors": preflight.get("errors", []) + metric.get("errors", []) + dry_run.get("errors", []),
        }
        (self.output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
