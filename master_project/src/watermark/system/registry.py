"""Build all 33 method identities without importing research executables."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .common import CatalogError, canonical, csv_rows, digest, read_json, source_ref
from .contracts import OPERATIONS, record

SCOPE = "configs/rp1/rp1_current_baseline_scope.json"
LITERATURE = "results/rp1_baseline_literature_v8/literature_matrix.csv"
PROGRESS = "results/rp1_boundary_validation_v14/literature_progress.csv"
CONFIGURATIONS = "results/rp1_grouped_budget_v13/configuration_comparison.csv"
GEN_CAPABILITIES = "results/rp1_detection_audit_v15/capabilities.csv"

CAPABILITY_COLUMNS = (
    "dataset", "point", "comparison_group", "information_bits", "coded_bits",
    "Original_required", "Original_equivalent_side", "label_informed",
    "message_mode", "side_bytes_min", "side_bytes_max", "shared_model_bytes",
    "shared_model_path", "shared_model_sha256", "embedding_fit_bytes",
    "embedding_fit_path", "embedding_fit_sha256", "label_access_stage",
    "negative_control_kind", "secret_ownership_key", "independent_message_choices",
)


def build_registry(root: Path, config: dict) -> dict:
    names = [SCOPE, LITERATURE, PROGRESS, CONFIGURATIONS, GEN_CAPABILITIES]
    names += [b["protocol"] for b in config["batches"]]
    names += ["results/rp1_grouped_budget_v13/input_manifest.json"]
    sources = [source_ref(root, n) for n in dict.fromkeys(names)]
    scope = read_json(root / SCOPE)
    literature = {r["id"]: r for r in csv_rows(root / LITERATURE)}
    progress = csv_rows(root / PROGRESS)
    if len(progress) != 33 or len(literature) != 33:
        raise CatalogError("expected_33_literature_identities")
    methods_by_lit = {r["id"]: r["local_method"] for r in literature.values()
                      if r["local_method"]}
    methods_by_lit.update({m["literature_id"]: m["method"]
                          for m in scope["active_methods"] if "literature_id" in m})
    methods_by_lit.update(G02="TabWak", G03="MUSE", G04="TableMark", G05="TimeWak", S09="TIN")
    active = {m["method"] for m in scope["active_methods"]}
    configurations = csv_rows(root / CONFIGURATIONS)
    gen_caps = csv_rows(root / GEN_CAPABILITIES)
    obs_protocol = read_json(root / config["batches"][0]["protocol"])
    gen_protocol = read_json(root / config["batches"][2]["protocol"])
    methods = []
    for row in progress:
        lit = literature[row["id"]]
        name = methods_by_lit.get(row["id"], row["name"])
        branch = ("observational" if name in active else
                  "generative" if name in {"MUSE", "TableMark", "TabWak", "TimeWak"} else
                  "zero_watermark" if name == "TIN" else "pending")
        caps = [{k: r[k] for k in CAPABILITY_COLUMNS} for r in configurations
                if r["method"] == name]
        if branch == "generative":
            caps = [r for r in gen_caps if r["method"] == name]
        # This is the frozen shared implementation set, not a newly audited
        # per-method call graph. Keep every original path/hash verbatim.
        hashes = (obs_protocol.get("source_sha256", {}) if branch == "observational" else
                  gen_protocol.get("source_sha256", {}) if branch == "generative" else {})
        methods.append(record(
            "MethodSpec", name, literature_id=row["id"], name=row["name"], branch=branch,
            literature=lit, implementation_status=row["current_status"],
            implementation_hashes=hashes,
            system_support={
                "inspect": "supported", "check_compatibility": "supported",
                "import_results": "supported" if branch != "pending" else "no_experiment_evidence",
                "compare": "historical_groups_only", "report": "supported",
                "evaluate_registered_input": "not_implemented",
                "evaluate_new_input": "not_implemented",
                **{op: "not_implemented" for op in OPERATIONS},
            },
            configuration_capabilities=caps,
            adaptation_boundary=(
                lit["adaptation_boundary"] + "; " + row["execution"] +
                "; implementation_hashes denotes the frozen shared source set, "
                "not a new per-method implementation audit"
            ),
            sources=[{"path": PROGRESS, "literature_id": row["id"]},
                     {"path": LITERATURE, "literature_id": row["id"]},
                     {"path": GEN_CAPABILITIES if branch == "generative" else CONFIGURATIONS,
                      "method": name}] if caps else [
                         {"path": PROGRESS, "literature_id": row["id"]},
                         {"path": LITERATURE, "literature_id": row["id"]}],
            gaps=(["Core mechanism evidence pending; not an implementation failure"]
                  if branch == "pending" else
                  ["System execution and independent detector context not yet connected"]),
        ))
    counts = dict(Counter(m["branch"] for m in methods))
    if counts != {"observational": 23, "generative": 4, "zero_watermark": 1, "pending": 5}:
        raise CatalogError(f"scope_mismatch: {counts}")
    if {m["id"] for m in methods if m["branch"] == "observational"} != active:
        raise CatalogError("active_scope_mapping_mismatch")

    datasets = []
    for branch, years in [("daily", [2020, 2024, 2025]), ("weekly", [2019, 2020, 2022])]:
        for year in years:
            datasets.append(record(
                "DatasetSpec", f"{branch}_{year}", branch=branch,
                product_version="OISST v2.1 daily" if branch == "daily" else "OI.v2 weekly",
                units="degree_Celsius", encoding={"status": "see_frozen_input_manifest"},
                coordinates={"status": "see_frozen_input_manifest"},
                time={"score_year": year, "cadence": branch, "context": "protocol_specific"},
                mask={"status": "see_frozen_input_manifest"},
                native_mapping={"status": "not_validated_by_system_adapter"},
                file_hashes={}, array_hashes={}, support_status="historical_evidence_only",
                sources=[{"path": "results/rp1_grouped_budget_v13/input_manifest.json"},
                         {"path": config["batches"][1 if year == 2019 else 0]["protocol"]}],
                gaps=["Native file/array, coordinate and mask identities must be resolved by S2; "
                      "this card does not authorize arbitrary NetCDF input"],
            ))
    datasets.append(record(
        "DatasetSpec", "generation_v15_holdout", branch="generative",
        product_version="frozen v14 generators / v15 native int16 pairs",
        units="degree_Celsius", encoding={"dtype": "int16", "native_days": 480},
        coordinates={"sites": [119, 390, 602, 807], "TimeWak": "joint four-site table"},
        time={"start": "2024-10-09", "end": "2026-01-31", "score_year": 2025,
              "preceding_days": 84, "following_days": 31},
        mask={"status": "frozen_generation_protocol"},
        native_mapping={"status": "see_generation_protocol"},
        file_hashes={}, array_hashes={}, support_status="historical_evidence_only",
        sources=[{"path": config["batches"][3]["protocol"]},
                 {"path": "results/rp1_generation_usefulness_v16/selection.json"}],
        gaps=["Per-pair hashes are registered during import; no fresh generation supported"],
    ))
    task_rows = [
        ("daily_mhw", "daily", "ordered native daily series with real dates",
         {"seasonal_threshold": "frozen", "events": "full context; censor truncated events"},
         ["days", "degree_Celsius", "degree_Celsius_days"], False),
        ("daily_dhw", "daily", "ordered native daily series at applicable sites",
         {"accumulation_days": 84, "MMM": "frozen", "domain_threshold_is_tolerance": False},
         ["degree_Celsius_weeks", "days"], False),
        ("weekly_fixed_reconstruction", "weekly", "frozen observed mask and common scoring target",
         {"training_history": "frozen protocol", "silent_retraining": False},
         ["degree_Celsius"], True),
        ("generation_distributions", "generative", "marked/unmarked table pair; no rowwise pairing",
         {"days": 480, "score_days": 365, "DHW_sites": [2, 3],
          "TimeWak_repeat_unit": "joint table", "TableMark_variants_share_pairs": True},
         ["days", "degree_Celsius_weeks", "degree_Celsius"], False),
    ]
    tasks = [record(
        "TaskSpec", name, branch=branch, input_structure=structure, context=context,
        definition_sources=["docs/RP1_Core_Evaluation_Protocol_v1.0.md",
                            config["batches"][3 if branch == "generative" else 0]["protocol"]],
        reference_or_model={"status": "resolve_frozen_dependencies_in_S2"},
        scoring_support={"status": "source_record_specific"}, units=units,
        resources={"cuda_required_for_neural_inference": cuda},
        execution_status="import_only", gaps=["Registered-input replay adapter pending"],
    ) for name, branch, structure, context, units, cuda in task_rows]
    profiles = []
    for identifier, origin, scenario, requirements in [
        ("observed_preservation", "research_scientific_preservation",
         "Frozen v13/v14 exact-result-preservation scenarios; no business acceptance",
         [{"source_table": "purpose_comparison.csv", "rule": "preserve original requirement"}]),
        ("generation_sensitivity", "research_hypothesis",
         "Frozen v16 MHW/DHW distribution tolerance scenarios",
         [{"task": "MHW_distribution_days", "tolerance": 1, "unit": "days"},
          {"task": "DHW_state_days", "tolerance": 1, "unit": "days"},
          {"task": "DHW_peak", "tolerance": 0.1, "unit": "degree_Celsius_weeks"}]),
        ("business_unspecified", "operational_requirement",
         "Actual use requirements have not been confirmed", []),
    ]:
        profiles.append(record(
            "UseProfile", identifier, scenario=scenario, requirements=requirements,
            basis_types=["domain_definition", "engineering_reproduction",
                         "research_scientific_preservation", "operational_requirement"],
            origin_type=origin, confirmation_status="not_confirmed_for_business",
            proposer=None, confirmed_date=None, business_status="not_evaluated",
            sources=[{"path": config["batches"][3 if identifier == "generation_sensitivity"
                                             else 0]["protocol"]}],
            gaps=["No sourced operational acceptance criteria"],
        ))
    result = {"schema_version": "1.0", "methods": methods, "datasets": datasets,
              "tasks": tasks, "use_profiles": profiles, "sources": sources,
              "method_counts": counts, "identity_rules": config["identity_rules"]}
    result["registry_sha256"] = digest(canonical(result))
    return result


def check_compatibility(registry: dict, method: str, operation: str,
                        dataset: str | None = None, task: str | None = None) -> dict:
    methods = {m["id"]: m for m in registry["methods"]}
    datasets = {d["id"]: d for d in registry["datasets"]}
    tasks = {t["id"]: t for t in registry["tasks"]}
    reasons = []
    if method not in methods:
        reasons.append("unknown_method")
    else:
        support = methods[method]["system_support"].get(operation, "not_implemented")
        if support not in ("supported", "historical_groups_only"):
            reasons.append(f"operation_{support}")
    if dataset and dataset not in datasets:
        reasons.append("unknown_dataset; new input adapter not implemented")
    if task and task not in tasks:
        reasons.append("unknown_task")
    if dataset in datasets and method in methods:
        data_branch = datasets[dataset]["branch"]
        expected = "observational" if data_branch in ("daily", "weekly") else data_branch
        if methods[method]["branch"] != expected:
            reasons.append("method_dataset_branch_mismatch")
        if task in tasks and tasks[task]["branch"] != data_branch:
            reasons.append("task_dataset_cadence_or_branch_mismatch")
    if operation in ("evaluate", "evaluate_new_input", "evaluate_registered_input"):
        reasons.append("S2_execution_adapter_pending")
    return {"compatible": not reasons, "operation": operation, "method": method,
            "dataset": dataset, "task": task, "reasons": reasons,
            "scope": "catalog operation only; not scientific suitability"}
