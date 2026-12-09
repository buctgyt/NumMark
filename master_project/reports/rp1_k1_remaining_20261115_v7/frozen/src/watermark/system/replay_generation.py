"""Retained paired native tables, frozen context and existing v16 pure functions."""

from pathlib import Path

from .common import atomic_json, read_json
from .replay_support import (array_hash, arrays, evaluation_records, exact_array, exact_json,
                             legacy, require, save_native, task_card, validate_daily, write_dataset)


def run(root: Path, case: dict, out: Path, device: str):
    import numpy as np
    cfg = case["inputs"]
    detection = read_json(root / cfg["detection_result"])
    historical = read_json(root / cfg["science_result"])
    source = arrays(root / cfg["native_pair"])
    original, candidate = source["unmarked"], source["marked"]
    require(original.shape == candidate.shape and original.ndim == 2,
            "unsupported_input_structure", "registered single-site generated table required")
    for name, value in [("unmarked", original), ("marked", candidate)]:
        require(array_hash(value) == detection[name+"_array_sha256"] ==
                historical[name+"_array_sha256"], "artifact_identity_mismatch", name)
    require(historical["source_result"] == cfg["detection_result"],
            "cross_artifact_join_rejected", case["id"])
    original, a = save_native(out, "unmarked", original)
    candidate, b = save_native(out, "candidate", candidate)
    model = arrays(root / cfg["generator_model"])
    climate = arrays(root / cfg["reference"] / "mhw_climatology.npz")
    mmm = arrays(root / cfg["reference"] / "dhw_climatology.npz")["mmm"]
    scale, cell = float(model["scale"]), int(model["cell"])
    require(cell == cfg["cell"], "coordinate_mapping_mismatch", "generator site")
    dates = np.arange(cfg["start"], cfg["end_exclusive"], dtype="datetime64[D]")
    score = validate_daily(dates, original.T, scale, case["units"], case["year"])
    validate_daily(dates, candidate.T, scale, case["units"], case["year"])
    artifact_id = write_dataset(
        out, case, original=original, candidate=candidate, dates=dates,
        coordinates={"site": np.array([cfg["site"]]), "registered_cell": np.array([cell])},
        score=score, scale=scale, branch="generative",
        context={"sequence_rows": len(original), "preceding_days": 84, "following_days": 31})
    c = dict(scale=scale, mean=climate["seasonal"][:, cell], threshold=climate["threshold"][:, cell],
             mmm=float(mmm[cell]), tropical=cfg["site"] in (2, 3))
    v16 = legacy(root, "generation_usefulness_v16")
    uv, uc, um = v16.science(original, cfg["site"], dates=dates, year=case["year"], ctx=c)
    mv, mc, mm = v16.science(candidate, cfg["site"], dates=dates, year=case["year"], ctx=c)
    metrics = {
        "unmarked": {name: v16.describe(uv[:, i]) for i, name in enumerate(v16.METRICS)},
        "marked": {name: v16.describe(mv[:, i]) for i, name in enumerate(v16.METRICS)},
        "unmarked_meta": um, "marked_meta": mm, **v16.compare(uv, mv, uc, mc)}
    site = cfg["site"]
    payload = {f"site{site}_unmarked": uv, f"site{site}_marked": mv}
    for kind, curves in (("unmarked", uc), ("marked", mc)):
        payload.update({f"site{site}_{kind}_{name}": value for name, value in curves.items()})
    np.savez_compressed(out / "science.npz", **payload)
    saved = arrays(root / cfg["science_arrays"])
    require(set(saved) == set(payload), "replay_mismatch", "generation metric-array keys")
    checks = [a, b, exact_json(metrics, historical["sites"][str(site)], "generation_summary")]
    checks.extend(exact_array(value, saved[name], name) for name, value in payload.items())
    support = {"native_pair": case["historical_experiment_id"], "site": site,
               "rows_per_table": len(original), "score_days": int(score.sum()),
               "dates_sha256": array_hash(dates[score]), "new_independent_pairs": 0,
               "rowwise_pairing": False}
    entries = []
    for name, values in metrics["distribution"].items():
        unit = ("degree_Celsius_weeks" if name.startswith("DHW_") and "_days" not in name else
                "degree_Celsius_days" if name == "MHW_cumulative_anomaly_C_days" else
                "days" if "days" in name else
                "degree_Celsius" if name.endswith("_C") else
                "count" if name.endswith("_count") or name == "MHW_starts" else
                "ordinal_category" if name == "MHW_category_max" else "dimensionless")
        entries.append(dict(id=name, value=values,
                            units={"mean_change": unit, "W1": unit, "KS": "dimensionless"},
                            support=support,
                            denominator={"unmarked_valid_sequences": metrics["unmarked"][name]["n"],
                                         "marked_valid_sequences": metrics["marked"][name]["n"],
                                         "historical_pair_references": 1}))
    evaluation_records(out, root, case, metrics, entries, artifact_id)
    task_card(out, case, context={"preceding_days": 84, "following_days": 31, "score_year": 2025},
              references={"climatology": cfg["reference"], "generator_model": cfg["generator_model"],
                          "training_years": [1982, 2006], "diagnostic_years": [2007, 2010]},
              support=support, units=["days", "degree_Celsius", "degree_Celsius_weeks", "dimensionless"])
    atomic_json(out / "detection_link.json", {
        "status": "imported_existing_detection_not_recomputed", "artifact_id": artifact_id,
        "source": cfg["detection_result"], "source_sha256": historical["source_result_sha256"],
        "native_array_sha256": array_hash(candidate), "results": historical["detection"],
        "private_key_access": False})
    return {"checks": checks, "artifact_id": artifact_id, "metric_count": len(entries),
            "support": support, "scientific_status": "measured", "business_status": "not_evaluated"}
