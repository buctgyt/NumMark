"""Registered daily MHW/DHW replay using the frozen v13 scientific function."""

from pathlib import Path

from .common import atomic_json, read_json
from .replay_support import (arrays, array_hash, evaluation_records, exact_array, exact_json,
                             legacy, materialize_difference, require, save_native, task_card,
                             validate_daily, write_dataset)


def run(root: Path, case: dict, out: Path, device: str):
    import numpy as np
    cfg = case["inputs"]
    reference = root / cfg["reference"]
    climate = arrays(reference / "mhw_climatology.npz")
    mmm = arrays(reference / "dhw_climatology.npz")["mmm"]
    coordinates = arrays(reference / "coordinates.npz")
    scale = read_json(reference / "extraction.json")["scale_factor"]
    dd, qq = [], []
    for folder in cfg["context_folders"]:
        manifest = read_json(root / folder / "manifest.json")
        require(manifest["scale"] == scale, "inconsistent_encoding", folder)
        dd.append(np.load(root / folder / "dates.npy", allow_pickle=False))
        qq.append(np.load(root / folder / "original.npy", allow_pickle=False))
    dates, original = np.concatenate(dd), np.concatenate(qq)
    score = validate_daily(dates, original, scale, case["units"], case["year"])
    indices = coordinates["indices"]
    require(len(indices) == original.shape[1] and len(np.unique(indices)) == len(indices),
            "coordinate_mapping_mismatch", "ocean cell identities")
    require(climate["seasonal"].shape == (366, len(indices)) and
            climate["threshold"].shape == (366, len(indices)) and mmm.shape == (len(indices),),
            "climatology_shape_mismatch", case["id"])
    require(np.all(np.isfinite(climate["seasonal"])) and
            np.all(climate["threshold"] > climate["seasonal"]) and np.all(np.isfinite(mmm)),
            "invalid_climatology", case["id"])
    folder = root / cfg["artifact"]
    native_original = np.ascontiguousarray(original[score].T)
    candidate = materialize_difference(root, folder, native_original)
    candidate, readback = save_native(out, "candidate", candidate)
    artifact_id = write_dataset(
        out, case, original=native_original, candidate=candidate, dates=dates,
        coordinates=coordinates, score=score, scale=scale, branch="daily",
        context={"preceding_days": int(np.flatnonzero(score)[0]),
                 "following_days": int(len(dates)-np.flatnonzero(score)[-1]-1)})

    g = legacy(root, "grouped_budget_v13")
    full = original.astype(float) * scale
    om, oc, oe = g.science.mhw_events(dates, full, climate["seasonal"], climate["threshold"])
    _, od, ol, ol7 = g.science.dhw_metrics(full, mmm)
    state = dict(full=full, ev=score, scale=scale, dates=dates, c=coordinates,
                 year=case["year"], cl=climate, mmm=mmm,
                 original_science=(om, oc, oe, od, ol, ol7))
    science_dir = out / "science"
    science_dir.mkdir()
    metrics = g.science_score(state, candidate, science_dir)
    historical = read_json(folder / "metrics.json")
    checks = [readback, exact_json(metrics, {k: historical[k] for k in metrics}, "daily_metrics")]
    old_changes = arrays(folder / "scientific_changes.npz")
    new_changes = arrays(science_dir / "scientific_changes.npz")
    require(set(new_changes) == set(old_changes), "replay_mismatch", "daily change-array keys")
    checks.extend(exact_array(new_changes[k], old_changes[k], f"change_array:{k}") for k in old_changes)
    checks.append(exact_json(read_json(science_dir / "events.json"),
                             read_json(folder / "events.json"), "event_catalog"))
    tropical = np.abs(coordinates["lat"]) <= 30
    support = {
        "MHW": {"dates_sha256": array_hash(dates[score]), "cells_sha256": array_hash(indices),
                "cell_days": int(score.sum()*len(indices)), "complete_events": "exclude connected censored components"},
        "DHW": {"dates_sha256": array_hash(dates[score]),
                "cells_sha256": array_hash(indices[tropical]),
                "cell_days": int(score.sum()*tropical.sum()), "trailing_days": 84},
    }
    # One record per metric keeps units and the denominator visible.
    entries = []
    for name, value in metrics.items():
        is_dhw = name.startswith("DHW")
        unit = ("degree_Celsius_weeks" if "_C_weeks" in name else
                "degree_Celsius_days" if "_C_days" in name else
                "degree_Celsius" if "_C_" in name else
                "days" if "_days_" in name else "count")
        metric_support = dict(support["DHW" if is_dhw else "MHW"])
        denominator = {}
        if name == "MHW_context_changes":
            metric_support.update(dates_sha256=array_hash(dates[~score]),
                                  cell_days=int((~score).sum()*len(indices)),
                                  scope="outside scoring year")
        if name.startswith("MHW_") and (name.endswith("_MAE") or name.endswith("_max_abs")):
            metric_support.update(scope="one-to-one complete event pairs",
                                  complete_event_pairs=metrics["MHW_one_to_one_complete"])
            if name.endswith("_MAE"):
                denominator = {"complete_event_pairs": metrics["MHW_one_to_one_complete"]}
        elif name == "DHW_MAE_C_weeks":
            denominator = {"valid_tropical_cell_days": support["DHW"]["cell_days"]}
        entries.append(dict(id=name, value={name: value}, units={name: unit},
                            support=metric_support, denominator=denominator))
    evaluation_records(out, root, case, metrics, entries, artifact_id)
    task_card(out, case, context={"score_year": case["year"], "MHW_censoring": "frozen connected-component rule",
                                 "DHW_days": 84},
              references={"climatology": str(reference.relative_to(root)),
                          "MHW_baseline": [1982, 2011], "DHW_MMM": "frozen OISST adaptation"},
              support=support, units=["count", "days", "degree_Celsius", "degree_Celsius_weeks"])
    atomic_json(out / "detection_link.json", {
        "status": "imported_existing_detection_not_recomputed", "artifact_id": artifact_id,
        "native_array_sha256": array_hash(candidate), "source": f"{cfg['artifact']}/detection.json",
        "detected": historical["detected"], "observed_gate": historical["observed_gate"],
        "private_key_access": False})
    return {"checks": checks, "artifact_id": artifact_id, "metric_count": len(metrics),
            "support": support, "scientific_status": "measured", "business_status": "not_evaluated"}
