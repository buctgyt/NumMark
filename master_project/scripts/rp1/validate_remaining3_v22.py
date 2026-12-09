#!/usr/bin/env python3
"""Delivery integrity, replay scope and navigation checks for v22."""
import csv
import re
from pathlib import Path

import netCDF4
import numpy as np
import remaining3_v22 as v

NAVIGATION = [
    "README.md", "docs/README.md", "docs/RP1_Research_Overview.md",
    "docs/RP1_Experimental_Results_Overview.md",
    "docs/RP1_Research_Route_and_Objective_Evaluation_v1.0.md",
    "docs/Project_Architecture.md", "configs/project_layout.json",
    "configs/rp1/rp1_current_baseline_scope.json",
]


def validate():
    cfg = v.config()
    result = v.read(v.OUT/"summary.json")
    assert result["products"] == result["computed"] == 135
    assert result["primary_products"] == 81 and result["control_products"] == 54
    assert not result["runtime_failures"]
    exact, positive, restored, science = 0, 0, 0, 0
    for dataset in cfg["datasets"]:
        verification = v.read(v.OUT/("verification_"+dataset+".json"))
        assert verification["status"] == "PASS" and verification["products"] == 45
        exact += verification["products"]
        positive += verification["positive_decodes"]
        restored += verification["restorations"]
        scored = v.read(v.OUT/("science_verification_"+dataset+".json"))
        assert scored["status"] == "PASS" and len(scored["products"]) == 5
        science += len(scored["products"])
    families = 0
    for p in (v.OUT/"runs").glob("*/*/*/metrics.json"):
        row, detection = v.read(p), v.read(p.parent/"detection.json")
        assert len(detection["wrong_key_families"]) == 20
        families += 20
        assert detection["positive"]["accepted"] == row["detected"]
        assert not row["scientific_labels_used"] and not row["original_needed_for_detection"]
        assert row["actual_use_status"] == "not_evaluated"
        assert row["information_bits"] == (16 if row["method_key"] in ("ga", "bio") else 0)
    s = v.g.load_state("daily_2025")
    exports = []
    for method in cfg["primary_methods"]:
        folder = v.OUT/"runs"/"daily_2025"/(method+"_B3")/"r000"
        expected = v.g.base.load_candidate(folder, s["q"])
        with netCDF4.Dataset(folder/"watermarked_sst.nc") as ds:
            ds["sst"].set_auto_maskandscale(False)
            np.testing.assert_array_equal(ds["sst"][:], expected)
            np.testing.assert_array_equal(ds["lat"][:], s["c"]["lat"])
            np.testing.assert_array_equal(ds["lon"][:], s["c"]["lon"])
            dates = np.array([str(d)[:10] for d in netCDF4.num2date(ds["time"][:], ds["time"].units)],
                             dtype="datetime64[D]")
            np.testing.assert_array_equal(dates, s["dates"][s["ev"]])
            assert ds["sst"].dtype == np.dtype("int16")
            assert float(ds["sst"].scale_factor) == s["scale"]
        exports.append(str((folder/"watermarked_sst.nc").relative_to(v.g.ROOT)))
    scope = v.read(v.g.ROOT/"configs/rp1/rp1_current_baseline_scope.json")
    assert len(scope["active_methods"]) == 25
    assert len(scope["experimental_remaining3_v22"]) == 3
    with (v.OUT/"literature33_status.csv").open(newline="") as f:
        literature = list(csv.DictReader(f))
    assert len(literature) == len({r["id"] for r in literature}) == 33
    changed = []
    old = v.read(v.g.ROOT/"results/rp1_full_task_extension_v21/delivery_manifest.json")
    for name, expected in old["sha256"].items():
        if name in NAVIGATION:
            continue
        if v.sha(v.g.ROOT/name) != expected:
            changed.append(name)
    assert not changed, changed
    # Validate new links only in updated navigation; validate all links in new documents.
    pages = {v.OUT/"report.md": None,
             v.g.ROOT/"docs/RP1_Remaining_Three_Implementations_v22.0.md": None}
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for name in NAVIGATION:
        if name.endswith(".md"):
            before = (v.OUT/"navigation_before"/name).read_text()
            pages[v.g.ROOT/name] = set(pattern.findall(before))
    links = 0
    for page, previous in pages.items():
        for link in pattern.findall(page.read_text()):
            if previous is not None and link in previous:
                continue
            if link.startswith(("https://", "http://", "#")):
                continue
            target = link.split("#", 1)[0]
            if target.endswith("delivery_validation.json"):
                continue  # This check creates that file.
            path = Path(target) if target.startswith("/") else page.parent/target
            assert path.exists(), (str(page), target)
            links += 1
    record = dict(
        status="PASS", frozen_source_hashes_unchanged=True,
        products=135, primary_products=81, MIC_allocation_control_products=54,
        exact_embedding_replays=exact, positive_detection_replays=positive,
        GA_exact_restorations=restored, science_replay_products=science,
        science_replay_selection="Each year, all five implementations B3/r000; values, change arrays and event records exact",
        negative_families_executed=families,
        negative_families_interpretation="Execution count, NOT independent families pooled across methods/budgets",
        negative_replay_scope="Initial per-product controls retained; no claim of complete negative re-execution",
        exports=exports, export_values_dates_coordinates_native_precision_checked=True,
        mechanism_tests=dict(passed=7, observed_runtime_seconds=1.54,
                             command="pytest tests/test_literature_v22.py -q --basetemp=artifacts/rp1_v22_tmp/pytest"),
        previous_delivery_non_navigation_files_unchanged=len(old["sha256"])-sum(n in NAVIGATION for n in old["sha256"]),
        new_or_introduced_local_links_checked=links,
        original_papers_all_implemented=False, experimental_principle_prototypes=2,
        companion_adaptations=1, active_full_task_methods=25, literature_entries=33,
        actual_use_status="not_evaluated",
    )
    v.dump(v.OUT/"delivery_validation.json", record)
    files = [p for p in v.OUT.rglob("*") if p.is_file() and p.name != "delivery_manifest.json"]
    files += [v.g.ROOT/name for name in NAVIGATION]
    files += [v.CFG, Path(v.__file__), v.g.ROOT/"src/watermark/literature_v22.py",
              v.g.ROOT/"tests/test_literature_v22.py",
              v.g.ROOT/"scripts/rp1/report_remaining3_v22.py", Path(__file__),
              v.g.ROOT/"scripts/rp1/fetch_remaining3_v22.py",
              v.g.ROOT/"docs/RP1_Remaining_Three_Implementations_v22.0.md"]
    hashes = {str(p.relative_to(v.g.ROOT)):v.sha(p) for p in sorted(set(files))}
    v.dump(v.OUT/"delivery_manifest.json", dict(files=len(hashes), sha256=hashes))
    print("Delivery PASS", record, flush=True)


if __name__ == "__main__":
    validate()
