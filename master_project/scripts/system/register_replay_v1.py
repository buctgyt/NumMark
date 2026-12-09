#!/usr/bin/env python3
"""Freeze three explicit S2 cases; validate against existing historical hashes.

This registers dependencies only. It never embeds, generates, trains, or reads
keys. Existing registration cannot be silently updated.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from watermark.system.common import atomic_json, read_json, source_ref

REF = "results/rp1_daily_mhw_dhw_v1"
POD = "results/rp1_original_weekly_baselines_v4"
LSTM = "results/rp1_confirmation_v2/sdeim"
V13 = "results/rp1_grouped_budget_v13"
V14 = "results/rp1_boundary_validation_v14"
V15 = "results/rp1_detection_audit_v15"
V16 = "results/rp1_generation_usefulness_v16"
P13 = "configs/rp1/grouped_budget_v13/protocol.json"
P14 = "configs/rp1/boundary_validation_v14/protocol.json"
P15 = "configs/rp1/detection_audit_v15/protocol.json"
P16 = "configs/rp1/generation_usefulness_v16/protocol.json"
RECON = f"{V14}/reconstruction/weekly_2019"


def main():
    expected, origins = {}, {}

    def register_expected(name, value, source):
        # Historical deliveries may cover different dates. Never silently choose
        # between conflicting identities for a dependency used by this registry.
        expected.setdefault(name, set()).add(value)
        origins.setdefault(name, []).append(source)

    for source in [P13, P14, P15, P16, f"{RECON}/protocol.json"]:
        for name, value in read_json(ROOT / source).get("source_sha256", {}).items():
            register_expected(name, value, source)
    for batch in ["v13", "v14", "v15", "v16"]:
        source = f"reports/system_maintenance/s0_s1_v1/batches/{batch}/manifest.json"
        for item in read_json(ROOT / source)["sources"]:
            register_expected(item["path"], item["sha256"], source)
    for directory in [V13, V14, V15, V16]:
        source = directory + "/delivery_manifest.json"
        if (ROOT / source).exists():
            for name, value in read_json(ROOT / source).get("files", {}).items():
                if isinstance(value, dict) and "sha256" in value:
                    register_expected(name, value["sha256"], source)

    source_code = {name for name in read_json(ROOT / P13)["source_sha256"]
                   if name.endswith(".py")}
    source_code.update(name for name in read_json(ROOT / P16)["source_sha256"]
                       if name.endswith(".py"))
    source_code.update(["scripts/rp1/comparable_best_v8.py", "scripts/rp1/run_core_evaluation_v1.py",
                        "scripts/rp1/run_expanded_panel_v9.py", "scripts/rp1/grouped_budget_v13.py",
                        "scripts/rp1/reconstruct_grouped_budget_v13.py",
                        "downstream/sdeim_python/src/sdeim/lstm.py"])

    def dependencies(paths):
        results = []
        for name in sorted(set(paths) | source_code):
            if name.startswith("keys/"):
                raise ValueError("Private key must not be an S2 dependency")
            ref = source_ref(ROOT, name)
            if name in expected and any(h != ref["sha256"] for h in expected[name]):
                raise ValueError(f"Historical dependency changed/conflicts: {name}")
            ref["identity_basis"] = origins.get(name, ["S2 registration snapshot; no older hash asserted"])
            results.append(ref)
        return results

    common = [f"{REF}/{name}" for name in
              ["extraction.json", "coordinates.npz", "mhw_climatology.npz", "dhw_climatology.npz"]]
    daily_artifact = f"{V13}/runs/daily_2024/ak_0/r000"
    daily_folders = [f"{V13}/data/daily_{year}" for year in [2023, 2024, 2025]]
    daily_paths = [P13, *common]
    for folder in daily_folders:
        source = folder + "/manifest.json"
        manifest = read_json(ROOT / source)
        for name, value in manifest["arrays"].items():
            register_expected(folder+"/"+name, value, source)
        daily_paths += [source, folder+"/original.npy", folder+"/dates.npy"]
    daily_paths += [f"{daily_artifact}/{name}" for name in
                    ["candidate.npz", "metadata.json", "metrics.json", "detection.json",
                     "scientific_changes.npz", "events.json"]]

    weekly_artifact = f"{V14}/runs/weekly_2019/qim_0/r000"
    pod_registry = "configs/rp1/rp1_original_weekly_baselines_v4.json"
    masks = ["random_20pct_seed11", "random_20pct_seed23", "block_nino34"]
    weekly_paths = [P13, P14, pod_registry, f"{RECON}/protocol.json",
                    "data/sst.wkmean.1990-present.nc", f"{LSTM}/manifest.json"]
    weekly_paths += [f"{POD}/{name}" for name in
                     ["representation.npz", "evaluation_reference.npz", "missing_masks.npz",
                      "reconstruction_model.npz", "reconstruction_selected_model.json", "registry.sha256"]]
    weekly_paths += [f"{LSTM}/original/{name}.npy" for name in
                     ["train_mean", "train_anomalies", "ocean_indices", "cpqr_sensor_indices",
                      "Phi_300", "B_pseudoinverse", "Z"]]
    weekly_paths += [f"{LSTM}/paired_original/seed_0/{name}" for name in
                     ["trained_lstm.pt", "input_mean.npy", "input_std.npy", "target_mean.npy", "target_std.npy"]]
    weekly_paths += [f"{weekly_artifact}/{name}" for name in
                     ["candidate.npz", "metadata.json", "metrics.json", "detection.json"]]
    weekly_paths += [f"{RECON}/{condition}/qim_0_r000.{extension}"
                     for condition in ["pod_"+name for name in masks]+["lstm_seed0"]
                     for extension in ["json", "npz"]]

    native_folder = f"{V15}/runs/MUSE/site2/m4/test/r0000"
    science_folder = f"{V16}/runs/MUSE/site2/m4/r0000"
    gen_model = f"{V14}/generation/models/site2/model.npz"
    gen_paths = [P15, P16, *common, gen_model,
                 f"{native_folder}/result.json", f"{native_folder}/native.npz",
                 f"{science_folder}/metrics.json", f"{science_folder}/science.npz"]
    for folder in [daily_artifact, weekly_artifact]:
        for name, value in read_json(ROOT / folder / "metadata.json")["files_sha256"].items():
            register_expected(folder+"/"+name, value, folder+"/metadata.json")
    detection = read_json(ROOT / native_folder / "result.json")
    register_expected(native_folder+"/native.npz", detection["native_file_sha256"],
                      native_folder+"/result.json")
    for condition in ["pod_"+name for name in masks]+["lstm_seed0"]:
        name = f"{RECON}/{condition}/qim_0_r000"
        register_expected(name+".npz", read_json(ROOT / (name+".json"))["coefficients_sha256"], name+".json")
    science = read_json(ROOT / science_folder / "metrics.json")
    register_expected(science_folder+"/science.npz", science["science_array_sha256"],
                      science_folder+"/metrics.json")
    register_expected(native_folder+"/result.json", science["source_result_sha256"],
                      science_folder+"/metrics.json")

    shared = dict(units="degree_Celsius",
                  resources={"minimum_free_disk_bytes": 128*2**20, "cuda": False,
                             "minimum_free_gpu_bytes": 0})
    cases = [
        dict(**shared, id="daily_2024_ak_r000", adapter="daily_mhw_dhw",
             method="AK", dataset="daily_2024", branch="daily", year=2024,
             tasks=["daily_mhw", "daily_dhw"], product_version="OISST v2.1 daily",
             array_layout="candidate [ocean_cell, score_day]; context [day, ocean_cell]",
             independent_unit="one historical marked annual input, not a new repeat",
             comparison_group="existence / no Original required by historical detector",
             historical_experiment_id="observational:"+daily_artifact,
             prior_use="v13 temporal transfer on historically available inputs; no untouched-test claim",
             protocols=[source_ref(ROOT, P13)],
             inputs={"reference": REF, "context_folders": daily_folders, "artifact": daily_artifact},
             dependencies=dependencies(daily_paths)),
        dict(**{**shared, "resources": {"minimum_free_disk_bytes": 256*2**20, "cuda": True,
                                       "minimum_free_gpu_bytes": 2*2**30}},
             id="weekly_2019_qim_r000", adapter="weekly_fixed_reconstruction",
             method="QIM", dataset="weekly_2019", branch="weekly", year=2019,
             tasks=["weekly_fixed_reconstruction"], product_version="OI.v2 weekly",
             array_layout="native [ocean_cell, week]; reconstruction [week, ocean_cell]",
             independent_unit="one historical weekly product; four model/mask views are not repeats",
             comparison_group="frozen QIM configuration / per-model scoring support",
             historical_experiment_id="observational:"+weekly_artifact,
             prior_use="v14 completeness-based 2019 selection; historically used year; no retraining",
             protocols=[source_ref(ROOT, p) for p in [P14, f"{RECON}/protocol.json", pod_registry]],
             inputs={"artifact": weekly_artifact, "netcdf": "data/sst.wkmean.1990-present.nc",
                     "pod": POD, "pod_masks": masks, "pod_registry": pod_registry, "lstm": LSTM,
                     "point": "qim_0", "repeat": 0, "reconstruction": RECON},
             dependencies=dependencies(weekly_paths)),
        dict(**shared, id="generation_muse_site2_m4_r0000", adapter="generation_distribution",
             method="MUSE", dataset="generation_v15_holdout", branch="generative", year=2025,
             tasks=["generation_distributions"], product_version="frozen v14 generator / v15 native pair",
             array_layout="each table [sequence, day]; no shuffled-row pairing",
             independent_unit="one existing generated table pair; no new independent sample",
             comparison_group="MUSE / site2 / m4 / frozen v15 detection and v16 science",
             historical_experiment_id="generative:"+native_folder+"/result.json",
             prior_use="v15 detection known before v16 retrospective science; retained pair, no regeneration",
             protocols=[source_ref(ROOT, p) for p in [P15, P16]],
             inputs={"reference": REF, "native_pair": native_folder+"/native.npz",
                     "detection_result": native_folder+"/result.json",
                     "science_result": science_folder+"/metrics.json",
                     "science_arrays": science_folder+"/science.npz", "generator_model": gen_model,
                     "cell": 602, "site": 2, "start": "2024-10-09", "end_exclusive": "2026-02-01"},
             dependencies=dependencies(gen_paths)),
    ]
    config = dict(schema_version="1.0", registered_date="2026-10-20", timezone="Asia/Shanghai",
                  scope="S2 representative registered-input replay only; no arbitrary inputs",
                  comparison={"rule": "exact arrays and scalars; paired undefined NaNs allowed",
                              "basis": "frozen v13/v14 verification and v16 saved outputs",
                              "engineering_tolerance_is_scientific_tolerance": False},
                  cases=cases)
    destination = ROOT / "configs/system/replay_v1.json"
    if destination.exists():
        if read_json(destination) != config:
            raise ValueError("Existing replay registry differs; create an explicit new version")
        print("unchanged", destination)
    else:
        atomic_json(destination, config)
        print("registered", destination)
    print({case["id"]: len(case["dependencies"]) for case in cases})


if __name__ == "__main__":
    main()
