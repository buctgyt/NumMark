"""Prepare small labeled engineering inputs; never download or overwrite data."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.common import dump, sha256


def prepare(destination):
    out = Path(destination).resolve()
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261021)
    n = 240
    x = rng.integers(20, 180, size=(n, 6)).astype(float)
    y = (x[:, 0] + .6 * x[:, 1] - .3 * x[:, 2] + rng.normal(0, 15, n) > 110).astype(int)
    split = np.array(["train"] * 144 + ["development"] * 24 + ["calibration"] * 24 + ["test"] * 48)
    with (out / "synthetic_table.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", *[f"feature_{j}" for j in range(6)], "label", "split", "protected_category"])
        for i in range(n):
            writer.writerow([f"fixture_{i}", *x[i], y[i], split[i], "group_A" if i % 2 else "group_B"])
    table = {"id": "synthetic_table", "kind": "csv", "path": str(out / "synthetic_table.csv"),
             "columns": [f"feature_{j}" for j in range(6)], "id_column": "id", "label_column": "label",
             "split_column": "split", "protected_columns": ["protected_category"],
             "domain": "general", "axes": ["record", "attribute"], "source_role": "synthetic_engineering_fixture_not_UCI",
             "task": {"kind": "binary_classification", "scenario": "T", "l2": 1.},
             "methods": [
                 {"id": "ak", "name": "AK", "parameters": {"gamma": 1, "xi": 1, "quantum": 1.}},
                 {"id": "qim", "name": "QIM", "parameters": {"strength": .5}},
                 {"id": "tabularmark", "name": "TabularMark", "parameters": {"p": .5, "nw": 256, "k": 20}},
                 {"id": "tabdrw", "name": "TAB-DRW", "parameters": {"fraction": .5, "attenuation": .1}},
                 {"id": "hgw_boundary", "name": "HGW", "parameters": {"quantum": 1., "profile": "B"}},
             ]}
    # A fixed projection fixture verifies common scoring positions. This is
    # NOT the project's trained OISST POD model or a new scientific dataset.
    basis, _ = np.linalg.qr(rng.normal(size=(16, 3)))
    mean = np.linspace(15, 25, 16)
    truth = mean[:, None] + basis @ rng.normal(size=(3, 64))
    cell_ids = np.arange(16).astype(str)
    np.savez_compressed(out / "synthetic_pod.npz", values=truth, row_ids=cell_ids)
    mask = np.ones(truth.shape, bool)
    mask[:8] = False
    np.savez_compressed(out / "synthetic_pod_reference.npz", basis=basis, mean=mean, truth=truth,
                        sensors=np.arange(8), score_mask=mask, cell_ids=cell_ids, column_ids=np.arange(64).astype(str))
    pod = {"id": "synthetic_pod", "kind": "npz", "path": str(out / "synthetic_pod.npz"),
           "domain": "fixture", "axes": ["cell", "time"], "source_role": "synthetic_engineering_fixture_not_OISST_POD",
           "task": {"kind": "fixed_pod", "reference_path": str(out / "synthetic_pod_reference.npz")},
           "methods": [{"id": "qim", "name": "QIM", "parameters": {"strength": .01}}]}
    daily_root = ROOT / "results/rp1_daily_mhw_dhw_v1"
    source_paths = [daily_root / p for p in ("original_packed.npy", "dates.npy", "coordinates.npz",
                                            "mhw_climatology.npz", "dhw_climatology.npz", "extraction.json")]
    source_hashes = {str(p): sha256(p) for p in source_paths}
    raw_dates = np.load(daily_root / "dates.npy", allow_pickle=False).astype("datetime64[D]")
    pick = (raw_dates >= np.datetime64("2013-10-01")) & (raw_dates <= np.datetime64("2014-12-31"))
    with np.load(daily_root / "coordinates.npz", allow_pickle=False) as f:
        coords = dict(f)
    cells = np.concatenate([np.flatnonzero(coords["region_id"] == r)[:8] for r in np.unique(coords["region_id"])])
    packed = np.load(daily_root / "original_packed.npy", mmap_mode="r", allow_pickle=False)[pick][:, cells].T.copy()
    scale = json.loads((daily_root / "extraction.json").read_text())["scale_factor"]
    ids = coords["indices"][cells].astype(str)
    np.savez_compressed(out / "oisst_daily_subset.npz", values=packed, row_ids=ids,
                        dates=raw_dates[pick], column_ids=raw_dates[pick].astype(str),
                        latitude=coords["lat"][cells], longitude=coords["lon"][cells], region_id=coords["region_id"][cells])
    with np.load(daily_root / "mhw_climatology.npz", allow_pickle=False) as f:
        seasonal, threshold = f["seasonal"][:, cells], f["threshold"][:, cells]
    with np.load(daily_root / "dhw_climatology.npz", allow_pickle=False) as f:
        mmm = f["mmm"][cells]
    np.savez_compressed(out / "oisst_daily_reference.npz", seasonal=seasonal, threshold=threshold,
                        mmm=mmm, cell_ids=ids)
    dump(out / "preparation.json", {"purpose": "stage3 engineering verification only", "source_hashes": source_hashes,
         "daily_selection": {"start": "2013-10-01", "end": "2014-12-31", "first_cells_per_region": 8,
                              "cell_indices_in_source": cells, "scale": scale},
         "table_is_synthetic": True, "pod_is_synthetic": True,
         "new_datasets_downloaded": False})
    daily = {"id": "oisst_daily_subset", "kind": "npz", "path": str(out / "oisst_daily_subset.npz"),
             "domain": "sst", "axes": ["cell", "time"], "source_role": "real_OISST_engineering_subset_not_independent_validation",
             "provenance_paths": [str(out / "preparation.json"), str(Path(__file__).resolve()), *map(str, source_paths)],
             "encoding": {"dtype": "int16", "scale": scale},
             "task": {"kind": "mhw_dhw", "reference_path": str(out / "oisst_daily_reference.npz"),
                      "score_start": "2014-01-01", "score_end": "2014-12-31"},
             "methods": [
                 {"id": "ak", "name": "AK", "parameters": {"gamma": 1, "xi": 1, "quantum": scale}},
                 {"id": "qim", "name": "QIM", "parameters": {"strength": .02}, "budget": {"max_abs": .03}},
                 {"id": "hgw", "name": "HGW", "parameters": {"quantum": scale, "profile": "B"}},
                 {"id": "tabularmark", "name": "TabularMark", "parameters": {"p": .02, "nw": 256, "k": 20}},
                 {"id": "tabdrw", "name": "TAB-DRW", "parameters": {"fraction": .1, "attenuation": .1}, "budget": {"max_abs": .03}},
             ]}
    config = {"schema_version": 1, "protocol_mode": "engineering", "seed": 20261021,
              "message_hex": "5250315354414733", "null_calibration_families": 3, "null_test_families": 3,
              "matched_noise_control": True, "output_dir": "results/rp1_benchmark_stage3_v1",
              "datasets": [table, daily, pod]}
    dump(out / "smoke.json", config)
    print(out / "smoke.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="fixtures/rp1_benchmark_stage3_v1")
    prepare(parser.parse_args().output)
