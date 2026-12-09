"""Replay a fixed-mask, before/after watermark reconstruction case for the meeting.

Only existing inputs, fixed model parameters and saved coefficients are used.
No embedding, model fitting, parameter selection or new independent trial.
"""
from datetime import date
from pathlib import Path
import csv
import hashlib
import json
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
import numpy as np
from scipy.io import netcdf_file

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rp1_group_meeting_20261022"
POD = ROOT / "results/rp1_original_weekly_baselines_v4"
RUN = ROOT / "results/rp1_grouped_budget_v13/runs/weekly_2022/gahsw_0/r000"
SAVED = ROOT / "results/rp1_grouped_budget_v13/reconstruction/weekly_2022/pod_block_nino34/gahsw_0_r000"
MASK = "block_nino34"


def filehash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arrhash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def build():
    source = ROOT / "data/sst.wkmean.1990-present.nc"
    with np.load(POD / "evaluation_reference.npz") as z:
        indices = z["ocean_flat_indices"]
        coords = z["coordinates"]
    with netcdf_file(source, "r", mmap=True) as ds:
        assert ds.variables["time"].units == b"days since 1800-1-1 00:00:00"
        time = ds.variables["time"][:].copy()
        np.testing.assert_array_equal(time, time.astype(np.int64))
        dates = np.datetime64("1800-01-01") + time.astype("timedelta64[D]")
        selected = np.flatnonzero((dates >= np.datetime64("2022-01-01")) & (dates < np.datetime64("2023-01-01")))
        dates = dates[selected]
        v = ds.variables["sst"]; scale = float(v.scale_factor)
        assert float(getattr(v, "add_offset", 0)) == 0
        packed = np.asarray(v[selected]).reshape(len(selected), -1)[:, indices].T.astype(np.int16).copy()
        del v
    assert packed.dtype == np.int16 and packed.shape == (44219, 52)
    with np.load(RUN / "candidate.npz") as z:
        assert tuple(z["shape"]) == packed.shape
        assert str(z["original_sha256"]) == arrhash(packed)
        ix = z["indices"]
        assert np.all(np.diff(ix.astype(np.int64)) > 0)
        marked = packed.astype(np.int64).ravel()
        marked[ix] += z["delta"]
        assert marked.min() > -32768 and marked.max() < 32767
        marked = marked.reshape(packed.shape).astype(np.int16)
        assert str(z["marked_sha256"]) == arrhash(marked)
    with np.load(POD / "representation.npz") as z:
        rep = dict(z)
    with np.load(POD / "reconstruction_model.npz") as z:
        rank, penalty = int(z["rank"]), float(z["relative_penalty"])
    with np.load(POD / "missing_masks.npz") as z:
        hidden = z[MASK]
    assert hidden.dtype == bool and hidden.sum() == 500
    lat, lon = coords.T
    np.testing.assert_array_equal(hidden, (lat >= -5) & (lat <= 5) & (lon >= 190) & (lon <= 240))
    obs = np.flatnonzero(~hidden)
    truth, marked_C = packed.T.astype(float)*scale, marked.T.astype(float)*scale
    weeks = np.array([date.fromisoformat(str(d)).isocalendar()[1] for d in dates])
    climate = rep["climatology_C"][weeks-1]
    u = rep["U_area_weighted"][:, :rank]
    weights = rep["weights"]
    uo = u[obs]; gram = uo.T @ uo
    matrix = gram + penalty*np.trace(gram)/rank*np.eye(rank)

    def coefficients(visible):
        # Only the 43,719 visible values enter inference. Hidden targets are absent.
        return np.linalg.solve(matrix, ((visible-climate[:, obs])*np.sqrt(weights[obs]) @ uo).T).T

    original_coef = coefficients(truth[:, obs])
    fresh_coef = coefficients(marked_C[:, obs])
    saved_json = json.loads(SAVED.with_suffix(".json").read_text())
    assert filehash(SAVED.with_suffix(".npz")) == saved_json["coefficients_sha256"]
    with np.load(SAVED.with_suffix(".npz")) as z:
        marked_coef = z["coefficients"]
    np.testing.assert_allclose(fresh_coef, marked_coef, rtol=0, atol=2e-12)
    basis = (u[hidden]/np.sqrt(weights[hidden])[:, None]).T
    before = original_coef @ basis + climate[:, hidden]
    after = marked_coef @ basis + climate[:, hidden]
    target = truth[:, hidden]
    w = weights[hidden].astype(float); w /= w.sum()
    e0, e1, delta = before-target, after-target, after-before
    mse0, mse1, out_mse = e0**2 @ w, e1**2 @ w, delta**2 @ w
    cross = 2*(e0*delta @ w)
    np.testing.assert_allclose(mse1-mse0, out_mse+cross, rtol=1e-7, atol=2e-12)
    metrics = dict(original_RMSE_C=float(np.sqrt(mse0.mean())), candidate_RMSE_C=float(np.sqrt(mse1.mean())),
                   task_RMSE_change_C=float(np.sqrt(mse1.mean())-np.sqrt(mse0.mean())),
                   original_MAE_C=float((abs(e0) @ w).mean()), candidate_MAE_C=float((abs(e1) @ w).mean()),
                   output_RMS_C=float(np.sqrt(out_mse.mean())), output_max_C=float(abs(delta).max()),
                   output_MSE_C2=float(out_mse.mean()), error_alignment_cross_C2=float(cross.mean()),
                   task_MSE_change_C2=float((mse1-mse0).mean()))
    scores_path = ROOT / "results/rp1_temporal_pod_diagnostics_v19/pod/scores.csv"
    with scores_path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "weekly_2022" and r["point"] == "gahsw_0"
                and r["model"] == MASK and r["support"] == "original_"+MASK]
    old = next(r for r in rows if r["repeat"] == "0")
    for k in metrics:
        if k in old:
            np.testing.assert_allclose(metrics[k], float(old[k]), rtol=1e-9, atol=2e-12, err_msg=k)
    series = []
    regional = {"reference_mean_C": target @ w, "before_mean_C": before @ w, "after_mean_C": after @ w}
    for i, d in enumerate(dates):
        series.append(dict(date=str(d), **{k: float(v[i]) for k, v in regional.items()},
                           before_RMSE_C=float(np.sqrt(mse0[i])), after_RMSE_C=float(np.sqrt(mse1[i])),
                           RMSE_change_C=float(np.sqrt(mse1[i])-np.sqrt(mse0[i])),
                           output_RMS_C=float(np.sqrt(out_mse[i]))))
    csv_path = OUT / "reconstruction_before_after.csv"
    with csv_path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(series[0])); writer.writeheader(); writer.writerows(series)
    with (OUT / "reconstruction_hidden_positions.csv").open("w") as f:
        writer = csv.writer(f); writer.writerow(["ocean_index", "latitude", "longitude", "area_weight"])
        for i, a in enumerate(np.flatnonzero(hidden)):
            writer.writerow([a, float(lat[a]), float(lon[a]), float(w[i])])
    run_metrics = json.loads((RUN / "metrics.json").read_text())
    assert run_metrics["detected"] and run_metrics["observed_gate"]
    assert np.count_nonzero(marked_C[:, obs]-truth[:, obs]) == saved_json["metrics"]["observed_modified_values"]
    evidence = dict(
        selection="Retain the previously displayed GAHSW gahsw_0 r000 case and its existing block_nino34 mask; show all 52 weeks and all 500 hidden cells. Explanatory selection, not random or preregistered.",
        dataset="weekly_2022", point="gahsw_0", method="GAHSW", repeat=0, mask=MASK,
        hidden_cells=int(hidden.sum()), visible_cells=len(obs), weeks=len(dates), grid_point_weeks=int(target.size),
        date_start=str(dates[0]), date_end=str(dates[-1]), rank=rank, relative_penalty=penalty,
        reference="Unwatermarked OISST hidden values; not independent in situ truth. Only visible values enter inference.",
        protocol="Embed in the existing complete product, then use the identical missing mask, fixed model, target and weights in both runs.",
        literature=[dict(authors="Beckers, Barth and Alvera-Azcarate", year=2006, section="3, printed p.185",
                         url="https://os.copernicus.org/articles/2/183/2006/os-2-183-2006.pdf",
                         supports="Artificially withhold known SST and compare reconstruction with withheld values using RMS error. This project does not implement full DINEOF or retune the model on test results."),
                    dict(authors="Everson and Sirovich", year=1995,
                         url="https://empslocal.ex.ac.uk/people/staff/reverson/archive/pubs/gappy-abs.html",
                         supports="Estimate coefficients of known empirical eigenfunctions by least squares from partial observations.")],
        metrics=metrics, watermark={k: run_metrics[k] for k in ["information_bits", "BER", "detected", "null_accepted", "null_families", "input_RMS_C", "input_max_C", "observed_gate", "side_bytes", "restoration_exact"]},
        weekly_RMSE_change_range_C=[float((np.sqrt(mse1)-np.sqrt(mse0)).min()), float((np.sqrt(mse1)-np.sqrt(mse0)).max())],
        existing_same_config_repeats=[{k: r[k] for k in ["repeat", "detected", "observed_gate", "original_RMSE_C", "candidate_RMSE_C", "task_RMSE_change_C", "output_RMS_C"]} for r in rows],
        checks=dict(original_and_marked_input_hashes_match=True, saved_coefficients_replayed=True,
                    coefficients_max_absolute_difference=float(abs(fresh_coef-marked_coef).max()),
                    archived_v19_scores_replayed=True, error_decomposition_checked=True,
                    hidden_values_excluded_from_inference=True, new_embeddings=0, new_training=0),
        extracted_input_sha256=dict(original=arrhash(packed), marked=arrhash(marked), dates=arrhash(dates), mask=arrhash(hidden)),
        source_sha256={str(p.relative_to(ROOT)): filehash(p) for p in [POD/"representation.npz", POD/"reconstruction_model.npz", POD/"missing_masks.npz",
                        RUN/"candidate.npz", RUN/"metrics.json", SAVED.with_suffix(".npz"), SAVED.with_suffix(".json"), scores_path, csv_path, Path(__file__)]},
        weekly_source=dict(path=str(source.relative_to(ROOT)), selected_time_indices=selected.tolist(), size_bytes=source.stat().st_size,
                           extracted_array_hash_checked_against_original_experiment=True))
    (OUT / "reconstruction_before_after_audit.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"metrics": metrics, "weekly_RMSE_change_range_C": evidence["weekly_RMSE_change_range_C"],
                      "regional_temperature_range_C": [float(min(v.min() for v in regional.values())), float(max(v.max() for v in regional.values()))],
                      "rows": len(series), "checks": evidence["checks"]}, ensure_ascii=False))
    return evidence


if __name__ == "__main__":
    build()
