"""Explicit-data adapter for the unchanged v13/v14 POD and LSTM equations."""

from datetime import date
from pathlib import Path

from .common import atomic_json, read_json
from .replay_support import (array_hash, arrays, engineering_json, evaluation_records, exact_array, exact_json,
                             legacy, materialize_difference, require, save_native,
                             scientific_units, task_card, write_dataset)


def run(root: Path, case: dict, out: Path, device: str):
    import netCDF4
    import numpy as np
    import torch
    cfg = case["inputs"]
    require(device.startswith("cuda:") and torch.cuda.is_available(),
            "cuda_unavailable", "neural replay requires CUDA; no CPU fallback")
    pod = root / cfg["pod"]
    ref = arrays(pod / "evaluation_reference.npz")
    rep = arrays(pod / "representation.npz")
    model = arrays(pod / "reconstruction_model.npz")
    masks = arrays(pod / "missing_masks.npz")
    frozen_protocol = read_json(root / cfg["reconstruction"] / "protocol.json")
    ocean = ref["ocean_flat_indices"]
    with netCDF4.Dataset(root / cfg["netcdf"]) as nc:
        values = nc["sst"]
        scientific_units(str(values.units))
        values.set_auto_maskandscale(False)
        require(values.dtype == np.dtype("int16") and float(values.add_offset) == 0,
                "invalid_native_encoding", "weekly int16 without offset")
        scale = float(values.scale_factor)
        require(scale == frozen_protocol["native_scale"], "inconsistent_encoding", "weekly scale")
        dates_all = np.array([str(v)[:10] for v in netCDF4.num2date(
            nc["time"][:], nc["time"].units)], dtype="datetime64[D]")
        indices = np.flatnonzero((dates_all >= np.datetime64(f"{case['year']}-01-01")) &
                                 (dates_all < np.datetime64(f"{case['year']+1}-01-01")))
        dates = dates_all[indices]
        require(dates.astype(str).tolist() == frozen_protocol["actual_times"] and
                np.all(np.diff(dates) == np.timedelta64(7, "D")),
                "time_mapping_mismatch", "frozen weekly dates")
        q = np.asarray(values[indices]).reshape(len(indices), -1)[:, ocean].T.copy()
        full = np.asarray(values[1253:int(indices[-1])+1]).reshape(
            int(indices[-1])+1-1253, -1)[:, ocean].astype(float)*scale
        coordinates = ref["coordinates"]
        exact_array(np.array(nc["lat"][:])[ocean//360].astype(coordinates.dtype),
                    coordinates[:, 0], "latitude_mapping")
        exact_array(np.array(nc["lon"][:])[ocean % 360].astype(coordinates.dtype),
                    coordinates[:, 1], "longitude_mapping")
    require(not np.any(q == -32768), "missing_native_values", "weekly ocean")
    folder = root / cfg["artifact"]
    marked = materialize_difference(root, folder, q)
    marked, readback = save_native(out, "candidate", marked)
    artifact_id = write_dataset(
        out, case, original=q, candidate=marked, dates=dates,
        coordinates={"indices": ocean, "lat": coordinates[:, 0], "lon": coordinates[:, 1],
                     "source_time_indices": indices},
        score=np.ones(len(dates), bool), scale=scale, branch="weekly",
        context={"LSTM_continuous_source_indices": [1253, int(indices[-1])+1],
                 "LSTM_fit_indices": [0, 1253], "burn_in_fit_weeks": 50})
    truth, candidate = q.T.astype(float)*scale, marked.T.astype(float)*scale
    g = legacy(root, "grouped_budget_v13")
    rank = int(model["rank"])
    u = rep["U_area_weighted"][:, :rank]
    weights = rep["weights"]
    basis = (u / np.sqrt(weights)[:, None]).T
    iso_weeks = np.array([date.fromisoformat(str(d)).isocalendar()[1] for d in dates])
    climatology = rep["climatology_C"][iso_weeks-1]
    checks, metrics_by_condition, supports, entries = [readback], {}, {}, []
    historical_detection = read_json(folder / "metrics.json")
    output = out / "downstream"
    output.mkdir()

    def persist(condition, prediction, original, support, weight, coefficients, observed, identity):
        met, regions = g.base.metrics(prediction, original, truth, support, weight, coordinates)
        row = dict(dataset=case["dataset"], point=cfg["point"], method=case["method"],
                   repeat=cfg["repeat"], condition=condition,
                   detected=historical_detection["detected"],
                   observed_gate=historical_detection["observed_gate"],
                   observed_modified_values=int(np.count_nonzero(observed)), **met)
        stem = root / cfg["reconstruction"] / condition / f"{cfg['point']}_r{cfg['repeat']:03d}"
        frozen = read_json(stem.with_suffix(".json"))
        # Retain computed diagnostic values even when validation subsequently fails.
        np.savez_compressed(output / f"{condition}.npz", coefficients=coefficients, support=support)
        atomic_json(output / f"{condition}.json", {"metrics": row, "regions": regions})
        tolerance = case.get("engineering_comparison", {}).get("scalar_absolute_tolerance", 0)
        checks.append(engineering_json(row, frozen["metrics"], f"{condition}:metrics",
                                       absolute_tolerance=tolerance))
        checks.append(engineering_json(regions, frozen["regions"], f"{condition}:regions",
                                       absolute_tolerance=tolerance))
        checks.append(exact_array(coefficients, arrays(stem.with_suffix(".npz"))["coefficients"],
                                  f"{condition}:coefficients"))
        checks.append(identity)
        metrics_by_condition[condition] = {"metrics": row, "regions": regions}
        support_record = {
            "scored_cells": int(support.sum()), "scored_weeks": len(dates),
            "cell_time_values": int(support.sum()*len(dates)),
            "mask_sha256": array_hash(support), "weights_sha256": array_hash(weight),
            "dates_sha256": array_hash(dates), "common_target_sha256": array_hash(truth),
            "observation_definition": (cfg["lstm"]+"/original/cpqr_sensor_indices.npy"
                                       if condition == "lstm_seed0" else
                                       f"{cfg['pod']}/missing_masks.npz:{condition[4:]} complement"),
        }
        supports[condition] = support_record
        entries.append(dict(id=condition, value=met,
                            units={k: "count" if k == "scored_cells" else "degree_Celsius" for k in met},
                            support=support_record,
                            denominator={"scored_cell_weeks": support_record["cell_time_values"]}))

    for name in cfg["pod_masks"]:
        hidden = masks[name]
        require(hidden.dtype == np.bool_ and hidden.shape == (q.shape[0],) and hidden.any()
                and (~hidden).any(), "invalid_observation_mask", name)
        observed = np.flatnonzero(~hidden)
        uo = u[observed]
        gram = uo.T @ uo
        matrix = gram + float(model["relative_penalty"])*np.trace(gram)/rank*np.eye(rank)

        def infer(values):
            coef = np.linalg.solve(matrix, ((values-climatology[:, observed]) *
                                   np.sqrt(weights[observed]) @ uo).T).T
            return coef @ basis + climatology, coef

        original, _ = infer(truth[:, observed])
        identity, _ = infer(truth[:, observed].copy())
        pred, coef = infer(candidate[:, observed])
        persist("pod_"+name, pred, original, hidden, weights, coef,
                candidate[:, observed]-truth[:, observed],
                exact_array(identity, original, f"pod_{name}:unmodified_control"))

    torch.cuda.set_device(torch.device(device))
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lstm = root / cfg["lstm"]
    manifest = read_json(lstm / "manifest.json")
    require(manifest["split"]["fit_indices"] == [0, 1253] and
            manifest["split"]["burn_in_weeks"] == 50 and not manifest["split"]["test_access"],
            "training_history_mismatch", "frozen LSTM fit history")
    ar = {name: np.load(lstm / "original" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
          for name in ["train_mean", "train_anomalies", "ocean_indices", "cpqr_sensor_indices",
                       "Phi_300", "B_pseudoinverse", "Z"]}
    checks.append(exact_array(ar["ocean_indices"], ocean, "LSTM_ocean_mapping"))
    positions = indices - 1253
    checks.append(exact_array(full[positions], truth, "continuous_context_score_mapping"))
    tensor = lambda x: torch.as_tensor(np.array(x), dtype=torch.float64, device=device)
    phi, bplus, z = [tensor(ar[n]) for n in ["Phi_300", "B_pseudoinverse", "Z"]]
    mean = tensor(ar["train_mean"])[:, None]
    sensors = np.array(ar["cpqr_sensor_indices"], int)
    burn = tensor(ar["train_anomalies"][sensors, -50:])
    inputs = tensor(full[:, sensors].T) - mean[sensors]
    checkpoint = lstm / "paired_original/seed_0"
    state = torch.load(checkpoint / "trained_lstm.pt", map_location=device, weights_only=True)
    kernel = legacy(root, "sdeim.lstm").KernelLSTM
    with torch.device(device):
        net = kernel(int(state["input_size"]), int(state["hidden_size"]), int(state["output_size"]))
    net.load_state_dict(state["model_state_dict"])
    net.eval()
    im, ist, tm, tst = [tensor(np.load(checkpoint / f"{n}.npy", allow_pickle=False))[:, None]
                       for n in ["input_mean", "input_std", "target_mean", "target_std"]]

    def infer_lstm(values):
        with torch.no_grad():
            seq = torch.cat([(burn-im)/ist, (values-im)/ist], 1).T[None].float()
            require(seq.is_cuda, "cuda_unavailable", "input tensor is not CUDA")
            pred, _ = net(seq)
            xi = pred[0, 50:].T.double()*tst+tm
            coef = bplus @ values + z @ xi
            chosen = coef[:, positions]
            return (phi @ chosen + mean).T.cpu().numpy(), chosen.cpu().numpy()

    original, _ = infer_lstm(inputs)
    identity, _ = infer_lstm(inputs.clone())
    altered = inputs.clone()
    altered[:, positions] = tensor(candidate[:, sensors].T)-mean[sensors]
    pred, coef = infer_lstm(altered)
    persist("lstm_seed0", pred, original, np.ones(truth.shape[1], bool),
            np.ones(truth.shape[1]), coef, candidate[:, sensors]-truth[:, sensors],
            exact_array(identity, original, "lstm_seed0:unmodified_control"))
    evaluation_records(out, root, case, metrics_by_condition, entries, artifact_id)
    task_card(out, case, context={"LSTM_continuous_source_indices": [1253, int(indices[-1])+1],
                                 "fit_indices": [0, 1253], "burn_in_fit_weeks": 50,
                                 "POD_training_history": cfg["pod_registry"]},
              references={"POD": cfg["pod"], "LSTM": cfg["lstm"], "silent_retraining": False},
              support=supports, units=["degree_Celsius"], cuda=True)
    atomic_json(out / "detection_link.json", {
        "status": "imported_existing_detection_not_recomputed", "artifact_id": artifact_id,
        "source": f"{cfg['artifact']}/detection.json", "native_array_sha256": array_hash(marked),
        "detected": historical_detection["detected"], "private_key_access": False})
    return {"checks": checks, "artifact_id": artifact_id, "metric_count": len(entries),
            "support": supports, "device": device, "GPU": torch.cuda.get_device_name(),
            "scientific_status": "measured", "business_status": "not_evaluated"}
