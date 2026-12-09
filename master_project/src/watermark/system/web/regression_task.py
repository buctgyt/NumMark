"""Clean-trained Ridge regression; identical-feature groups never cross splits."""
import csv
import json
import shutil
import time
import numpy as np

from watermark.benchmark.numerical_tabular_v1 import metrics
from . import classification_task as numeric
from .csv_data import file_hash
from .service import InputError, write_json

TASK_ID = "numeric_ridge_regression"


def validate(info, spec):
    # Same feature, seed and fraction contract; different target semantics.
    checked = numeric.validate(info, {**spec, "id": numeric.TASK_ID})
    checked["id"] = TASK_ID
    field = info["fields"][info["columns"].index(checked["label"])]
    if field["kind"] not in ("integer", "number") or field["missing"] or field["nonfinite"]:
        raise InputError("回归目标需为无缺失的有限数值")
    if max(abs(field["minimum"]), abs(field["maximum"])) > 1e12:
        raise InputError("回归目标绝对值超过 1e12，请先调整单位")
    return checked


def group_split(data, columns, seed, fraction):
    unique, groups = numeric.feature_groups(data, columns)
    if len(unique) < 4:
        raise InputError("回归至少需要 4 个不同的特征样本组")
    order = np.random.default_rng(seed).permutation(len(unique))
    count = max(2, min(len(unique) - 2, round(len(unique) * fraction)))
    held = np.zeros(len(unique), dtype=bool)
    held[order[:count]] = True
    return np.flatnonzero(~held[groups]), np.flatnonzero(held[groups]), len(unique)


def evaluate(directory, info, data, marked_column, watermark_column, spec, output, update,
             replay_directory=None):
    started = time.perf_counter()
    columns = [info["columns"].index(c) for c in spec["features"]]
    y = np.asarray(data[:, info["columns"].index(spec["label"])])
    update("training", 62)
    if replay_directory:
        with np.load(replay_directory / "model.npz", allow_pickle=False) as z:
            model = {k: z[k] for k in ("mean", "scale", "weight")}
        train = np.load(replay_directory / "train_rows.npy", allow_pickle=False)
        test = np.load(replay_directory / "test_rows.npy", allow_pickle=False)
        split = json.loads((replay_directory / "split.json").read_text())
        shutil.copyfile(replay_directory / "model.npz", output / "model.npz")
    else:
        train, test, groups = group_split(data, columns, spec["seed"], spec["test_fraction"])
        model = numeric.fit(data, columns, y, train)
        split = {"policy": "random identical-feature groups; train clean, test both branches",
                 "seed": spec["seed"], "requested_test_fraction": spec["test_fraction"],
                 "train_rows": len(train), "test_rows": len(test), "unique_feature_groups": groups,
                 "group_overlap": 0}
        np.savez(output / "model.npz", **model)
    np.save(output / "train_rows.npy", train)
    np.save(output / "test_rows.npy", test)
    write_json(output / "split.json", split)
    training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    update("evaluating", 74)
    predictions = [np.empty(len(test)) for _ in range(2)]
    wm_index = spec["features"].index(watermark_column) if watermark_column in spec["features"] else None
    examples, offset, changed = [], 0, 0
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "target", "original_prediction", "watermarked_prediction", "delta"])
        for ids in numeric.blocks(test):
            x = np.array(data[ids][:, columns])
            p0 = np.column_stack([np.ones(len(ids)), (x - model["mean"]) / model["scale"]]) @ model["weight"]
            if wm_index is not None:
                x[:, wm_index] = marked_column[ids]
            p1 = np.column_stack([np.ones(len(ids)), (x - model["mean"]) / model["scale"]]) @ model["weight"]
            if not np.isfinite(p0).all() or not np.isfinite(p1).all():
                raise InputError("回归预测不是有限数值，请检查数据尺度")
            for side, values in enumerate((p0, p1)):
                predictions[side][offset:offset + len(ids)] = values
            for i, a, b in zip(ids, p0, p1):
                writer.writerow([int(i), y[i], a, b, b - a])
                if abs(b - a) > 1e-12:
                    changed += 1
                    if len(examples) < 20:
                        examples.append({"row": int(i), "original": float(a), "watermarked": float(b)})
            offset += len(ids)
    values = [metrics(y[test], p, "regression") for p in predictions]
    delta = {k: values[1][k] - values[0][k] if values[0][k] is not None else None for k in values[0]}
    diffs = predictions[1] - predictions[0]
    identity = {"id": TASK_ID, "name": "通用数值特征 Ridge 回归", "protocol": "train_clean_holdout_inference",
                "trained_in_this_run": not bool(replay_directory), "model_sha256": file_hash(output / "model.npz"), "training": split}
    task = {"status": "completed", "original": values[0], "watermarked": values[1], "delta": delta,
            "label_status": "available", "evaluation_rows": len(test), "training_rows": len(train),
            "prediction_changed_count": changed, "prediction_changed_fraction": changed / len(test),
            "prediction_change_tolerance": 1e-12, "score_mae": float(np.abs(diffs).mean()),
            "prediction_delta_rmse": float(np.sqrt(np.mean(diffs ** 2))), "changed_examples": examples,
            "score_kind": "continuous_target_units", "split": split, "watermark_feature_used": wm_index is not None}
    return identity, task, {"training_seconds": training_seconds, "paired_regression_seconds": time.perf_counter() - started}
