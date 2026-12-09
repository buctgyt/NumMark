"""Numeric-feature classification with clean-only training and a shared held-out test set."""
from __future__ import annotations

import csv
import hashlib
import shutil
import time

import numpy as np

from watermark.benchmark.numerical_tabular_v1 import metrics
from .csv_data import CHUNK_ROWS, file_hash
from .service import InputError, write_json

TASK_ID = "numeric_ridge_holdout"


def validate(info, spec):
    if not isinstance(spec, dict) or set(spec) - {"id", "label", "features", "seed", "test_fraction"}:
        raise InputError("下游任务配置无效")
    if spec.get("id") == "none":
        return {"id": "none"}
    if spec.get("id") != TASK_ID:
        raise InputError("下游任务未登记")
    label, features = spec.get("label"), spec.get("features")
    if label not in info["columns"] or not isinstance(features, list) or not 1 <= len(features) <= 128:
        raise InputError("分类需选择标签和 1–128 个数值特征")
    if any(not isinstance(f, str) for f in features) or len(set(features)) != len(features) or label in features:
        raise InputError("特征不可重复或包含标签")
    fields = {f["name"]: f for f in info["fields"]}
    for name in features:
        f = fields.get(name)
        if not f or f["kind"] not in ("integer", "number") or f["missing"] or f["nonfinite"]:
            raise InputError(f"特征「{name}」需为无缺失的有限数值；文本特征请先编码或取消选择")
        if max(abs(f["minimum"]), abs(f["maximum"])) > 1e12:
            raise InputError(f"特征「{name}」绝对值超过 1e12，请先调整单位或尺度")
    seed, fraction = spec.get("seed", 42), spec.get("test_fraction", 0.2)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise InputError("随机种子需为 0 到 4294967295 的整数")
    if type(fraction) not in (int, float) or not 0.1 <= fraction <= 0.5:
        raise InputError("测试比例需在 0.1 到 0.5 之间")
    return {"id": TASK_ID, "label": label, "features": features, "seed": seed, "test_fraction": fraction}


def targets(path, info, label):
    codes, values = {}, np.empty(info["rows"], dtype=np.int32)
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        j = next(reader).index(label)
        for i, row in enumerate(reader):
            value = row[j]
            if not value.strip() or len(value) > 128:
                raise InputError("分类标签不能为空或超过 128 字符")
            if value not in codes:
                codes[value] = len(codes)
            if len(codes) > 100:
                raise InputError("分类当前最多支持 100 类；请检查是否误选连续值或 ID 为标签")
            values[i] = codes[value]
    if len(codes) < 2:
        raise InputError("分类至少需要两个标签类别")
    names = sorted(codes)
    mapping = np.array([names.index(k) for k in codes])
    return mapping[values], names


def feature_groups(data, columns):
    """Identical feature vectors share a partition in every numeric task."""
    hashes = np.empty(len(data), dtype="V16")
    for start in range(0, len(data), CHUNK_ROWS):
        x = np.ascontiguousarray(data[start:start + CHUNK_ROWS, columns], dtype="<f8")
        x[x == 0] = 0  # Normalize signed zero before grouping.
        for k, row in enumerate(x):
            hashes[start + k] = hashlib.blake2b(row.tobytes(), digest_size=16).digest()
    return np.unique(hashes, return_inverse=True)


def group_split(data, columns, y, seed, fraction):
    unique, groups = feature_groups(data, columns)
    low = np.full(len(unique), len(np.unique(y)), dtype=np.int32)
    high = np.full(len(unique), -1, dtype=np.int32)
    np.minimum.at(low, groups, y)
    np.maximum.at(high, groups, y)
    if not np.array_equal(low, high):
        raise InputError("相同特征出现冲突标签；请先处理标签冲突或补充区分特征")
    rng = np.random.default_rng(seed)
    held = np.zeros(len(unique), dtype=bool)
    for c in np.unique(y):
        ids = np.flatnonzero(low == c)
        if len(ids) < 2:
            raise InputError("每类至少需要两个不同的特征样本组，才能分离训练与测试")
        rng.shuffle(ids)
        n = max(1, min(len(ids) - 1, int(round(len(ids) * fraction))))
        held[ids[:n]] = True
    test = held[groups]
    return np.flatnonzero(~test), np.flatnonzero(test), len(unique)


def blocks(indices):
    for start in range(0, len(indices), CHUNK_ROWS):
        yield indices[start:start + CHUNK_ROWS]


def fit(data, columns, y, train, classes=None):
    # Online moments avoid cancellation for large-offset numeric columns.
    mean, m2, count = np.zeros(len(columns)), np.zeros(len(columns)), 0
    for ids in blocks(train):
        x = np.asarray(data[ids][:, columns])
        batch_mean = x.mean(0)
        change = batch_mean - mean
        total = count + len(x)
        m2 += ((x - batch_mean) ** 2).sum(0) + change ** 2 * count * len(x) / total
        mean += change * len(x) / total
        count = total
    scale = np.sqrt(m2 / count)
    scale[scale < 1e-12] = 1
    gram, rhs = np.zeros((len(columns) + 1,) * 2), np.zeros((len(columns) + 1, classes)) if classes is not None else np.zeros(len(columns) + 1)
    for ids in blocks(train):
        z = np.column_stack([np.ones(len(ids)), (data[ids][:, columns] - mean) / scale])
        gram += z.T @ z
        rhs += z.T @ (np.eye(classes)[y[ids]] if classes is not None else y[ids])
    regularizer = np.eye(len(gram))
    regularizer[0, 0] = 0
    weight = np.linalg.solve(gram + regularizer, rhs)
    if not np.isfinite(weight).all():
        raise InputError("模型拟合未得到有限参数，请检查数据尺度")
    return {"mean": mean, "scale": scale, "weight": weight}


def evaluate(directory, info, data, marked_column, watermark_column, spec, output, update,
             replay_directory=None):
    started = time.perf_counter()
    columns = [info["columns"].index(c) for c in spec["features"]]
    y, names = targets(directory / "input.csv", info, spec["label"])
    update("training", 62)
    if replay_directory:
        with np.load(replay_directory / "model.npz", allow_pickle=False) as z:
            model = {k: z[k] for k in ("mean", "scale", "weight")}
        train = np.load(replay_directory / "train_rows.npy", allow_pickle=False)
        test = np.load(replay_directory / "test_rows.npy", allow_pickle=False)
        import json
        split = json.loads((replay_directory / "split.json").read_text())
    else:
        train, test, group_count = group_split(data, columns, y, spec["seed"], spec["test_fraction"])
        model = fit(data, columns, y, train, len(names))
        split = {"policy": "stratified identical-feature groups; train clean, test both branches",
                 "seed": spec["seed"], "requested_test_fraction": spec["test_fraction"],
                 "train_rows": len(train), "test_rows": len(test), "unique_feature_groups": group_count,
                 "group_overlap": 0, "classes": names,
                 "train_class_counts": np.bincount(y[train], minlength=len(names)).tolist(),
                 "test_class_counts": np.bincount(y[test], minlength=len(names)).tolist()}
    if replay_directory:
        shutil.copyfile(replay_directory / "model.npz", output / "model.npz")
    else:
        np.savez(output / "model.npz", **model, classes=np.asarray(names))
    np.save(output / "train_rows.npy", train)
    np.save(output / "test_rows.npy", test)
    write_json(output / "split.json", split)
    train_seconds = time.perf_counter() - started
    update("evaluating", 74)
    started = time.perf_counter()
    predictions, scores = [np.empty(len(test), dtype=np.int32) for _ in range(2)], [None, None]
    if len(names) == 2:
        scores = [np.empty((len(test), 2)) for _ in range(2)]
    differences, changed, examples = 0.0, 0, []
    wm_index = spec["features"].index(watermark_column) if watermark_column in spec["features"] else None
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row_index", "target", "original_prediction", "watermarked_prediction", "changed"])
        offset = 0
        for ids in blocks(test):
            x = np.array(data[ids][:, columns])
            s0 = np.column_stack([np.ones(len(ids)), (x - model["mean"]) / model["scale"]]) @ model["weight"]
            if wm_index is not None:
                x[:, wm_index] = marked_column[ids]
            s1 = np.column_stack([np.ones(len(ids)), (x - model["mean"]) / model["scale"]]) @ model["weight"]
            p0, p1 = s0.argmax(1), s1.argmax(1)
            predictions[0][offset:offset + len(ids)] = p0
            predictions[1][offset:offset + len(ids)] = p1
            if len(names) == 2:
                scores[0][offset:offset + len(ids)] = s0
                scores[1][offset:offset + len(ids)] = s1
            differences += float(np.abs(s1 - s0).sum())
            changed += int(np.count_nonzero(p0 != p1))
            for i, a, b in zip(ids, p0, p1):
                writer.writerow([int(i), names[y[i]], names[a], names[b], int(a != b)])
                if a != b and len(examples) < 20:
                    examples.append({"row": int(i), "original": names[a], "watermarked": names[b]})
            offset += len(ids)
    values = [metrics(y[test], predictions[i], "classification", np.arange(len(names)), scores[i]) for i in (0, 1)]
    for value in values:
        value["classes"] = names
        value.setdefault("auroc", None)
    delta = {k: values[1][k] - values[0][k] if values[0][k] is not None else None for k in ("accuracy", "macro_f1", "auroc")}
    identity = {"id": TASK_ID, "name": "通用数值特征 Ridge 分类", "classes": names,
                "protocol": "train_clean_holdout_inference", "trained_in_this_run": not bool(replay_directory),
                "model_sha256": file_hash(output / "model.npz"), "training": split}
    task = {"status": "completed", "original": values[0], "watermarked": values[1], "delta": delta,
            "label_status": "available", "evaluation_rows": len(test), "training_rows": len(train),
            "prediction_changed_count": changed, "prediction_changed_fraction": changed / len(test),
            "score_mae": differences / (len(test) * len(names)), "changed_examples": examples,
            "score_kind": "ridge_class_scores_not_probabilities", "split": split,
            "watermark_feature_used": wm_index is not None}
    return identity, task, {"training_seconds": train_seconds, "paired_classification_seconds": time.perf_counter() - started}
