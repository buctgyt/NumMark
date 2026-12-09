"""Task plugins with fixed targets/references and explicit scoring support."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from .common import Incompatible, legacy, quality, resolve, sha256


def binary_metrics(labels, probability):
    labels = np.asarray(labels, int)
    prediction = probability >= .5
    f1 = []
    for label in (0, 1):
        tp = np.count_nonzero((labels == label) & (prediction == label))
        fp = np.count_nonzero((labels != label) & (prediction == label))
        fn = np.count_nonzero((labels == label) & (prediction != label))
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
    pos = int(labels.sum())
    neg = len(labels) - pos
    auc = None if not pos or not neg else float(
        (rankdata(probability)[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
    order = np.argsort(-probability, kind="stable")
    sorted_y = labels[order]
    ends = np.r_[np.flatnonzero(np.diff(probability[order]) != 0), len(labels) - 1]
    tp = np.cumsum(sorted_y)[ends]
    recall = tp / pos if pos else np.zeros(len(ends))
    ap = float(np.sum(np.diff(np.r_[0., recall]) * tp / (ends + 1))) if pos else None
    clipped = np.clip(probability, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return {"accuracy": float(np.mean(prediction == labels)), "macro_f1": float(np.mean(f1)),
            "roc_auc": auc, "average_precision": ap,
            "brier_score": float(np.mean((probability - labels) ** 2)),
            "log_loss": float(-np.mean(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)))}


class Task:
    def __init__(self, config, dataset):
        self.config, self.data = config, dataset
        self.kind = config["kind"]
        self.input_files = {}
        self.original = dataset.values
        self.reference = None
        if "reference_path" in config:
            path = resolve(config["reference_path"])
            self.input_files[str(path)] = sha256(path)
            with np.load(path, allow_pickle=False) as f:
                self.reference = {k: f[k] for k in f.files}
        if self.kind in ("binary_classification", "regression"):
            self._prepare_tabular()
        elif self.kind == "mhw_dhw":
            self._prepare_daily()
        elif self.kind == "fixed_pod":
            self._prepare_pod()
        else:
            raise Incompatible(f"Task plugin not connected: {self.kind}")
        self.baseline, self.original_output = self._compute(self.original)

    def _prepare_tabular(self):
        metadata = self.data.metadata
        if "split" not in metadata or "labels" not in metadata:
            raise ValueError("Tabular tasks require persisted split and labels")
        split = metadata["split"].astype(str)
        if set(split) - {"train", "development", "calibration", "test"}:
            raise ValueError("Unknown split label")
        self.train, self.test = split == "train", split == "test"
        if self.train.sum() < 4 or self.test.sum() < 2:
            raise ValueError("Insufficient train/test rows")
        self.labels = metadata["labels"].astype(float)
        if not np.isfinite(self.labels).all():
            raise ValueError("Nonfinite task labels")
        if self.kind == "binary_classification":
            if set(np.unique(self.labels)) != {0., 1.} or len(np.unique(self.labels[self.train])) != 2:
                raise Incompatible("Binary classification requires labels 0/1 and both classes in training")
        self.scenario = self.config.get("scenario", "T")
        if self.scenario not in ("I", "T"):
            raise Incompatible("Tabular task supports I or T")
        # One scaler fit to unchanged training data, reused in both branches.
        self.context_numeric = np.asarray(metadata.get("task_numeric", np.empty((len(self.original), 0))), float)
        if self.context_numeric.ndim != 2 or len(self.context_numeric) != len(self.original) or not np.isfinite(self.context_numeric).all():
            raise ValueError("Protected numeric context must align with records")
        numeric = np.column_stack([self.original, self.context_numeric])
        self.mean = numeric[self.train].mean(axis=0)
        self.std = numeric[self.train].std(axis=0)
        self.std[self.std == 0] = 1.
        categories = np.asarray(metadata.get("task_categorical", np.empty((len(self.original), 0), str)))
        if categories.ndim != 2 or len(categories) != len(self.original):
            raise ValueError("Protected categorical context must align with records")
        blocks = []
        self.feature_names = ["intercept", *metadata["column_ids"].astype(str).tolist(),
                              *metadata.get("task_numeric_names", np.array([], str)).astype(str).tolist()]
        self.category_vocabulary = {}
        for j, name in enumerate(metadata.get("task_categorical_names", [])):
            known = np.unique(categories[self.train, j])
            self.category_vocabulary[str(name)] = known.astype(str).tolist()
            blocks.append((categories[:, j, None] == known[None, :]).astype(float))
            blocks.append((~np.isin(categories[:, j], known)).astype(float)[:, None])
            self.feature_names.extend([f"{name}={v}" for v in known] + [f"{name}=<UNKNOWN>"])
        self.one_hot = np.column_stack(blocks) if blocks else np.empty((len(self.original), 0))
        self.penalty = float(self.config.get("l2", 1.))
        if not np.isfinite(self.penalty) or self.penalty <= 0:
            raise ValueError("Positive L2 regularization required")
        self.optimizer_maxiter = int(self.config.get("optimizer_maxiter", 500))
        if self.optimizer_maxiter < 1:
            raise ValueError("Positive optimizer iteration limit required")
        self.optimization_log = []
        self.fixed_weights = self._fit(self.original[self.train])

    def _features(self, x, rows):
        numeric = np.column_stack([x, self.context_numeric[rows]])
        return np.column_stack([np.ones(len(x)), (numeric - self.mean) / self.std, self.one_hot[rows]])

    def _fit(self, x):
        x = self._features(x, self.train)
        y = self.labels[self.train]
        penalty = np.r_[0., np.full(x.shape[1] - 1, self.penalty)]
        if self.kind == "regression":
            return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y)

        def objective(w):
            z = x @ w
            return (np.logaddexp(0, z).sum() - y @ z + .5 * np.sum(penalty * w ** 2),
                    x.T @ (expit(z) - y) + penalty * w)

        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                          options={"maxiter": self.optimizer_maxiter, "ftol": 1e-12})
        self.optimization_log.append({"success": bool(result.success), "iterations": int(result.nit),
                                      "objective": float(result.fun), "gradient_inf": float(np.max(np.abs(result.jac))),
                                      "message": str(result.message), "maxiter": self.optimizer_maxiter})
        if not result.success:
            raise RuntimeError(f"Logistic baseline did not converge: {result.message}")
        return result.x

    def _prepare_daily(self):
        if self.data.config.get("domain") != "sst" or self.data.config.get("axes") != ["cell", "time"]:
            raise Incompatible("MHW/DHW requires SST [cell,time] with Celsius values")
        self.dates = np.asarray(self.data.metadata["dates"], dtype="datetime64[D]")
        if len(self.dates) != self.original.shape[1] or len(self.dates) < 90:
            raise ValueError("Daily task requires aligned dates and >=90 days of history")
        legacy("daily_mhw_dhw_v1").calendar(self.dates)
        ref = self.reference
        if ref is None or not {"seasonal", "threshold", "mmm", "cell_ids"} <= set(ref):
            raise ValueError("Daily task requires fixed climatology, MMM and cell identities")
        n = self.original.shape[0]
        if ref["seasonal"].shape != (366, n) or ref["threshold"].shape != (366, n) or ref["mmm"].shape != (n,):
            raise ValueError("Climatology shape mismatch")
        if not np.array_equal(ref["cell_ids"].astype(str), self.data.metadata["row_ids"].astype(str)):
            raise ValueError("Climatology cell identities do not match data")
        if any(not np.isfinite(ref[k]).all() for k in ("seasonal", "threshold", "mmm")) or not np.all(ref["threshold"] > ref["seasonal"]):
            raise ValueError("Invalid fixed scientific references")
        self.scoring = ((self.dates >= np.datetime64(self.config["score_start"])) &
                        (self.dates <= np.datetime64(self.config["score_end"])))
        if not self.scoring.any() or np.flatnonzero(self.scoring)[0] < 89:
            raise ValueError("Scored dates must include >=89 preceding days")

    def _prepare_pod(self):
        ref = self.reference
        if ref is None:
            raise ValueError("Fixed POD reference required")
        self.basis = np.asarray(ref["basis"], float)
        self.mean = np.asarray(ref["mean"], float)
        raw_sensors = np.asarray(ref["sensors"])
        if raw_sensors.dtype.kind not in "iu":
            raise ValueError("Integer sensor positions required")
        self.sensors = raw_sensors.astype(int)
        self.truth = np.asarray(ref["truth"], float)
        self.scoring = np.asarray(ref["score_mask"], bool)
        n, t = self.original.shape
        if self.basis.ndim != 2 or self.basis.shape[0] != n or self.mean.shape != (n,) or self.truth.shape != (n, t) or self.scoring.shape != (n, t):
            raise ValueError("Fixed POD shape mismatch")
        if not np.array_equal(ref["cell_ids"].astype(str), self.data.metadata["row_ids"].astype(str)):
            raise ValueError("Fixed POD cell identities mismatch")
        if not np.array_equal(ref["column_ids"].astype(str), self.data.metadata["column_ids"].astype(str)):
            raise ValueError("Fixed POD time/column identities mismatch")
        if self.sensors.ndim != 1 or not len(self.sensors) or len(np.unique(self.sensors)) != len(self.sensors) or self.sensors.min() < 0 or self.sensors.max() >= n:
            raise ValueError("Invalid sensor indices")
        if not self.scoring.any() or not all(np.isfinite(a).all() for a in (self.basis, self.mean, self.truth)):
            raise ValueError("Invalid POD reference or empty scoring support")
        self.pinv = np.linalg.pinv(self.basis[self.sensors])

    def embedding_rows(self):
        if self.kind in ("binary_classification", "regression"):
            return self.train if self.scenario == "T" else self.test
        return np.ones(len(self.original), bool)

    def _compute(self, x):
        if self.kind in ("binary_classification", "regression"):
            weights = self._fit(x[self.train]) if self.scenario == "T" else self.fixed_weights
            # Training-data experiments always use the untouched common test.
            test_x = self.original[self.test] if self.scenario == "T" else x[self.test]
            prediction = self._features(test_x, self.test) @ weights
            truth = self.labels[self.test]
            if self.kind == "binary_classification":
                prediction = expit(prediction)
                metrics = binary_metrics(truth, prediction)
            else:
                metrics = quality(truth, prediction)
                denom = float(np.sum((truth - truth.mean()) ** 2))
                metrics["r2"] = 1 - float(np.sum((prediction - truth) ** 2)) / denom if denom else None
            return metrics, {"prediction": prediction, "truth": truth, "test_rows": np.flatnonzero(self.test),
                             "weights": weights, "training_mean": self.mean, "training_std": self.std,
                             "feature_names": np.asarray(self.feature_names)}
        if self.kind == "mhw_dhw":
            mod = legacy("daily_mhw_dhw_v1")
            ref = self.reference
            a, category, events = mod.mhw_events(self.dates, x.T, ref["seasonal"], ref["threshold"])
            _, dhw, level, level7 = mod.dhw_metrics(x.T, ref["mmm"])
            score = self.scoring
            events = [e for e in events if e["start"] <= self.config["score_end"] and e["end"] >= self.config["score_start"]]
            return {"event_cell_days": int(a[score].sum()), "events_overlapping_score": len(events),
                    "censored_events": sum(e["censored"] for e in events),
                    "mean_dhw": float(dhw[score].mean()), "max_dhw": float(dhw[score].max())}, {
                        "membership": a[score], "category": category[score], "dhw": dhw[score],
                        "level": level[score], "level7": level7[score], "dates": self.dates[score],
                        "events": events}
        prediction = self.mean[:, None] + self.basis @ self.pinv @ (x[self.sensors] - self.mean[self.sensors, None])
        return quality(self.truth[self.scoring], prediction[self.scoring]), {
            "prediction": prediction[self.scoring], "truth": self.truth[self.scoring],
            "score_mask": self.scoring, "sensors": self.sensors}

    def evaluate(self, x):
        metrics, output = self._compute(x)
        delta = {k: metrics[k] - v for k, v in self.baseline.items()
                 if isinstance(v, (int, float)) and isinstance(metrics.get(k), (int, float))}
        result = {"task": self.kind, "original": self.baseline, "candidate": metrics,
                  "delta": delta, "judgment": "not_assigned_without_registered_use_requirements"}
        arrays = {"original_" + k: v for k, v in self.original_output.items() if k != "events"}
        arrays.update({"candidate_" + k: v for k, v in output.items() if k != "events"})
        if self.kind == "mhw_dhw":
            for k in ("membership", "category", "level", "level7"):
                result[k + "_changed"] = int(np.count_nonzero(output[k] != self.original_output[k]))
            result["dhw_change"] = quality(self.original_output["dhw"], output["dhw"])
            result["event_catalog_change"] = legacy("daily_mhw_dhw_v1").compare_catalog(
                self.original_output["events"], output["events"], self.config["score_start"], self.config["score_end"])[0]
            result["scope"] = "retrospective MHW and OISST-adapted DHW, not forecasts or official CoralTemp alerts"
        else:
            result["output_change"] = quality(self.original_output["prediction"], output["prediction"])
            if self.kind in ("binary_classification", "regression"):
                result["scenario"] = self.scenario
        return result, arrays
