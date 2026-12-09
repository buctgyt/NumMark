"""Physical-unit regression and raw-record rolling prediction for new datasets.

Targets and original physical observations are private evaluation references.
Watermark methods see only the registered table of field-specific integer ticks.
"""
import numpy as np
from .common import quality, resolve


def regression_metrics(y, prediction):
    return dict(rmse=float(np.sqrt(np.mean((prediction-y)**2))),
                mae=float(np.mean(np.abs(prediction-y))),
                r2=float(1-np.sum((prediction-y)**2)/np.sum((y-y.mean())**2)))


def lag_indices(times, entities, split, lags):
    """Every target and lag must belong to one split and one physical series."""
    lookup = {(str(e), int(t)): i for i, (e, t) in enumerate(zip(entities, times))}
    if len(lookup) != len(times):
        raise ValueError('Duplicate entity/timestamp')
    targets, inputs = [], []
    for i, (entity, time) in enumerate(zip(entities, times)):
        indices = [lookup.get((str(entity), int(time)-int(lag))) for lag in lags]
        if all(j is not None and split[j] == split[i] for j in indices):
            targets.append(i)
            inputs.append(indices)
    return np.asarray(targets, int), np.asarray(inputs, int).reshape(-1, len(lags))


class ExpansionTask:
    def __init__(self, entry, data):
        self.entry, self.data = entry, data
        self.quantum = np.asarray(entry['physical_quantum'])
        self.unmarked = data.values * self.quantum
        with np.load(resolve(entry['task']['reference_path']), allow_pickle=False) as f:
            self.reference = {k: f[k] for k in f.files}
        self.original = self.reference['physical_values']
        self.labels = self.reference['labels']
        self.split = data.metadata['split'].astype(str)
        self.train = self.split == 'train'
        self.test = self.split == 'test'
        self.scenario = entry['task']['scenario']
        self.lags = entry['task'].get('lags_hours')
        if self.lags:
            self.targets, self.inputs = lag_indices(data.metadata['time_hours'], data.metadata['entity'],
                                                    self.split, self.lags)
            self.score = self.split[self.targets] == 'test'
            self.fit_rows = self.split[self.targets] == 'train'
            assert np.all(data.metadata['time_hours'][self.inputs] < data.metadata['time_hours'][self.targets, None])
        else:
            self.targets = np.arange(len(data.values))
            self.fit_rows, self.score = self.train, self.test
        if self.fit_rows.sum() < 4 or self.score.sum() < 2:
            raise ValueError('Insufficient uncontaminated training/test targets')
        self.y = self.labels[self.targets]
        self.context = self._context()
        original_features = self.features(self.unmarked)
        self.mean = original_features[self.fit_rows].mean(axis=0)
        self.std = original_features[self.fit_rows].std(axis=0)
        self.std[self.std == 0] = 1.
        self.weights = self.fit(original_features)
        self.baseline, self.original_prediction = self.compute(self.unmarked)
        # Separate the unavoidable preprocessing effect from watermark effects.
        raw_features = self.features(self.original)
        raw_mu = raw_features[self.fit_rows].mean(axis=0)
        raw_sd = raw_features[self.fit_rows].std(axis=0)
        raw_sd[raw_sd == 0] = 1.
        raw_design = np.column_stack([np.ones(len(raw_features)), (raw_features-raw_mu)/raw_sd])
        raw_weights = self.solve(raw_design[self.fit_rows], self.y[self.fit_rows])
        raw_pred = raw_design[self.score] @ raw_weights
        self.raw_baseline = regression_metrics(self.y[self.score], raw_pred)
        self.preprocessing_prediction_change = quality(raw_pred, self.original_prediction)
        self.raw_prediction = raw_pred
        self.structure_reference = self.structure(self.unmarked)

    def _context(self):
        meta = self.data.metadata
        if self.lags:
            hours = meta['time_hours'][self.targets]
            t = hours.astype('datetime64[h]')
            days = t.astype('datetime64[D]').astype(int)
            calendar = np.column_stack([
                np.sin(2*np.pi*(hours % 24)/24), np.cos(2*np.pi*(hours % 24)/24),
                np.sin(2*np.pi*((days+3) % 7)/7), np.cos(2*np.pi*((days+3) % 7)/7)])
            known = np.unique(meta['entity'][self.train])
            groups = (meta['entity'][self.targets, None] == known[None, :]).astype(float)
            return np.column_stack([calendar, groups])
        return (meta['entity'][:, None] == np.array(['white'])[None, :]).astype(float)

    def features(self, physical):
        numeric = physical[self.inputs].reshape(len(self.targets), -1) if self.lags else physical
        return np.column_stack([numeric, self.context])

    def design(self, features):
        return np.column_stack([np.ones(len(features)), (features-self.mean)/self.std])

    def solve(self, x, y):
        penalty = np.ones(x.shape[1]) * self.entry['task']['l2']
        penalty[0] = 0.
        return np.linalg.solve(x.T @ x + np.diag(penalty), x.T @ y)

    def fit(self, features):
        return self.solve(self.design(features[self.fit_rows]), self.y[self.fit_rows])

    def compute(self, physical):
        features = self.features(physical)
        weights = self.fit(features) if self.scenario == 'T' else self.weights
        prediction = self.design(features[self.score]) @ weights
        return regression_metrics(self.y[self.score], prediction), prediction

    def structure(self, physical):
        """Descriptive numerical diagnostics, with no arbitrary usability label."""
        rows = self.test if self.lags else self.train
        x = physical[rows]
        scale = self.unmarked[self.train].std(axis=0)
        active = scale > 0
        correlation = np.corrcoef(x[:, active], rowvar=False)
        result = dict(correlation=correlation)
        if self.lags:
            t, links = lag_indices(self.data.metadata['time_hours'], self.data.metadata['entity'], self.split, [1])
            mask = self.split[t] == 'test'
            a, b = physical[t[mask], 0], physical[links[mask, 0], 0]
            result['lag1_correlation'] = float(np.corrcoef(a, b)[0, 1])
            # Fixed complete-day groups; partial days are omitted, never filled.
            group = {}
            for i in np.flatnonzero(rows):
                key = (str(self.data.metadata['entity'][i]), int(self.data.metadata['time_hours'][i])//24)
                group.setdefault(key, []).append(i)
            full = [ids for _, ids in sorted(group.items()) if len(ids) == 24]
            result['daily_mean'] = np.array([physical[ids, 0].mean() for ids in full])
        return result

    def evaluate(self, ticks):
        physical = ticks * self.quantum
        metrics, prediction = self.compute(physical)
        structure = self.structure(physical)
        sr = self.structure_reference
        result = dict(task=self.entry['task']['kind'], scenario=self.scenario,
            original=self.baseline, candidate=metrics,
            delta={k: metrics[k]-v for k, v in self.baseline.items()},
            output_change=quality(self.original_prediction, prediction),
            correlation_matrix_max_abs_change=float(np.max(np.abs(structure['correlation']-sr['correlation']))),
            score_targets=int(self.score.sum()), train_targets=int(self.fit_rows.sum()),
            judgment='not_assigned_without_registered_use_requirements')
        arrays = dict(original_prediction=self.original_prediction, candidate_prediction=prediction,
                      truth=self.y[self.score], target_rows=self.targets[self.score],
                      original_correlation=sr['correlation'], candidate_correlation=structure['correlation'])
        if self.lags:
            changed = np.any(ticks != self.data.values, axis=1)
            result['scored_windows_with_changed_input'] = int(np.any(changed[self.inputs[self.score]], axis=1).sum())
            result['raw_record_consistency'] = True
            result['lag1_correlation_change'] = structure['lag1_correlation']-sr['lag1_correlation']
            if len(sr['daily_mean']):
                result['daily_target_mean_change'] = quality(sr['daily_mean'], structure['daily_mean'])
            arrays.update(original_daily_mean=sr['daily_mean'], candidate_daily_mean=structure['daily_mean'])
        return result, arrays
