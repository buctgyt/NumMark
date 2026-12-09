"""Real-data split and candidate-evaluation checks (run after preparation)."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from watermark.benchmark.numerical_timeseries_v1 import DERIVED, evaluate, features, sha


class NumericalSequenceChecks(unittest.TestCase):
    def load(self, name):
        with np.load(DERIVED / name / "prepared.npz", allow_pickle=False) as f:
            return dict(f)

    def test_subject_and_operating_configuration_separation(self):
        for name, group_key in (("har", "subject_id"), ("hydraulic", "configuration_group")):
            data = self.load(name)
            for group in np.unique(data[group_key]):
                self.assertEqual(len(np.unique(data["split"][data[group_key] == group])), 1)
            for phase in range(4):
                mask = (data["split"] == phase) & data["eligible"]
                self.assertEqual(set(np.unique(data["target"][mask])), set(np.unique(data["target"])))

    def test_forecast_has_no_future_or_cross_split_inputs(self):
        data = self.load("appliances")
        valid = np.flatnonzero(data["eligible"])
        for lag in range(6):
            np.testing.assert_array_equal(data["split"][valid-lag], data["split"][valid])
        np.testing.assert_array_equal(data["split"][valid+1], data["split"][valid])
        np.testing.assert_array_equal(data["target"][valid], data["values"][valid+1, 0])
        before = features("appliances", data["values"], data)
        candidate = data["values"].copy()
        candidate[1000:] += 123
        after = features("appliances", candidate, data)
        np.testing.assert_array_equal(before[:1000], after[:1000])
        self.assertGreater(np.max(abs(before[1000:] - after[1000:])), 0)

    def test_clean_replay_and_phase_isolation(self):
        for name in ("har", "hydraulic", "appliances"):
            data = self.load(name)
            path = DERIVED / name
            model_hash = sha(path / "model.npz")
            baseline = json.loads((path / "baseline.json").read_text())
            replay = evaluate(path, data["values"], phase="development", return_arrays=True)
            self.assertEqual(set(replay["phases"]), {"development"})
            self.assertEqual(replay["phases"]["development"], baseline["phases"]["development"])
            self.assertEqual(len(replay["arrays"]["development"]["prediction"]), replay["phases"]["development"]["n"])
            candidate = data["values"].copy()
            candidate[data["split"] == 1] += 1
            changed = evaluate(path, candidate, phase="development")
            self.assertEqual(changed["phases"]["development"]["changed_input_fraction"], 1.0)
            untouched = evaluate(path, candidate, phase="validation")
            self.assertEqual(untouched["phases"]["validation"], baseline["phases"]["validation"])
            self.assertEqual(model_hash, sha(path / "model.npz"))

    def test_reject_shape_and_nonfinite(self):
        data = self.load("hydraulic")
        with self.assertRaises(ValueError):
            evaluate(DERIVED / "hydraulic", data["values"][:-1], phase="development")
        bad = data["values"].copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(DERIVED / "hydraulic", bad, phase="development")


if __name__ == "__main__":
    unittest.main()
