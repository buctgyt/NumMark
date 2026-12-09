"""Regression checks for scientific interpretation risks in the summary join."""
import unittest
from scripts.rp1 import build_evidence_synthesis_v7 as synthesis


class EvidenceSynthesisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master, cls.trials, cls.curves, cls.coverage, _ = synthesis.compile_evidence()

    def test_detection_failure_does_not_become_scientific_failure(self):
        row = next(r for r in self.master if r["batch"] == "v4_daily"
                   and r["point"] == "ntm_p0.02_k4_n100" and r["requirement"] == "DHW_JOINT")
        self.assertEqual((row["science_met"], row["joint_met"], row["gate_failed"]), (57, 53, 4))
        self.assertEqual(row["science_failed"], 2)

    def test_model_conditions_never_inflate_independent_embeddings(self):
        rows = [r for r in self.trials if r["batch"] == "v5_weekly"]
        self.assertEqual(len(rows), 3420)
        self.assertEqual(len({(r["point"], r["repeat"]) for r in rows}), 90)
        self.assertTrue(all(r["trials"] == 30 for r in self.master if r["batch"] == "v5_weekly"))

    def test_regional_requirement_keeps_its_failures(self):
        counts = {r["metric"]:int(r["joint_met"]) for r in self.curves
                  if r["point"] == "p031" and float(r["tolerance_C"]) == 1e-5}
        self.assertEqual(counts, {"task_RMSE_degradation_C":30, "primary_and_regions_degradation_C":14})

    def test_registry_coverage_not_promoted_to_repeated_validation(self):
        self.assertEqual(len(self.coverage), 13)
        repeated = [r for r in self.coverage if not r["latest_repeated_evidence"].startswith("historical")]
        self.assertEqual(len(repeated), 5)
        self.assertTrue(all(r["actual_use_status"] == "not_evaluated_no_sourced_requirement" for r in self.master))


if __name__ == "__main__":
    unittest.main()
