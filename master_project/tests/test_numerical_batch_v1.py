"""Focused integrity checks for the seven-dataset batch; no repeated embedding."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.rp1 import numerical_batch_v1 as b

class BatchChecks(unittest.TestCase):
    def test_all_inputs_and_dependencies_locked(self):
        cfg=b.read(b.CONFIG);b.verify_lock(cfg)
        self.assertEqual(len(cfg['datasets']),7)
        for rel in ['SciWaterBench/owb/keys.py','SciWaterBench/owb/fast_hash.so','src/watermark/payload.py']:
            self.assertIn(rel,cfg['code'])

    def test_validation_requires_calibration_before_writing(self):
        cfg=b.read(b.CONFIG);old=b.OUT
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/benchmark_stage3_tmp') as tmp:
            try:
                b.OUT=Path(tmp)
                with self.assertRaisesRegex(ValueError,'calibration'):
                    b.one(cfg,'D11','TabularMark','validation',1,0)
                self.assertEqual(list(Path(tmp).iterdir()),[])
            finally:b.OUT=old

    def test_resume_rejects_damaged_task_prediction(self):
        cfg=b.read(b.CONFIG);old=b.OUT
        with tempfile.TemporaryDirectory(dir=ROOT/'artifacts/benchmark_stage3_tmp') as tmp:
            try:
                rel=Path('execution/development/D11/TabularMark/b1/r0')
                shutil.copytree(old/rel,Path(tmp)/rel)
                (Path(tmp)/rel/'task_prediction.npz').write_bytes(b'broken')
                b.OUT=Path(tmp)
                with self.assertRaisesRegex(ValueError,'prediction'):
                    b.one(cfg,'D11','TabularMark','development',1,0)
            finally:b.OUT=old

    def test_domain_failure_retained_without_success_claim(self):
        r=b.read(b.OUT/'execution/development/D17/QIM/b1/r0/record.json')
        self.assertFalse(r['domain_constraints_pass'])
        self.assertGreater(r['task_constraints']['std_above_range'],0)
        self.assertEqual(r['status'],'development_interface_only')
        self.assertNotIn('detection_validation',r)

if __name__=='__main__':unittest.main()
