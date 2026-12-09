"""Synthetic contract regressions. No dataset embedding, fitting or re-scoring."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/rp1'))
import benchmark_contract_v1 as c
import run_k1_governed_v3 as runner


class BenchmarkContractTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((ROOT/'configs/rp1/k1_governed_v3.json').read_text())

    def test_presence_and_legacy_aliases_are_excluded_globally(self):
        for name in ['AK', 'B2Mark', 'B2Mark-numeric-presence-adapted', 'PKF-adapted', 'TabularMark', 'MomentCorr']:
            with self.subTest(name=name):
                self.assertEqual(c.entry(name)['status'], 'excluded')
                with self.assertRaises(ValueError): c.require_admission(name, 'dry_bean', 'S1')

    def test_unknown_pending_and_wrong_task_are_refused(self):
        for name, dataset in [('new-method', 'dry_bean'), ('ATBaM-adapted', 'dry_bean'), ('QIM', 'dry_bean'), ('QIM-grouped64-v2', 'gas_drift')]:
            with self.assertRaises(ValueError): c.require_admission(name, dataset, 'S1')

    def test_native_atbam_tie_survives_generic_erasure(self):
        bits = c.native_information_bits('ATBaM-adapted', {'bits': [-1]*8, 'paper_bits': [1]*8}, 8)
        self.assertEqual(c.score_information_bits(bits, b'\xff')['ber'], 0)

    def test_no_fallback_to_bits_or_reported_ber(self):
        with self.assertRaises(ValueError): c.native_information_bits('ATBaM-adapted', {'bits': [1]*8, 'ber': 0}, 8)
        with self.assertRaises(ValueError): c.native_information_bits('Zhou2007-BCH-core-adapted', {'paper_bits': [1]*8}, 8)

    def test_erasure_and_wrong_bit_share_fixed_information_denominator(self):
        result = c.score_information_bits([-1, 1, 0, 0, 0, 0, 0, 0], b'\x00')
        self.assertEqual((result['errors'], result['information_bits'], result['ber']), (2, 8, .25))
        self.assertEqual(result['erasures_counted_as_errors'], 1)

    def test_invalid_output_does_not_become_fake_ber(self):
        for bits in [[0]*7, [0]*9, [np.nan]*8, [2]*8, [[0]*8]]:
            with self.assertRaises(ValueError): c.score_information_bits(bits, b'\x00')

    def test_extraction_api_has_no_truth_parameter(self):
        import inspect
        self.assertNotIn('payload', inspect.signature(c.extract_k1).parameters)
        self.assertNotIn('payload', inspect.signature(c.native_information_bits).parameters)

    def test_constant_fields_not_in_nrmse_denominator(self):
        x=np.array([[2., 7.], [4., 7.]]); y=x.copy(); y[:, 0]+=.1
        r=c.budget_metrics(x,y,[1.,0.],[0],.2,.2)
        self.assertAlmostEqual(r['nrmse'], .1)
        self.assertAlmostEqual(runner.distortion(x,y,np.array([1.,0.]))['nrmse_all_fields_train_sd'],.1)
        self.assertEqual(r['nrmse_fields'],1)
        self.assertTrue(r['budget_pass'])

    def test_constant_and_unregistered_field_change_are_rejected(self):
        x=np.zeros((2,2));y=x.copy();y[:,1]=.01
        for sd in [[1.,0.],[1.,1.]]:
            self.assertFalse(c.budget_metrics(x,y,sd,[0],1,1)['budget_pass'])

    def test_cell_budget_and_nrmse_budget_both_apply(self):
        x=np.zeros((2,2));y=np.ones((2,2))*.1
        self.assertFalse(c.budget_metrics(x,y,[1,1],[0,1],.2,.05)['budget_pass'])
        self.assertFalse(c.budget_metrics(x,y,[1,1],[0,1],.05,.2)['budget_pass'])
        with self.assertRaises(ValueError): c.budget_metrics(x,x,[0,0],[],.1,.1)

    def test_plan_rejects_repeats_extra_code_and_missing_budget(self):
        self.assertIs(c.validate_plan(self.plan),self.plan)
        for key,value in [('repeats',2),('extra_ecc_crc',True),('nrmse_budget_by_alpha',{}),('methods',['AK']),('methods',['Li-T-lattice64']*2),('seed',99)]:
            plan=copy.deepcopy(self.plan);plan[key]=value
            with self.assertRaises(ValueError): c.validate_plan(plan)

    def test_worker_rejects_unknown_before_files_or_embedding(self):
        with patch.object(runner.wm,'qim_embed') as embed:
            with self.assertRaises(ValueError): runner.worker('dry_bean','AK',.001,'S1')
            with self.assertRaises(ValueError): runner.worker('dry_bean','QIM-grouped64-v2',.123,'S1')
            embed.assert_not_called()

    def test_existing_worker_reuses_before_freeze_or_embedding(self):
        with patch.object(runner,'existing_condition',return_value=Path('/existing/condition')), patch.object(runner.wm,'qim_embed') as embed, patch.object(runner,'evaluate') as evaluate:
            runner.worker('dry_bean','QIM-grouped64-v2',.001,'S1')
            embed.assert_not_called();evaluate.assert_not_called()

    def test_alias_identity_is_unambiguous(self):
        ids=[name for row in c.registry()['methods'] for name in [row['id']]+row['aliases']]
        self.assertEqual(len(ids),len(set(ids)))

    def test_global_claim_survives_output_folder_change(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(c,'CLAIMS',Path(folder)):
            c.claim_condition('dry_bean','QIM-grouped64-v2',.002,'S1')
            with self.assertRaises(FileExistsError): c.claim_condition('dry_bean','QIM-grouped64-v2',.002,'S1')
            c.claim_condition('dry_bean','QIM-grouped64-v2',.002,'S2')

    def test_modified_approved_source_is_rejected(self):
        row=copy.deepcopy(c.entry('QIM-grouped64-v2'))
        key=next(iter(row['approved_source_sha256']))
        row['approved_source_sha256'][key]='0'*64
        with patch.object(c,'entry',return_value=row), self.assertRaises(ValueError):
            c.require_admission('QIM-grouped64-v2','dry_bean','S1')


if __name__=='__main__': unittest.main()
