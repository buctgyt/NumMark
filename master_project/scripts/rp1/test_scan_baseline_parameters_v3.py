"""Integration checks for the new pilot's data exchange and metric units."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import scan_baseline_parameters_v3 as b

class ExchangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=b.inputs()

    def test_float64_and_float32_ascending_preserve_ocean_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'candidate.nc'
            for dtype,ascending in [('float64',False),('float32',True)]:
                y=self.d['x'].astype(dtype)
                # Coordinate-specific signal exposes row reversal/mask mistakes.
                y[123,17]+=0.03125
                b.write_nc(p,y,self.d,ascending=ascending)
                z=b.read_nc(p,self.d,ascending=ascending)
                self.assertTrue(np.array_equal(z,y));self.assertEqual(z.dtype,y.dtype)

    def test_signed_packed_preserved_and_decodes_in_celsius(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'packed.nc';y=self.d['packed'].copy();y[123,17]+=1
            b.write_nc(p,y,self.d,packed=True);z=b.read_nc(p,self.d,packed=True)
            self.assertTrue(np.array_equal(y,z))
            self.assertAlmostEqual(b.metrics(z.astype(float)*.01,self.d)['max_abs_C'],.01)

    def test_corrupt_coordinate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'candidate.nc';b.write_nc(p,self.d['x'],self.d)
            with b.netCDF4.Dataset(p,'r+') as nc:nc['latitude'][0]=0
            with self.assertRaises(AssertionError):b.read_nc(p,self.d)

    def test_metrics_zero_identity_and_uniform_shift(self):
        self.assertEqual(b.metrics(self.d['x'],self.d)['rms_C'],0)
        r=b.metrics(self.d['x']+.02,self.d)
        for name in ['rms_C','area_weighted_rms_C','area_weighted_weekly_rms_mean_C','max_abs_C','p95_abs_C']:
            self.assertAlmostEqual(r[name],.02)
        self.assertEqual(r['changed_fraction'],1)

if __name__=='__main__':unittest.main()
