"""Independent small examples for the decision and time-window contracts."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import netCDF4
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rp1'))
from run_core_evaluation_v1 import verdict, read_host, compare_numeric, Run
import daily_mhw_dhw_v1 as s

class CoreProtocolTests(unittest.TestCase):
    def test_missing_evidence_never_passes(self):
        self.assertEqual(verdict([]),'insufficient')
        self.assertEqual(verdict(['met','insufficient']),'insufficient')
        self.assertEqual(verdict(['not_met','insufficient']),'not_met')
        self.assertEqual(verdict(['met','met']),'met')

    def test_mhw_duration_threshold_and_gap(self):
        dates=np.arange('2020-01-01','2020-01-20',dtype='datetime64[D]')
        x=np.zeros((19,1));x[1:6]=2;x[8:13]=2 # two-day gap merges
        mean=np.zeros((366,1));threshold=np.ones((366,1))
        m,c,e=s.mhw_events(dates,x,mean,threshold)
        self.assertEqual([(v['start_index'],v['end_index']) for v in e],[(1,12)])
        self.assertTrue(m[6,0]);self.assertEqual(c[6,0],0)
        x[1,0]=1 # equal threshold breaks the first qualifying run
        _,_,e=s.mhw_events(dates,x,mean,threshold)
        self.assertEqual([(v['start_index'],v['end_index']) for v in e],[(8,12)])

    def test_mhw_censor_and_missing_dates(self):
        d=np.arange('2020-01-01','2020-01-07',dtype='datetime64[D]');x=np.ones((6,1))*2
        _,_,e=s.mhw_events(d,x,np.zeros((366,1)),np.ones((366,1)))
        self.assertTrue(e[0]['censored'])
        with self.assertRaises(ValueError):s.calendar(d[[0,2]])

    def test_dhw_complete_context_and_exact_entry(self):
        x=np.full((91,1),26.0);mmm=np.array([25.0])
        hs,dhw,lev,lev7=s.dhw_metrics(x,mmm)
        self.assertTrue(np.isnan(dhw[:83]).all());self.assertEqual(dhw[83,0],12.0)
        self.assertEqual(lev[83,0],5);self.assertTrue((lev7[:89]==-1).all());self.assertEqual(lev7[89,0],5)
        _,d,_,_=s.dhw_metrics(np.full((91,1),25.999),mmm)
        self.assertEqual(d[-1,0],0)

    def test_watch_is_not_dhw_crossing(self):
        x=np.full((90,1),25.0);x[-1,0]=25.01
        _,d,l,_=s.dhw_metrics(x,np.array([25.0]))
        self.assertEqual(d[-1,0],0);self.assertEqual(l[-1,0],1)

    def test_nan_replay_fails(self):
        with self.assertRaises(ValueError):compare_numeric(float('nan'),0,1,'invalid')

    def test_wrong_coordinate_order_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tests') as temp:
            p=Path(temp)/'host.nc'
            with netCDF4.Dataset(p,'w') as n:
                n.createDimension('time',1);n.createDimension('cell',2)
                v=n.createVariable('sst','i2',('time','cell'));v.scale_factor=.01;v.add_offset=0.;v.set_auto_maskandscale(False);v[:]=[[100,200]]
                t=n.createVariable('time','i4',('time',));t.units='days since 2020-01-01';t[:]=[0]
                n.createVariable('indices','i4',('cell',))[:]=[1,2]
            with self.assertRaises(AssertionError):read_host(p,expected_indices=np.array([2,1]))

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'results') as temp:
            p=Path(temp)/'status.json';p.write_text('{"status":"RUNNING"}')
            r=Run(temp,'cuda:1')
            with self.assertRaises(ValueError):r.audit()
            self.assertFalse(r.created_output);self.assertEqual(p.read_text(),'{"status":"RUNNING"}')

if __name__=='__main__':unittest.main()
