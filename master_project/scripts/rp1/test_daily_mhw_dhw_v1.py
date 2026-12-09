import unittest
import numpy as np
import daily_mhw_dhw_v1 as m

class DailyDefinitions(unittest.TestCase):
    def series(self,values):
        x=np.array(values,float)[:,None];dates=np.datetime64('2014-01-01')+np.arange(len(x))
        return m.mhw_events(dates,x,np.zeros((366,1)),np.ones((366,1)))
    def test_duration_then_gap_merge(self):
        _,_,e=self.series([0]+[2]*5+[0]*2+[2]*5+[0]);self.assertEqual(e[0]['duration_days'],12)
        self.assertEqual(len(e),1)
        self.assertEqual(len(self.series([0]+[2]*3+[0]+[2]*3+[0])[2]),0)
        self.assertEqual(len(self.series([0]+[2]*5+[0]*3+[2]*5+[0])[2]),2)
    def test_threshold_strict_and_category(self):
        self.assertEqual(len(self.series([1]*10)[2]),0)
        a,c,e=self.series([0]+[2]*5+[0]);self.assertEqual(e[0]['category'],2);self.assertEqual(a.sum(),5)
    def test_dhw_exact_84_and_not_excess_above_one(self):
        x=np.zeros((100,1));x[0]=1.;x[1]=2.;x[2]=.8;x[83]=1.2
        hs,d,l,l7=m.dhw_metrics(x,np.array([0.]))
        self.assertAlmostEqual(d[83,0],.6);self.assertAlmostEqual(d[84,0],3.2/7)
        self.assertTrue(np.isnan(d[:83]).all())
        # Old heat does not imply current alert when hotspot has disappeared.
        self.assertEqual(l[84,0],0)
    def test_alert_levels_and_trailing_max(self):
        x=np.ones((120,1));hs,d,l,l7=m.dhw_metrics(x,np.array([0.]))
        self.assertEqual(d[90,0],12.);self.assertEqual(l[90,0],5)
        x[100:]=0;hs,d,l,l7=m.dhw_metrics(x,np.array([0.]));self.assertEqual(l[100,0],0)
        self.assertEqual(l7[105,0],5);self.assertEqual(l7[106,0],0)
    def test_all_alert_boundaries(self):
        for count,height,expected in [(28,1.,3),(56,1.,4),(84,1.,5),(28,4.,6),(28,5.,7)]:
            x=np.zeros((100,1));x[-count:]=height
            _,d,l,_=m.dhw_metrics(x,np.array([0.]))
            self.assertEqual(l[-1,0],expected)
            self.assertEqual(d[-1,0],count*height/7)
    def test_event_split_not_forced_one_to_one(self):
        def event(a,b):
            return dict(cell=0,start=f'2014-01-{a+1:02d}',end=f'2014-01-{b+1:02d}',start_index=a,end_index=b,
                duration_days=b-a+1,category=1,peak_anomaly_C=2.,mean_anomaly_C=1.5,cumulative_intensity_C_days=10.,censored=False)
        s,pairs,lost,new=m.compare_catalog([event(1,20)],[event(1,8),event(12,20)],'2014-01-01','2014-01-31')
        self.assertEqual(s['original_split'],1);self.assertEqual(pairs,[]);self.assertEqual(lost,[]);self.assertEqual(new,[])
        s,_,_,_=m.compare_catalog([event(1,8),event(12,20)],[event(1,20)],'2014-01-01','2014-01-31')
        self.assertEqual(s['candidate_merged'],1)
    def test_calendar_leap_and_gaps(self):
        dates=np.arange('2012-02-28','2012-03-02',dtype='datetime64[D]')
        np.testing.assert_array_equal(m.calendar(dates)[2],[58,59,60])
        self.assertRaises(ValueError,m.calendar,dates[[0,2]])
    def test_crw_recenter_linear_monthly_series(self):
        dates=np.arange('1985-01-01','2013-01-01',dtype='datetime64[D]');yr,mo,_=m.calendar(dates)
        x=(20+.1*(yr-1998.5)+mo/12)[:,None]
        mmm,adj,slopes=m.crw_mmm(dates,x)
        np.testing.assert_allclose(slopes,.1,atol=1e-12)
        self.assertAlmostEqual(mmm[0],21+.1*(1988.285714285714-1998.5))
if __name__=='__main__':unittest.main()
