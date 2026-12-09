"""Numerical and encoding invariants, independent of experimental outcomes."""
import unittest
import numpy as np
from core import SULState, pair_window_feasible, parities, coordinate_groups


def fixture():
    raw=np.full((300,3),120,np.int16)
    raw[130,0]=121;raw[131,0]=121
    events=[dict(cell=0,start_index=120,end_index=150,duration_days=31,censored=False),
            dict(cell=1,start_index=110,end_index=170,duration_days=61,censored=False)]
    return SULState(raw,np.full(raw.shape,20),.01,np.zeros(raw.shape),np.ones(raw.shape),
                    np.zeros(3),np.array([1.,2.,3.]),events,100,199)


def independent(st):
    z=st.delta.astype(float);reg=z[st.first:st.last+1]@st.weights
    means=[];peaks=[]
    for e in st.events:
        ids=slice(e['start_index'],e['end_index']+1);c=e['cell']
        means.append(z[ids,c].mean())
        peaks.append((st.anomaly[ids,c]+z[ids,c]).max()-st.anomaly[ids,c].max())
    effective=z*st.active
    cumulative=np.vstack([np.zeros(st.nc),effective.cumsum(axis=0)])
    # Direct 84-day sums, distinct from the incremental updating path.
    dhw=np.stack([effective[t-83:t+1].sum(axis=0) for t in range(st.first,st.last+84)])
    return np.array([np.sqrt(np.mean(reg**2)),
                     (np.sqrt(np.mean(np.array(means)**2))+np.sqrt(np.mean(np.array(peaks)**2)))/2,
                     np.sqrt(np.mean(dhw**2))/84])


class CoreTests(unittest.TestCase):
    def test_incremental_matches_direct_across_signed_edits_and_peak_ties(self):
        st=fixture()
        for t,c,d in [(130,0,-1),(131,0,-1),(132,0,1),(125,1,-1),(125,2,1),(199,1,1)]:
            st.apply(t,c,d)
            np.testing.assert_allclose(st.components(),independent(st),atol=1e-13)
        self.assertNotEqual(st.window_delta[st.last+83,1],0)

    def test_science_constraints_not_only_physical(self):
        st=fixture();st.original[100,0]=100
        # Recreate so caches reflect the threshold-boundary Original.
        st=SULState(st.original,st.err,st.q,st.seasonal,st.threshold,st.mmm,st.areas,st.events,st.first,st.last)
        self.assertFalse(st.feasible(100,0,1))

    def test_strict_err_and_repeat_edit_rejected(self):
        st=fixture();st.err[100,1]=1;st.point_masks,st.point_margins=st._point_rules()
        self.assertFalse(st.feasible(100,1,-1));st.apply(100,0,1)
        self.assertFalse(st.feasible(100,0,-1))

    def test_pair_exact_and_nonadditive(self):
        st=fixture();edits=[(125,0,1),(126,0,-1)]
        expected=st.diagnostic_edits(edits)
        self.assertTrue(pair_window_feasible(st,edits))
        separate=sum(st.diagnostic_edits([e]).mean() for e in edits)
        for e in edits:st.apply(*e)
        np.testing.assert_allclose(expected,independent(st),atol=1e-13)
        self.assertLess(expected.mean(),separate)

    def test_only_effective_hotspot_changes_windows(self):
        st=fixture();raw=st.original.copy();raw[:,2]=90
        st=SULState(raw,st.err,st.q,st.seasonal,st.threshold,st.mmm,st.areas,st.events,st.first,st.last)
        st.apply(125,2,1)
        self.assertEqual(st.components()[2],0.)

    def test_coordinates_order_invariant(self):
        pk=np.arange(100,110);g=coordinate_groups(pk,b'test-key')
        np.testing.assert_array_equal(coordinate_groups(pk[::-1],b'test-key'),g[::-1])
        bits,_=parities(np.arange(10),g)
        reverse,_=parities(np.arange(10)[::-1],g[::-1])
        np.testing.assert_array_equal(bits,reverse)

    def test_unknown_payload_decode_and_missing_group(self):
        import run_round1 as run
        message=bytes.fromhex('923871bfea4451a0');frame,coded=run.n.w.frame(message)
        bits=np.tile(coded,(24,1));counts=np.ones_like(bits)
        dec=run.decode_blocks(bits,counts,np.eye(24))
        self.assertTrue(dec['accept'].all());self.assertEqual(bytes(dec['raw'][0,:8]),message)
        counts[0,0]=0
        self.assertFalse(run.decode_blocks(bits,counts,np.eye(24))['accept'][0])

    def test_window_violation_not_label_proxy(self):
        st=fixture();st.sums[125,0]=st.upper[125,0]-.005
        self.assertFalse(st.feasible(125,0,1))


if __name__=='__main__':unittest.main()
