import unittest
import numpy as np
import subset_release_diagnosis_v1 as s


class SubsetTests(unittest.TestCase):
    def test_batch_decoder_matches_existing_decoder(self):
        rng=np.random.default_rng(810)
        x=rng.normal(size=(20,240))
        _,word=s.n.w.frame(bytes.fromhex('123456789abcdef0'))
        x[0]=2*word.astype(float)-1
        x[1]=x[0];x[1,::3]*=-1
        dec=s.c.decode_batch(x)
        for i,row in enumerate(x):
            old=s.r.result(row)
            self.assertEqual(dec['accept'][i],old['crc_pass'])
            self.assertEqual(bytes(dec['raw'][i,:8]).hex(),old['payload_hex'])
        self.assertTrue(dec['accept'][0] and dec['accept'][1])

    def test_partial_xor_is_not_full_xor(self):
        full,_=s.c.subset_scores(np.array([1,0]),np.array([0,0]),'parity')
        partial,_=s.c.subset_scores(np.array([0]),np.array([0]),'parity')
        self.assertEqual(full[0],1);self.assertEqual(partial[0],-1)

    def test_hgw_primary_keys_are_subset_and_order_stable(self):
        pk=np.array([20,30,40,50,60]);key=b'x'*32
        full=s.h.h.group_ids(pk,key,240);idx=np.array([4,1,0])
        np.testing.assert_array_equal(full[idx],s.h.h.group_ids(pk[idx],key,240))

    def test_empty_votes_cannot_accept_hgw(self):
        _,word=s.n.w.frame(bytes.fromhex('123456789abcdef0'))
        scores=(2*word.astype(float)-1)[None,:];votes=np.ones((1,240));votes[0,0]=0
        self.assertFalse(s.c.decode_batch(scores,votes=votes)['accept'][0])

    def test_prefix_aggregation_matches_direct_crops(self):
        rng=np.random.default_rng(72);days=13;cells=8
        oldC=getattr(s.n,'C',None);oldQ=getattr(s.n,'Q',None);oldcfg=getattr(s.a,'CFG',None)
        try:
            s.n.C={'indices':np.arange(cells),'region_id':np.repeat(np.arange(4),2)}
            s.n.Q=.009999999776482582;s.a.CFG={'strength_C':.006}
            g=rng.integers(0,240,cells*days);x=rng.integers(1000,2000,cells*days);aux=rng.random(cells*days)
            sp=[]
            for reg in [-1,0,1,2,3]:
                for lo,hi in [(0,days),(0,4),(4,10),(10,13)]:
                    sp.append(dict(region=reg,_days=np.arange(lo,hi)))
            meta={'predictor':1500,'params':{str(i):{'peak':i,'direction':'right'} for i in range(240)}}
            for kind in ['parity','QIM','HGW']:
                scores,counts=s.batch_window_scores(x,g,kind,aux,meta,sp,days)
                for i,spec in enumerate(sp):
                    cc=np.arange(cells) if spec['region']==-1 else np.flatnonzero(s.n.C['region_id']==spec['region'])
                    ids=(cc[:,None]*days+spec['_days'][None,:]).ravel()
                    direct,n=s.scores(x[ids],g[ids],kind,aux[ids],meta)
                    np.testing.assert_allclose(scores[i],direct,atol=1e-12,rtol=1e-12)
                    np.testing.assert_array_equal(counts[i],n)
        finally:s.n.C=oldC;s.n.Q=oldQ;s.a.CFG=oldcfg


if __name__=='__main__':unittest.main()
