import unittest
import numpy as np
import parity_crop_core as p
import block_control_core as c


class CropTests(unittest.TestCase):
    def test_fast_and_direct_cropped_parity(self):
        dates=np.arange(np.datetime64('2024-01-01'),np.datetime64('2025-01-01'))
        lat=np.tile(np.repeat([.5,1.5,2.5,3.5],4),4);lon=np.tile([.5,1.5,2.5,3.5],16)
        coords=dict(lat=lat,lon=lon,region_id=np.repeat(np.arange(4),16))
        regions=[dict(id=f'R{i}',bounds=[0,4,0,4]) for i in range(4)]
        cfg=dict(spatial_widths_degrees=[4,3,2,1],spatial_positions=['center','southwest','northeast'],
                 temporal_anchor_months=[1,4,7,10],temporal_start_offsets_days=[7,15],temporal_lengths_days=[7,14,30,60])
        geos,qq=p.plans(coords,dates,regions,cfg)
        self.assertEqual(len(qq),864)
        rng=np.random.default_rng(481);x=rng.integers(1500,2900,len(lat)*len(dates),dtype=np.int16)
        g=rng.integers(0,240,len(x),dtype=np.int16)
        raw,whole=p.decode_crops(x,g,len(dates),geos,qq)
        block=(coords['region_id'][:,None]*12+(dates.astype('datetime64[M]').astype(int)%12)[None,:]).ravel()
        for i in np.linspace(0,len(qq)-1,100,dtype=int):
            q=qq[i];cells=geos[q['geometry']]['cells']
            for label,only,dd in [('raw',False,raw),('whole',True,whole)]:
                days=np.concatenate([np.arange(a,z) for a,z,complete in q['segments'] if complete or not only]) if any(com or not only for _,_,com in q['segments']) else np.array([],int)
                ids=(cells[:,None]*len(dates)+days[None,:]).ravel()
                sc,ct=c.block_scores(x[ids],g[ids],np.zeros(len(ids)),block[ids],{'kind':'parity'},.01)
                mem=np.ones((1,48));direct=c.query_decode(sc,ct,mem)
                np.testing.assert_array_equal(direct['raw'][0],dd['raw'][i],err_msg=f'{i} {label}')
                self.assertEqual(direct['agreement'][0],dd['agreement'][i]);self.assertEqual(direct['eligible'][0],dd['eligible'][i])
        self.assertTrue(any(q['complete_blocks']>0 and q['family']=='temporal' for q in qq))
        self.assertTrue(all(q['complete_blocks']==0 for q in qq if q['width']==1))


if __name__=='__main__':unittest.main()
