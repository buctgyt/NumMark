import numpy as np
from scripts.rp1.dem_benchmark_v1 import terrain,angular_delta,task,SpatialDEM

def test_plane_direction_and_vertical_offset():
    lat=np.full(8,40.5);base=terrain(np.zeros((8,8)),lat);rows,cols=np.indices((8,8));z=2*cols*base['dx'][0]-3*rows*base['dy'][0]
    t=terrain(z,lat)
    np.testing.assert_allclose(t['slope'],np.rad2deg(np.arctan(np.sqrt(13))),atol=1e-12)
    np.testing.assert_allclose(t['aspect'],np.mod(np.rad2deg(np.arctan2(-2,-3)),360),atol=1e-12)
    shifted=terrain(z+100,lat);np.testing.assert_allclose(t['slope'],shifted['slope'],atol=1e-12)

def test_circular_aspect_and_flat_undefined():
    np.testing.assert_array_equal(angular_delta(np.array([359,1,0]),np.array([1,359,180])),[2,-2,-180])
    t=terrain(np.ones((8,8)),np.full(8,40.));assert np.isnan(t['aspect']).all();assert (t['slope']==0).all()

def test_stencil_support_not_center():
    z=np.zeros((8,8));y=z.copy();y[3,3]=1;r,a=task(z,y,np.full(8,40.))
    assert a['dependent_mask'].sum()==4 and not a['dependent_mask'][2,2]
    assert r['all_interior']['aspect_became_defined']==4

def test_native_dem_blocks_cover_every_cell_once():
    x=np.arange(4096,dtype=float).reshape(-1,1);m=SpatialDEM('DEM-DCT',x,np.zeros((4096,2)))
    np.testing.assert_array_equal(np.sort(m.maps.ravel()),np.arange(4096));assert m.maps.shape==(64,8,8)
