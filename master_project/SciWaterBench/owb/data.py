from dataclasses import dataclass
from pathlib import Path
import numpy as np
import netCDF4
from .common import ROOT, sha

@dataclass
class Bundle:
    values: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    mask: np.ndarray
    dates: np.ndarray
    indices: np.ndarray
    metadata: dict

def canonical_grid(values, lat, lon):
    """Named time/lat/lon array -> descending lat, [0,360) ascending lon."""
    lat=np.asarray(lat); lon=np.mod(lon,360)
    if len(np.unique(lat))!=len(lat) or len(np.unique(lon))!=len(lon): raise ValueError('duplicate coordinates')
    a=np.argsort(-lat,kind='stable'); b=np.argsort(lon,kind='stable')
    return np.asarray(values)[:,a,:][:,:,b],lat[a],lon[b],a,b

class OISSTDatasetAdapter:
    def __init__(self, root=ROOT):
        self.root=Path(root)
        self.source=self.root/'data/sst.wkmean.1990-present.nc'
        self.mask_path=self.root/'data/lsmask.nc'
        self._description=None
    def describe(self):
        if self._description is None:
            self._description={'dataset':'NOAA official 1deg weekly OISST v2','units':'degC',
                'source':str(self.source),'source_sha256':sha(self.source),
                'mask_source':str(self.mask_path),'mask_sha256':sha(self.mask_path),
                'train':['1989-12-31','2021-12-26',1670], 'test':['2022-01-02','2023-01-29',57],
                'ordering':'canonical time, descending latitude, ascending longitude; ocean row-major lat/lon',
                'decode':'float64(raw packed integer)*float64(scale_factor)+float64(add_offset)'}
        return self._description.copy()
    def canonicalize(self, values, lat, lon, mask, dates):
        grid,la,lo,a,b=canonical_grid(values,lat,lon)
        mask=np.asarray(mask)[a,:][:,b].astype(bool)
        idx=np.flatnonzero(mask.ravel())
        dates=np.asarray(dates,dtype='datetime64[D]'); ti=np.argsort(dates)
        if len(np.unique(dates))!=len(dates): raise ValueError('duplicate dates')
        vals=grid[ti].reshape(len(ti),-1)[:,idx].T.copy()
        vals.setflags(write=False)
        return Bundle(vals,la,lo,mask,dates[ti],idx,{'units':'degC','ordering':'lat-major ocean indices'})
    def _load(self,start,end,expected):
        with netCDF4.Dataset(self.source) as nc, netCDF4.Dataset(self.mask_path) as mc:
            tv=nc.variables['time']; dates=np.asarray([str(d)[:10] for d in netCDF4.num2date(tv[:],tv.units)])
            select=np.flatnonzero((dates>=start)&(dates<=end))
            var=nc.variables['sst']; scale=float(getattr(var,'scale_factor',1)); offset=float(getattr(var,'add_offset',0))
            var.set_auto_maskandscale(False)
            raw=np.asarray(var[select],dtype=np.float64)*scale+offset
            lat=np.asarray(nc.variables['lat'][:]);lon=np.asarray(nc.variables['lon'][:])
            assert np.array_equal(lat,np.asarray(mc.variables['lat'][:]))
            assert np.array_equal(lon,np.asarray(mc.variables['lon'][:]))
            mask=np.asarray(mc.variables['mask'][0])==1
        result=self.canonicalize(raw,lat,lon,mask,dates[select]); del raw
        assert result.values.shape==(44219,expected)
        assert np.all(np.diff(result.dates).astype(int)==7)
        # Verify current mask-derived MATLAB pipeline layout (no fitted artifact used).
        from sdeim.data import load_ocean_layout
        _,legacy_idx,legacy_lat,legacy_lon=load_ocean_layout(self.mask_path)
        assert np.array_equal(result.indices,legacy_idx)
        assert np.array_equal(result.lat,legacy_lat) and np.array_equal(result.lon,legacy_lon)
        result.metadata.update(self.describe());result.metadata.update({'start':start,'end':end,'ordering_verified':True,'packing_step_C':scale})
        return result
    def load_train(self): return self._load('1989-12-31','2021-12-26',1670)
    def load_test(self): return self._load('2022-01-02','2023-01-29',57)

def save_legacy_nc(path,values,indices,nlat,nlon):
    """Candidate-only exchange container for the unchanged legacy detector."""
    with netCDF4.Dataset(path,'w') as nc:
        nc.createDimension('time',values.shape[1]);nc.createDimension('lat',nlat);nc.createDimension('lon',nlon)
        v=nc.createVariable('sst','f8',('time','lat','lon'));v.units='degC'
        for t in range(values.shape[1]):
            grid=np.zeros(nlat*nlon);grid[indices]=values[:,t];v[t]=grid.reshape(nlat,nlon)
