import shutil
import numpy as np
import netCDF4
from owb.common import ROOT
from owb.data import OISSTDatasetAdapter

def load():
    adapter=OISSTDatasetAdapter();train=adapter.load_train()
    with netCDF4.Dataset(adapter.source) as d:
        v=d.variables['sst'];scale=float(v.scale_factor);offset=float(v.add_offset);v.set_auto_maskandscale(False)
        lat=np.asarray(d.variables['lat'][:]);lon=np.asarray(d.variables['lon'][:]);time=np.asarray(d.variables['time'][:])
        assert np.array_equal(train.lat,lat) and np.array_equal(train.lon,lon)
        packed=np.ascontiguousarray(np.asarray(v[:1670]).reshape(1670,-1)[:,train.indices].T)
        np.testing.assert_array_equal(packed.astype(float)*scale+offset,train.values)
        meta={'scale_factor':scale,'scale_factor_dtype':str(np.asarray(v.scale_factor).dtype),
              'offset':offset,'dtype':str(v.dtype),'fill_value':None,'missing_value':int(v.missing_value),
              'valid_range_packed':np.asarray(v.valid_range).tolist(),'units':str(v.units),
              'time_start':0,'time_units':d.variables['time'].units,'metadata_inspected':True}
    cfg={'lat_index':(train.indices//len(lon)).tolist(),'lon_index':(train.indices%len(lon)).tolist(),
         'time_start':0,'gamma':50,'xi':1,'alpha':.01}
    return adapter,train,packed,cfg,meta

def write_candidate(source,dest,values,idx,packed):
    """Full coordinate/test/land-preserving exchange, with explicit physical decode."""
    if packed:
        shutil.copyfile(source,dest)
        with netCDF4.Dataset(dest,'r+') as d:
            v=d.variables['sst'];v.set_auto_maskandscale(False)
            for t in range(values.shape[1]):
                grid=np.asarray(v[t]).copy();grid.ravel()[idx]=values[:,t];v[t]=grid
    else:
        with netCDF4.Dataset(source) as src,netCDF4.Dataset(dest,'w',format='NETCDF4') as dst:
            for name,dim in src.dimensions.items():dst.createDimension(name,len(dim))
            dst.setncatts({k:src.getncattr(k) for k in src.ncattrs()})
            for name,v in src.variables.items():
                v.set_auto_maskandscale(False)
                if name!='sst':
                    kw={'fill_value':v.getncattr('_FillValue')} if '_FillValue' in v.ncattrs() else {}
                    out=dst.createVariable(name,v.dtype,v.dimensions,**kw)
                    out.setncatts({k:v.getncattr(k) for k in v.ncattrs() if k!='_FillValue'});out[:]=v[:]
                    continue
                out=dst.createVariable(name,'f8',v.dimensions,fill_value=32767.)
                out.setncatts({k:v.getncattr(k) for k in v.ncattrs() if k not in ['_FillValue','scale_factor','add_offset','valid_range','actual_range','least_significant_digit','precision','missing_value']})
                out.missing_value=32767.;out.valid_range=np.array([-5.,40.]);out.units='degC'
                for t in range(v.shape[0]):
                    raw=np.asarray(v[t]);grid=raw.astype(float)*float(v.scale_factor)+float(v.add_offset)
                    grid[raw==32767]=32767.
                    if t<values.shape[1]:grid.ravel()[idx]=values[:,t]
                    out[t]=grid

def verify_candidate(source,path,values,idx,packed):
    with netCDF4.Dataset(source) as src,netCDF4.Dataset(path) as dst:
        for k in ['lat','lon','time']:np.testing.assert_array_equal(src.variables[k][:],dst.variables[k][:])
        a=src.variables['sst'];b=dst.variables['sst'];a.set_auto_maskandscale(False);b.set_auto_maskandscale(False)
        keep=np.ones(180*360,bool);keep[idx]=False
        for t in range(a.shape[0]):
            raw=np.asarray(a[t]);actual=np.asarray(b[t]);baseline=raw if packed else raw.astype(float)*float(a.scale_factor)+float(a.add_offset)
            if not packed:baseline[raw==32767]=32767.
            np.testing.assert_array_equal(actual.ravel()[keep],baseline.ravel()[keep])
            np.testing.assert_array_equal(actual==32767,raw==32767)
            if t<values.shape[1]:np.testing.assert_array_equal(actual.ravel()[idx],values[:,t])
            else:np.testing.assert_array_equal(actual,baseline)
    return {'pass':True,'lat_lon_time_unchanged':True,'mask_and_missing_unchanged':True,
            'land_values_unchanged':True,'test_all_57_unchanged':True,'candidate_exact_roundtrip':True}
