"""Convert official OI.v2 normalized variance with its first-guess std field."""
from scipy.io import FortranFile
import native_precision_weekly_v9 as w
import numpy as np
import netCDF4
b=w.b;OUT=w.OUT

def run():
    source=OUT/'sources';fp=source/'guess-oi.stat';ep=source/'err.complete.nc'
    with FortranFile(fp,'r',header_dtype='>u4') as f:
        header=f.read_record('u1').tobytes().decode().strip();assert header=='fg stand deviation'
        fg=f.read_reals('>f4').astype(float).reshape(180,360)[::-1]
    with netCDF4.Dataset(w.a.ROOT/'data/processed/oisst_train_original.nc') as orig,netCDF4.Dataset(ep) as ds:
        np.testing.assert_array_equal(orig['lat'][:],ds['lat'][:]);np.testing.assert_array_equal(orig['lon'][:],ds['lon'][:])
        np.testing.assert_array_equal(orig['time'][1253:1617],ds['time'][1253:1617]);assert orig['time'].units==ds['time'].units
        idx=w.a.c.prior.old.load_data(1253,1305)['idx']
        e=np.ma.asarray(ds['err'][1253:1617]).reshape(364,-1)[:,idx];valid=(~np.ma.getmaskarray(e))&np.isfinite(e.filled(np.nan))&(e.filled(-1)>=0)&(e.filled(2)<=1)
        e=e.filled(np.nan).astype(float)
        if (OUT/'normalized_variance_raw.npy').exists():
            proof=b.read(OUT/'raw_error_verification.json');assert proof['status']=='PASS' and proof['array_sha256']==b.sha(OUT/'normalized_variance_raw.npy')
            e=np.load(OUT/'normalized_variance_raw.npy');valid=np.isfinite(e)&(e>=0)&(e<=1)
        sigma=np.full(e.shape,np.nan);f=fg.ravel()[idx];sigma[valid]=(np.sqrt(np.maximum(e,0))*f[None,:])[valid]
        op=orig['sst'];op.set_auto_maskandscale(False);original=np.asarray(op[1253:1617]).reshape(364,-1)[:,idx].astype(int)
        attrs={k:str(ds['err'].getncattr(k)) for k in ds['err'].ncattrs()}
    np.save(OUT/'sigma_C.npy',sigma);rows=[]
    for r in b.rows(OUT/'packing_summary.csv'):
        with netCDF4.Dataset(w.a.ROOT/r['path']) as nc:nc['sst'].set_auto_maskandscale(False);q=np.asarray(nc['sst'][:]).astype(int)
        d=abs(q-original)*.01;changed=d>0;unknown=int((changed&~valid).sum());exceeded=int((changed&valid&(d>=sigma)).sum());zero=int((sigma==0).sum())
        rows.append(dict(r,limit2='满足' if unknown==exceeded==0 else '不满足' if exceeded else '证据不足',err_exceeded=exceeded,err_unknown_modified=unknown,reason='Official first-guess std * sqrt(normalized error variance); no fixed global error substituted'))
    b.savecsv(OUT/'constraints.csv',rows)
    b.dump(OUT/'uncertainty.json',dict(status='COMPLETE',valid=int(valid.sum()),values=int(valid.size),missing_or_invalid=int((~valid).sum()),zero=zero,
        sigma_C_quantiles=np.quantile(sigma[valid],[0,.05,.5,.95,1]).tolist(),first_guess_header=header,first_guess_std_range_C=[float(fg.min()),float(fg.max())],
        mapping='NCEP binary fields: longitude fastest, south-to-north latitude. Flip latitude to match PSL north-to-south grid; identical SST/err times and coordinates asserted.',
        source_sha256={str(p.relative_to(w.a.ROOT)):b.sha(p) for p in [fp,ep]},err_attributes=attrs,
        raw_binary_verification=str((OUT/'raw_error_verification.json').relative_to(w.a.ROOT)) if (OUT/'raw_error_verification.json').exists() else None,
        formula='sigma_analysis_C = sigma_first_guess_C * sqrt(normalized_error_variance)',
        sources=['https://ftp.emc.ncep.noaa.gov/cmb/sst/oisst_v2/','https://ftp.emc.ncep.noaa.gov/cmb/sst/oisst_v2/OIv2.info.asc','https://daac.ornl.gov/ISLSCP_II/guides/sea_surface_temp_1deg.html'],
        interpretation='Estimated OI analysis error from original uncertainty inputs, not a bound on all observational/systematic errors. First-guess field from official archive; source normalization definition from OI.v2 documentation section6.1.'))
    print('weekly uncertainty',np.quantile(sigma[valid],[0,.5,1]),'invalid',(~valid).sum(),'constraints pass',[r['point'] for r in rows if r['limit2']=='满足'],flush=True)

if __name__=='__main__':run()
