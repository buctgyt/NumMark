"""Independent full-payload read-back gates for the penalty demonstration.

The blind detector's function receives only a candidate path, public support
and schedule, and a key path.  It never receives coefficients, bases, a
teacher, the carrier construction table, or Original Train.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg

RMS_CAP = .001941739
ABS_CAP = .01


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')


def serialize_candidate(train_path, delta, prep, output):
    """Stream one explicit float64 decode, retaining land and all coordinates."""
    import netCDF4
    if train_path.name != 'oisst_train_original.nc':
        raise ValueError('Only Original Train is allowed')
    expected = 'e7fb6850e2e8ca4d71b6be289636eef2f3aed4af1dc6797b055ca133837e3ea5'
    if digest(train_path) != expected:
        raise ValueError('Original Train identity mismatch')
    ocean = np.load(prep/'ocean_indices.npy', allow_pickle=False)
    mask = np.load(prep/'ocean_mask.npy', allow_pickle=False)
    if delta.shape != (44219,1670) or delta.dtype != np.float64:
        raise ValueError('Perturbation shape/dtype mismatch')
    candidate = output/'Tw.nc'
    original = np.empty_like(delta)
    with netCDF4.Dataset(train_path,'r') as source, netCDF4.Dataset(candidate,'w',format='NETCDF4') as target:
        for name, dim in source.dimensions.items():
            target.createDimension(name, None if dim.isunlimited() else len(dim))
        target.setncatts({name:source.getncattr(name) for name in source.ncattrs()})
        target.setncattr('rp2_profile','RP2_DETECTION_PENALTY_DEMONSTRATION_v1')
        for name, var in source.variables.items():
            var.set_auto_maskandscale(False)
            if name != 'sst':
                kwargs = {'fill_value':var.getncattr('_FillValue')} if '_FillValue' in var.ncattrs() else {}
                dest = target.createVariable(name,var.dtype,var.dimensions,**kwargs)
                dest.set_auto_maskandscale(False)
                dest.setncatts({attr:var.getncattr(attr) for attr in var.ncattrs() if attr!='_FillValue'})
                dest[:] = var[:]
                continue
            scale, offset = np.float64(getattr(var,'scale_factor',1)), np.float64(getattr(var,'add_offset',0))
            fill = np.float64(var.getncattr('_FillValue'))*scale+offset if '_FillValue' in var.ncattrs() else None
            dest = target.createVariable('sst','f8',var.dimensions,fill_value=fill,
                                         zlib=True,complevel=1,chunksizes=(1,180,360))
            dest.set_auto_maskandscale(False)
            attrs = {attr:var.getncattr(attr) for attr in var.ncattrs()
                     if attr not in ('_FillValue','scale_factor','add_offset','missing_value','valid_range','valid_min','valid_max')}
            if 'missing_value' in var.ncattrs():
                attrs['missing_value'] = np.asarray(var.getncattr('missing_value'),dtype=np.float64)*scale+offset
            dest.setncatts(attrs)
            for t in range(1670):
                raw = np.asarray(var[t])
                decoded = raw.astype(np.float64)*scale+offset
                flat = decoded.reshape(-1)
                original[:,t] = flat[ocean]
                flat[ocean] += delta[:,t]
                dest[t] = decoded
    restored = np.empty_like(delta)
    land_identity, coordinate_identity = True, True
    with netCDF4.Dataset(train_path,'r') as source, netCDF4.Dataset(candidate,'r') as target:
        s, w = source['sst'], target['sst']
        s.set_auto_maskandscale(False); w.set_auto_maskandscale(False)
        scale, offset = np.float64(getattr(s,'scale_factor',1)), np.float64(getattr(s,'add_offset',0))
        if w.dtype != np.float64 or 'scale_factor' in w.ncattrs() or 'add_offset' in w.ncattrs():
            raise ValueError('Candidate is not a decoded float64 field')
        for t in range(1670):
            host = np.asarray(s[t]).astype(np.float64)*scale+offset
            field = np.asarray(w[t])
            land_identity &= np.array_equal(host[~mask],field[~mask],equal_nan=True)
            restored[:,t] = field.reshape(-1)[ocean]
        for name, var in source.variables.items():
            if name == 'sst': continue
            var.set_auto_maskandscale(False); target[name].set_auto_maskandscale(False)
            coordinate_identity &= np.array_equal(np.asarray(var[:]),np.asarray(target[name][:]),equal_nan=True)
    read_delta = restored-original
    np.save(output/'Delta.npy',delta,allow_pickle=False)
    np.save(output/'Delta_readback.npy',read_delta,allow_pickle=False)
    np.save(output/'Tw_ocean.npy',restored,allow_pickle=False)
    public = {name:np.load(prep/(name+'.npy'),allow_pickle=False)
              for name in ('ocean_indices','ocean_mask','pair_weeks','pair_block_ids','pair_local_ids')}
    np.savez(output/'public_support_schedule.npz',**public)
    result = {'status':'PASS' if land_identity and coordinate_identity and np.isfinite(restored).all() else 'FAIL',
              'dtype':'float64','ocean_shape':list(restored.shape),'grid_shape':[1670,180,360],
              'land_identity':bool(land_identity),'coordinate_time_identity':bool(coordinate_identity),
              'mask_identity':bool(np.array_equal(np.flatnonzero(mask.ravel()),ocean)),
              'max_serialization_delta_error':float(np.max(np.abs(read_delta-delta))),
              'readback_performed':True,'post_hoc_rescale':False,'clipping':False,
              'source_sha256':expected,'candidate_file':'Tw.nc','test_access':False}
    write_json(output/'serialization_results.json',result)
    return original, restored, read_delta, result


def blind_detection(candidate_path, public_path, key_path, output_path):
    """Strictly candidate-only V1 detector with the canonical public schedule."""
    import netCDF4
    from src.watermark.carrier import read_key, carrier_vector, pair_sign
    from src.watermark.payload import encode_payload, bit_signs, decode_scores
    key = read_key(str(key_path))
    if hashlib.sha256(key).hexdigest() != '5e5dd039c5fb037794c850b6887d2315f0f6af34e63a895d7fff4d19d9e98c40':
        raise ValueError('embed_001 key identity mismatch')
    with np.load(public_path,allow_pickle=False) as public:
        ocean = public['ocean_indices'].copy()
        weeks, blocks, pairs = (public[x].copy() for x in ('pair_weeks','pair_block_ids','pair_local_ids'))
    if weeks.shape != (832,2) or len(ocean) != 44219:
        raise ValueError('Public canonical support mismatch')
    numer = np.zeros(240,dtype=np.float64)
    energy = np.zeros(240,dtype=np.float64)
    count = np.zeros(240,dtype=np.int64)
    with netCDF4.Dataset(candidate_path,'r') as nc:
        var = nc['sst']; var.set_auto_maskandscale(False)
        if var.dtype != np.float64 or var.shape != (1670,180,360):
            raise ValueError('Candidate data contract mismatch')
        for idx,(first,second) in enumerate(weeks):
            difference = .5*(np.asarray(var[int(first)]).ravel()[ocean]-np.asarray(var[int(second)]).ravel()[ocean])
            if not np.isfinite(difference).all(): raise ValueError('Nonfinite candidate')
            partitions, pn = carrier_vector(key,int(blocks[idx]),int(pairs[idx]),len(ocean),240)
            sign = pair_sign(key,int(blocks[idx]),int(pairs[idx]))
            for bit,(partition,carrier) in enumerate(zip(partitions,pn)):
                centered = difference[partition]
                centered = centered-centered.mean()
                numer[bit] += np.dot(centered,carrier.astype(np.float64)*sign)
                energy[bit] += np.dot(centered,centered)
                count[bit] += len(partition)
    del key
    scores = numer/np.sqrt(energy*count)
    expected_id = 0x4F49535354563231
    uncoded,coded = encode_payload(expected_id)
    decoded = decode_scores(scores)
    matched = bit_signs(coded)*scores
    denom = matched.std(ddof=1)/np.sqrt(240)
    zscore = float(matched.mean()/denom) if denom>0 else 0.
    strict = bool(np.all(np.sqrt(energy)>1e-12*np.sqrt(count)))
    valid_scores = bool(np.isfinite(scores).all() and np.all(scores!=0) and np.all(count>0))
    errors = int(np.count_nonzero(decoded['coded_bits']!=coded))
    success = (decoded['dataset_id']==expected_id and decoded['crc_pass'] and errors==0
               and zscore>=5 and strict and valid_scores)
    result = {'status':'PASS' if success else 'FAIL','scope':'full 240-bit blind candidate-only detector',
              'payload_match':bool(decoded['dataset_id']==expected_id),'crc_pass':bool(decoded['crc_pass']),
              'recovered_dataset_id_hex':decoded['dataset_id_hex'],'expected_dataset_id_hex':f'{expected_id:016x}',
              'coded_bit_errors':errors,'coded_BER':errors/240,
              'frame_BER':float(np.mean(decoded['uncoded_bits']!=uncoded)),
              'ID_BER':float(np.mean(decoded['uncoded_bits'][:64]!=uncoded[:64])),
              'z_score':zscore,'z_threshold':5.,'strict_nondegeneracy':strict,'finite_nonzero_scores':valid_scores,
              'per_bit_scores':scores.tolist(),'per_bit_matched_scores':matched.tolist(),
              'mean_matched_score':float(matched.mean()),'min_matched_score':float(matched.min()),
              'soft_target_eta':.05,'bits_below_soft_target':int(np.count_nonzero(matched<.05)),
              'count':count.tolist(),'min_nondegeneracy_margin':float(np.min(np.sqrt(energy)-1e-12*np.sqrt(count))),
              'original_or_bases_or_coefficients_read':False,'test_access':False}
    write_json(output_path,result)
    return result


def representation_gates(original, watermarked, delta, prep, torch, device, progress=None):
    """Actual Dproj/Dsv, original spectral threshold, Dspec and CPQR checks."""
    def tensor(value): return torch.as_tensor(np.asarray(value),dtype=torch.float64,device=device)
    def load(name): return np.load(prep/(name+'.npy'),allow_pickle=False)
    X = original-original.mean(axis=1,keepdims=True)
    Xw = watermarked-watermarked.mean(axis=1,keepdims=True)
    Uo, so, Vo = load('U300'),load('Sigma300'),load('V300')
    with torch.no_grad():
        txw = tensor(Xw)
        gram_w = (txw.T@txw).cpu().numpy()
        values, right = linalg.eigh(gram_w,subset_by_index=[1370,1669],driver='evr',check_finite=True)
        if np.any(values<=0): raise ValueError('Candidate leading singular values invalid')
        sw = np.sqrt(values[::-1].copy())
        right = right[:,::-1].copy()
        Uw = (txw@tensor(right)/tensor(sw)[None,:]).cpu().numpy()
        dproj = float(linalg.norm(Uw-Uo@(Uo.T@Uw),'fro')/np.sqrt(300))
        dsv = float(.5*np.sum(np.abs(sw/sw.sum()-so/so.sum())))
        # Full residual Gram covers ALL temporal directions.  A Cholesky
        # certificate tests threshold^2 I - (R+Delta).T(R+Delta) > 0.
        residual = tensor(X)+tensor(delta)-(tensor(Uo)*tensor(so)[None,:])@tensor(Vo).T
        rg = (residual.T@residual).cpu().numpy()
        frob_sq = float(torch.sum(residual*residual).item())
        del txw,residual
    target = float(so[-1]-.1)
    largest = float(linalg.eigvalsh(rg,subset_by_index=[1669,1669],driver='evr')[0])
    lhs = float(np.sqrt(max(largest,0.)))
    # A full eigenpair alone is only an estimate.  Certify global positivity
    # via Cholesky reconstruction and a norm bound for its verified inverse.
    sym = (rg+rg.T)/2
    cmat = target**2*np.eye(1670)-sym
    unit = np.finfo(np.float64).eps/2
    gamma_n = 44219*unit/(1-44219*unit)
    gram_rounding_bound = gamma_n*frob_sq
    input_rounding_padding = 256*np.finfo(float).eps*(linalg.norm(X,'fro')+linalg.norm(delta,'fro'))
    input_gram_padding = 2*np.sqrt(frob_sq)*input_rounding_padding+input_rounding_padding**2
    try:
        chol = linalg.cholesky(cmat,lower=True)
        inverse = linalg.solve_triangular(chol,np.eye(1670),lower=True)
        inverse_residual = float(linalg.norm(np.eye(1670)-chol@inverse,'fro'))
        reconstruction = float(linalg.norm(cmat-chol@chol.T,'fro'))
        multiplication_padding = 32*(1670*unit/(1-1670*unit))*(linalg.norm(chol,'fro')**2+target**2*1670)
        lower = ((max(0.,1-inverse_residual)/linalg.norm(inverse,'fro'))**2
                 -reconstruction-gram_rounding_bound-input_gram_padding-multiplication_padding)
        spectral_pass = inverse_residual<1 and lower>0
        certified_upper = float(np.sqrt(max(0.,target**2-lower))) if spectral_pass else None
    except linalg.LinAlgError:
        inverse_residual,reconstruction,lower,certified_upper = None,None,None,None
        multiplication_padding = None
        spectral_pass = False
    spectral = {'status':'PASS' if spectral_pass else 'FAIL','original_spectral_LHS_estimate':lhs,
                'original_spectral_RHS':target,'spectral_margin_estimate':target-lhs,
                'global_certified_upper_bound':certified_upper,
                'certificate':'full residual Gram; verified positive Cholesky quadratic form with roundoff padding',
                'positive_definiteness_lower_bound':lower,'Cholesky_reconstruction_residual':reconstruction,
                'inverse_residual':inverse_residual,'Gram_roundoff_bound':gram_rounding_bound,
                'input_formation_padding':input_gram_padding,'Cholesky_multiplication_padding':multiplication_padding,
                'trust_ball_used':False,'Ritz_residual_used_as_global_bound':False}
    if progress: progress({'stage':'POD_and_original_spectral','Dproj':dproj,'Dsv':dsv,'spectral':spectral['status']})
    _,_,pivot = linalg.qr(Uw[:,:100].T,mode='economic',pivoting=True)
    selected = np.asarray(pivot[:100],dtype=np.int64)
    Bw = Uw[selected]
    Zw = linalg.null_space(Bw)
    rank = int(np.linalg.matrix_rank(Bw)); condition = float(np.linalg.cond(Bw))
    bz = float(linalg.norm(Bw@Zw,2)); zz = float(linalg.norm(Zw.T@Zw-np.eye(200),2))
    cpqr = {'status':'PASS' if rank==100 and condition<=1e8 and max(bz,zz)<=1e-10 else 'FAIL',
            'rank':rank,'condition':condition,'BZ_norm':bz,'Z_orthogonality':zz,
            'sensor_overlap_count':int(len(set(selected)&set(load('sensor_indices'))))}
    weeks = load('pair_weeks')
    starts = weeks[::26,0]
    window_records = []
    hann = np.hanning(52)
    for start in starts:
        spectra = []
        for field in (original,watermarked):
            a = field[:,int(start):int(start)+52].copy()
            a -= a.mean(axis=1,keepdims=True)
            transform = np.fft.rfft(a*hann,axis=1)
            power = np.sum(np.abs(transform)**2,axis=0,dtype=np.float64)
            power[1:-1] *= 2
            power = power[1:]
            if not np.isfinite(power).all() or power.sum()<=0:
                raise ValueError('Invalid registered spectrum denominator')
            spectra.append(power/power.sum())
        score = float(.5*np.sum(np.abs(spectra[0]-spectra[1])))
        window_records.append({'start':int(start),'stop_exclusive':int(start)+52,'Dspec':score})
    maximum = max(row['Dspec'] for row in window_records)
    structural = {'U300_T_Delta_max_abs':float(np.max(np.abs(Uo.T@delta))),
                  'Delta_V300_max_abs':float(np.max(np.abs(delta@Vo))),
                  'Delta_ones_max_abs':float(np.max(np.abs(delta.sum(axis=1)))),
                  'area_T_Delta_max_abs':float(np.max(np.abs(load('area_weights')@delta))),
                  'six_week_remainder_max_abs':float(np.max(np.abs(delta[:,1560:1566])))}
    okay = dproj<=1e-10 and dsv<=1e-8 and maximum<=5e-4 and spectral_pass and cpqr['status']=='PASS'
    return {'status':'PASS' if okay else 'FAIL',
            'Dproj':{'value':dproj,'threshold':1e-10,'status':'PASS' if dproj<=1e-10 else 'FAIL'},
            'Dsv':{'value':dsv,'threshold':1e-8,'status':'PASS' if dsv<=1e-8 else 'FAIL'},
            'Dspec':{'maximum':maximum,'threshold':5e-4,'windows':window_records,
                     'status':'PASS' if maximum<=5e-4 else 'FAIL','six_week_remainder':'excluded'},
            'dominant_order':spectral,'CPQR_kernel':cpqr,'structural_diagnostics':structural,
            'candidate_POD_recomputed':True,'readback_used':True,'test_access':False}


def physical_gates(delta):
    rms = float(np.sqrt(np.einsum('ij,ij->',delta,delta)/delta.size))
    max_abs = float(np.max(np.abs(delta)))
    return {'status':'PASS' if rms<=RMS_CAP and max_abs<=ABS_CAP else 'FAIL',
            'RMS':rms,'RMS_budget':RMS_CAP,'max_absolute':max_abs,'max_absolute_budget':ABS_CAP,
            'RMS_ratio':rms/RMS_CAP,'readback_used':True,'clipping':False,'rescale':False}


__all__ = ['serialize_candidate','blind_detection','representation_gates','physical_gates']
