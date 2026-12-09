"""Common saved-host interface for 13 existing and 2 new RP1 methods.

All matrices are [cell,time]. Expected messages are evaluator-only. Legacy
global message arguments are set only during embedding in isolated workers.
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'SciWaterBench'), str(ROOT/'scripts/rp1'), str(ROOT/'v2_srp_watermark/src'), str(ROOT)]
import run_daily_watermarks_v1 as w
import daily_remaining_v2 as m
import three_adapted_methods_v4 as ad
import expanded_methods_v4 as rcv
import expanded_methods_v5 as pkf
import reconstruction_adapters_v5 as accelerated
from watermark.literature_v9 import tabdrw_embed, tabdrw_prepare, tabdrw_score, sdhsw_embed, sdhsw_decode_restore


PRESENCE = {'AK','TabularMark','WGTD-float-adapted','B2Mark-numeric-presence-adapted','PKF-adapted','TAB-DRW-numeric-adapted'}


def ak_config(p, c):
    return dict(gamma=p['gamma'], xi=1, alpha=.0001,
                lat_index=c['indices']//c['nlon'], lon_index=c['indices'] % c['nlon'],
                time_start=int(c['time_ids'][0]))


def primary_keys(c):
    return (c['indices'][:, None]+c['time_ids'][None, :]*(c['nlat']*c['nlon'])).ravel()


def selection(x, c, key, n):
    ids = np.sort(rcv.rng(key, 'Shehab/panel-v9/subset').choice(x.size, min(n, x.size), replace=False))
    rows, times = np.unravel_index(ids, x.shape)
    return ids, np.column_stack([c['time_ids'][times],c['indices'][rows]//c['nlon'],c['indices'][rows] % c['nlon']])


def features(x, c):
    mod = m.st.module('watermark_embedding_sst', c['resolution'])
    points = []
    for region in np.unique(c['region_id']):
        ids = np.flatnonzero(c['region_id'] == region)
        lat, lon = np.unique(c['lat'][ids]), np.unique(c['lon'][ids])
        ii, jj = np.searchsorted(lat,c['lat'][ids]), np.searchsorted(lon,c['lon'][ids])
        grid = np.full((x.shape[1],len(lat),len(lon)), np.nan)
        grid[:,ii,jj] = x[ids].T
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            pp = mod.extract_candidate_points(grid,lon,lat,None,np.all(np.isfinite(grid),axis=0))
        lookup = {(int(i),int(j)):int(k) for i,j,k in zip(ii,jj,ids)}
        points.extend(dict(coords=p['coords'],row=lookup[tuple(p['indices'])]) for p in pp)
    if len(points) < 2:
        raise ValueError('ST-Mark insufficient stable geometric reference points')
    return points


def adjacent_pairs(c,key,n):
    lookup = {int(v):i for i,v in enumerate(c['indices'])}
    pp = [(i,lookup[int(v)+1]) for i,v in enumerate(c['indices'])
          if v % c['nlon'] % 2 == 0 and int(v)+1 in lookup and (v+1)//c['nlon'] == v//c['nlon']]
    order = rcv.rng(key,'RCV/spatial-pair-selection').permutation(len(pp))[:n]
    return np.asarray(pp,int)[order]


def embed(x, key, payload, p, c, scale):
    method = p['method']; side = {}; aux = {}; diag = {}
    bits = np.unpackbits(np.frombuffer(payload,np.uint8))[:p.get('information_bits',64)]
    q = np.ascontiguousarray(np.rint(x/scale).astype(np.int16))
    if method == 'AK':
        yq = w.AK().embed(q,None,key,ak_config(p,c)); y = yq.astype(float)*scale
    elif method == 'QIM':
        y = w.ScalarMethod('QIM').prepare(x.size,key).embed(x,payload,key,p)
    elif method == 'TabularMark':
        y = w.tm.embed(x,p['p'],p['nw'],key,c['context'],p['k'])
    elif method == 'WGTD-float-adapted':
        y = w.wgtd_embed(x.ravel(),key,p['m'],c['context']).reshape(x.shape)
    elif method == 'B2Mark-numeric-presence-adapted':
        y = pkf.b2_embed(x,np.column_stack([c['lat'],c['lon']]),key,p['k'],p['g'],p['bounds'])
    elif method == 'PKF-adapted':
        n = x.shape[1]//2*2; y = x.copy()
        y[:,:n],diag = pkf.pkf_embed(x[:,:n],key,p['amplitude'],p['width'])
    elif method == 'HGW-OISST-adapted':
        yq,side,diag = accelerated.hgw.embed(q.ravel(),primary_keys(c),payload,key,profile=p['profile'])
        y = yq.reshape(x.shape)*scale
    elif method == 'RCV-adapted':
        y = x.copy(); failures = total = 0; g = p['group_days']
        for a,b in adjacent_pairs(c,key,p['n_pairs']):
            for t in range(0,x.shape[1]-g+1,g):
                bid = rcv.bit_id(key,int(c['indices'][b]),c['time_ids'][t:t+g],len(bits))
                y[b,t:t+g],log = rcv.rcv_generate_group(x[b,t:t+g],x[a,t:t+g],key,f'{c["context"]}/{b}/{t}',int(bits[bid]))
                failures += not log['success']; total += 1
        diag = dict(groups=total,unembedded_groups=failures)
    elif method == 'Shehab-sparse-adapted':
        profile = json.loads((ROOT/'SciWaterBench/results/shehab_v0.8.1/preregistration.json').read_text())['benchmark_fixed']['profiles']['A']
        ids,pk = selection(x,c,key,p['n_selected']); y = x.copy()
        yy,side,diag = m.sh.embed(pk,x.ravel()[ids],bits,key,-p['bound_C'],p['bound_C'],profile)
        y.ravel()[ids] = yy
    elif method == 'ST-Mark':
        pp = features(x,c); pa,pb = m.cal.fast_anchors(pp)
        groups = m.st_groups(pp,pa,pb,len(bits)); y = x.astype(np.float32)
        for pt,g in zip(pp,groups):
            if g >= 0: y[pt['row']] = p['delta']*(np.round(x[pt['row']]/p['delta'])+.5*bits[g])
        y = y.astype(float)
        side = dict(Pa=pa,Pb=pb,payload_bits=len(bits))
        diag = dict(feature_points=len(pp),covered_bits=len(set(groups[groups >= 0])),public_reference=True)
    elif method in ('SCPW-OISST-adapted','GAHSW-OISST-adapted','Farfoura-PEE-OISST-adapted'):
        old = ad.PAYLOAD
        try:
            ad.PAYLOAD = bits
            y,side,aux,diag = ad.embed(x,key,dict(p,payload_bits=len(bits)),scale,c['context'])
        finally:
            ad.PAYLOAD = old
    elif method == 'TAB-DRW-numeric-adapted':
        y,diag = tabdrw_embed(x,key,p['fraction'],p['attenuation'])
    elif method == 'SDHSW-OISST-adapted':
        yq,side,diag = sdhsw_embed(q,key,bits,p['groups'],p['frequency']); y = yq*scale
    else:
        raise ValueError(method)
    return y,side,aux,diag


class Detector:
    def __init__(self,p,c,scale,side,aux,original=None):
        self.p,self.c,self.scale,self.side,self.aux = p,c,scale,side,aux
        if original is not None and p['method'] != 'TabularMark':
            raise ValueError('Only TabularMark may read Original')
        self.original = original
        self.cache = {}

    def decode(self,x,key,label='candidate',wrong_reference=False):
        p,c,scale,side,aux = self.p,self.c,self.scale,self.side,self.aux
        method = p['method']
        if method == 'AK':
            r = w.AK().detect(np.ascontiguousarray(np.rint(x/scale).astype(np.int16)),key,ak_config(p,c))
            return dict(score=-1. if r['score_z'] is None else r['score_z'],native=bool(r['native_accept']),samples=r['n'])
        if method == 'QIM':
            bits,dither = w.ScalarMethod('QIM').prepare(x.size,key)._maps
            counts = np.bincount(bits,minlength=240)
            scores = np.bincount(bits,weights=w.lattice_scores(x.ravel(),p['strength'],2*p['strength']*dither),minlength=240)/counts
            z = w.result(scores)
            return dict(bits=z['decoded_frame_bits'][:64],coded_bits=z['coded_bits'],crc=bool(z['crc_pass']))
        if method == 'TabularMark':
            if self.original is None: raise ValueError('Aligned Original required')
            z = w.tm.detect(self.original,x,p['p'],p['nw'],key,c['context'],p['k'])
            return dict(score=float(z['z']),native=True,samples=z['key_cells'])
        if method == 'WGTD-float-adapted':
            return dict(score=float(w.wgtd_membership(x.ravel(),key,p['m']).mean()),native=True)
        if method == 'B2Mark-numeric-presence-adapted':
            return dict(pkf.b2_score(x,np.column_stack([c['lat'],c['lon']]),key,p['k'],p['g'],p['bounds']),native=True)
        if method == 'PKF-adapted':
            return dict(pkf.pkf_score(x[:,:x.shape[1]//2*2],key,p['width']),native=True)
        if method == 'HGW-OISST-adapted':
            groups = accelerated.groups(primary_keys(c),key,p['information_bits'])
            z = m.cal.hgw_decode(np.rint(x/scale).astype(np.int64).ravel(),side,groups)
            return dict(bits=[-1 if v is None else int(v) for v in z['bits']])
        if method == 'RCV-adapted':
            votes = np.zeros((p['information_bits'],2),int); g = p['group_days']
            for _,b in adjacent_pairs(c,key,p['n_pairs']):
                for t in range(0,x.shape[1]-g+1,g):
                    bid = rcv.bit_id(key,int(c['indices'][b]),c['time_ids'][t:t+g],len(votes))
                    votes[bid,rcv.group_bit(x[b,t:t+g],key)] += 1
            bits = np.where(votes[:,0] == votes[:,1],-1,(votes[:,1] > votes[:,0]).astype(int))
            return dict(bits=bits.tolist())
        if method == 'Shehab-sparse-adapted':
            ids,pk = selection(x,c,key,p['n_selected'])
            return dict(bits=m.sh.detect(pk,x.ravel()[ids],key,side)['bits'])
        if method == 'ST-Mark':
            if label not in self.cache: self.cache[label] = features(x,c)
            pp = self.cache[label]; pa,pb = side['Pa'],side['Pb']
            if wrong_reference:
                ids = rcv.rng(key,'ST/panel/reference').choice(len(pp),2,replace=False)
                pa,pb = pp[ids[0]]['coords'],pp[ids[1]]['coords']
            groups = m.st_groups(pp,pa,pb,p['information_bits'])
            counts = np.zeros(p['information_bits'],int); ones = counts.copy()
            for pt,g in zip(pp,groups):
                if g < 0: continue
                rem = np.remainder(x[pt['row']],p['delta'])
                bit = np.count_nonzero(~((rem < .25*p['delta']) | (rem > .75*p['delta']))) > x.shape[1]/2
                counts[g] += 1; ones[g] += bit
            return dict(bits=np.where(counts > 0,(ones > counts/2).astype(int),-1).tolist(),covered_bits=int(np.count_nonzero(counts)))
        if method in ('SCPW-OISST-adapted','GAHSW-OISST-adapted','Farfoura-PEE-OISST-adapted'):
            return ad.detect(np.ascontiguousarray(x),key,side,aux)
        if method == 'TAB-DRW-numeric-adapted':
            if label not in self.cache: self.cache[label] = tabdrw_prepare(x)
            return dict(tabdrw_score(self.cache[label],key),native=True)
        if method == 'SDHSW-OISST-adapted':
            bits,_,votes = sdhsw_decode_restore(np.rint(x/scale).astype(np.int64),key,side)
            return dict(bits=bits.tolist(),minimum_votes=int(votes.sum(axis=1).min()))
        raise ValueError(method)


def restoration(x,key,p,c,scale,side,aux):
    method = p['method']
    if method == 'HGW-OISST-adapted':
        return accelerated.hgw.restore(np.rint(x/scale).astype(np.int64).ravel(),primary_keys(c),side,key).reshape(x.shape)
    if method == 'GAHSW-OISST-adapted':
        return np.rint(ad.gahsw_restore(x,key,side,aux)/scale).astype(np.int64)
    if method == 'Farfoura-PEE-OISST-adapted':
        return np.rint(ad.farfoura_restore(x,key,side,aux)/scale).astype(np.int64)
    if method == 'SDHSW-OISST-adapted':
        return sdhsw_decode_restore(np.rint(x/scale).astype(np.int64),key,side)[1]
    return None
