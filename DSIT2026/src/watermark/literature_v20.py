"""Source-supported spatial OISST adaptations; see v20 mechanism audit.

DEM: Liu & Lv (2008), sections 3.2-3.4. SST feature selection and unit
coefficient weights replace terrain/HVS components; nonblind extraction.
Near-lossless: Barni et al., IGARSS 2002 companion, section II, with a
simplified spatial DWT additive carrier. NOT the complete 2002 journal method.
Neither detector accepts the expected message as an input.
"""
from __future__ import annotations
import hashlib
import hmac
import numpy as np
from scipy.fft import dctn, idctn


def rng(key, domain):
    seed = hmac.new(key, domain.encode(), hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(seed[:16], "big"))


def spatial_blocks(coords, size=8):
    """Complete, disjoint native spatial blocks; never bridge missing land."""
    ids = np.asarray(coords["indices"])
    rows, cols = ids // coords["nlon"], ids % coords["nlon"]
    regions = np.asarray(coords["region_id"])
    blocks = []
    for region in np.unique(regions):
        use = np.flatnonzero(regions == region)
        lookup = {(int(rows[i]), int(cols[i])): i for i in use}
        for r in range(int(rows[use].min()), int(rows[use].max())+1, size):
            for c in range(int(cols[use].min()), int(cols[use].max())+1, size):
                grid = [[lookup.get((r+i, c+j), -1) for j in range(size)] for i in range(size)]
                if np.min(grid) >= 0:
                    blocks.append(grid)
    return np.asarray(blocks, dtype=np.int32).reshape(-1, size, size)


def zigzag(size=8):
    result = []
    for total in range(2*size-1):
        pairs = [(r, total-r) for r in range(size) if 0 <= total-r < size]
        result.extend(pairs[::-1] if total % 2 == 0 else pairs)
    return np.asarray(result)


def gather(x, blocks):
    return x[blocks, :].transpose(0, 3, 1, 2).reshape(-1, 8, 8)


def scatter(x, blocks, tiles):
    out = x.copy()
    out[blocks, :] = tiles.reshape(len(blocks), x.shape[1], 8, 8).transpose(0, 2, 3, 1)
    return out


def dem_support(x, blocks):
    tiles = gather(x, blocks)
    gy, gx = np.gradient(tiles, axis=(-2, -1))
    grad = np.hypot(gx, gy)
    # Frozen OISST proxy, in degrees C per native grid step; not DEM slope.
    keep = ((grad < .01).mean(axis=(1, 2)) < .25) & (tiles.std(axis=(1, 2)) <= 3.)
    return np.flatnonzero(keep).astype(np.int32)


def dem_carrier(key, ntiles, nbits=16):
    order = rng(key, "DEM-DCT/bit-permutation").permutation(nbits)
    signs = rng(key, "DEM-DCT/whitening").choice([-1., 1.], size=(ntiles, nbits))
    return order, signs


def dem_embed(x, blocks, key, bits, rms_C, max_C):
    bits = np.asarray(bits, dtype=int)
    if len(bits) != 16 or not np.isin(bits, [0, 1]).all():
        raise ValueError("DEM adaptation requires 16 bits")
    tiles = gather(x, blocks)
    selected = dem_support(x, blocks)
    order, signs = dem_carrier(key, len(selected), len(bits))
    ij = zigzag()[7:23]  # one-based zigzag start 8; 16 coefficients
    perturbation = np.zeros((len(selected), 8, 8))
    perturbation[:, ij[:, 0], ij[:, 1]] = .1*signs*(2*bits[order]-1)
    epsilon = idctn(perturbation, axes=(-2, -1), norm="ortho")
    if len(selected):
        peak = np.max(np.abs(epsilon), axis=(1, 2))
        rms = np.sqrt(np.mean(epsilon**2, axis=(1, 2)))
        alpha = np.minimum(1., np.minimum(max_C/peak, rms_C/rms))
        tiles[selected] += epsilon*alpha[:, None, None]
    # No message-dependent alpha, coefficients or original values in side info.
    # Decoder only needs positions and the explicitly supplied original array.
    return scatter(x, blocks, tiles), {"selected": selected}, {
        "selected_tiles": len(selected), "total_tiles": len(tiles),
        "weighting": "unit .1 C coefficient scale, no visual model",
        "selection": "frozen SST gradient/variability proxy, not terrain extraction"}


def dem_decode(y, original, blocks, key, side):
    selected = side["selected"]
    if not len(selected):
        return dict(bits=[-1]*16, evidence_norm=0.)
    dy = gather(y-original, blocks)[selected]
    co = dctn(dy, axes=(-2, -1), norm="ortho")
    ij = zigzag()[7:23]
    order, signs = dem_carrier(key, len(selected), 16)
    votes = (co[:, ij[:, 0], ij[:, 1]]*signs).mean(axis=0)
    bits = np.full(16, -1, int)
    # Exact zero residual must abstain, including the all-zero message case.
    bits[order] = np.where(abs(votes) > 1e-10, (votes > 0).astype(int), -1)
    return dict(bits=bits.tolist(), evidence_norm=float(np.linalg.norm(votes)))


def haar(x):
    a, b, c, d = x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a+b+c+d)/2, np.stack([(a+b-c-d)/2, (a-b+c-d)/2, (a-b-c+d)/2], axis=-3)


def inverse_haar(low, details):
    h, v, d = details[..., 0, :, :], details[..., 1, :, :], details[..., 2, :, :]
    out = np.empty(low.shape[:-2]+(low.shape[-2]*2, low.shape[-1]*2))
    out[..., 0::2, 0::2] = (low+h+v+d)/2
    out[..., 0::2, 1::2] = (low+h-v-d)/2
    out[..., 1::2, 0::2] = (low-h+v-d)/2
    out[..., 1::2, 1::2] = (low-h-v+d)/2
    return out


def wavelet_carrier(key, shape):
    return rng(key, "NearLossless-DWT/spatial-carrier").choice([-1., 1.], size=shape)


def near_lossless_embed(x, blocks, key, rms_C, max_C, clipped=True):
    tiles = gather(x, blocks)
    low, detail = haar(tiles)
    code = wavelet_carrier(key, detail.shape)
    # Explicit OISST design: common amplitude, Haar, no HVS mask.
    # 1.1 deliberately permits budget failures; never optimize against outcomes.
    amplitude = 1.1*rms_C/np.sqrt(.75)
    proposed = inverse_haar(low, detail+amplitude*code)
    residual = proposed-tiles
    clipped_cells = int(np.count_nonzero(abs(residual) > max_C))
    if clipped:
        residual = np.clip(residual, -max_C, max_C)  # algorithm, not evaluator
    return scatter(x, blocks, tiles+residual), {
        "clipped_cells_before_quantization": clipped_cells if clipped else 0,
        "amplitude_C": amplitude, "clipping": clipped,
        "scope": "2002 IGARSS companion-supported simplified DWT branch",
        "payload": "presence; no independently decoded message"}


def near_lossless_score(y, blocks, key):
    _, detail = haar(gather(y, blocks))
    code = wavelet_carrier(key, detail.shape)
    norm = float(np.linalg.norm(detail))
    return 0. if norm == 0 else float(np.sum(detail*code)/norm)
