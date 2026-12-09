"""Source-derived fixed-message UNet and physical-unit-bounded Energy adapter.

All learned artifacts require CUDA. Bounds are part of the declared embedder,
never a hidden repair performed by the evaluator.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .energy_frequency_v11 import EnergyNet, spectrum, time_domain, maps as energy_maps
from .literature_v11 import rng


FIXED_BITS = np.pad(np.unpackbits(np.frombuffer(b'Hello World!', np.uint8)), (0, 4))
FIXED_PAYLOAD = np.packbits(FIXED_BITS).tobytes()


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class PhysicsNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = DoubleConv(2, 16)
        self.down1 = DoubleConv(16, 32)
        self.down2 = DoubleConv(32, 64)
        self.message = nn.Linear(100, 64*2*2)
        self.up1 = DoubleConv(64+32, 32)
        self.up2 = DoubleConv(32+16, 16)
        self.output = nn.Conv2d(16, 1, 1)
        self.reader = nn.Sequential(DoubleConv(2, 16), nn.AvgPool2d(2),
                                    DoubleConv(16, 32), nn.AvgPool2d(2), nn.Flatten(), nn.Linear(128, 100))

    def encode(self, x, mask, bits, std, bound_C=.1):
        a = self.first(torch.cat([x, mask], 1))
        b = self.down1(F.avg_pool2d(a, 2))
        c = self.down2(F.avg_pool2d(b, 2))+self.message(bits).reshape(-1, 64, 2, 2)
        d = self.up1(torch.cat([F.interpolate(c, scale_factor=2, mode='nearest'), b], 1))
        e = self.up2(torch.cat([F.interpolate(d, scale_factor=2, mode='nearest'), a], 1))
        return x+bound_C/std*torch.tanh(self.output(e))*mask

    def decode(self, x, mask):
        return self.reader(torch.cat([x*mask, mask], 1))


def native(values, ste=False):
    rounded = torch.round(values/.01)*.01
    return values+(rounded-values).detach() if ste else rounded


def anomaly_correlation_loss(original, marked, climate, weights):
    a, b = original-climate, marked-climate
    dims = (1, 2, 3)
    cross = (a*b*weights).sum(dims)
    denom = torch.sqrt((a*a*weights).sum(dims)*(b*b*weights).sum(dims)).clamp_min(1e-8)
    valid = ((a*a*weights).sum(dims) > 1e-8)
    loss = 1-cross/denom
    return loss[valid].mean() if valid.any() else loss.sum()*0


def patch_layout(indices, nlon):
    """Nonoverlapping native 8x8 spatial tiles, ocean mask; no image resizing."""
    indices = np.asarray(indices, int)
    lat, lon = indices//nlon, indices % nlon
    tile_id = (lat//8)*((nlon+7)//8)+lon//8
    grids = []
    for tile in np.unique(tile_id):
        cells = np.flatnonzero(tile_id == tile)
        if len(cells) < 16:
            continue
        grid = np.full((8, 8), -1, int)
        grid[lat[cells] % 8, lon[cells] % 8] = cells
        grids.append(grid)
    if not grids:
        raise ValueError('No 8x8 tile with >=16 valid ocean cells')
    return np.array(grids)


def physics_maps(shape, c, key, p):
    grids = patch_layout(c['indices'], c['nlon'])
    ids = np.sort(rng(key, 'Physics/public-patch-sampling').choice(len(grids)*shape[1],
                  min(p['max_patches'], len(grids)*shape[1]), replace=False))
    return grids[ids//shape[1]], ids % shape[1]


_CACHE = {}


def load(path, device):
    if not device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no neural CPU fallback')
    cachekey = (str(Path(path).resolve()), device)
    if cachekey not in _CACHE:
        data = torch.load(path, map_location=device, weights_only=True)
        if data['training_steps'] <= 0:
            raise ValueError('Trained checkpoint required')
        net = PhysicsNet() if data['kind'] == 'physics' else EnergyNet()
        net.to(device); net.load_state_dict(data['model_state_dict']); net.eval()
        _CACHE[cachekey] = net, data
    return _CACHE[cachekey]


def energy_bounded(net, z, x, bits, mean, std, bound_C, ste=False):
    raw, latent = net.encode(z, bits)
    raw_time = time_domain(raw, mean, std)
    value = x+bound_C*torch.tanh((raw_time-x)/bound_C)
    value = native(value, ste)
    return (spectrum(value)-mean)/std, value, latent


def embed(x, key, bits, p, c, path, device):
    net, model = load(path, device)
    mean, std = model['mean'], model['std']
    y = x.copy()
    if model['kind'] == 'physics':
        grids, tt = physics_maps(x.shape, c, key, p)
        with torch.no_grad():
            for start in range(0, len(tt), 128):
                g, times = grids[start:start+128], tt[start:start+128]
                valid = g >= 0
                values = np.where(valid, x[np.maximum(g, 0), times[:, None, None]], float(mean))
                t = torch.tensor(values[:, None], dtype=torch.float32, device=device)
                mask = torch.tensor(valid[:, None], dtype=torch.float32, device=device)
                b = torch.tensor(FIXED_BITS, dtype=torch.float32, device=device).expand(len(t), -1)
                z = (t-mean)/std
                raw = net.encode(z, mask, b, std, model['bound_C'])
                output = ((z+p['residual_scale']*(raw-z))*std+mean).cpu().numpy()[:, 0]
                row, i, j = np.where(valid)
                y[g[row, i, j], times[row]] = output[row, i, j]
        return y, dict(model_path=str(path), message_mode='fixed_100_bits',
            sampling_seed_public_hex=key.hex(), secret_ownership_key=False), {}, dict(
            patches=len(tt), valid_modified_support=sum(np.count_nonzero(g >= 0) for g in grids),
            model_bytes=Path(path).stat().st_size, CUDA=True, independent_message_choices=1,
            padding='8x8 native grid with ocean mask, no interpolation',
            fixed_message='Hello World! 96 bits plus four zero pad bits; arbitrary payload unsupported')
    rr, tt, masks = energy_maps(x.shape, key, p)
    with torch.no_grad():
        for start in range(0, len(rr), 256):
            r, t = rr[start:start+256], tt[start:start+256]
            values = torch.tensor(x[r[:, None], t[:, None]+np.arange(30)], dtype=torch.float32, device=device)
            z = (spectrum(values)-mean)/std
            b = torch.tensor(np.logical_xor(bits[None], masks[start:start+256]), dtype=torch.float32, device=device)
            _, marked, _ = energy_bounded(net, z, values, b, mean, std, model['bound_C'])
            y[r[:, None], t[:, None]+np.arange(30)] = marked.cpu().numpy()
    return y, dict(model_path=str(path), model_shared_not_per_candidate=True), {}, dict(
        frames=len(rr), model_bytes=Path(path).stat().st_size, CUDA=True, bound_C=model['bound_C'],
        adaptation='time-domain tanh residual budget trained end-to-end; native quantization; physical-unit bound part of embedder')


def decode(x, key, p, c, side, path, device):
    net, model = load(path, device); mean, std = model['mean'], model['std']
    total = np.zeros(100 if model['kind'] == 'physics' else 16)
    count = 0
    if model['kind'] == 'physics':
        # Sampling identity is public candidate metadata, not a secret ownership key.
        grids, tt = physics_maps(x.shape, c, bytes.fromhex(side['sampling_seed_public_hex']), p)
        with torch.no_grad():
            for start in range(0, len(tt), 128):
                g, times = grids[start:start+128], tt[start:start+128]
                valid = g >= 0
                values = np.where(valid, x[np.maximum(g, 0), times[:, None, None]], float(mean))
                t = torch.tensor(values[:, None], dtype=torch.float32, device=device)
                mask = torch.tensor(valid[:, None], dtype=torch.float32, device=device)
                total += net.decode((t-mean)/std, mask).cpu().numpy().sum(0); count += len(t)
    else:
        rr, tt, masks = energy_maps(x.shape, key, p)
        with torch.no_grad():
            for start in range(0, len(rr), 256):
                r, t = rr[start:start+256], tt[start:start+256]
                values = torch.tensor(x[r[:, None], t[:, None]+np.arange(30)], dtype=torch.float32, device=device)
                logits = net.decode((spectrum(values)-mean)/std).cpu().numpy()
                total += (logits*(1-2*masks[start:start+256])).sum(0); count += len(r)
    return dict(bits=np.where(total == 0, -1, total > 0).astype(int).tolist(), frames=count,
                mean_signed_logits=(total/max(count, 1)).tolist())
