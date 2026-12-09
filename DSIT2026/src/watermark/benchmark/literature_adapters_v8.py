"""Explicit numerical adaptations of C01/C02/C03/C06; no paper-exact claim.

All arrays are engineering fixed-point values. Projection and serialization are
runner responsibilities. Detection never reads the embedded payload from sidecar.
See configs/rp1/literature_adaptation_v8/method_contracts.json for limitations.
"""
import hashlib
from functools import lru_cache

import numpy as np


def digest(*parts):
    return hashlib.sha256(b"|".join(str(p).encode() for p in parts)).digest()


def generator(key, tag):
    return np.random.default_rng(int.from_bytes(digest(key.hex(), tag)[:8], "big"))


def bits(payload):
    return np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).astype(int)


def recovery(recovered, target, score=None, **extra):
    recovered, target = np.asarray(recovered), np.asarray(target)
    return dict(score=float(np.mean(recovered == target) if score is None else score),
                bits=recovered.tolist(), message_ber=float(np.mean(recovered != target)),
                erased_bits=int(np.sum(recovered < 0)), payload_match=bool(np.array_equal(recovered, target)), **extra)


class SelfIdentifying:
    name = "SelfID"
    information_bits = 32
    null_kind = "alternative_public_message"

    @staticmethod
    def components(x):
        q = np.rint(x).astype(np.int64) + 2**46
        if np.any(q < 0) or np.any(q >= 2**53):
            raise ValueError("SelfID fixed-point range")
        return q, np.unique(q >> 3, return_inverse=True)

    def embed(self, x, key, payload):
        b = bits(payload)
        if len(b) != 32:
            raise ValueError("SelfID requires 32 bits")
        q, (u, inverse) = self.components(x)
        low = np.array([(int.from_bytes(digest("piece", int(s))[:4], "big") % 32,
                         digest("pc", int(s), 32)[0] & 1,
                         digest("mc", int(s), payload.hex())[0] & 1) for s in u])
        suffix = (4*low[:, 1] + 2*low[:, 2] + b[low[:, 0]])[inverse].reshape(q.shape)
        y = ((q >> 3) << 3) + suffix - 2**46
        return y.astype(float), {"profile": "known-representation-3-low-bits", "metadata_bits": 3}, {
            "distinct_high_words": len(u), "piece_coverage": len(np.unique(low[:, 0]))}

    def detect(self, x, key, payload, side):
        q, (u, inverse) = self.components(x)
        idx = np.array([int.from_bytes(digest("piece", int(s))[:4], "big") % 32 for s in u])
        pc = np.array([digest("pc", int(s), 32)[0] & 1 for s in u])[inverse].reshape(q.shape)
        mc = np.array([digest("mc", int(s), payload.hex())[0] & 1 for s in u])[inverse].reshape(q.shape)
        piece = idx[inverse].ravel()
        votes = np.bincount(piece, weights=(q.ravel() & 1)*2-1, minlength=32)
        counts = np.bincount(piece, minlength=32)
        out = np.where((counts == 0) | (votes == 0), -1, (votes > 0).astype(int))
        return recovery(out, bits(payload), score=np.mean(((q >> 1) & 1) == mc),
                        parameter_check=float(np.mean(((q >> 2) & 1) == pc)),
                        distinct_high_words=len(u), piece_coverage=int(np.sum(counts > 0)))


class MomentCorrelation:
    name = "MomentCorr"
    information_bits = 0
    null_kind = "wrong_key"

    def __init__(self, center, scale, iterations=512):
        self.center = np.asarray(center)
        self.scale = np.where(np.asarray(scale) > 0, scale, 1.)
        self.iterations = iterations

    @staticmethod
    def objective(x, y):
        var = x.var(0)
        keep = var > 1e-20
        x, y, var = x[:, keep], y[:, keep], var[keep]
        if not len(var):
            return 0.
        dm = x.mean(0)-y.mean(0)
        d2 = (x.T@x-y.T@y)/len(x)
        return float(np.sum(dm*dm/var) + np.sum(np.diag(d2)**2/var**2)
                     + np.sum(np.triu(d2*d2/(var[:, None]*var[None, :]), 1)))

    def embed(self, x, key, payload):
        z = (x-self.center)/self.scale
        rng = generator(key, "moment")
        s = rng.choice([-1., 1.], size=z.shape)
        active = z.var(0) > 1e-20
        target = .005
        y = z.copy()
        y[:, active] += s[:, active]*(target-np.mean(s*z, axis=0)[active])
        # Incremental exact original objective: avoid repeated full covariance.
        var = z.var(0)
        ids = np.flatnonzero(active)
        if not len(ids):
            return x.copy(), {"active": [], "target": target}, {"constant_only": True}
        za, ya, va = z[:, ids], y[:, ids], var[ids]
        mx, xx = za.mean(0), za.T@za/len(z)
        my, yy = ya.mean(0), ya.T@ya/len(z)
        corr = np.mean(s*y, axis=0)

        def obj(mean, moment):
            d = xx-moment
            return float(np.sum((mx-mean)**2/va) + np.sum(np.diag(d)**2/va**2)
                         + np.sum(np.triu(d*d/(va[:, None]*va[None, :]), 1)))

        initial = loss = obj(my, yy)
        accepts = 0
        for _ in range(self.iterations):
            i, jj = int(rng.integers(len(z))), int(rng.integers(len(ids)))
            j = ids[jj]
            delta = float(rng.uniform(-.01, .01))
            newcorr = corr[j] + s[i, j]*delta/len(z)
            if not target-1e-12 <= newcorr <= target*1.1+1e-12:
                continue
            nm, ns = my.copy(), yy.copy()
            nm[jj] += delta/len(z)
            ns[jj, :] += delta*ya[i]/len(z)
            ns[:, jj] += delta*ya[i]/len(z)
            ns[jj, jj] += delta*delta/len(z)
            newloss = obj(nm, ns)
            if newloss < loss:
                y[i, j] += delta
                ya[i, jj] += delta
                my, yy, loss, corr[j] = nm, ns, newloss, newcorr
                accepts += 1
        return y*self.scale+self.center, {"active": ids.tolist(), "target": target}, {
            "initial_objective": initial, "final_objective": loss, "accepted_steps": accepts,
            "iterations": self.iterations, "pre_projection_min_correlation": float(corr[ids].min())}

    def detect(self, x, key, payload, side):
        z = (x-self.center)/self.scale
        s = generator(key, "moment").choice([-1., 1.], size=z.shape)
        ids = side["active"]
        corr = np.mean(s*z, axis=0)[ids]
        score = float(corr.min()) if len(corr) else 0.
        return dict(score=score, correlations=corr.tolist(), paper_threshold=side["target"]/2,
                    paper_accepted=bool(len(corr) and score > side["target"]/2),
                    message_ber=None, payload_match=None, erased_bits=0)


class SensorStreams:
    """Bounded multi-hash variant of sections 3/4, with explicit adaptations.

    Extrema and labels use immutable coarse value runs. Full contiguous-average
    conditions within <=4 active samples; 512 search candidates, no retry-to-pass.
    This changes the original exact radius rule and does NOT claim full affine
    invariance or automatic sampling-rate recovery.
    """
    name = "SensorStream"
    information_bits = 16
    null_kind = "wrong_key"

    def __init__(self, segments, trials=512):
        self.segments, self.trials = segments, trials

    def groups(self, x, key):
        for start, stop in self.segments:
            for col in range(x.shape[1]):
                q = np.rint(x[start:stop, col]).astype(np.int64)
                high = q // 64
                ends = np.r_[0, np.flatnonzero(np.diff(high)) + 1, len(q)]
                vals = high[ends[:-1]]
                extremes = [k for k in range(1, len(vals)-1)
                            if (vals[k]-vals[k-1])*(vals[k+1]-vals[k]) < 0]
                for j in range(10, len(extremes)):
                    k = extremes[j]
                    prev = vals[np.array(extremes[j-10:j])]
                    label = "1" + "".join(str(int(abs(prev[t]) < abs(prev[t+2]))) for t in range(8))
                    msg_index = int.from_bytes(digest(key.hex(), "index", int(vals[k]))[:4], "big") % 16
                    rows = np.arange(ends[k], min(ends[k+1], ends[k]+4)) + start
                    yield col, rows, label, msg_index

    @staticmethod
    @lru_cache(maxsize=8192)
    def table(key, label):
        return np.array([digest(key, label, i)[0] & 1 for i in range(64)], int)

    def interval_bits(self, v, key, label):
        v = np.atleast_2d(v)
        sums = np.c_[np.zeros(len(v)), np.cumsum(v, axis=1)]
        means = np.array([np.floor((sums[:, j+1]-sums[:, i])/(j-i+1)).astype(np.int64) % 64
                          for i in range(v.shape[1]) for j in range(i, v.shape[1])]).T
        return self.table(key.hex(), label)[means]

    def embed(self, x, key, payload):
        y = x.copy()
        b = bits(payload)
        rng = generator(key, "stream-search")
        total = accepted = 0
        for col, rows, label, index in self.groups(x, key):
            total += 1
            v = x[rows, col]
            candidates = np.rint(v)[None, :] + rng.integers(-7, 8, size=(self.trials, len(rows)))
            candidates[0] = v
            candidates = np.clip(candidates, (np.floor(v/64)*64)[None, :],
                                 (np.floor(v/64)*64+63)[None, :])
            valid = np.all(self.interval_bits(candidates, key, label) == b[index], axis=1)
            if valid.any():
                options = candidates[valid]
                chosen = options[np.argmin(np.sum((options-v)**2, axis=1))]
                y[rows, col] = chosen
                accepted += 1
        return y, {"profile": "coarse-extrema-local-label-bounded-multihash", "segments": self.segments}, {
            "eligible_extrema": total, "encoded_extrema": accepted, "failed_searches": total-accepted,
            "search_candidates_per_extreme": self.trials, "active_subset_max": 4}

    def detect(self, x, key, payload, side):
        votes = np.zeros(16)
        count = np.zeros(16, int)
        for col, rows, label, index in self.groups(x, key):
            bb = self.interval_bits(x[rows, col], key, label)[0]
            votes[index] += np.sum(2*bb-1)
            count[index] += len(bb)
        out = np.where((count == 0) | (votes == 0), -1, (votes > 0).astype(int))
        return recovery(out, bits(payload), recovered_positions=int(np.sum(count > 0)), interval_votes=int(count.sum()))


def hamming_encode(b):
    b = np.asarray(b, int).reshape(-1, 4)
    c = np.zeros((len(b), 7), int)
    c[:, [2, 4, 5, 6]] = b
    c[:, 0] = b[:, 0] ^ b[:, 1] ^ b[:, 3]
    c[:, 1] = b[:, 0] ^ b[:, 2] ^ b[:, 3]
    c[:, 3] = b[:, 1] ^ b[:, 2] ^ b[:, 3]
    return c.ravel()


def hamming_decode(c):
    c = np.asarray(c, int).reshape(-1, 7).copy()
    syndrome = (c[:, 0]^c[:, 2]^c[:, 4]^c[:, 6]) + 2*(c[:, 1]^c[:, 2]^c[:, 5]^c[:, 6]) + 4*(c[:, 3]^c[:, 4]^c[:, 5]^c[:, 6])
    rows = np.flatnonzero(syndrome)
    c[rows, syndrome[rows]-1] ^= 1
    return c[:, [2, 4, 5, 6]].ravel()


class ECGMetadata:
    name = "ECGMetadata"
    information_bits = 32
    null_kind = "wrong_key_fixed_original_statistics"

    def __init__(self, length=1000, power=.5):
        self.length, self.power = length, power

    def transform(self, x, key):
        l, block = 56, 168
        if len(x) % self.length:
            raise ValueError("ECG requires complete records")
        v = x.reshape(-1, self.length, x.shape[-1])
        shift = int(generator(key, "ecg-start").integers(self.length))
        rolled = np.roll(v, -shift, axis=1)
        n = self.length//block
        chunks = rolled[:, :n*block].reshape(len(v), n, block, x.shape[-1])
        f = np.fft.rfft(chunks, axis=2, norm="ortho")
        beta = np.abs(f[:, :, 1:l+1]).mean(axis=1)
        return rolled.copy(), f, beta, shift

    def mask(self, key):
        return generator(key, "ecg-test-id-mask").integers(0, 2, 32)

    def embed(self, x, key, payload):
        rolled, f, beta, shift = self.transform(x, key)
        w = 2*hamming_encode(bits(payload)^self.mask(key))-1
        old = f[:, :, 1:57].copy()
        mag = np.maximum(0, np.abs(old)+self.power*w[None, None, :, None])
        f[:, :, 1:57] = mag*np.exp(1j*np.angle(old))
        chunks = np.fft.irfft(f, n=168, axis=2, norm="ortho")
        n = chunks.shape[1]
        rolled[:, :n*168] = chunks.reshape(len(rolled), n*168, x.shape[-1])
        y = np.roll(rolled, shift, axis=1).reshape(x.shape)
        return y, {"beta": beta.tolist(), "power": self.power, "profile": "robust-layer-only",
                   "length": self.length, "coded_bits": 56}, {
            "segments_per_record_lead": n, "beta_values": beta.size,
            "clipped_magnitudes": int(np.sum(np.abs(old)+self.power*w[None, None, :, None] < 0))}

    def detect(self, x, key, payload, side):
        _, _, now, _ = self.transform(x, key)
        original = np.asarray(side["beta"])
        if now.shape != original.shape:
            raise ValueError("ECG beta alignment requires same record/lead shape")
        # Averaging across these registered records/leads is an explicit profile.
        delta = (now-original).mean(axis=(0, 2))
        coded = (delta > 0).astype(int)
        out = hamming_decode(coded)^self.mask(key)
        w = 2*hamming_encode(bits(payload)^self.mask(key))-1
        return recovery(out, bits(payload), score=float(delta@w/(56*side["power"])),
                        coded_ber=float(np.mean(coded != (w+1)//2)),
                        original_statistics_required=True)


def make(name, center=None, scale=None, segments=None):
    if name == "SelfID":
        return SelfIdentifying()
    if name == "MomentCorr":
        return MomentCorrelation(center, scale)
    if name == "SensorStream":
        return SensorStreams(segments)
    if name == "ECGMetadata":
        return ECGMetadata()
    raise ValueError(name)
