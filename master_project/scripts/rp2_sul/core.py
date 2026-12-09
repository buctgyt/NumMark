"""Exact incremental *registered* daily SUL; no learned surrogate or decoder truth.

Under fixed MHW membership and HotSpot branch, updates are evaluated in integer
tick units. Final validation must independently rerun the full scientific code.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


@dataclass
class SULState:
    original: np.ndarray
    err: np.ndarray
    scale: float
    seasonal: np.ndarray
    threshold: np.ndarray
    mmm: np.ndarray
    areas: np.ndarray
    events: list
    first: int
    last: int
    guard: float = 1e-8

    def __post_init__(self):
        if self.original.dtype.kind not in 'iu' or self.original.ndim != 2:
            raise ValueError('Expected native integer [day,cell] SST')
        self.nt, self.nc = self.original.shape
        if self.first < 83 or self.last + 83 >= self.nt:
            raise ValueError('Incomplete full-year and 84-day context')
        if not self.events or any(e['censored'] for e in self.events):
            raise ValueError('MHW score needs complete registered events')
        self.nd = self.last - self.first + 1
        self.nw = self.nd + 83
        self.q = self.scale
        self.x = self.original.astype(float) * self.q
        self.anomaly = (self.x - self.seasonal) / self.q
        self.weights = self.areas / self.areas.sum()
        self.hs = np.maximum(self.x - self.mmm, 0)
        self.active = self.hs >= 1
        effective = np.where(self.active, self.hs, 0)
        cs = np.vstack([np.zeros(self.nc), effective.cumsum(axis=0)])
        self.sums = np.full(self.x.shape, np.nan)
        self.sums[83:] = cs[84:] - cs[:-84]
        bins = np.searchsorted([28., 56., 84., 112., 140.], self.sums, side='right')
        self.lower = np.array([0., 28., 56., 84., 112., 140.])[bins]
        self.upper = np.array([28., 56., 84., 112., 140., np.inf])[bins]
        self.event_map = np.full(self.x.shape, -1, np.int32)
        self.duration = np.array([e['duration_days'] for e in self.events])
        self.peak0 = np.array([self.anomaly[e['start_index']:e['end_index']+1, e['cell']].max()
                              for e in self.events])
        for j, e in enumerate(self.events):
            self.event_map[e['start_index']:e['end_index']+1, e['cell']] = j
        self.point_masks, self.point_margins = self._point_rules()
        self.reset()

    def reset(self):
        self.delta = np.zeros(self.original.shape, np.int8)
        self.window_delta = np.zeros(self.original.shape, np.int16)
        self.regional = np.zeros(self.nt)
        self.event_sum = np.zeros(len(self.events), np.int32)
        self.peak_delta = np.zeros(len(self.events))
        self.energy = np.zeros(4)  # regional, event mean, event peak, DHW sums

    def _point_rules(self):
        width = self.threshold - self.seasonal
        if np.any(width <= 0):
            raise ValueError('Invalid climatology width')
        cat = np.clip(np.floor((self.x-self.seasonal)/width), 0, 4)
        branch = lambda z: np.where(z >= 1, 2, np.where(z > 0, 1, 0))
        low = np.maximum(np.where(self.x > self.threshold, self.threshold, -np.inf),
                         np.where(cat > 0, self.seasonal+cat*width, -np.inf))
        high = np.minimum(np.where(self.x > self.threshold, np.inf, self.threshold),
                          np.where(cat < 4, self.seasonal+(cat+1)*width, np.inf))
        low = np.maximum(low, np.where(self.hs >= 1, self.mmm+1,
                                      np.where(self.hs > 0, self.mmm, -np.inf)))
        high = np.minimum(high, np.where(self.hs >= 1, np.inf,
                                        np.where(self.hs > 0, self.mmm+1, self.mmm)))
        masks, margins = [], []
        for d in (-1, 1):
            codes = self.original.astype(np.int32) + d
            y = codes*self.q
            ok = (self.err > 1) & (codes >= -300) & (codes <= 4500)
            ok &= ((y > self.threshold) == (self.x > self.threshold))
            ok &= np.clip(np.floor((y-self.seasonal)/width), 0, 4) == cat
            ok &= branch(np.maximum(y-self.mmm, 0)) == branch(self.hs)
            masks.append(ok)
            margins.append(((self.x-low) if d < 0 else (high-self.x))/self.q)
        return np.array(masks), np.array(margins)

    def feasible(self, t, c, d):
        if d not in (-1, 1) or not self.first <= t <= self.last:
            return False
        if self.delta[t, c] or not self.point_masks[int(d > 0), t, c]:
            return False
        if not self.active[t, c]:
            return True
        z = self.window_delta[t:t+84, c].astype(np.int32) + d
        new = self.sums[t:t+84, c] + z*self.q
        lower, upper = self.lower[t:t+84, c], self.upper[t:t+84, c]
        ok = ((new >= lower+np.where(lower == 0, -self.guard, self.guard)) &
              (new < upper-self.guard)) | (z == 0)
        return bool(ok.all())

    def margin(self, t, c, d):
        value = self.point_margins[int(d > 0), t, c]
        if self.active[t, c]:
            cur = self.sums[t:t+84, c] + self.window_delta[t:t+84, c]*self.q
            remain = ((cur-self.lower[t:t+84, c]) if d < 0 else (self.upper[t:t+84, c]-cur))
            value = min(value, float(remain.min()/self.q))
        return float(value)

    def components(self, energy=None):
        en = np.maximum(self.energy if energy is None else energy, 0.)
        r = np.sqrt(en[0]/self.nd)
        m1, m2 = np.sqrt(en[1:3]/len(self.events))
        dhw = np.sqrt(en[3]/(self.nw*self.nc))/84
        return np.array([r, (m1+m2)/2, dhw])

    def preview(self, t, c, d):
        """Return exact candidate energy and event peak; feasibility is separate."""
        en = self.energy.copy()
        change = d*self.weights[c]
        en[0] += 2*self.regional[t]*change + change*change
        eid = int(self.event_map[t, c]); peak = None
        if eid >= 0:
            old = self.event_sum[eid]/self.duration[eid]
            new = (self.event_sum[eid]+d)/self.duration[eid]
            en[1] += new*new-old*old
            e = self.events[eid]; a, b = e['start_index'], e['end_index']+1
            values = self.anomaly[a:b, c]+self.delta[a:b, c]
            values = values.copy(); values[t-a] += d
            peak = float(values.max()-self.peak0[eid])
            en[2] += peak*peak-self.peak_delta[eid]**2
        if self.active[t, c]:
            cur = self.window_delta[t:t+84, c].astype(np.int64)
            en[3] += 2*d*cur.sum()+84
        return en, peak

    def apply(self, t, c, d):
        if not self.feasible(t, c, d):
            raise ValueError('Infeasible or already modified candidate')
        self.energy, peak = self.preview(t, c, d)
        self.delta[t, c] = d
        self.regional[t] += d*self.weights[c]
        eid = self.event_map[t, c]
        if eid >= 0:
            self.event_sum[eid] += d; self.peak_delta[eid] = peak
        if self.active[t, c]:
            self.window_delta[t:t+84, c] += d

    def score(self):
        return float(self.components().mean())

    def diagnostic_edits(self, edits):
        """Exact from-Original loss for a short pointwise-admissible edit set.

        Used even when a singleton violates the cumulative-window constraint;
        feasibility and utility are deliberately distinct diagnostic outputs.
        """
        regional, esums, peaks, windows = {}, {}, {}, {}
        for t,c,d in edits:
            regional[t] = regional.get(t, 0.) + d*self.weights[c]
            eid = int(self.event_map[t,c])
            if eid >= 0:
                esums[eid] = esums.get(eid, 0)+d
                if eid not in peaks:
                    e = self.events[eid]
                    peaks[eid] = self.anomaly[e['start_index']:e['end_index']+1,c].copy()
                peaks[eid][t-self.events[eid]['start_index']] += d
            if self.active[t,c]:
                for tt in range(t,t+84):
                    windows[tt,c] = windows.get((tt,c),0)+d
        en = np.array([sum(v*v for v in regional.values()),
                       sum((v/self.duration[e])**2 for e,v in esums.items()),
                       sum((v.max()-self.peak0[e])**2 for e,v in peaks.items()),
                       sum(v*v for v in windows.values())])
        return self.components(en)

def coordinate_groups(pk, key):
    """Same public group map as prior block control, without QIM dither work."""
    result = np.empty(len(pk), np.int16)
    for i, p in enumerate(pk):
        raw = int(p).to_bytes(8, 'big', signed=False)
        digest = hashlib.sha256(key+hashlib.sha256(key+raw).digest()).digest()
        result[i] = int.from_bytes(digest, 'big') % 240
    return result

def parities(values, groups):
    counts = np.bincount(groups, minlength=240)
    bits = np.bincount(groups, weights=np.asarray(values, np.int64)&1, minlength=240).astype(np.int64)&1
    return bits, counts

def pair_window_feasible(state, edits):
    """Check simultaneous edits without requiring either intermediate to be safe."""
    changes = {}
    if len({(t,c) for t,c,d in edits}) != len(edits):
        return False
    for t,c,d in edits:
        if not state.point_masks[int(d > 0), t, c]:
            return False
        if state.active[t,c]:
            for tt in range(t,t+84):
                changes[tt,c] = changes.get((tt,c),0)+d
    for (t,c), dd in changes.items():
        if dd == 0:
            continue
        new = state.sums[t,c]+dd*state.q
        if not (new >= state.lower[t,c] + (-state.guard if state.lower[t,c] == 0 else state.guard)
                and new < state.upper[t,c]-state.guard):
            return False
    return True
