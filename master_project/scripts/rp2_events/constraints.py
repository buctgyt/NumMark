"""Task-configurable constraints on FINAL integer SST proposals.

This is a feasibility prototype, not a new optimal solver. Local-safe uses a
conservative independent budget. Window-safe greedily accepts proposals only
when every affected cumulative window remains in its Original bin.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class EventConstraints:
    original: np.ndarray
    scale: float
    err_ticks: np.ndarray
    seasonal: np.ndarray
    threshold: np.ndarray
    mmm: np.ndarray
    tropical: np.ndarray
    tasks: tuple = ("mhw", "dhw")
    guard: float = 1e-8

    def __post_init__(self):
        if not set(self.tasks) <= {"mhw", "dhw"}:
            raise ValueError("Unknown task")
        if self.original.ndim != 2 or self.original.dtype.kind not in "iu":
            raise ValueError("Expected [day, cell] integer SST")
        for a in (self.err_ticks, self.seasonal, self.threshold):
            if a.shape != self.original.shape:
                raise ValueError("Context array shape mismatch")
        if self.mmm.shape != (self.original.shape[1],) or self.tropical.shape != self.mmm.shape:
            raise ValueError("Cell reference shape mismatch")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid scale")
        if not all(np.isfinite(a).all() for a in (self.seasonal, self.threshold, self.mmm)):
            raise ValueError("Nonfinite task reference")
        if np.any(self.threshold <= self.seasonal):
            raise ValueError("Invalid MHW category denominator")
        self.x = self.original.astype(float) * self.scale
        self.hotspot = np.maximum(self.x - self.mmm, 0)
        self.effective = np.where(self.hotspot >= 1, self.hotspot, 0)
        cs = np.vstack([np.zeros((1, self.x.shape[1])), self.effective.cumsum(axis=0)])
        self.sums = np.full(self.x.shape, np.nan)
        self.sums[83:] = cs[84:] - cs[:-84]
        bins = np.searchsorted([28., 56., 84., 112., 140.], self.sums, side="right")
        self.lower = np.array([0., 28., 56., 84., 112., 140.])[bins]
        self.upper = np.array([28., 56., 84., 112., 140., np.inf])[bins]
        # A point contributes to at most 84 complete trailing windows.
        margin = np.minimum(self.sums - self.lower, self.upper - self.sums)
        margin[:83] = np.inf
        budget = np.full(self.x.shape, np.inf)
        for lag in range(min(84, len(self.x))):
            budget[:len(self.x)-lag] = np.minimum(budget[:len(self.x)-lag], margin[lag:])
        self.local_budget = np.maximum(budget - self.guard, 0) / 84

    def point_allowed(self, proposal):
        if proposal.shape != self.original.shape or proposal.dtype.kind not in "iu":
            raise ValueError("Expected matching integer proposal")
        delta = proposal.astype(np.int64) - self.original.astype(np.int64)
        allowed = ((delta == 0) | ((self.err_ticks > 0) & (abs(delta) < self.err_ticks)))
        allowed &= (proposal >= -300) & (proposal <= 4500)
        y = proposal.astype(float) * self.scale
        if "mhw" in self.tasks:
            allowed &= (y > self.threshold) == (self.x > self.threshold)
            category = lambda a: np.clip(np.floor((a-self.seasonal)/(self.threshold-self.seasonal)), 0, 4)
            allowed &= category(y) == category(self.x)
        hs = np.maximum(y - self.mmm, 0)
        if "dhw" in self.tasks:
            branch = lambda a: np.where(a >= 1, 2, np.where(a > 0, 1, 0))
            allowed[:, self.tropical] &= (branch(hs) == branch(self.hotspot))[:, self.tropical]
        effective = np.where(hs >= 1, hs, 0)
        return allowed, effective - self.effective

    def apply(self, proposal, mode):
        if mode not in ("local", "window"):
            raise ValueError("Unknown constraint strategy")
        allowed, effect = self.point_allowed(proposal)
        delta = proposal.astype(np.int64) - self.original.astype(np.int64)
        if "dhw" in self.tasks and mode == "local":
            allowed[:, self.tropical] &= (abs(effect) <= self.local_budget)[:, self.tropical]
        out = np.where(allowed, proposal, self.original).astype(np.int16)
        rejected_windows = 0
        if "dhw" in self.tasks and mode == "window":
            current = self.sums.copy()
            # Fixed chronological/cell order, no key-, message- or outcome-tuned order.
            for t, c in np.argwhere(allowed & (delta != 0) & self.tropical[None, :] & (effect != 0)):
                a, b = max(83, t), min(len(out), t+84)
                new = current[a:b, c] + effect[t, c]
                lower = self.lower[a:b, c]
                good = ((new >= lower + np.where(lower == 0, -self.guard, self.guard)) &
                        (new < self.upper[a:b, c] - self.guard)).all()
                if good:
                    current[a:b, c] = new
                else:
                    out[t, c] = self.original[t, c]
                    rejected_windows += 1
        changed = out != self.original
        return out, {
            "proposed_changes": int(np.count_nonzero(delta)),
            "accepted_changes": int(changed.sum()),
            "rejected_point_or_local_constraints": int(((delta != 0) & ~allowed).sum()),
            "rejected_coupled_windows": rejected_windows,
            "strategy": mode,
            "tasks": list(self.tasks),
            "optimality_claim": False,
        }
