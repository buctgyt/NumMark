"""Integer lattice variant of the existing QIM framing; the v0.4 codec stays frozen."""
import numpy as np
from .qim_text import TextQIM


class IntegerQIM(TextQIM):
    def __init__(self, strength):
        super().__init__()
        self.strength = strength

    def _maps(self, n, key, metadata):
        assignment, noise = super()._maps(n, key, metadata)
        # Integer shifts and integer lattice spacing preserve integer-valued CSV cells.
        return assignment, np.floor(2 * self.strength * noise) / (2 * self.strength)

    def embed(self, values, payload, key, strength, repetition=3):
        return np.rint(super().embed(values, payload, key, strength, repetition))
