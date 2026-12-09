"""Reservoir computing matching generate_Wr.m, RC_train.m, and RC_pred.m."""

from __future__ import annotations

import numpy as np
import scipy.linalg


def initialize_rc(input_size: int, reservoir_size: int, density: float,
                  spectral_radius: float, seed: int):
    rng = np.random.Generator(np.random.MT19937(seed))
    mask = rng.random((reservoir_size, reservoir_size)) < density
    wr = np.zeros((reservoir_size, reservoir_size), dtype=np.float64)
    wr[mask] = rng.random(np.count_nonzero(mask)) - 0.5
    radius = np.max(np.abs(np.linalg.eigvals(wr)))
    if radius == 0:
        raise ValueError("Reservoir has zero spectral radius")
    wr *= spectral_radius / radius
    bias = rng.random((reservoir_size, 1)) - 0.5
    win = rng.random((reservoir_size, input_size)) - 0.5
    initial_state = rng.standard_normal((reservoir_size, 1))
    return wr, win, bias, initial_state


def train_rc(inputs: np.ndarray, targets: np.ndarray, wr: np.ndarray, win: np.ndarray,
             bias: np.ndarray, initial_state: np.ndarray, leak_rate: float,
             regularization: float):
    n_time = inputs.shape[1]
    states = np.empty((wr.shape[0], n_time), dtype=np.float64)
    state = np.asarray(initial_state, dtype=np.float64).copy()
    for t in range(n_time):
        state = (1.0 - leak_rate) * state + leak_rate * np.tanh(
            wr @ state + win @ inputs[:, t:t + 1] + bias
        )
        states[:, t:t + 1] = state
    lhs = states @ states.T + regularization * np.eye(wr.shape[0])
    rhs = states @ targets.T
    wout = scipy.linalg.solve(lhs, rhs, assume_a="pos", check_finite=False).T
    return wout, state, states


def predict_rc(inputs: np.ndarray, wr: np.ndarray, win: np.ndarray, bias: np.ndarray,
               leak_rate: float, wout: np.ndarray, state: np.ndarray):
    predictions = np.empty((wout.shape[0], inputs.shape[1]), dtype=np.float64)
    current = np.asarray(state, dtype=np.float64).copy()
    for t in range(inputs.shape[1]):
        current = (1.0 - leak_rate) * current + leak_rate * np.tanh(
            wr @ current + win @ inputs[:, t:t + 1] + bias
        )
        predictions[:, t:t + 1] = wout @ current
    return predictions, current

