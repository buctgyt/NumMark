from __future__ import annotations

import numpy as np


def best_fit(phi: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return phi @ (phi.T @ truth)


def qdeim(phi: np.ndarray, b_plus: np.ndarray, observations: np.ndarray) -> np.ndarray:
    return phi @ (b_plus @ observations)


def sdeim(phi: np.ndarray, b_plus: np.ndarray, z: np.ndarray,
          observations: np.ndarray, xi: np.ndarray) -> np.ndarray:
    return phi @ (b_plus @ observations + z @ xi)


def optimal_sdeim(phi: np.ndarray, b_plus: np.ndarray, z: np.ndarray,
                  observations: np.ndarray, truth: np.ndarray) -> np.ndarray:
    xi = z.T @ (phi.T @ truth)
    return sdeim(phi, b_plus, z, observations, xi)

