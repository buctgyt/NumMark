"""Pre-specified paired equivalence statistics for the confirmatory experiment."""

from __future__ import annotations

import numpy as np
import scipy.stats


def paired_equivalence_statistics(
    deltas: np.ndarray,
    margin: float,
    alpha: float = 0.05,
    bootstrap_iterations: int = 100_000,
    bootstrap_seed: int = 20260922,
) -> dict:
    values = np.asarray(deltas, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("At least two one-dimensional paired deltas are required")
    n = values.size
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    se = std / np.sqrt(n)
    df = n - 1
    critical_90 = float(scipy.stats.t.ppf(0.95, df))
    critical_95 = float(scipy.stats.t.ppf(0.975, df))
    ci90 = [mean - critical_90 * se, mean + critical_90 * se]
    ci95 = [mean - critical_95 * se, mean + critical_95 * se]

    t_lower = (mean + margin) / se
    t_upper = (mean - margin) / se
    p_lower = float(scipy.stats.t.sf(t_lower, df))
    p_upper = float(scipy.stats.t.cdf(t_upper, df))

    rng = np.random.default_rng(bootstrap_seed)
    indices = rng.integers(0, n, size=(bootstrap_iterations, n))
    bootstrap_means = values[indices].mean(axis=1)
    bootstrap_90 = np.quantile(bootstrap_means, [0.05, 0.95]).tolist()
    bootstrap_95 = np.quantile(bootstrap_means, [0.025, 0.975]).tolist()
    shapiro = scipy.stats.shapiro(values)
    equivalent = bool(p_lower < alpha and p_upper < alpha)
    return {
        "n": int(n),
        "margin": float(margin),
        "alpha": float(alpha),
        "mean_delta": mean,
        "std_delta": std,
        "standard_error": float(se),
        "paired_effect_size_cohen_dz": float(mean / std),
        "parametric_90ci": [float(x) for x in ci90],
        "parametric_95ci": [float(x) for x in ci95],
        "tost": {
            "lower_null": f"mean_delta <= {-margin}",
            "upper_null": f"mean_delta >= {margin}",
            "lower_t": float(t_lower),
            "upper_t": float(t_upper),
            "degrees_of_freedom": int(df),
            "lower_p_value": p_lower,
            "upper_p_value": p_upper,
            "both_rejected": equivalent,
        },
        "bootstrap": {
            "method": "paired nonparametric percentile CI of the mean delta",
            "iterations": int(bootstrap_iterations),
            "seed": int(bootstrap_seed),
            "90ci": [float(x) for x in bootstrap_90],
            "95ci": [float(x) for x in bootstrap_95],
        },
        "normality_diagnostic": {
            "test": "Shapiro-Wilk on paired deltas",
            "statistic": float(shapiro.statistic),
            "p_value": float(shapiro.pvalue),
        },
        "statistically_equivalent": equivalent,
    }
