"""Explicit embedding-side projection variant; detection is always rerun.

This is not a repair in a scorer and not a claim to preserve the watermark.
The underlying detector receives no extra Original or original-dependent mask.
"""
import numpy as np

from .input_checks import check_constraints


def project_integer_fields(original, proposal, columns, constraints, max_abs):
    """Nearest feasible integer under field bounds and a per-cell budget.

    Supported contract: physical integer fields, unit serialization quantum.
    Ties use numpy's round-to-even. Bounds combine global and field rules.
    """
    x, y = np.asarray(original, float), np.asarray(proposal, float)
    if x.shape != y.shape or x.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("Aligned finite 2D proposals required")
    if not np.isfinite(x).all() or not np.equal(x, np.rint(x)).all():
        raise ValueError("Projection requires original integer physical values")
    if not np.isfinite(max_abs) or max_abs < 0:
        raise ValueError("Finite nonnegative max_abs required")
    if len(columns) != x.shape[1] or len(set(columns)) != len(columns):
        raise ValueError("Unique aligned column names required")
    if not check_constraints(x, columns, constraints)["valid"]:
        raise ValueError("Original violates field constraints")
    low, high = np.ceil(x - max_abs), np.floor(x + max_abs)
    for j, name in enumerate(columns):
        for rule in (constraints.get("*", {}), constraints.get(str(name), {})):
            if "min" in rule:
                minimum = np.floor(rule["min"]) + 1 if rule.get("strict_min") else np.ceil(rule["min"])
                low[:, j] = np.maximum(low[:, j], minimum)
            if "max" in rule:
                high[:, j] = np.minimum(high[:, j], np.floor(rule["max"]))
    if np.any(low > high):
        raise ValueError("No feasible integer within constraints and budget")
    rounded = np.rint(y)
    out = np.minimum(np.maximum(rounded, low), high)
    assert check_constraints(out, columns, constraints)["valid"]
    assert np.max(np.abs(out - x)) <= max_abs
    return out, {"identity": "integer-field-budget-projection-v1",
                 "raw_proposal_changed_by_rounding": int(np.count_nonzero(rounded != y)),
                 "rounded_values_changed_by_projection": int(np.count_nonzero(out != rounded)),
                 "proposed_edits_erased": int(np.count_nonzero((rounded != x) & (out == x))),
                 "final_changed_values": int(np.count_nonzero(out != x)),
                 "detector_changed": False, "extra_detector_original_access": False}
