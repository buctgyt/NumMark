"""Declared value constraints and field-level quality; never repair candidates."""
import numpy as np

from .common import quality


def check_constraints(values, columns, rules):
    columns = list(map(str, columns))
    bad = np.zeros(values.shape, bool)
    details = []
    for field, rule in rules.items():
        if field != "*" and field not in columns:
            raise ValueError(f"Unknown constrained column: {field}")
        if set(rule) - {"min", "max", "strict_min", "integer"}:
            raise ValueError("Unknown value constraint")
        ids = np.arange(values.shape[1]) if field == "*" else [columns.index(field)]
        x = values[:, ids]
        invalid = ~np.isfinite(x)
        if "min" in rule:
            invalid |= x <= rule["min"] if rule.get("strict_min", False) else x < rule["min"]
        if "max" in rule:
            invalid |= x > rule["max"]
        if rule.get("integer", False):
            invalid |= x != np.rint(x)
        bad[:, ids] |= invalid
        details.append({"field": field, "rules": rule, "violating_values": int(invalid.sum())})
    return {"valid": not bad.any(), "violating_values": int(bad.sum()),
            "violating_rows": int(np.any(bad, axis=1).sum()), "details": details}


def field_quality(original, candidate, columns):
    rows = []
    for j, name in enumerate(columns):
        row = {"field": str(name), **quality(original[:, j], candidate[:, j])}
        sd = float(np.std(original[:, j]))
        row.update(original_sd=sd, normalized_rmse=row["rmse"] / sd if sd else None)
        rows.append(row)
    return rows
