#!/usr/bin/env python3
"""Add an explicitly sourced scalar-roundoff rule; preserve exact registry v1."""

import ast
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from watermark.system.common import atomic_json, read_json, source_ref


def main():
    previous = "configs/system/replay_v1.json"
    source = "scripts/rp1/evaluate_independent_sdeim_v1.py"
    tree = ast.parse((ROOT / source).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "require_close")
    tolerance = ast.literal_eval(function.args.defaults[-1])
    config = copy.deepcopy(read_json(ROOT / previous))
    config["registration_revision"] = 2
    config["previous_registration"] = source_ref(ROOT, previous)
    config["engineering_revision_reason"] = (
        "S2 adapter replay has exact coefficients/native arrays but ~2.2e-16 changes in "
        "three LSTM scalar aggregates. Adopt the existing require_close absolute engineering "
        "tolerance explicitly; preserve v1 strict failures. No detector/science threshold changed.")
    config["comparison"] = {
        "native_arrays_coefficients_discrete_results": "exact",
        "daily_and_generation": "exact, including paired undefined NaNs",
        "weekly_continuous_scalars": {"absolute_tolerance": tolerance, "relative_tolerance": 0},
        "engineering_tolerance_is_scientific_tolerance": False,
    }
    for case in config["cases"]:
        if case["adapter"] == "weekly_fixed_reconstruction":
            case["engineering_comparison"] = {
                "scalar_absolute_tolerance": tolerance, "relative_tolerance": 0,
                "basis_type": "engineering_reproduction",
                "source": {**source_ref(ROOT, source), "function": "require_close", "line": function.lineno},
                "array_comparison": "exact", "discrete_comparison": "exact",
                "operational_or_scientific_acceptance": False,
            }
            if source not in {d["path"] for d in case["dependencies"]}:
                case["dependencies"].append(source_ref(ROOT, source))
    destination = ROOT / "configs/system/replay_v2.json"
    if destination.exists():
        if read_json(destination) != config:
            raise ValueError("Existing registration differs; do not overwrite")
        print("unchanged", destination)
    else:
        atomic_json(destination, config)
        print("registered", destination, "scalar_atol", tolerance)


if __name__ == "__main__":
    main()
