"""Separated calibration and held-out key validation on saved artifacts."""
import hashlib

import numpy as np
from scipy.stats import beta

from .runner import derive, detect_case


def upper_binomial(false_count, trials, confidence=.95):
    if not 0 <= false_count <= trials or trials < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid binomial interval arguments")
    return 1. if false_count == trials else float(beta.ppf(confidence, false_count + 1, trials - false_count))


def accepts(result, threshold):
    return bool(result["claim_valid"] and np.isfinite(result["score"]) and result["score"] >= threshold)


def key_trials(method, original, saved, side, payload, root, label, count):
    """One null family = the same wrong key on unmarked and marked inputs."""
    if count < 1:
        raise ValueError("Positive number of key families required")
    rows = []
    for i in range(count):
        key = derive(root, f"{label}/{i}")
        for source, values in (("unmarked", original), ("marked", saved)):
            decoded = detect_case(method, original, values, side, key, payload)
            if not np.isfinite(decoded["score"]):
                raise ValueError("Nonfinite null detection score")
            rows.append({"family": i, "input": source,
                         "key_sha256": hashlib.sha256(key).hexdigest(), **decoded})
    return rows


def freeze_threshold(calibration_records):
    """Pool only registered calibration artifacts, never validation scores."""
    scores = []
    for record in calibration_records:
        scores.append(record["unmarked_control"]["score"])
        scores.extend(r["score"] for r in record["null_trials"])
    if not scores or not np.isfinite(scores).all():
        raise ValueError("Finite nonempty calibration required")
    return float(np.nextafter(max(scores), np.inf))


def summarize_validation(positive, unmarked, trials, threshold, target=.05, confidence=.95):
    families = sorted(set(r["family"] for r in trials))
    if not families or families != list(range(len(families))):
        raise ValueError("Contiguous nonempty families required")
    for i in families:
        rows = [r for r in trials if r["family"] == i]
        if len(rows) != 2 or {r["input"] for r in rows} != {"marked", "unmarked"}:
            raise ValueError("Each family needs marked and unmarked inputs")
        if len({r["key_sha256"] for r in rows}) != 1:
            raise ValueError("Family inputs must share a key")
    false = sum(any(accepts(r, threshold) for r in trials if r["family"] == i) for i in families)
    upper = upper_binomial(false, len(families), confidence)
    pos, control = accepts(positive, threshold), accepts(unmarked, threshold)
    return {"threshold": threshold, "positive_accepted": pos, "unmarked_correct_key_accepted": control,
            "false_families": false, "families": len(families), "conditional_false_rate": false / len(families),
            "one_sided_confidence": confidence, "conditional_rate_upper": upper, "target": target,
            "conditional_rate_supported": upper <= target,
            "detection_checks_pass": pos and not control and upper <= target,
            "scope": "per fixed saved artifact and frozen threshold; IID pseudorandom wrong-key model; not population FPR",
            "simultaneous_claim": False}
