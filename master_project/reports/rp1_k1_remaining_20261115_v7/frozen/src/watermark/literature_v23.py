"""Explicit frame-length adaptation of the frozen v22 companion implementation.

Only temporal frame length changes for weekly data (32 rather than 64 samples).
No cross-cell concatenation or synthetic padding. v22 remains immutable.
"""
import numpy as np
from . import literature_v22 as a


def layout(x, key, length=32):
    if length < 32 or length % 32:
        raise ValueError("Four-level odd/even Haar requires a multiple of 32")
    records = a.frames(x, length)
    if len(records) < 640:
        raise ValueError("Insufficient complete temporal frames")
    ids = a.rng(key, "bio/frames").permutation(len(records))[:640]
    pilots = a.rng(key, "bio/pilots").permutation(np.tile(np.array([0, 1], np.uint8), 64))
    return records, ids, pilots


def bio_embed(x, key, payload, margin_C, length=32):
    records, ids, pilots = layout(x, key, length)
    mask = a.rng(key, "bio/whitening").integers(0, 2, 512, dtype=np.uint8)
    coded = np.asarray(payload, np.uint8)[np.arange(512) % len(payload)] ^ mask
    bits = np.concatenate([pilots, coded])
    selected = records[ids].copy()
    left, right = a.haar_approximation(selected[:, ::2]), a.haar_approximation(selected[:, 1::2])
    mu1, mu2 = np.mean(left**2, axis=1), np.mean(right**2, axis=1)
    wrong = np.where(bits == 1, mu1 <= mu2, mu1 >= mu2)
    gap = 8 * np.sqrt((mu1 + mu2) / 2) * margin_C
    shift = (abs(mu1 - mu2) + gap) / 2
    sign = 2 * bits.astype(float) - 1
    target1, target2 = mu1 + sign * shift, mu2 - sign * shift
    valid = (mu1 > 1e-12) & (mu2 > 1e-12) & (target1 > 0) & (target2 > 0)
    change = wrong & valid
    new1, new2 = left.copy(), right.copy()
    new1[change] *= (target1[change] / mu1[change])[:, None]
    new2[change] *= (target2[change] / mu2[change])[:, None]
    selected[:, ::2] = a.replace_haar_approximation(selected[:, ::2], left, new1)
    selected[:, 1::2] = a.replace_haar_approximation(selected[:, 1::2], right, new2)
    records[ids] = selected
    difference = np.mean(new1**2, axis=1) - np.mean(new2**2, axis=1)
    return a.put_frames(x, records, length), {}, dict(
        frame_length=length, reference_bits=128, coded_payload_bits=512, payload_bits=len(payload),
        changed_frames=int(change.sum()), skipped_nonpositive_energy=int((wrong & ~valid).sum()),
        pre_save_relationship_errors=int(np.count_nonzero((difference > 0) != bits)),
        equation8="literal linear energy-ratio scaling; relationship, not target energy, checked",
    )


def bio_decode(x, key, length=32):
    records, ids, pilots = layout(x, key, length)
    feature = a.bio_features(records[ids])
    norm = max(float(np.sqrt(np.mean(feature[:128]**2))), 1e-9)
    feature /= norm
    model = a.svdd_fit(feature[:128], pilots)
    coded = (a.svdd_distance(model, feature[128:]) <= model["radius"]).astype(np.uint8)
    mask = a.rng(key, "bio/whitening").integers(0, 2, 512, dtype=np.uint8)
    decoded, missing = a.majority(coded ^ mask)
    predicted = a.svdd_distance(model, feature[:128]) <= model["radius"]
    return dict(bits=decoded, undecidable_bits=missing,
                pilot_fit_accuracy=float(np.mean(predicted == pilots)), dual_residual=model["dual_residual"])


def correlation_terms(original, marked, key):
    """Exact observed score decomposition; no null-distribution assumption."""
    before, after = a.frames(original, 8), a.frames(marked, 8)
    b = before - before.mean(axis=0, keepdims=True)
    y = after - after.mean(axis=0, keepdims=True)
    carrier = a.mic_carrier(y.shape, key)
    norm = np.linalg.norm(y)
    background = float(np.sum(b * carrier) / norm) if norm else 0.
    addition = float(np.sum((y-b) * carrier) / norm) if norm else 0.
    score = a.mic_score(marked, key)
    return dict(background_term=background, watermark_term=addition, score=score,
                identity_error=abs(score-background-addition), denominator=float(norm))
