"""Three explicitly scoped OISST implementations.

GADEW and MIC are principle prototypes, NOT verified implementations of every
original equation. The biomedical implementation follows the indexed ICPR 2016
companion with declared Haar/features/SVDD choices. See the v22 source register.
No algorithm here uses MHW/DHW results, or a target payload during decoding.
"""
import hashlib
import hmac
import itertools

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def rng(key, domain):
    digest = hmac.new(key, domain.encode(), hashlib.sha256).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def frames(x, length):
    """Nonoverlapping temporal records; never concatenate different locations."""
    count = x.shape[1] // length
    return x[:, :count * length].reshape(-1, length).copy()


def put_frames(x, values, length):
    out = x.copy()
    count = x.shape[1] // length
    out[:, :count * length] = values.reshape(x.shape[0], count * length)
    return out


def de_forward(a, b, bit):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    mean, difference = (a + b) // 2, 2 * (a - b) + bit
    return mean + (difference + 1) // 2, mean - difference // 2


def de_inverse(a, b):
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    mean, difference = (a + b) // 2, (a - b) // 2
    return mean + (difference + 1) // 2, mean - difference // 2, (a - b) % 2


def majority(bits, length=16):
    out, missing = [], 0
    for j in range(length):
        sample = np.asarray(bits)[j::length]
        if len(sample) == 0 or np.sum(sample) * 2 == len(sample):
            out.append(-1)
            missing += 1
        else:
            out.append(int(np.mean(sample) > .5))
    return np.array(out, np.int8), missing


def ga_embed(q, key, payload, max_ticks, selected=512, population=20, generations=30):
    """Actual GA over attribute-pair genes; feasible for BOTH bit values.

    Local objective = 10*failed fraction + normalized tuple change +
    normalized change in distance to temporal-neighbor means.
    This is disclosed local objective design, not a recovered GADEW equation.
    """
    rows = frames(q, 8).astype(np.int64)
    ids = rng(key, "ga/rows").permutation(len(rows))[:min(selected, len(rows))]
    pairs = np.array(list(itertools.combinations(range(8), 2)))
    a, b = rows[ids][:, pairs[:, 0]], rows[ids][:, pairs[:, 1]]
    times = q.shape[1] // 8
    cell, t = ids // times, ids % times
    neighbor = np.zeros_like(rows[ids], float)
    counts = np.zeros(len(ids), int)
    for shift in (-2, -1, 1, 2):
        valid = (t + shift >= 0) & (t + shift < times)
        neighbor[valid] += rows[cell[valid] * times + t[valid] + shift]
        counts[valid] += 1
    neighbor /= np.maximum(counts[:, None], 1)
    feasible = np.ones(a.shape, bool)
    tuple_cost = np.zeros(a.shape)
    neighbor_cost = np.zeros(a.shape)
    for bit in (0, 1):
        aa, bb = de_forward(a, b, bit)
        feasible &= (np.maximum(abs(aa - a), abs(bb - b)) <= max_ticks)
        feasible &= (aa > -32768) & (aa < 32767) & (bb > -32768) & (bb < 32767)
        tuple_cost += (abs(aa - a) + abs(bb - b)) / (4 * max_ticks)
        na, nb = neighbor[:, pairs[:, 0]], neighbor[:, pairs[:, 1]]
        neighbor_cost += (
            abs(abs(aa - na) - abs(a - na)) +
            abs(abs(bb - nb) - abs(b - nb))
        ) / (4 * max_ticks)
    costs = np.where(feasible, tuple_cost + neighbor_cost, 10.)
    random = rng(key, "ga/optimizer")
    pop = random.integers(0, len(pairs), (population, len(ids)))
    scores = costs[np.arange(len(ids)), pop].mean(1)
    history = []
    for _ in range(generations):
        order = np.argsort(scores, kind="stable")
        history.append(float(scores[order[0]]))
        elite = pop[order[:max(2, population // 4)]]
        left = elite[random.integers(len(elite), size=population)]
        right = elite[random.integers(len(elite), size=population)]
        pop = np.where(random.random(left.shape) < .5, left, right)
        mutate = random.random(pop.shape) < .08
        pop[mutate] = random.integers(len(pairs), size=int(mutate.sum()))
        pop[0] = elite[0]
        scores = costs[np.arange(len(ids)), pop].mean(1)
    genes = pop[np.argmin(scores)]
    keep = feasible[np.arange(len(ids)), genes]
    locations = pairs[genes[keep]]
    ids = ids[keep]
    mask = rng(key, "ga/whitening").integers(0, 2, len(ids), dtype=np.uint8)
    bits = np.asarray(payload, np.uint8)[np.arange(len(ids)) % len(payload)] ^ mask
    aa, bb = de_forward(rows[ids, locations[:, 0]], rows[ids, locations[:, 1]], bits)
    rows[ids, locations[:, 0]], rows[ids, locations[:, 1]] = aa, bb
    side = dict(row_ids=ids, attribute_pairs=locations)
    return put_frames(q, rows.astype(np.int16), 8), side, dict(
        selected_records=int(len(keep)), embedded_records=len(ids),
        payload_bits=len(payload), fitness_history=history,
        final_fitness=float(scores.min()), map_independent_of_payload=True,
    )


def ga_decode(q, key, side):
    rows = frames(q, 8).astype(np.int64)
    ids, pairs = side["row_ids"], side["attribute_pairs"]
    raw = (rows[ids, pairs[:, 0]] - rows[ids, pairs[:, 1]]) % 2
    mask = rng(key, "ga/whitening").integers(0, 2, len(ids), dtype=np.uint8)
    bits, missing = majority(raw ^ mask)
    return dict(bits=bits, undecidable_bits=missing)


def ga_restore(q, side):
    rows = frames(q, 8).astype(np.int64)
    ids, pairs = side["row_ids"], side["attribute_pairs"]
    a, b, _ = de_inverse(rows[ids, pairs[:, 0]], rows[ids, pairs[:, 1]])
    rows[ids, pairs[:, 0]], rows[ids, pairs[:, 1]] = a, b
    return put_frames(q, rows.astype(np.int16), 8)


def haar_approximation(x):
    """Four-level orthonormal Haar approximation, with 16 samples/coefficient."""
    if x.shape[-1] % 16:
        raise ValueError("Subframe length must be a multiple of 16")
    return x.reshape(*x.shape[:-1], -1, 16).sum(-1) / 4.


def replace_haar_approximation(x, old, new):
    return x + np.repeat((new - old) / 4., 16, axis=-1)


def bio_layout(x, key, reference=128, coded=512):
    records = frames(x, 64)
    if len(records) < reference + coded:
        raise ValueError("Insufficient complete temporal frames")
    ids = rng(key, "bio/frames").permutation(len(records))[:reference + coded]
    pilots = np.tile(np.array([0, 1], np.uint8), reference // 2)
    pilots = rng(key, "bio/pilots").permutation(pilots)
    return records, ids, pilots


def bio_embed(x, key, payload, margin_C):
    records, ids, pilots = bio_layout(x, key)
    mask = rng(key, "bio/whitening").integers(0, 2, len(ids)-len(pilots), dtype=np.uint8)
    coded = np.asarray(payload, np.uint8)[np.arange(len(mask)) % len(payload)] ^ mask
    bits = np.concatenate([pilots, coded])
    selected = records[ids].copy()
    left, right = haar_approximation(selected[:, ::2]), haar_approximation(selected[:, 1::2])
    mu1, mu2 = np.mean(left**2, axis=1), np.mean(right**2, axis=1)
    wrong = np.where(bits == 1, mu1 <= mu2, mu1 >= mu2)
    # Declared local conversion of Celsius margin to coefficient-energy margin.
    gap = 8 * np.sqrt((mu1 + mu2) / 2) * margin_C
    shift = (abs(mu1 - mu2) + gap) / 2
    sign = 2 * bits.astype(float) - 1
    target1, target2 = mu1 + sign * shift, mu2 - sign * shift
    valid = (mu1 > 1e-12) & (mu2 > 1e-12) & (target1 > 0) & (target2 > 0)
    change = wrong & valid
    new1, new2 = left.copy(), right.copy()
    # Literal indexed Eq.(8), not square-root target-energy correction.
    new1[change] *= (target1[change] / mu1[change])[:, None]
    new2[change] *= (target2[change] / mu2[change])[:, None]
    selected[:, ::2] = replace_haar_approximation(selected[:, ::2], left, new1)
    selected[:, 1::2] = replace_haar_approximation(selected[:, 1::2], right, new2)
    records[ids] = selected
    difference = np.mean(new1**2, axis=1) - np.mean(new2**2, axis=1)
    return put_frames(x, records, 64), {}, dict(
        reference_bits=len(pilots), coded_payload_bits=len(coded), payload_bits=len(payload),
        changed_frames=int(change.sum()), skipped_nonpositive_energy=int((wrong & ~valid).sum()),
        pre_save_relationship_errors=int(np.count_nonzero((difference > 0) != bits)),
        equation8="literal linear energy-ratio scaling; relationship, not target energy, checked",
    )


def bio_features(selected):
    left, right = haar_approximation(selected[:, ::2]), haar_approximation(selected[:, 1::2])
    common = (left + right) / 2
    scale = np.maximum(np.sqrt(np.mean(common**2, axis=1)), 1e-6)
    # Explicit SST adaptation: retain all four coefficients after paired centering.
    return np.concatenate([left-common, right-common], axis=1) / scale[:, None]


def svdd_fit(features, labels, gamma=.125, nu=.1):
    """Kernel hypersphere with negative reference examples (signed SVDD dual)."""
    x = np.asarray(features, float)
    y = np.where(np.asarray(labels) == 1, 1., -1.)
    if np.count_nonzero(y == 1) < 2 or np.count_nonzero(y == -1) < 2:
        raise ValueError("Both reference classes required")
    kernel = np.exp(-gamma * cdist(x, x, "sqeuclidean"))
    q = kernel * y[:, None] * y[None, :]
    caps = np.where(y == 1, 1 / (nu * np.sum(y == 1)), 1 / (nu * np.sum(y == -1)))
    initial = np.where(y == 1, 1 / np.sum(y == 1), 0.)
    result = minimize(
        lambda a: a @ q @ a - y @ a, initial,
        jac=lambda a: 2 * q @ a - y, method="SLSQP",
        bounds=list(zip(np.zeros(len(y)), caps)),
        constraints=[dict(type="eq", fun=lambda a: y @ a - 1, jac=lambda a: y)],
        options=dict(maxiter=300, ftol=1e-10),
    )
    if not result.success or abs(y @ result.x - 1) > 1e-6:
        raise RuntimeError("SVDD dual failed: "+result.message)
    weights = result.x * y
    center_norm = float(weights @ kernel @ weights)
    distance = 1 - 2 * kernel @ weights + center_norm
    free = (result.x > 1e-7) & (result.x < caps - 1e-7)
    if not free.any():
        raise RuntimeError("SVDD has no free support vector; radius undefined")
    radius = float(np.median(distance[free]))
    return dict(training=x, weights=weights, center_norm=center_norm,
                radius=radius, gamma=gamma, dual_residual=abs(float(weights.sum())-1))


def svdd_distance(model, x):
    kernel = np.exp(-model["gamma"] * cdist(x, model["training"], "sqeuclidean"))
    return 1 - 2 * kernel @ model["weights"] + model["center_norm"]


def bio_decode(x, key):
    records, ids, pilots = bio_layout(x, key)
    feature = bio_features(records[ids])
    norm = max(float(np.sqrt(np.mean(feature[:len(pilots)]**2))), 1e-9)
    feature /= norm
    model = svdd_fit(feature[:len(pilots)], pilots)
    coded = (svdd_distance(model, feature[len(pilots):]) <= model["radius"]).astype(np.uint8)
    mask = rng(key, "bio/whitening").integers(0, 2, len(coded), dtype=np.uint8)
    decoded, missing = majority(coded ^ mask)
    predicted_pilots = svdd_distance(model, feature[:len(pilots)]) <= model["radius"]
    return dict(bits=decoded, undecidable_bits=missing,
                pilot_fit_accuracy=float(np.mean(predicted_pilots == pilots)),
                dual_residual=model["dual_residual"])


def mic_fit(x):
    """Frozen nearest-centroid classifier and local channel-sensitivity proxy.

    For squared-distance nearest-centroid classification, the gradient of the
    runner-up margin is exactly 2*(nearest centroid - runner-up centroid).
    The inverse RMS gradient is a LOCAL allocation rule, not a verified MIC
    coefficient equation. No scientific-event labels enter this model.
    """
    rows = frames(x, 8)
    ids = np.random.default_rng(22001).permutation(len(rows))[:4096]
    sample = rows[ids]
    centers, labels = kmeans2(sample, 4, iter=50, minit="++", seed=22002)
    distances = cdist(sample, centers, "sqeuclidean")
    nearest = np.argsort(distances, axis=1)[:, :2]
    margin = distances[np.arange(len(sample)), nearest[:, 1]] - distances[np.arange(len(sample)), nearest[:, 0]]
    gradient = 2 * (centers[nearest[:, 0]] - centers[nearest[:, 1]])
    sensitivity = np.sqrt(np.mean(gradient**2 / np.maximum(margin[:, None], .01), axis=0))
    weights = 1 / np.maximum(sensitivity, .01)
    weights /= np.sqrt(np.mean(weights**2))
    return dict(centers=centers, sensitivity=sensitivity, weights=weights,
                training_rows=len(sample), seed=22002)


def mic_weights(model, variant):
    if variant == "sensitive_control":
        weights = model["sensitivity"].copy()
    elif variant == "uniform_control":
        weights = np.ones(8)
    elif variant == "inverse_sensitivity":
        weights = model["weights"].copy()
    else:
        raise ValueError(variant)
    return weights / np.sqrt(np.mean(weights**2))


def mic_carrier(shape, key):
    return 2 * rng(key, "mic/carrier").integers(0, 2, shape, dtype=np.int8) - 1


def mic_embed(x, key, model, amplitude, variant="inverse_sensitivity"):
    records = frames(x, 8)
    carrier = mic_carrier(records.shape, key)
    delta = amplitude * carrier * mic_weights(model, variant)
    return put_frames(x, records + delta, 8), {}, dict(
        payload_bits=0, function="keyed presence", variant=variant,
        amplitude_C=amplitude, channel_weights=mic_weights(model, variant).tolist(),
    )


def mic_score(x, key):
    records = frames(x, 8)
    residual = records - records.mean(axis=0, keepdims=True)
    carrier = mic_carrier(records.shape, key)
    norm = np.linalg.norm(residual)
    return float(np.sum(residual * carrier) / norm) if norm > 0 else 0.


def mic_diagnostics(original, marked, model):
    before, after = frames(original, 8), frames(marked, 8)
    centers = model["centers"]
    distances = cdist(before, centers, "sqeuclidean")
    nearest = np.argsort(distances, axis=1)[:, :2]
    row = np.arange(len(before))
    margin = distances[row, nearest[:, 1]] - distances[row, nearest[:, 0]]
    delta = after - before
    predicted = margin + 2 * np.sum(delta * (centers[nearest[:, 0]] - centers[nearest[:, 1]]), axis=1)
    after_distances = cdist(after, centers, "sqeuclidean")
    actual_fixed_pair = after_distances[row, nearest[:, 1]] - after_distances[row, nearest[:, 0]]
    shifts = []
    for label in range(len(centers)):
        mask = nearest[:, 0] == label
        shifts.append(np.mean(delta[mask], axis=0).tolist() if mask.any() else None)
    return dict(
        classifier_changes=int(np.count_nonzero(after_distances.argmin(1) != nearest[:, 0])),
        classified_records=len(before),
        fixed_pair_margin_identity_max_error=float(np.max(abs(predicted - actual_fixed_pair))),
        fixed_assignment_cluster_displacements=shifts,
        interpretation="Frozen SST clusters; neither MHW classification nor original MIC clusters.",
    )
