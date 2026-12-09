"""Fixed engineering GA operators where the cited papers do not specify them.

No restarts, convergence-driven retries, or test-data parameter selection.
"""
import numpy as np


def minimize(initial, objective, rng, generations, mutate, repair=lambda x: x):
    population = np.asarray(initial).copy()
    if len(population) < 2 or generations < 0:
        raise ValueError('GA requires at least two individuals and nonnegative generations')
    history = []
    cache = {}

    def score(row):
        token = row.tobytes()
        if token not in cache:
            value = float(objective(row))
            if not np.isfinite(value):
                raise ValueError('nonfinite GA fitness')
            cache[token] = value
        return cache[token]

    scores = np.array([score(p) for p in population])
    for generation in range(generations + 1):
        best = int(np.argmin(scores))
        history.append(float(scores[best]))
        if generation == generations:
            break
        offspring = [population[best].copy()]  # One elite, tournament of three.
        while len(offspring) < len(population):
            parents = []
            for _ in range(2):
                tournament = rng.integers(0, len(population), size=3)
                parents.append(population[tournament[np.argmin(scores[tournament])]])
            child = parents[0].copy()
            if len(child) > 1:
                cut = int(rng.integers(1, len(child)))
                child[cut:] = parents[1][cut:]
            child = repair(mutate(child))
            offspring.append(child)
        population = np.asarray(offspring)
        scores = np.array([score(p) for p in population])
    best = int(np.argmin(scores))
    return population[best].copy(), {'best_objective': float(scores[best]),
                                    'history': history, 'unique_evaluations': len(cache)}
