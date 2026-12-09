"""TASK_OFF energy Gram accumulation, without a solver or constraint builder.

Imports remain inert. Numerical calls use the physical dictionary G exactly as
provided: Delta = G z. The requested Hessian is 2*lambda_E*(G.T G). To use this
physical Hessian for v1.81 L_E, the consumer must additionally divide by
N*M*rms_cap**2; this module never silently normalizes dictionary columns.
"""

from __future__ import annotations

import hashlib

from ..contracts import SolverProblemSpec

def _checked(value, shape, name):
    import numpy as np

    if not isinstance(value, np.ndarray) or value.dtype != np.dtype("float64"):
        raise TypeError(f"{name} must be a float64 ndarray; no implicit cast")
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return value


_GRAM_OPERATOR = None


def _gram_worker(index):
    """Compute one complete column in a forked worker.

    The parent consumes columns in logical order. A worker never returns a
    field, only the 480-vector produced by the registered adjoint.
    """
    import numpy as np

    if _GRAM_OPERATOR is None:
        raise RuntimeError("Gram worker was not initialized with an operator")
    operator, dimension, field_shape = _GRAM_OPERATOR
    unit = np.zeros(dimension, dtype=np.float64)
    unit[index] = 1.0
    field = _checked(operator.apply(unit), field_shape, "apply output")
    energy = float(np.einsum("ij,ij->", field, field))
    column = _checked(operator.adjoint(field), (dimension,), "adjoint output")
    del field
    return index, column, energy


def _init_gram_workers(operator, dimension, field_shape):
    global _GRAM_OPERATOR
    _GRAM_OPERATOR = (operator, dimension, field_shape)


def accumulate_exact_gram(operator, *, dimension=480, field_shape=(44219, 1670),
                          progress=None, tolerance=1e-10, workers=1):
    """Compute every column K[:,j] = G.adjoint(G.apply(e_j)), in index order.

    Only one full operator output is alive at a time. There is no sampling,
    direction pruning, diagonal approximation or field dictionary on disk.
    'Exact' means complete operator accumulation in float64, not exact-real
    arithmetic. Small asymmetry is measured before symmetric averaging; no
    eigenvalue clipping or diagonal jitter is used.
    """
    import numpy as np

    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be positive and finite")
    gram = np.empty((dimension, dimension), dtype=np.float64)
    diagonal_energies = np.empty(dimension, dtype=np.float64)
    if workers == 1:
        for index in range(dimension):
            # Keep the serial path explicit; this avoids a global worker state
            # and is also useful for a deterministic one-field audit.
            unit = np.zeros(dimension, dtype=np.float64)
            unit[index] = 1.0
            field = _checked(operator.apply(unit), field_shape, "apply output")
            diagonal_energies[index] = np.einsum("ij,ij->", field, field)
            column = _checked(operator.adjoint(field), (dimension,), "adjoint output")
            gram[:, index] = column
            del field, column, unit
            if progress is not None:
                progress(index + 1, dimension)
    else:
        # Linux/fork inherits the read-only operator arrays without pickling
        # them for every task. Columns remain ordered at the parent boundary;
        # each worker owns at most one temporary full field.
        import multiprocessing as mp

        global _GRAM_OPERATOR
        _GRAM_OPERATOR = (operator, dimension, field_shape)
        context = mp.get_context("fork")
        with context.Pool(processes=workers) as pool:
            for completed, (index, column, energy) in enumerate(
                pool.imap(_gram_worker, range(dimension), chunksize=1), start=1
            ):
                if index != completed - 1:
                    raise RuntimeError("Worker column order is not canonical")
                gram[:, index] = _checked(column, (dimension,), "adjoint output")
                diagonal_energies[index] = float(energy)
                if progress is not None:
                    progress(completed, dimension)

    raw_digest = hashlib.sha256(gram.astype("<f8", copy=False).tobytes()).hexdigest()
    asymmetry = gram - gram.T
    raw_norm = float(np.linalg.norm(gram, "fro"))
    asymmetry_absolute = float(np.linalg.norm(asymmetry, "fro"))
    asymmetry_relative = asymmetry_absolute / max(raw_norm, np.finfo(float).tiny)
    diagonal_relative = float(np.max(
        np.abs(np.diag(gram) - diagonal_energies) / np.maximum(1.0, diagonal_energies)
    ))
    if asymmetry_relative > tolerance or diagonal_relative > tolerance:
        raise ValueError("Gram symmetry or direct-energy/adjoint diagnostic failed")
    # Both triangular parts were actually accumulated, not inferred.
    gram = 0.5 * (gram + gram.T)
    eigenvalues = np.linalg.eigvalsh(gram)
    spectral_scale = max(float(np.max(np.abs(eigenvalues))), 1.0)
    psd_tolerance = dimension * np.finfo(np.float64).eps * spectral_scale
    minimum = float(eigenvalues[0])
    if minimum < -psd_tolerance:
        raise ValueError("Gram has a negative eigenvalue beyond roundoff tolerance")
    report = {
        "status": "PASS", "dimension": dimension, "dtype": str(gram.dtype),
        "recipe": "K[:,j] = adjoint(apply(e_j)); j=0..d-1; float64",
        "raw_accumulation_sha256_le_float64_C": raw_digest,
        "raw_symmetry_absolute_frobenius": asymmetry_absolute,
        "raw_symmetry_relative_frobenius": asymmetry_relative,
        "raw_symmetry_max_absolute": float(np.max(np.abs(asymmetry))),
        "saved_symmetry_absolute_frobenius": float(np.linalg.norm(gram-gram.T, "fro")),
        "symmetrization": "(K + K.T)/2 after verifying both accumulated triangles",
        "direct_energy_diagonal_max_scaled_error": diagonal_relative,
        "diagnostic_relative_tolerance": tolerance,
        "psd": {"minimum_eigenvalue": minimum, "maximum_eigenvalue": float(eigenvalues[-1]),
                "negative_eigenvalue_count": int(np.count_nonzero(eigenvalues < 0)),
                "roundoff_tolerance": psd_tolerance, "accepted": True,
                "eigenvalue_clipping": False, "diagonal_jitter": False,
                "scope": "float64 diagnostic; not an exact rank/PSD certificate"},
        "operator_apply_calls": dimension, "operator_adjoint_calls": dimension,
        "full_field_outputs_retained_at_once": workers,
        "worker_count": workers,
        "full_dictionary_materialized": False,
        "random_approximation": False, "sampling_approximation": False,
        "diagonal_approximation": False, "pruning": False,
    }
    return gram, report


def validate_gram_operator(operator, gram, *, field_shape=(44219, 1670), tolerance=1e-10):
    """Check dense deterministic probes and independent Frobenius duality.

    These finite probes validate the fully accumulated Gram; they are not a
    sampling algorithm for constructing it, and they never add a field to T.
    """
    import numpy as np

    d = gram.shape[0]
    _checked(gram, (d, d), "Gram")
    indices = np.arange(d, dtype=np.float64)
    probes = (np.ones(d), np.where(indices % 2 == 0, 1.0, -1.0),
              ((indices % 17) - 8.0) / 8.0)
    reports = []
    for label, probe in zip(("ones", "alternating", "periodic_17"), probes):
        probe /= np.linalg.norm(probe)
        field = _checked(operator.apply(probe), field_shape, "probe field")
        direct = _checked(operator.adjoint(field), (d,), "probe adjoint")
        norm_squared = float(np.einsum("ij,ij->", field, field))
        del field
        mapped = gram @ probe
        residual = float(np.linalg.norm(mapped-direct)/max(np.linalg.norm(direct), 1.0))
        energy_residual = abs(float(probe @ mapped)-norm_squared)/max(norm_squared, 1.0)
        if max(residual, energy_residual) > tolerance:
            raise ValueError("Gram failed independent dense-probe consistency")
        reports.append({"probe": label, "gram_vs_adjoint_relative_error": residual,
                        "quadratic_vs_frobenius_scaled_error": energy_residual})

    # Test adjoint on a full-support deterministic rank-one field unrelated to
    # G's range, without keeping it alive alongside an apply output.
    spatial = (np.arange(field_shape[0], dtype=np.float64) % 19) - 9.0
    temporal = (np.arange(field_shape[1], dtype=np.float64) % 23) - 11.0
    spatial /= max(np.linalg.norm(spatial), 1.0)
    temporal /= max(np.linalg.norm(temporal), 1.0)
    dual = np.multiply.outer(spatial, temporal)
    dual_coeffs = _checked(operator.adjoint(dual), (d,), "independent dual adjoint")
    del dual
    probe = probes[-1]
    field = _checked(operator.apply(probe), field_shape, "duality apply")
    lhs = float(spatial @ (field @ temporal))
    field_norm = float(np.sqrt(np.einsum("ij,ij->", field, field)))
    del field
    rhs = float(probe @ dual_coeffs)
    error = abs(lhs-rhs)/max(abs(lhs), abs(rhs), np.finfo(float).eps * field_norm, 1e-30)
    if error > tolerance:
        raise ValueError("Independent Frobenius adjoint check failed")
    return {"status": "PASS", "probes": reports,
            "independent_duality": {"lhs": lhs, "rhs": rhs, "relative_error": error},
            "tolerance": tolerance, "scope": "operator algebra only; no candidate/detection"}


def energy_objective_matrix(gram, *, lambda_E=1e-2):
    """Return the physical-energy Hessian P=2*lambda_E*K, with no normalization."""
    import numpy as np

    if not isinstance(gram, np.ndarray) or gram.ndim != 2 or gram.shape[0] != gram.shape[1]:
        raise ValueError("Gram must be a square matrix")
    _checked(gram, gram.shape, "Gram")
    if not np.isfinite(lambda_E) or lambda_E <= 0:
        raise ValueError("lambda_E must be positive and finite")
    if not np.array_equal(gram, gram.T):
        raise ValueError("Expected the verified symmetric Gram")
    return _checked((2.0 * lambda_E) * gram, gram.shape, "objective")


__all__ = ["SolverProblemSpec", "accumulate_exact_gram", "validate_gram_operator",
           "energy_objective_matrix"]
