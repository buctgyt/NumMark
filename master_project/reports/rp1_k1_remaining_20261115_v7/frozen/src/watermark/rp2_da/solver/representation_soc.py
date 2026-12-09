"""Structural POD checks and two exact energy SOC components; no solver.

G below is the existing *physical* dictionary, Delta = G z.  A full-rank
Cholesky factor L of its complete Gram satisfies ||L z||_2 = ||G z||_F.
The RMS map is L/(sqrt(N*M)*rms_cap); the dominant-order map uses physical L.
No dictionary columns, eigenvalues or budgets are truncated or rescaled.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _array(value, shape, name):
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype("float64"):
        raise TypeError(f"{name} must be a float64 ndarray")
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return value


def energy_factor(gram, *, tolerance=1e-12):
    """Return full L with L.T@L=Gram, to float64 roundoff.

    Fail closed for a nonsymmetric or non-positive-definite input. There is
    deliberately no eigenvalue clipping, jitter, low-rank or fallback factor.
    """
    if not isinstance(gram, np.ndarray) or gram.ndim != 2:
        raise TypeError("Gram must be a square float64 ndarray")
    d = gram.shape[0]
    _array(gram, (d, d), "Gram")
    if d == 0 or not np.array_equal(gram, gram.T):
        raise ValueError("Gram must be nonempty and exactly symmetric")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Factorization tolerance must be positive")
    factor = np.linalg.cholesky(gram).T.copy()
    difference = factor.T @ factor - gram
    relative = float(np.linalg.norm(difference, "fro") / np.linalg.norm(gram, "fro"))
    if relative > tolerance:
        raise ValueError("Full Gram factorization residual exceeded tolerance")
    return factor, {
        "method": "full Cholesky; L = chol(Gram).T",
        "shape": [d, d], "dtype": "float64", "status": "PASS",
        "relative_frobenius_residual": relative,
        "max_absolute_residual": float(np.max(np.abs(difference))),
        "tolerance": tolerance, "exactness": "algebraically exact; checked in float64",
        "approximation": False, "eigenvalue_clipping": False,
        "jitter": False, "pruning": False, "fallback": False,
    }


def soc_component(factor, radius, reference=None):
    """Encode ||factor@(z-reference)|| <= radius as A z + s = b, s in SOC.

    A=[0; -factor], b=[radius; -factor@reference], hence
    s=b-Az=[radius; factor@(z-reference)]. No Clarabel import is needed.
    """
    if not isinstance(factor, np.ndarray) or factor.ndim != 2:
        raise TypeError("SOC factor must be a float64 matrix")
    rows, d = factor.shape
    _array(factor, (rows, d), "SOC factor")
    if rows == 0 or d == 0 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("SOC dimensions and radius must be positive")
    reference = np.zeros(d, dtype=np.float64) if reference is None else reference
    _array(reference, (d,), "SOC reference")
    a = sparse.vstack((sparse.csc_matrix((1, d), dtype=np.float64),
                       sparse.csc_matrix(-factor)), format="csc")
    a.sort_indices()
    b = np.concatenate((np.array([radius], dtype=np.float64), -factor @ reference))
    return a, b, {"type": "SecondOrderConeT", "dimension": rows + 1,
                  "variable_dimension": d, "A_shape": list(a.shape), "A_nnz": a.nnz,
                  "b_shape": list(b.shape), "dtype": "float64", "format": "csc",
                  "standard_form": "A z + s = b; s in SOC",
                  "slack": "[radius; factor @ (z-reference)]", "equality_rows": 0}


def structural_factors(operator, u, v, *, tolerance=1e-10):
    """Check the identities that protect every column of the dictionary.

    Never form Pi_s (N by N), the full field dictionary or equality rows.
    Checking Pi_s U=0 and Pi_tau J.T V=0 establishes the parameterization
    identity for arbitrary H(z), beyond the later operator probes. Residuals
    are floating-point diagnostics, not outward-rounded certificates.
    """
    qs, qt, j = operator.Q_s, operator.Q_tau, operator.J
    n, m, p = qs.shape[0], j.shape[0], qt.shape[0]
    k = u.shape[1]
    for name, value, shape in (("U", u, (n, k)), ("V", v, (m, k)),
                               ("Q_s", qs, qs.shape), ("Q_tau", qt, qt.shape),
                               ("J", j, (m, p))):
        _array(value, shape, name)
    spatial = u - qs @ (qs.T @ u)
    jtv = j.T @ v
    temporal = jtv - qt @ (qt.T @ jtv)
    defects = {
        "Pi_s_U_relative_frobenius": float(np.linalg.norm(spatial) / np.linalg.norm(u)),
        "Pi_tau_JtV_relative_frobenius": float(np.linalg.norm(temporal) / max(np.linalg.norm(jtv), np.finfo(float).tiny)),
        "Qs_orthogonality_frobenius": float(np.linalg.norm(qs.T @ qs - np.eye(qs.shape[1]))),
        "Qtau_orthogonality_frobenius": float(np.linalg.norm(qt.T @ qt - np.eye(qt.shape[1]))),
        "J_isometry_frobenius": float(np.linalg.norm(j.T @ j - np.eye(p))),
        "U_orthogonality_frobenius": float(np.linalg.norm(u.T @ u - np.eye(k))),
        "V_orthogonality_frobenius": float(np.linalg.norm(v.T @ v - np.eye(k))),
    }
    if not all(np.isfinite(value) and value <= tolerance for value in defects.values()):
        raise ValueError("Protected subspace factor identities failed")
    return {
        "status": "PASS", "tolerance": tolerance, "diagnostics": defects,
        "spatial_defect_frobenius": float(np.linalg.norm(spatial)),
        "temporal_defect_frobenius": float(np.linalg.norm(temporal)),
        "identities": ["U.T Delta=(Pi_s U).T H(z) Pi_tau J.T",
                       "Delta V=Pi_s H(z) (Pi_tau J.T V)"],
        "scope": "all logical directions via factor identities, checked to float64 tolerance",
        "large_projector_materialized": False, "solver_equality_rows": 0,
        "outward_rounded_certificate": False,
    }


def validate_operator_range(operator, u, v, factor, *, tolerance=1e-10, progress=None):
    """Check actual apply output, subspace residuals and energy factor parity.

    Tests four ordering-boundary columns and four dense deterministic probes.
    These are ephemeral directions, never added to T or saved as candidates.
    The factor identities separately cover the entire parameterized range.
    """
    d = factor.shape[1]
    n, m = u.shape[0], v.shape[0]
    report = structural_factors(operator, u, v, tolerance=tolerance)
    probes = []
    for index in sorted({0, d // 2 - 1, d // 2, d - 1}):
        z = np.zeros(d, dtype=np.float64)
        z[index] = 1.0
        probes.append((f"unit_{index}", z))
    rng = np.random.Generator(np.random.PCG64(70))
    probes += [("dense_ones", np.ones(d, dtype=np.float64)),
               ("dense_alternating", np.where(np.arange(d) % 2 == 0, 1.0, -1.0)),
               ("dense_seed70_0", rng.standard_normal(d)),
               ("dense_seed70_1", rng.standard_normal(d))]
    entries = []
    for label, z in probes:
        z /= np.linalg.norm(z)
        field = _array(operator.apply(z), (n, m), "apply output")
        norm = float(np.sqrt(np.einsum("ij,ij->", field, field)))
        if norm == 0:
            raise ValueError("Unexpected zero probe with positive-definite energy factor")
        left = u.T @ field
        right = field @ v
        factored_norm = float(np.linalg.norm(factor @ z))
        entry = {
            "probe": label, "field_frobenius": norm,
            "Ut_Delta_frobenius": float(np.linalg.norm(left)),
            "Ut_Delta_max_absolute": float(np.max(np.abs(left))),
            "Delta_V_frobenius": float(np.linalg.norm(right)),
            "Delta_V_max_absolute": float(np.max(np.abs(right))),
            "Ut_Delta_relative_frobenius": float(np.linalg.norm(left) / norm),
            "Delta_V_relative_frobenius": float(np.linalg.norm(right) / norm),
            "energy_factor_relative_error": abs(factored_norm - norm) / norm,
        }
        del field, left, right
        if any(entry[name] > tolerance for name in (
            "Ut_Delta_relative_frobenius", "Delta_V_relative_frobenius",
            "energy_factor_relative_error",
        )):
            raise ValueError(f"Operator residual/factor parity failed: {label}")
        entries.append(entry)
        if progress:
            progress(label, entry)
    return {
        "status": "PASS", "validation_method": "projection factor identities + direct operator.apply residuals",
        "structural_factors": report, "probes": entries, "probe_count": len(entries),
        "tolerance": tolerance,
        "residual_normalization": "Frobenius residual divided by ||Delta||_F for each nonzero probe",
        "max_residual": max(max(e["Ut_Delta_relative_frobenius"], e["Delta_V_relative_frobenius"]) for e in entries),
        "max_absolute_entry_residual": max(max(e["Ut_Delta_max_absolute"], e["Delta_V_max_absolute"]) for e in entries),
        "Dproj_residual_diagnostics": {
            "quantity": "||U300.T Delta||_F / ||Delta||_F",
            "maximum": max(e["Ut_Delta_relative_frobenius"] for e in entries),
            "readback_metric_value": None, "readback_gate_executed": False,
            "readback_threshold": 1e-10,
        },
        "Dsv_residual_diagnostics": {
            "quantity": "||Delta V300||_F / ||Delta||_F (together with U300.T Delta=0)",
            "maximum": max(e["Delta_V_relative_frobenius"] for e in entries),
            "readback_metric_value": None, "readback_gate_executed": False,
            "readback_threshold": 1e-8,
        },
        "limitations": [
            "Structural residuals are not the Dproj/Dsv read-back metrics.",
            "Preserving the leading triplet also requires the dominant-order condition.",
            "Float64 diagnostics do not certify exact zero for every floating-point execution.",
            "Candidate read-back Dproj, Dsv, Dspec and original dominant-order gates remain mandatory.",
        ],
        "full_field_outputs_retained_at_once": 1, "full_dictionary_materialized": False,
        "solver_equality_rows": 0, "candidate_generated": False,
    }
