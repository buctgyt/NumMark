"""Check a returned scaled dual against the immutable canonical matrices.

No solver is imported or run. For As=C A, bs=C b, the original dual is
y=C ys, and the original slack is C^-1 ss. A positive scalar per cone
preserves both the primal and dual Lorentz/nonnegative cones.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rp2_da.solve_scaled_equivalent_taskoff import (
    BASE, SOURCE, OUT, digest, read, write, require, cone_residual,
)


def main():
    import numpy as np
    from scipy import sparse

    report = read(OUT / 'solver_record.json')
    require(report['status'] in ('PrimalInfeasible', 'AlmostPrimalInfeasible'),
            'Only returned infeasibility rays can enter this certificate check')
    manifest = read(SOURCE / 'clarabel_problem_manifest.json')
    for name, expected in manifest['files_sha256'].items():
        require(digest(SOURCE / name) == expected, 'Canonical input changed: ' + name)
    original = sparse.load_npz(SOURCE / 'A.npz').tocsc()
    rhs = np.load(SOURCE / 'b.npy', allow_pickle=False)
    scaled = sparse.load_npz(OUT / 'A.npz').tocsc()
    scaled_rhs = np.load(OUT / 'b.npy', allow_pickle=False)
    cones = read(SOURCE / 'cone_list.json')['cones']
    scale_record = read(OUT / 'scaling_manifest.json')
    factors = ([item['scalar'] for item in scale_record['detection']] +
               [item['scalar'] for item in scale_record['floors']] +
               [item['scalar'] for item in scale_record['other_cones']])
    require(len(factors) == len(cones), 'Wrong number of whole-cone factors')
    row_scale = np.concatenate([np.full(cone['dimension'], c, dtype=np.float64)
                                for cone, c in zip(cones, factors)])
    require(np.all(row_scale > 0) and np.isfinite(row_scale).all(), 'Invalid row scaling')
    require(np.array_equal(original.indices, scaled.indices) and
            np.array_equal(original.indptr, scaled.indptr), 'Sparse layout changed')
    for col in range(original.shape[1]):
        lo, hi = original.indptr[col:col + 2]
        require(np.array_equal(scaled.data[lo:hi],
                               original.data[lo:hi] * row_scale[original.indices[lo:hi]]),
                'Matrix is not exactly the recorded positive whole-cone scaling')
    require(np.array_equal(scaled_rhs, rhs * row_scale), 'RHS scaling mismatch')
    with np.load(OUT / 'solver_returned_vectors.npz', allow_pickle=False) as vectors:
        ys = vectors['dual']
    require(ys.shape == rhs.shape and np.isfinite(ys).all(), 'Invalid returned ray')
    y = row_scale * ys
    np.save(OUT / 'dual_certificate_original_coordinates.npy', y, allow_pickle=False)
    entries = {}
    for label, a, b, dual in (('scaled', scaled, scaled_rhs, ys),
                              ('original_canonical', original, rhs, y)):
        bdot = float(b @ dual)
        aty = a.T @ dual
        residual = float(np.linalg.norm(aty)) / max(-bdot, np.finfo(float).tiny)
        cone = cone_residual(dual, cones)
        passed = bool(bdot < -1e-8 and residual <= 1e-8 and
                      cone['max_relative_violation'] <= 1e-8)
        entries[label] = dict(status='PASS' if passed else 'FAIL', b_dot_dual=bdot,
                             A_transpose_dual_norm=float(np.linalg.norm(aty)),
                             stationarity_over_negative_bdot=residual, dual_cone=cone)
    passed = all(entry['status'] == 'PASS' for entry in entries.values())
    cert = dict(status='PASS' if passed else 'FAIL', tolerance=1e-8,
                solver_status=report['status'], coordinates=entries,
                map='y_original = C y_scaled', whole_cone_scaling_verified=True,
                scope='compiled canonical fixed dictionary including its conservative dominant-order trust ball',
                limitation='does not prove infeasibility outside the fixed dictionary/trust ball',
                rounding='independent float64 certificate checks; not interval arithmetic')
    write('original_coordinates_certificate_validation.json', cert)
    record = read(OUT / 'feasibility_record.json')
    record['certificate_original_coordinates'] = cert
    record['final_feasibility_state'] = 'INFEASIBLE_CERTIFIED' if passed else 'SOLVER_NOT_CONVERGED'
    record['reason'] = ('Certificate passed in scaled and original canonical coordinates' if passed
                        else 'Independent original-coordinate certificate did not meet locked tolerance')
    write('feasibility_record.json', record)
    write('failure_record.json', record)
    print(json.dumps(cert, indent=2))


if __name__ == '__main__':
    os.umask(0o077)
    main()
