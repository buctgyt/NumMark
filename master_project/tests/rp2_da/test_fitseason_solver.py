from __future__ import annotations

import numpy as np
import pytest

from src.watermark.rp2_da.fitseason_solver import (
    DetectionConstraint,
    LinearConstraint,
    solve_fitseason_problem,
)


def _base(**extra):
    d = 2
    args = dict(
        energy_gram=np.eye(d),
        task_y_gram=np.zeros((d, d)),
        task_q_gram=np.zeros((d, d)),
        teacher_grams=[np.diag([100.0, 1.0])] + [np.eye(d)] * 4,
        mode="FULL_RP2_A",
        energy_weight=1e-2,
        linear_constraints=[LinearConstraint(np.ones(d), 1.0, "eq", "sum")],
    )
    args.update(extra)
    return args


def test_teacher_worst_case_differs_from_average_teacher_objective():
    worst = solve_fitseason_problem(**_base())
    assert worst.accepted and worst.z is not None and worst.t is not None
    grams = _base()["teacher_grams"]
    values = np.array([worst.z @ g @ worst.z for g in grams])
    # The conic epigraph uses max(values), whereas a mean-teacher objective
    # would use values.mean().  The deliberately asymmetric fixture proves
    # that these are different criteria at the returned point.
    assert abs(worst.t - values.max()) <= 2e-6
    assert values.max() - values.mean() > 1e-3
    assert max(worst.violations[k] for k in worst.violations if k.startswith("teacher_")) <= 2e-6


def test_detection_is_a_hard_normalized_soc_gate():
    detection = DetectionConstraint(
        norm_matrix=np.array([[1.0, 0.0]]), norm_offset=np.zeros(1),
        score=np.zeros(2), score_offset=1.0, alpha=1.0, floor=0.5,
        name="bit0",
    )
    result = solve_fitseason_problem(**_base(detection=[detection]))
    assert result.accepted
    assert result.violations["bit0:soc"] <= 2e-6
    assert result.violations["bit0:floor"] <= 2e-6


def test_indefinite_gram_rejected_before_solver():
    with pytest.raises(ValueError, match="indefinite"):
        solve_fitseason_problem(**_base(energy_gram=np.diag([1.0, -1.0])))


def test_infeasible_hard_equality_is_reported():
    result = solve_fitseason_problem(
        **_base(linear_constraints=[
            LinearConstraint(np.array([1.0, 0.0]), 0.0, "eq", "zero"),
            LinearConstraint(np.array([1.0, 0.0]), 1.0, "eq", "one"),
        ])
    )
    assert result.accepted is False
    assert result.status in {"PrimalInfeasible", "AlmostPrimalInfeasible"}
    assert result.clarabel_status in {"PrimalInfeasible", "AlmostPrimalInfeasible"}


def test_task_off_rejects_teacher_inputs_and_does_not_use_them():
    with pytest.raises(ValueError, match="cannot receive"):
        solve_fitseason_problem(
            energy_gram=np.eye(2), task_y_gram=np.eye(2), task_q_gram=np.eye(2),
            teacher_grams=[np.eye(2)] * 5, mode="TASK_OFF_A",
            task_weights=(0.0, 0.0, 0.0),
        )


def test_energy_cap_is_a_hard_soc_constraint():
    result = solve_fitseason_problem(
        energy_gram=np.eye(2), mode="TASK_OFF_A", energy_cap=0.25,
        linear_constraints=[LinearConstraint(np.array([1.0, 0.0]), 1.0, "eq", "z1")],
    )
    assert result.accepted is False
    assert result.clarabel_status in {"PrimalInfeasible", "AlmostPrimalInfeasible"}
