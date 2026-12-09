from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from watermark.rp2_da import fitseason_task as ft


def _tiny_source(path):
    value = np.zeros((2, 2), dtype=np.float64)
    np.save(path, value)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def test_fit_only_validation_rejects_wrong_scope_before_training(tmp_path):
    basis = tmp_path / "basis"
    basis.mkdir()
    source = tmp_path / "train_anomalies.npy"
    digest = _tiny_source(source)
    (basis / "fit_only_basis_manifest.json").write_text(json.dumps({
        "status": "FIT_ONLY_BASIS_READY", "test_access": False,
        "fit_indices": [0, 1253],
        "source_files": {"train_anomalies.npy": {"sha256": digest}},
    }))
    with pytest.raises(ValueError, match="Original train_anomalies must have shape"):
        ft.validate_fit_only_basis(basis, source, expected_source_sha256=digest)


def test_teacher_seeds_are_closed_and_cpu_fallback_is_forbidden():
    assert ft.TEACHER_SEEDS == (90, 91, 92, 93, 94)
    fake = object.__new__(ft.FitOnlyInputs)
    with pytest.raises(ValueError, match="unregistered teacher seed"):
        ft.train_teacher(fake, 0, "/tmp/unused", device="cuda:0")
    with pytest.raises(RuntimeError, match="no CPU production fallback"):
        ft.train_teacher(fake, 90, "/tmp/unused", device="cpu")


def test_teacher_manifest_declares_fit_scope():
    source = open("scripts/rp2_da/prepare_fitseason_teachers_v1.py", encoding="utf-8").read()
    assert "fit_indices\": [0, 1253]" in source
    assert "eval_source_opened" in source
    assert "cpu_fallback" in source
