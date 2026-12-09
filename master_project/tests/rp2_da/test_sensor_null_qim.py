import numpy as np

from scripts.rp2_da.prepare_task_qim_sensor_null_v1 import (
    project_qs_complement_to_sensor_null,
    sensor_null_adjoint_from_parts,
    sensor_null_gram,
)


def test_sensor_null_joint_projection_matches_direct_dictionary_and_adjoint():
    rng = np.random.default_rng(240)
    n, m, d, protected = 17, 8, 4, 3
    q, _ = np.linalg.qr(rng.normal(size=(n, protected)))
    sensors = np.array([1, 7, 13], dtype=np.int64)
    raw = rng.normal(size=(n, m, d))
    dictionary = raw - np.einsum("nk,kl->nl", q, q.T @ raw.reshape(n, -1)).reshape(raw.shape)
    h = dictionary[sensors]
    k_inv = np.linalg.inv(np.eye(sensors.size) - q[sensors] @ q[sensors].T)
    original_gram = dictionary.reshape(n * m, d).T @ dictionary.reshape(n * m, d)
    actual = np.stack([project_qs_complement_to_sensor_null(dictionary[:, :, j], q, sensors, k_inv)
                       for j in range(d)], axis=2)
    q_aug, _ = np.linalg.qr(np.column_stack((q, np.eye(n)[:, sensors])))
    expected = (np.eye(n) - q_aug @ q_aug.T) @ dictionary.reshape(n, -1)
    assert np.allclose(actual.reshape(n, -1), expected, atol=2e-14)
    assert np.max(np.abs(actual[sensors])) < 2e-14
    assert np.linalg.norm(q.T @ actual.reshape(n, -1)) < 2e-14
    calculated_gram = sensor_null_gram(original_gram, h, k_inv, week_chunk=3)
    direct_gram = actual.reshape(n * m, d).T @ actual.reshape(n * m, d)
    assert np.allclose(calculated_gram, direct_gram, atol=4e-13)
    x = rng.normal(size=(n, m))
    raw_adjoint = np.einsum("nmd,nm->d", dictionary, x)
    calculated_adjoint = sensor_null_adjoint_from_parts(raw_adjoint, x, q, sensors, h, k_inv)
    direct_adjoint = np.einsum("nmd,nm->d", actual, x)
    assert np.allclose(calculated_adjoint, direct_adjoint, atol=4e-14)
