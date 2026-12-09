import numpy as np
import pytest

from src.watermark.rp2_da.detection_energy_bound import cone_distance, physical_rms_lower_bound


def test_inside_and_axis_distance():
    assert cone_distance(2.0, 2.0, 1, 0.5).inside
    d = cone_distance(1.0, 0.0, 1, 0.5)
    assert not d.inside and np.isclose(d.distance, 0.5)


def test_polar_distance():
    d = cone_distance(1.0, -2.0, 1, 0.5)
    assert d.polar and np.isclose(d.distance, 1.0)


def test_rms_conversion():
    assert np.isclose(physical_rms_lower_bound(np.array([3.0, 4.0]), 10, 2), np.sqrt(50 / 20))


def test_validation():
    with pytest.raises(ValueError):
        cone_distance(1.0, 0.0, 0, 0.5)
    with pytest.raises(ValueError):
        cone_distance(1.0, 0.0, 1, 1.0)

