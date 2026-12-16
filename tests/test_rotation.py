import numpy as np
import pytest

from bb_metrics.rotation import RotationConfig


@pytest.mark.parametrize("rotation", ["none", "cw90", "ccw90", "180"])
def test_orientation_matches_rotated_pixel_displacement(rotation):
    config = RotationConfig(rotation, original_width=100, original_height=80)
    x = np.array([10, 14, 11, 8, 10])
    y = np.array([10, 13, 17, 15, 10])
    angles = np.arctan2(np.diff(y), np.diff(x)) % (2 * np.pi)

    xr, yr = config.apply_rotation_pixels(x, y)
    expected = np.arctan2(np.diff(yr), np.diff(xr)) % (2 * np.pi)
    np.testing.assert_allclose(config.transform_orientation(angles), expected, atol=1e-12)
