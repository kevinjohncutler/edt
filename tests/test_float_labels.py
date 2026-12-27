"""Float labels are compared by their bits, which must not change their meaning."""
import numpy as np
import pytest

import edt


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("order", ["C", "F"])
def test_negative_zero_is_background(dtype, order):
    rng = np.random.default_rng(0)
    ints = rng.integers(0, 3, size=(17, 23, 9)).astype(np.uint8)
    floats = np.array(ints, dtype=dtype, order=order)
    floats[(ints == 0) & (rng.random(ints.shape) < 0.5)] = -0.0
    before = floats.copy()

    np.testing.assert_array_equal(edt.edtsq(floats), edt.edtsq(ints))
    np.testing.assert_array_equal(edt.build_graph(floats), edt.build_graph(ints))
    np.testing.assert_array_equal(edt.sdf(floats), edt.sdf(ints))
    np.testing.assert_array_equal(np.signbit(floats), np.signbit(before))


def test_negative_labels_stay_distinct():
    labels = np.array([1.0, 1.0, -1.0, -1.0, -0.0, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(edt.edtsq(labels), [4, 1, 1, 1, 0, 1])


def test_unsupported_dtype_raises():
    with pytest.raises(TypeError):
        edt.edtsq(np.ones((4, 4), dtype=np.complex64))
