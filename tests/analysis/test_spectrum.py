"""Contracts for preparing measured spectrum traces."""

import numpy as np
import pytest
from zcu_tools.analysis import spectrum


@pytest.mark.parametrize("shape", [(3, 5), (4, 4), (4, 5, 1), (20,)])
def test_drop_nan_traces_rejects_signal_shape_that_does_not_match_axes(shape):
    with pytest.raises(ValueError, match="signals shape"):
        spectrum.drop_nan_traces(
            np.arange(4.0), np.arange(5.0), np.ones(shape, dtype=np.complex128)
        )


def test_drop_nan_traces_keeps_complete_device_rows_in_order():
    dev_values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    freqs = np.array([4.0, 5.0, 6.0])
    signals = np.array(
        [
            [1j, 2j, 3j],
            [np.nan, np.nan, np.nan],
            [4j, 5j, 6j],
            [np.inf, 7j, complex(0, np.nan)],
            [np.nan, np.nan, np.nan],
        ]
    )

    kept_devices, kept_freqs, kept_signals = spectrum.drop_nan_traces(
        dev_values, freqs, signals
    )

    np.testing.assert_array_equal(kept_devices, [-2.0, 0.0])
    np.testing.assert_array_equal(kept_freqs, [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(kept_signals, [[1j, 2j, 3j], [4j, 5j, 6j]])


@pytest.mark.parametrize(
    ("dev_values", "freqs"),
    [([-np.inf, 0.0], [4.0, 5.0]), ([-1.0, 0.0], [4.0, np.inf])],
    ids=["device-axis", "frequency-axis"],
)
def test_drop_nan_traces_rejects_infinite_coordinates(dev_values, freqs):
    with pytest.raises(ValueError, match="infinite"):
        spectrum.drop_nan_traces(
            np.array(dev_values), np.array(freqs), np.full((2, 2), 1j)
        )
