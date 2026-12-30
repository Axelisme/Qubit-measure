"""
Unit tests for lib/zcu_tools/utils/process.py

All expected values are derived from the CURRENT implementation, pinning the
existing semantics as a regression anchor.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from numpy.testing import assert_allclose
from zcu_tools.utils.process import (
    SmoothingOptions,
    find_rotate_angle,
    minus_background,
    minus_mean,
    minus_median,
    rescale,
    rotate2real,
    smooth_signal1d,
    smooth_signal_nd,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)


def test_rescale_complex_warning_identifies_the_caller_and_preserves_data() -> None:
    signals = np.array([1.0 + 2.0j, 3.0 - 4.0j])
    original = signals.copy()
    with pytest.warns(
        UserWarning, match="^Rescale complex signals is not supported, do nothing$"
    ) as recorded:
        call_line = inspect.stack()[0].lineno + 1
        result = rescale(signals)
    assert len(recorded) == 1
    assert recorded[0].filename == __file__
    assert recorded[0].lineno == call_line
    assert result is not signals
    assert result.dtype == signals.dtype
    assert_allclose(result, original)
    assert_allclose(signals, original)


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_rescale_masked_axis_preserves_unselected_columns_and_input(
    axis: int, dtype: str
) -> None:
    signals = np.array(
        [[2.0, np.nan, 5.0], [6.0, np.nan, np.nan], [np.nan, np.nan, np.nan]],
        dtype=dtype,
    )
    expected = np.array(
        [[1.0, np.nan, 5.0], [3.0, np.nan, np.nan], [np.nan, np.nan, np.nan]],
        dtype=dtype,
    )
    if axis != 0:
        signals, expected = signals.T, expected.T
    original = signals.copy()

    result = rescale(signals, axis=axis)

    assert result is not signals
    assert not np.shares_memory(result, signals)
    assert result.dtype == signals.dtype
    assert_allclose(result, expected, equal_nan=True)
    np.testing.assert_array_equal(signals, original)


def _make_complex(rng: np.random.Generator, n: int = 50) -> np.ndarray:
    """Return a 1-D complex128 array with a known dominant direction."""
    angle = np.pi / 6  # 30 degrees
    spread = rng.standard_normal(n)
    noise = rng.standard_normal((n, 2)) * 0.05
    real = spread * np.cos(angle) + noise[:, 0]
    imag = spread * np.sin(angle) + noise[:, 1]
    return (real + 1j * imag).astype(np.complex128)


# ===========================================================================
# rotate2real
# ===========================================================================


class TestRotate2Real:
    def test_output_variance_on_real_axis(self) -> None:
        """After rotation the imaginary variance should be minimal."""
        signals = _make_complex(RNG)
        rotated = rotate2real(signals)
        assert rotated.dtype == np.complex128
        # real variance >> imag variance after rotation
        assert np.var(rotated.real) > 10 * np.var(rotated.imag)

    def test_amplitude_preserved(self) -> None:
        """rotate2real must not change signal amplitude."""
        signals = _make_complex(RNG)
        assert_allclose(np.abs(rotate2real(signals)), np.abs(signals), rtol=1e-12)

    def test_2d_input_accepted(self) -> None:
        """rotate2real should handle 2-D input (internally flattened)."""
        signals = _make_complex(RNG, 40).reshape(8, 5)
        out = rotate2real(signals)
        assert out.shape == signals.shape

    def test_too_few_valid_returns_input(self) -> None:
        """With fewer than 2 non-NaN values the original array is returned."""
        signals = np.array([1.0 + 1j, np.nan + 0j], dtype=np.complex128)
        out = rotate2real(signals)
        assert out is signals or np.array_equal(out, signals, equal_nan=True)

    def test_all_nan_returns_input(self) -> None:
        signals = np.array([np.nan + 0j, np.nan + 0j], dtype=np.complex128)
        out = rotate2real(signals)
        assert np.all(np.isnan(out))


# ===========================================================================
# minus_background / minus_median / minus_mean
# ===========================================================================


class TestMinusBackground:
    def test_dispatches_median(self) -> None:
        a = RNG.random((4, 4))
        assert_allclose(minus_background(a, method="median"), minus_median(a))

    def test_dispatches_mean(self) -> None:
        a = RNG.random((4, 4))
        assert_allclose(minus_background(a, method="mean"), minus_mean(a))

    def test_invalid_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid method"):
            minus_background(np.array([1.0, 2.0]), method="rms")


class TestMinusMedian:
    def test_1d_real_no_axis(self) -> None:
        a = np.array([1.0, 3.0, 5.0, 7.0])
        out = minus_median(a)
        assert_allclose(out, a - np.median(a))

    def test_does_not_modify_input(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        a_copy = a.copy()
        minus_median(a)
        np.testing.assert_array_equal(a, a_copy)

    def test_2d_axis0(self) -> None:
        a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        out = minus_median(a, axis=0)
        # axis=0: subtract per-column median
        col_med = np.median(a, axis=0)
        assert_allclose(out, a - col_med)

    def test_2d_axis1(self) -> None:
        a = np.array([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]])
        out = minus_median(a, axis=1)
        row_med = np.median(a, axis=1, keepdims=True)
        assert_allclose(out, a - row_med)

    def test_nan_ignored(self) -> None:
        a = np.array([1.0, np.nan, 3.0, 5.0])
        out = minus_median(a)
        expected = a - np.nanmedian(a)
        assert_allclose(out[~np.isnan(out)], expected[~np.isnan(expected)])

    def test_all_nan_returns_all_nan(self) -> None:
        a = np.array([np.nan, np.nan])
        out = minus_median(a)
        assert np.all(np.isnan(out))

    def test_complex_no_axis(self) -> None:
        a = np.array([1.0 + 2j, 3.0 + 4j, 5.0 + 6j], dtype=np.complex128)
        out = minus_median(a)
        assert_allclose(out.real, a.real - np.median(a.real))
        assert_allclose(out.imag, a.imag - np.median(a.imag))

    def test_invalid_axis_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid axis"):
            minus_median(np.array([[1.0, 2.0]]), axis=[0, 1])


class TestMinusMean:
    def test_1d_real_no_axis(self) -> None:
        a = np.array([1.0, 2.0, 3.0, 4.0])
        out = minus_mean(a)
        assert_allclose(out, a - np.mean(a))

    def test_does_not_modify_input(self) -> None:
        a = np.array([1.0, 2.0, 3.0])
        a_copy = a.copy()
        minus_mean(a)
        np.testing.assert_array_equal(a, a_copy)

    def test_2d_axis0(self) -> None:
        a = np.array([[1.0, 2.0], [3.0, 4.0]])
        out = minus_mean(a, axis=0)
        col_mean = np.mean(a, axis=0)
        assert_allclose(out, a - col_mean)

    def test_nan_ignored(self) -> None:
        a = np.array([1.0, np.nan, 3.0])
        out = minus_mean(a)
        expected = a - np.nanmean(a)
        mask = ~np.isnan(out)
        assert_allclose(out[mask], expected[mask])

    def test_all_nan_returns_all_nan(self) -> None:
        a = np.array([np.nan, np.nan])
        out = minus_mean(a)
        assert np.all(np.isnan(out))

    @pytest.mark.parametrize("axis", [0, 1, -1])
    @pytest.mark.parametrize("dtype", ["float32", "float64", "complex128"])
    def test_masked_axis_preserves_unselected_columns_and_input(
        self, axis: int, dtype: str
    ) -> None:
        signals = np.array(
            [[2.0, np.nan, 5.0], [6.0, np.nan, np.nan], [np.nan, np.nan, np.nan]],
            dtype=dtype,
        )
        expected = np.array(
            [[-2.0, np.nan, 0.0], [2.0, np.nan, np.nan], [np.nan, np.nan, np.nan]],
            dtype=dtype,
        )
        if axis != 0:
            signals, expected = signals.T, expected.T
        original = signals.copy()

        result = minus_mean(signals, axis=axis)

        assert result is not signals
        assert not np.shares_memory(result, signals)
        assert result.dtype == signals.dtype
        assert_allclose(result, expected, equal_nan=True)
        np.testing.assert_array_equal(signals, original)

    def test_invalid_axis_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid axis"):
            minus_mean(np.array([[1.0, 2.0]]), axis="bad")


# ===========================================================================
# find_rotate_angle
# ===========================================================================


class TestFindRotateAngle:
    def test_returns_float(self) -> None:
        signals = _make_complex(RNG)
        angle = find_rotate_angle(signals)
        assert isinstance(angle, float)

    def test_angle_in_range(self) -> None:
        """Returned angle must lie in (-pi/2, pi/2] — eigenvector convention."""
        for seed in range(5):
            rng2 = np.random.default_rng(seed)
            signals = _make_complex(rng2)
            angle = find_rotate_angle(signals)
            assert -np.pi / 2 <= angle <= np.pi / 2

    def test_wrong_dtype_raises(self) -> None:
        with pytest.raises(ValueError, match="complex"):
            find_rotate_angle(np.array([1.0, 2.0]))  # float64, not complex128

    def test_too_few_raises(self) -> None:
        with pytest.raises(ValueError, match="At least 2"):
            find_rotate_angle(np.array([1.0 + 1j], dtype=np.complex128))

    def test_2d_input_accepted(self) -> None:
        signals = _make_complex(RNG, 20).reshape(4, 5)
        angle = find_rotate_angle(signals)
        assert isinstance(angle, float)

    def test_known_angle(self) -> None:
        """Pure real signal -> dominant direction is 0 -> angle near 0."""
        rng2 = np.random.default_rng(7)
        x = rng2.standard_normal(200)
        signals = (x + 0j).astype(np.complex128)
        angle = find_rotate_angle(signals)
        assert abs(angle) < 0.1  # within ~6 degrees


class TestWaveletSmoothing:
    def test_wavelet_preserves_shape_and_nan_mask(self) -> None:
        x = np.linspace(0.0, 2.0 * np.pi, 64)
        data = np.vstack([np.sin(x), np.cos(x)]).astype(np.float64)
        data[1, 7] = np.nan

        out = smooth_signal1d(
            data, options=SmoothingOptions(method="wavelet", sigma=1.0), axis=1
        )

        assert out.shape == data.shape
        assert np.isnan(out[1, 7])
        assert np.all(np.isfinite(out[~np.isnan(data)]))

    def test_wavelet_handles_complex_nd_axis(self) -> None:
        x = np.linspace(0.0, 2.0 * np.pi, 32)
        real = np.vstack([np.sin(x), np.cos(x)])
        data = (real + 0.25j * real).astype(np.complex128)

        out = smooth_signal_nd(
            data, options=SmoothingOptions(method="wavelet", sigma=1.0), axes=(1,)
        )

        assert out.shape == data.shape
        assert np.iscomplexobj(out)
        assert np.all(np.isfinite(np.real(out)))
        assert np.all(np.isfinite(np.imag(out)))

    def test_gaussian_fallback_matches_scipy(self) -> None:
        from scipy.ndimage import gaussian_filter1d

        data = RNG.random((4, 20))
        out = smooth_signal1d(
            data, options=SmoothingOptions(method="gaussian", sigma=1.5), axis=1
        )
        expected = gaussian_filter1d(data, sigma=1.5, axis=1)

        assert_allclose(out, expected)

    def test_invalid_smooth_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid smoothing method"):
            smooth_signal1d(
                np.arange(8.0),
                # tolerated: Verify unsupported smoothing methods fail.
                options=SmoothingOptions(method="median"),  # pyright: ignore[reportArgumentType]
            )
