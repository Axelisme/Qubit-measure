"""FAST-DRAG public numerical contracts on synthetic pulses."""

from dataclasses import replace

import numpy as np
import pytest
from matplotlib.figure import Figure
from scipy import optimize
from zcu_tools.analysis.failure import AnalysisFailed
from zcu_tools.analysis.fast_drag import (
    AvoidLine,
    DesignRequest,
    FastDragShape,
    design,
    evaluate,
    render,
    sample_waveform,
    spectrum,
)


def test_samples_use_continuous_peak_and_derivative_quadrature() -> None:
    shape = FastDragShape((0.0, 1.0), beta_ns=80.0)
    samples = sample_waveform(80.0, shape, [0.0, 10.0, 20.0, 80.0])

    # For pure n=2 and beta/T=1, |E|²=5-2x-3x² with x=cos(4πt/T).
    # Its maximum is 16/3 at x=-1/3, which this grid does not sample.
    peak = 4 / np.sqrt(3)
    assert samples.i == pytest.approx(np.array([0, 1, 2, 0]) / peak)
    assert samples.q == pytest.approx(np.array([0, 2, 0, 0]) / peak)
    assert samples.magnitude == pytest.approx(np.array([0, np.sqrt(5), 2, 0]) / peak)


def test_spectra_scale_rf_by_photon_order_and_reference_their_own_carrier() -> None:
    request = DesignRequest(80.0, 1000.0, 1, ())
    shape = FastDragShape((1.0,), beta_ns=20.0)

    # At the first Fourier harmonics, E has coefficients -5/8 and -3/8.
    # E² has coefficients -5/4 and -3/4 relative to its DC term 47/32.
    rf = np.array([987.5, 1000.0, 1012.5])
    assert spectrum(request, shape, rf, photons=1) == pytest.approx(
        20 * np.log10([5 / 8, 1, 3 / 8])
    )
    rf = np.array([993.75, 1000.0, 1006.25])
    assert spectrum(request, shape, rf, photons=2) == pytest.approx(
        20 * np.log10([40 / 47, 1, 24 / 47])
    )


def test_window_evaluation_averages_power_and_scores_at_equal_i_area() -> None:
    request = DesignRequest(
        80.0,
        1000.0,
        1,
        (AvoidLine(1006.25, 0.0, 1.0, 2), AvoidLine(1012.5, 2.0, 3.0, 1)),
    )
    scored = evaluate(request, FastDragShape((2.0,), beta_ns=20.0))

    # Direct quadrature of E(t) exp(-i2πΔt) over t, then of its squared
    # magnitude over [+10.5, +14.5] MHz, gives this band mean at unit I area.
    one_photon_power = 0.14606760651947262
    assert scored.window_dbc == pytest.approx(
        (20 * np.log10(24 / 47), 10 * np.log10(one_photon_power))
    )
    # Cosine E² has DC term 3/2. The point has |S₂|=3/4 at equal I area.
    assert scored.score == pytest.approx(0.25 + 3 * one_photon_power)


@pytest.mark.parametrize(
    "i_weights, window_amplitude", [((1.0, -1.0), 0.5), ((-1.0, 0.0), 2 / 3)]
)
def test_nonpositive_area_only_disables_score(
    i_weights: tuple[float, ...], window_amplitude: float
) -> None:
    line = AvoidLine(6.25, 0.0, 1.0, 2)
    request = DesignRequest(80.0, 0.0, 2, (line,))
    shape = FastDragShape(i_weights, beta_ns=0.0)

    assert sample_waveform(80.0, shape, [40.0]).magnitude == pytest.approx([1.0])
    assert spectrum(request, shape, [0.0], photons=2) == pytest.approx([0.0])
    scored = evaluate(request, shape)
    assert scored.score is None
    assert scored.window_dbc == pytest.approx((20 * np.log10(window_amplitude),))


def test_exact_zero_area_stays_undefined_when_weights_need_rescaling() -> None:
    request = DesignRequest(80.0, 0.0, 3, (AvoidLine(6.25, 0.0, 1.0, 2),))
    shape = FastDragShape((3.0, -2.0, -1.0), beta_ns=0.0)

    scored = evaluate(request, shape)

    assert scored.score is None
    # E² has DC term 7 and Fourier coefficient -2 at +1.
    assert scored.window_dbc == pytest.approx((20 * np.log10(2 / 7),))


@pytest.mark.parametrize("beta_ns", [float("nan"), float("inf"), float("-inf")])
def test_request_rejects_nonfinite_beta(beta_ns: float) -> None:
    with pytest.raises(ValueError, match="beta_ns"):
        DesignRequest(80.0, 0.0, 1, (), beta_ns=beta_ns)


def test_one_harmonic_keeps_cosine_i_and_default_beta() -> None:
    request = DesignRequest(80.0, 0.0, 1, (AvoidLine(-6.25, 0.0, 1.0, 2),))
    result = design(request)

    assert result.shape.i_weights == pytest.approx((1.0,))
    assert result.shape.beta_ns == 0.0
    assert result.score == pytest.approx(4 / 9)
    samples = sample_waveform(80.0, result.shape, [0.0, 20.0, 40.0, 60.0, 80.0])
    assert samples.i == pytest.approx([0, 0.5, 1, 0.5, 0])


def test_one_harmonic_uses_input_beta_for_score_and_waveform() -> None:
    line = AvoidLine(-6.25, 0.0, 1.0, 2)
    request = DesignRequest(80.0, 0.0, 1, (line,), beta_ns=-120.0)

    result = design(request)

    assert result.shape.i_weights == (1.0,)
    assert result.shape.beta_ns == -120.0
    # At beta/T=-1.5, E² has amplitude 0.5 in mode -1; cosine's DC is 1.5.
    assert result.score == pytest.approx(1 / 9)
    samples = sample_waveform(80.0, result.shape, [20.0, 40.0, 60.0])
    assert samples.q[0] < 0 < samples.q[2]
    assert samples.i[1] == pytest.approx(2 * samples.i[0])


def test_one_harmonic_cannot_fix_a_violated_constraint() -> None:
    line = AvoidLine(12.5, 0.0, 1.0, 1)
    request = DesignRequest(80.0, 0.0, 1, (line,))

    with pytest.raises(AnalysisFailed, match="Design did not complete.*one-photon"):
        design(request)


@pytest.mark.parametrize(("freq_mhz", "beta_ns"), [(25.0, 0.0), (12.5, 20.0)])
def test_one_harmonic_accepts_a_feasible_constraint(
    freq_mhz: float, beta_ns: float
) -> None:
    # At +25 MHz cosine has a null; at +12.5 MHz beta=20 ns reduces power.
    request = DesignRequest(
        80.0, 0.0, 1, (AvoidLine(freq_mhz, 0.0, 1.0, 1),), beta_ns=beta_ns
    )

    assert design(request).shape == FastDragShape((1.0,), beta_ns)


def test_design_optimizes_weights_for_input_beta() -> None:
    line = AvoidLine(12.5, 0.0, 1.0, 2)
    request = DesignRequest(80.0, 0.0, 2, (line,), beta_ns=120.0)

    result = design(request)

    assert result.shape.beta_ns == 120.0
    # For beta/T=1.5 the E² mode +2 amplitude is 2*c2 + c1²/16.
    # Its zero needs a negative c2. A zero-beta solve instead takes c2 > 0.
    assert result.shape.i_weights[1] < 0.0
    assert result.score == pytest.approx(0.0, abs=1e-10)
    assert evaluate(request, result.shape).score == pytest.approx(result.score)


def test_one_photon_window_is_constrained_even_at_zero_weight() -> None:
    one_photon = AvoidLine(12.5, 0.0, 0.0, 1)
    two_photon = AvoidLine(18.75, 0.0, 1.0, 2)
    request = DesignRequest(80.0, 0.0, 2, (one_photon, two_photon))

    baseline = evaluate(request, FastDragShape((1.0, 0.0), 0.0)).window_dbc[0]
    designed = evaluate(request, design(request).shape).window_dbc[0]

    # Both envelopes have the same one-photon carrier power (unit I area).
    assert designed - baseline <= -0.2 + 1e-6


def test_common_weight_scaling_does_not_change_shape() -> None:
    avoid = (AvoidLine(6.25, 0.0, 4e-6, 2), AvoidLine(12.5, 0.0, 1e-6, 2))
    request = DesignRequest(80.0, 0.0, 2, avoid, beta_ns=7.0)

    result = design(request)
    scaled = design(
        replace(
            request,
            avoid=tuple(replace(line, weight=10 * line.weight) for line in avoid),
        )
    )

    assert scaled.shape.i_weights == pytest.approx(result.shape.i_weights)
    assert scaled.score / 10 == pytest.approx(result.score, rel=1e-9, abs=0.0)


def test_two_photon_only_design_can_increase_another_two_photon_window() -> None:
    avoid = (AvoidLine(6.25, 0.25, 4.0, 2), AvoidLine(12.5, 0.25, 1.0, 2))
    request = DesignRequest(80.0, 0.0, 2, avoid)
    baseline = evaluate(request, FastDragShape((1.0, 0.0), 0.0))

    result = design(request)
    designed = evaluate(request, result.shape)

    assert designed.window_dbc[0] < baseline.window_dbc[0]
    assert designed.window_dbc[1] > baseline.window_dbc[1]


def test_zero_carrier_signed_offsets_give_same_design_as_absolute_frequencies() -> None:
    avoid = (
        AvoidLine(-6.25, 0.25, 4.0, 2),
        AvoidLine(12.5, 1.25, 1.0, 1),
        AvoidLine(18.5, 0.5, 2.0, 2),
    )
    request = DesignRequest(80.0, 0.0, 3, avoid, beta_ns=7.0)
    carrier = 1000.0
    absolute = replace(
        request,
        carrier_mhz=carrier,
        avoid=tuple(replace(line, freq_mhz=line.freq_mhz + carrier) for line in avoid),
    )

    relative_result = design(request)
    absolute_result = design(absolute)

    assert absolute_result.shape.i_weights == pytest.approx(
        relative_result.shape.i_weights
    )
    assert absolute_result.shape.beta_ns == pytest.approx(relative_result.shape.beta_ns)
    assert absolute_result.score == pytest.approx(relative_result.score)
    assert sum(relative_result.shape.i_weights) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "one_photon_mhz, two_photon_mhz, c2, reason",
    [
        (12.5, 18.75, 1 - 10 ** (-0.2 / 20), None),
        (12.5, 18.75, 0.0, "one-photon"),
        (12.5, 18.75, 0.25, "stationarity"),
        (12.5, 18.75, 1.1, "parameter bounds"),
        # At 2.5 MHz the second harmonic's amplitude is 32/33 of cosine's.
        # This c2 makes g=8e-7: the constraint is active but λg is too large.
        (2.5, 12.5, 33 * (1 - np.sqrt(10 ** (-0.2 / 10) - 8e-7)), "complementarity"),
    ],
)
def test_status_eight_requires_a_feasible_stationary_design(
    monkeypatch: pytest.MonkeyPatch,
    one_photon_mhz: float,
    two_photon_mhz: float,
    c2: float,
    reason: str | None,
) -> None:
    request = DesignRequest(
        80.0,
        0.0,
        2,
        (
            AvoidLine(one_photon_mhz, 0.0, 0.0, 1),
            AvoidLine(two_photon_mhz, 0.0, 1.0, 2),
        ),
    )

    # Status 8 with a specified candidate is not reproducible via public
    # design inputs alone. Replace only SciPy's result, not certification.
    def status_eight(*args: object, **kwargs: object) -> optimize.OptimizeResult:
        return optimize.OptimizeResult(
            x=np.array([c2]), status=8, success=False, message="line search"
        )

    monkeypatch.setattr(optimize, "minimize", status_eight)
    if reason is None:
        result = design(request)
        assert result.shape.i_weights == pytest.approx((1 - c2, c2))
        assert result.score == pytest.approx(((1 - c2) * c2 / 3) ** 2)
    else:
        with pytest.raises(AnalysisFailed, match=f"status 8.*{reason}"):
            design(request)


def test_renderer_reports_window_dbcs_even_when_score_is_undefined() -> None:
    request = DesignRequest(80.0, 0.0, 1, (AvoidLine(6.25, 0.0, 1.0, 2),))
    shape = FastDragShape((-1.0,), beta_ns=0.0)
    figure = Figure()

    drawn = render(
        request,
        shape,
        waveform_ax=figure.add_subplot(311),
        envelope_ax=figure.add_subplot(312),
        squared_envelope_ax=figure.add_subplot(313),
    )

    assert drawn.score is None
    assert drawn.window_dbc == pytest.approx((20 * np.log10(2 / 3),))
