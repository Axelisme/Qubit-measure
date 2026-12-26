from __future__ import annotations

import warnings
from typing import TypedDict, Unpack

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from numpy.typing import NDArray

from ._plotting import (
    MagnitudePlotLayout,
    draw_magnitude_parameters,
    draw_trace_data,
    model_plot_grid,
)
from .base import (
    align_phase_to_data,
    best_refinement,
    calc_background,
    calc_phase,
    fit_circle_params,
    fit_edelay,
    fit_resonant_params,
    normalize_signal,
    phase_func,
    read_magnitude_extremum,
    remove_background,
    remove_edelay,
    run_complex_refinement,
    validate_complex_fit_inputs,
)
from .rational import fit_degree_one_rational


def calc_peak_signals(
    circle_params: tuple[float, float, float], theta0: float
) -> complex:
    xc, yc, r0 = circle_params
    center = xc + 1j * yc
    return center + r0 * np.exp(1j * theta0)


class TransmissionStart(TypedDict):
    """Starting point of the joint fit; fields mean the same as in TransmissionParams."""

    freq: float
    Ql: float
    a0: complex
    edelay: float


class TransmissionParams(TransmissionStart):
    fwhm: float
    theta0: float
    bg_amp_slope: float
    bg_phase_curvature: float
    circle_params: tuple[float, float, float]


class TransmissionModel:
    @classmethod
    # tolerated: Joint residuals pass scalars; public positional and **TransmissionParams calls keep this shape.
    def calc_signals(  # noqa: PLR0913
        cls,
        freqs: NDArray[np.float64],
        freq: float,
        Ql: float,
        a0: complex,
        edelay: float,
        bg_amp_slope: float = 0.0,
        bg_phase_curvature: float = 0.0,
        **_kwargs,
    ) -> NDArray[np.complex128]:
        dx = Ql * (freqs / freq - 1)
        center = a0 / 2
        vector = (a0 / 2) * (1 - 2j * dx) / (1 + 2j * dx)
        ideal = center + vector
        background = calc_background(
            freqs,
            freq=freq,
            bg_amp_slope=bg_amp_slope,
            bg_phase_curvature=bg_phase_curvature,
        )
        return background * ideal * np.exp(-1j * 2 * np.pi * freqs * edelay)

    @classmethod
    def _fit_sequential(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> TransmissionParams:
        rot_signals = remove_edelay(freqs, signals, edelay)
        circle_params = fit_circle_params(rot_signals.real, rot_signals.imag)
        freq, Ql, theta0 = fit_resonant_params(
            freqs,
            rot_signals,
            circle_params,
            fit_theta0=False,
        )
        a0 = calc_peak_signals(circle_params, theta0)

        return TransmissionParams(
            freq=freq,
            fwhm=freq / Ql,
            Ql=Ql,
            a0=a0,
            edelay=edelay,
            theta0=theta0,
            bg_amp_slope=0.0,
            bg_phase_curvature=0.0,
            circle_params=circle_params,
        )

    @classmethod
    def _initializer_for_refinement(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> TransmissionParams:
        try:
            corrected = remove_edelay(freqs, signals, edelay)
            rational_fit = fit_degree_one_rational(freqs, corrected)
        except ValueError as exc:
            warnings.warn(
                "transmission rational initializer failed; using sequential "
                f"initializer ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            return cls._fit_sequential(freqs, signals, edelay)
        if rational_fit.residual_rms > 0.25:
            return cls._fit_sequential(freqs, signals, edelay)

        denoised_raw = rational_fit.evaluate(freqs) * np.exp(
            -1j * 2.0 * np.pi * freqs * edelay
        )
        return cls._fit_sequential(freqs, denoised_raw, edelay)

    @staticmethod
    def _magnitude_start(
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> TransmissionStart:
        """Seed joint refinement from the magnitude peak, without a circle fit.

        A background slope or curvature can bend the circle until its phase fit
        lands far from the resonance; the peak stays in place.
        """
        index, linewidth, _ = read_magnitude_extremum(freqs, signals, dip=False)
        corrected = remove_edelay(freqs, signals, edelay)
        return TransmissionStart(
            freq=float(freqs[index]),
            Ql=float(freqs[index]) / linewidth,
            a0=complex(corrected[index]),
            edelay=edelay,
        )

    @classmethod
    def _refine_complex(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        initializer: TransmissionStart,
        *,
        refine_edelay: bool,
        fit_bg_amp_slope: bool,
        fit_bg_phase_curvature: bool,
    ) -> tuple[float, float, complex, float, float, float]:
        span = float(np.ptp(freqs))
        center = 0.5 * float(np.min(freqs) + np.max(freqs))
        amp_scale = max(float(np.sqrt(np.mean(np.abs(signals) ** 2))), 1e-12)
        init_edelay = initializer["edelay"]
        # Fit only what remains of the delay, with its phase counted from the scan
        # centre. Counted from 0 MHz, a small delay step turns a0 by many radians
        # and the optimizer stalls.
        aligned = remove_edelay(freqs, signals, init_edelay)

        def encode_frequency(value: float) -> float:
            return (value - center) / span

        def decode(
            values: NDArray[np.float64],
        ) -> tuple[float, float, complex, float, float, float]:
            freq = center + span * values[0]
            Ql = float(np.exp(values[1]))
            a0 = amp_scale * complex(values[2], values[3])
            index = 4
            if fit_bg_amp_slope:
                bg_amp_slope = float(values[index] / span)
                index += 1
            else:
                bg_amp_slope = 0.0
            if fit_bg_phase_curvature:
                bg_phase_curvature = float(values[index] / span**2)
            else:
                bg_phase_curvature = 0.0
            # The delay is always the last coordinate.
            delay_offset = float(values[-1] / span) if refine_edelay else 0.0
            return freq, Ql, a0, delay_offset, bg_amp_slope, bg_phase_curvature

        freq_lower = encode_frequency(float(np.min(freqs)))
        freq_upper = encode_frequency(float(np.max(freqs)))
        freq_init = float(
            np.clip(
                encode_frequency(initializer["freq"]),
                freq_lower + 1e-9,
                freq_upper - 1e-9,
            )
        )
        initial = [
            freq_init,
            np.log(max(initializer["Ql"], 1.0)),
            initializer["a0"].real / amp_scale,
            initializer["a0"].imag / amp_scale,
        ]
        lower = [freq_lower, np.log(1.0), -1e3, -1e3]
        upper = [freq_upper, np.log(1e9), 1e3, 1e3]
        parameter_names = [
            "freq_offset",
            "log_Ql",
            "a0_real_scaled",
            "a0_imag_scaled",
        ] + [
            name
            for name, enabled in (
                ("bg_amp_slope_scaled", fit_bg_amp_slope),
                ("bg_phase_curvature_scaled", fit_bg_phase_curvature),
                ("edelay_offset_scaled", refine_edelay),
            )
            if enabled
        ]
        if fit_bg_amp_slope:
            initial.append(0.0)
            lower.append(-5.0)
            upper.append(5.0)
        if fit_bg_phase_curvature:
            initial.append(0.0)
            lower.append(-12.0)
            upper.append(12.0)
        if refine_edelay:
            initial.append(0.0)
            lower.append(-1.0)
            upper.append(1.0)

        def residual(values: NDArray[np.float64]) -> NDArray[np.float64]:
            freq, Ql, a0, delay_offset, bg_amp_slope, bg_phase_curvature = decode(
                values
            )
            fitted = cls.calc_signals(
                freqs,
                freq,
                Ql,
                a0,
                0.0,
                bg_amp_slope,
                bg_phase_curvature,
            )
            delta = (
                fitted * np.exp(-2j * np.pi * (freqs - center) * delay_offset) - aligned
            ) / amp_scale
            return np.concatenate((delta.real, delta.imag))

        result = run_complex_refinement(
            residual,
            initial,
            (lower, upper),
            model_name="transmission",
            parameter_names=parameter_names,
        )
        freq, Ql, a0, delay_offset, bg_amp_slope, bg_phase_curvature = decode(result)
        a0 *= complex(np.exp(2j * np.pi * center * delay_offset))
        return (
            freq,
            Ql,
            a0,
            init_edelay + delay_offset,
            bg_amp_slope,
            bg_phase_curvature,
        )

    @classmethod
    # tolerated: Dispersive callers fix delay; public branch/radius and background keywords remain independent.
    def fit(  # noqa: PLR0913
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float | None = None,
        edelay_search_radius: float | None = None,
        edelay_branch_seed: float | None = None,
        edelay_max_search_radius: float | None = None,
        *,
        fit_bg_amp_slope: bool = False,
        fit_bg_phase_curvature: bool = False,
    ) -> TransmissionParams:
        """Fit a transmission response on a monotonic finite frequency grid.

        ``freqs`` and complex ``signals`` are equal-length 1-D arrays with at least
        four samples. Delay uses inverse-frequency units. Supplied ``edelay`` is
        fixed; otherwise the optional branch seed or search radii select its
        initial alias. A seed cannot be combined with search radii.
        The two background options independently enable log-amplitude slope and
        quadratic phase curvature. Disabled terms stay zero; with both off, use
        the sequential circle/phase fit.

        Return TransmissionParams. Invalid inputs raise ValueError. Background
        refinement runs from a circle fit and from the magnitude peak, and keeps
        the smaller residual. When both end in optimizer failure, non-finite
        results or active parameter bounds, it raises ValueError with the model
        and cause; it never substitutes an unrefined starting point.
        """
        validate_complex_fit_inputs(freqs, signals)
        refine_edelay = edelay is None
        if edelay is None:
            edelay = fit_edelay(
                freqs,
                signals,
                search_radius=edelay_search_radius,
                max_search_radius=edelay_max_search_radius,
                branch_seed=edelay_branch_seed,
            )

        if not fit_bg_amp_slope and not fit_bg_phase_curvature:
            return cls._fit_sequential(freqs, signals, edelay)

        starts: list[TransmissionStart] = [
            cls._initializer_for_refinement(freqs, signals, edelay),
            cls._magnitude_start(freqs, signals, edelay),
        ]
        refined = best_refinement(
            lambda start: cls._refine_complex(
                freqs,
                signals,
                start,
                refine_edelay=refine_edelay,
                fit_bg_amp_slope=fit_bg_amp_slope,
                fit_bg_phase_curvature=fit_bg_phase_curvature,
            ),
            starts,
            lambda fit: cls.calc_signals(freqs, *fit) - signals,
        )
        freq, Ql, a0, edelay, bg_amp_slope, bg_phase_curvature = refined

        corrected = remove_background(
            freqs,
            signals,
            freq=freq,
            edelay=edelay,
            bg_amp_slope=bg_amp_slope,
            bg_phase_curvature=bg_phase_curvature,
        )
        circle_params = fit_circle_params(corrected.real, corrected.imag)
        data_phases = calc_phase(corrected, circle_params[0], circle_params[1])
        theta0 = align_phase_to_data(float(np.angle(a0)), freqs, data_phases, freq)

        return TransmissionParams(
            freq=freq,
            fwhm=freq / Ql,
            Ql=Ql,
            a0=a0,
            edelay=edelay,
            theta0=theta0,
            bg_amp_slope=bg_amp_slope,
            bg_phase_curvature=bg_phase_curvature,
            circle_params=circle_params,
        )

    @classmethod
    def visualize_fit(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        param_dict: TransmissionParams,
        *,
        figure: Figure,
        fit_bg_amp_slope: bool = True,
        fit_bg_phase_curvature: bool = False,
        **layout: Unpack[MagnitudePlotLayout],
    ) -> Figure:
        """Draw the three fit panels for a MHz grid, raw IQ, and fitted parameters.

        Optional mean_covariance supplies one raw mean I,Q covariance per
        point (N, 2, 2) for magnitude and corrected phase SEM at fixed fit
        parameters. Shape mismatches raise ValueError; undefined bars are omitted.
        Add the panels to the supplied empty figure and return it. The
        background flags show the corresponding envelope and coefficients.
        magnitude_notes_outside puts the magnitude legend to the right of the
        axes so it cannot cover the curves. dense_model samples the phase and
        magnitude models on a dense grid without changing the data points.
        Unknown layout keys raise TypeError. This does not refit IQ; background
        correction and plotting errors propagate.
        """
        model_freqs = model_plot_grid(freqs, layout)
        freq = param_dict["freq"]
        fwhm = param_dict["fwhm"]
        theta0 = param_dict["theta0"]
        Ql = param_dict["Ql"]
        a0 = param_dict["a0"]
        edelay = param_dict["edelay"]
        bg_amp_slope = param_dict["bg_amp_slope"]
        bg_phase_curvature = param_dict["bg_phase_curvature"]
        circle_params = param_dict["circle_params"]

        xc, yc, _ = circle_params
        fit_signals = cls.calc_signals(
            model_freqs, freq, Ql, a0, edelay, bg_amp_slope, bg_phase_curvature
        )
        gain = remove_background(
            freqs,
            np.ones_like(signals),
            freq=freq,
            edelay=edelay,
            bg_amp_slope=bg_amp_slope,
            bg_phase_curvature=bg_phase_curvature,
        )
        corrected = signals * gain
        norm_signals, norm_circle_params = normalize_signal(
            corrected, circle_params, a0
        )
        norm_xc, norm_yc, norm_r0 = norm_circle_params

        figure.set_layout_engine("constrained")
        spec = figure.add_gridspec(2, 2)
        ax1 = figure.add_subplot(spec[0, 0])
        ax2 = figure.add_subplot(spec[0, 1])
        ax3 = figure.add_subplot(spec[1, :])

        base_info = "freq = " + f"{freq:.1f} MHz\n" + "FWHM = " + f"{fwhm:.1f} MHz"
        Q_info = r"$Q_l = $" + f"{Ql:.0f}"
        if fit_bg_amp_slope:
            Q_info += "\n" + r"$g = $" + f"{bg_amp_slope:.4g} MHz$^{{-1}}$"
        if fit_bg_phase_curvature:
            Q_info += "\n" + r"$c = $" + f"{bg_phase_curvature:.4g} rad/MHz$^2$"

        ax1.plot(norm_signals.real, norm_signals.imag, label="corrected data")
        ax1.add_patch(Circle((norm_xc, norm_yc), norm_r0, fill=False, color="red"))
        ax1.plot([norm_xc, 1], [norm_yc, 0], "kx--")
        ax1.set_aspect("equal")
        ax1.grid()
        ax1.set_xlabel(r"$Re(S_{21})$")
        ax1.set_ylabel(r"$Im(S_{21})$")

        draw_trace_data(
            (ax2, ax3),
            freqs,
            signals,
            corrected - complex(xc, yc),
            gain,
            layout.get("mean_covariance"),
        )
        ax2.plot(
            model_freqs,
            phase_func(model_freqs, freq, Ql, theta0),
            label="ideal phase fit",
        )
        ax2.axvline(freq, color="k", linestyle="--")
        ax2.grid()
        # The phase step fills any corner when the resonance is off centre.
        ax2.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=2,
            frameon=False,
            fontsize=10,
        )
        ax2.set(xlabel="Frequency (MHz)", ylabel="Phase (rad)")

        ax3.plot(model_freqs, np.abs(fit_signals), label="total fit")
        if fit_bg_amp_slope:
            ax3.plot(
                model_freqs,
                np.abs(a0) * np.exp(bg_amp_slope * (model_freqs - freq)),
                "--",
                label="multiplicative background envelope",
            )
        ax3.axvline(freq, color="k", linestyle="--", label=base_info)
        draw_magnitude_parameters(ax3, Q_info)
        ax3.grid()
        ax3.legend(
            loc="lower left",
            bbox_to_anchor=(1.0, 0.0)
            if layout.get("magnitude_notes_outside")
            else None,
            fontsize=10,
        )
        ax3.set(xlabel="Frequency (MHz)", ylabel="Magnitude (a.u.)")

        return figure
