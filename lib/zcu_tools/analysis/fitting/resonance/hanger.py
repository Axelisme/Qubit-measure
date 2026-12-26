from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TypedDict, Unpack

import numpy as np
from matplotlib.axes import Axes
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
from .projected import HangerDelayDiagnostics, solve_projected_pole
from .rational import fit_degree_one_rational


def calc_background_signals(
    circle_params: tuple[float, float, float], theta0: float
) -> complex:
    xc, yc, r0 = circle_params
    center = xc + 1j * yc
    return center - r0 * np.exp(1j * theta0)


def calc_phi(norm_yc: float, norm_r0: float) -> float:
    return -np.arcsin(np.clip(norm_yc / norm_r0, -1.0, 1.0))


def calc_Qc(Ql: float, phi: float, r0: float) -> complex:
    return Ql / (2 * r0 * np.exp(-1j * phi))


def calc_Qi(Ql: float, Qc: complex) -> float:
    return 1 / (1 / Ql - np.real(1 / Qc))


class HangerStart(TypedDict):
    """Starting point of the joint fit; fields mean the same as in HangerParams."""

    freq: float
    Ql: float
    Qc: complex
    phi: float
    a0: complex
    edelay: float


class HangerParams(HangerStart):
    fwhm: float
    Qi: float | None
    qi_status: str
    theta0: float
    bg_amp_slope: float
    bg_phase_curvature: float
    circle_params: tuple[float, float, float]


@dataclass(frozen=True)
class ProjectedHangerFit:
    """Successful projection with raw-IQ model parameters and delay evidence.

    ``params`` is accepted unchanged by HangerModel.calc_signals and visualize_fit.
    ``delay`` describes delay identifiability independently of resonance acceptance.
    """

    params: HangerParams
    delay: HangerDelayDiagnostics


def _draw_corrected_iq(
    axes: Axes,
    norm_signals: NDArray[np.complex128],
    norm_xc: float,
    norm_yc: float,
    norm_r0: float,
) -> None:
    """Draw normalized corrected IQ data, its circle and reference axes."""
    axes.plot(norm_signals.real, norm_signals.imag, label="corrected data")
    axes.add_patch(Circle((norm_xc, norm_yc), norm_r0, fill=False, color="red"))
    axes.plot([norm_xc, 1], [norm_yc, 0], "kx--")
    axes.axhline(0, color="k", linestyle="--")
    axes.set_aspect("equal")
    axes.grid()
    axes.set_xlabel(r"$Re(S_{21})$")
    axes.set_ylabel(r"$Im(S_{21})$")


class HangerModel:
    @classmethod
    # tolerated: Joint residuals pass scalars; public positional and **HangerParams calls keep this shape.
    def calc_signals(  # noqa: PLR0913
        cls,
        freqs: NDArray[np.float64],
        freq: float,
        Ql: float,
        Qc: float | complex,
        phi: float,
        a0: complex,
        edelay: float,
        bg_amp_slope: float = 0.0,
        bg_phase_curvature: float = 0.0,
        **_kwargs,
    ) -> NDArray[np.complex128]:
        dx = Ql * (freqs / freq - 1)
        center = a0 * (1 - np.exp(1j * phi) * (Ql / abs(Qc)) / 2)
        vector = (
            -a0 * np.exp(1j * phi) * (Ql / abs(Qc)) / 2 * (1 - 2j * dx) / (1 + 2j * dx)
        )
        ideal = center + vector
        background = calc_background(
            freqs,
            freq=freq,
            bg_amp_slope=bg_amp_slope,
            bg_phase_curvature=bg_phase_curvature,
        )
        return background * ideal * np.exp(-1j * 2 * np.pi * freqs * edelay)

    @classmethod
    def fit_projected(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        *,
        edelay_prior: float | None = None,
        edelay_max_search_radius: float | None = None,
    ) -> ProjectedHangerFit:
        """Fit complex hanger IQ with free delay and log-amplitude slope.

        Supply equal, finite 1-D arrays on a strictly monotonic frequency
        grid with at least nine points. Frequencies normally use MHz; a
        finite optional delay prior uses inverse frequency units. The prior
        can select a uniform-grid representative or suggest a nonuniform
        branch but does not fix delay. A positive finite search radius caps
        the nonuniform coarse scan in inverse frequency units (default 100,
        with a separate bound in turns across the sweep).
        Quadratic phase curvature is fixed at zero. Raise ValueError for
        invalid inputs or when no physical single pole can be resolved.
        """
        if edelay_prior is not None and not np.isfinite(edelay_prior):
            raise ValueError("projected hanger delay prior must be finite")
        if edelay_max_search_radius is not None and (
            not np.isfinite(edelay_max_search_radius) or edelay_max_search_radius <= 0.0
        ):
            raise ValueError(
                "projected hanger delay search radius must be finite and positive"
            )
        pole = solve_projected_pole(
            freqs,
            signals,
            prior=edelay_prior,
            max_search_radius=edelay_max_search_radius,
        )
        ql = pole.freq / pole.fwhm
        phi = float(np.angle(pole.coupling))
        qc = (ql / abs(pole.coupling)) * complex(np.exp(1j * phi))
        qi, qi_status = cls._resolve_qi(ql, qc)
        vector_at_resonance = -pole.a0 * pole.coupling / 2
        center = pole.a0 + vector_at_resonance
        circle = (center.real, center.imag, abs(vector_at_resonance))
        corrected = remove_background(
            freqs,
            signals,
            freq=pole.freq,
            edelay=pole.edelay,
            bg_amp_slope=pole.slope,
        )
        theta0 = align_phase_to_data(
            float(np.angle(vector_at_resonance)),
            freqs,
            calc_phase(corrected, center.real, center.imag),
            pole.freq,
        )
        params = HangerParams(
            freq=pole.freq,
            fwhm=pole.fwhm,
            Ql=ql,
            Qc=qc,
            Qi=qi,
            qi_status=qi_status,
            phi=phi,
            a0=pole.a0,
            edelay=pole.edelay,
            theta0=theta0,
            bg_amp_slope=pole.slope,
            bg_phase_curvature=0.0,
            circle_params=circle,
        )
        return ProjectedHangerFit(params=params, delay=pole.delay)

    @classmethod
    def _fit_sequential(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> HangerParams:
        rot_signals = remove_edelay(freqs, signals, edelay)
        circle_params = fit_circle_params(rot_signals.real, rot_signals.imag)
        freq, Ql, theta0 = fit_resonant_params(freqs, rot_signals, circle_params)
        a0 = calc_background_signals(circle_params, theta0)
        _, (_, norm_yc, norm_r0) = normalize_signal(rot_signals, circle_params, a0)
        phi = calc_phi(norm_yc, norm_r0)
        Qc = calc_Qc(Ql, phi, norm_r0)
        Qi, qi_status = cls._resolve_qi(Ql, Qc)

        return HangerParams(
            freq=freq,
            fwhm=freq / Ql,
            Ql=Ql,
            Qc=Qc,
            Qi=Qi,
            qi_status=qi_status,
            phi=phi,
            a0=a0,
            edelay=edelay,
            theta0=theta0,
            bg_amp_slope=0.0,
            bg_phase_curvature=0.0,
            circle_params=circle_params,
        )

    @staticmethod
    def _resolve_qi(Ql: float, Qc: complex) -> tuple[float | None, str]:
        Qi = calc_Qi(Ql, Qc)
        if np.isfinite(Qi) and Qi > 0.0:
            return float(Qi), "physical"
        return None, "model_incompatible"

    @classmethod
    def _initializer_for_refinement(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> HangerParams:
        """Seed joint refinement with circle/phase fitting at the supplied delay.

        Smooth with the rational fit only if its error is low and its pole is
        inside the sweep. Otherwise fit the raw trace.

        If phase fitting puts Ql at or below the joint lower bound of one, use
        the peak absolute circle-phase slope: Ql = |freq * dphase/df| / 4.
        Recompute Qc with the same normalized circle radius. This repair does
        not affect the public sequential fit when background fitting is off.
        """
        fit_signals = signals
        try:
            corrected = remove_edelay(freqs, signals, edelay)
            rational_fit = fit_degree_one_rational(freqs, corrected)
        except ValueError as exc:
            warnings.warn(
                "hanger rational initializer failed; using sequential initializer "
                f"({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            pole = rational_fit.pole
            # Low RMS alone can describe the background while missing the notch.
            if (
                rational_fit.residual_rms <= 0.25
                and pole is not None
                and np.min(freqs) < pole.real < np.max(freqs)
            ):
                fit_signals = rational_fit.evaluate(freqs) * np.exp(
                    -1j * 2.0 * np.pi * freqs * edelay
                )

        initializer = cls._fit_sequential(freqs, fit_signals, edelay)
        if initializer["Ql"] <= 1.0:
            xc, yc, r0 = initializer["circle_params"]
            phases = calc_phase(remove_edelay(freqs, fit_signals, edelay), xc, yc)
            slopes = np.gradient(phases, freqs)
            peak = int(np.argmax(np.abs(slopes)))
            Ql = float(abs(freqs[peak] * slopes[peak]) / 4.0)
            Qc = calc_Qc(Ql, initializer["phi"], r0 / abs(initializer["a0"]))
            initializer["Ql"] = Ql
            initializer["Qc"] = Qc
            initializer["fwhm"] = initializer["freq"] / Ql
            initializer["Qi"], initializer["qi_status"] = cls._resolve_qi(Ql, Qc)
        return initializer

    @staticmethod
    def _magnitude_start(
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        edelay: float,
    ) -> HangerStart:
        """Seed joint refinement from the magnitude dip, without a circle fit.

        A background slope or curvature can bend the circle until its phase fit
        lands far from the resonance; the dip stays in place.
        """
        index, linewidth, ratio = read_magnitude_extremum(freqs, signals, dip=True)
        Ql = float(freqs[index]) / linewidth
        corrected = remove_edelay(freqs, signals, edelay)
        n_edge = max(1, len(freqs) // 20)
        edges = np.concatenate((corrected[:n_edge], corrected[-n_edge:]))
        return HangerStart(
            freq=float(freqs[index]),
            Ql=Ql,
            # On resonance |S21| = 1 - Ql / Qc. The floor keeps Qc finite for a
            # dip lost in noise.
            Qc=complex(Ql / max(1.0 - ratio, 0.05)),
            phi=0.0,
            a0=complex(np.median(edges.real), np.median(edges.imag)),
            edelay=edelay,
        )

    @classmethod
    def _refine_complex(
        cls,
        freqs: NDArray[np.float64],
        signals: NDArray[np.complex128],
        initializer: HangerStart,
        *,
        refine_edelay: bool,
        fit_bg_amp_slope: bool,
        fit_bg_phase_curvature: bool,
    ) -> tuple[float, float, float, float, complex, float, float, float]:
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
        ) -> tuple[float, float, float, float, complex, float, float, float]:
            freq = center + span * values[0]
            Ql = float(np.exp(values[1]))
            Qc_abs = float(np.exp(values[2]))
            phi = float(values[3])
            a0 = amp_scale * complex(values[4], values[5])
            index = 6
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
            return (
                freq,
                Ql,
                Qc_abs,
                phi,
                a0,
                delay_offset,
                bg_amp_slope,
                bg_phase_curvature,
            )

        freq_lower = encode_frequency(float(np.min(freqs)))
        freq_upper = encode_frequency(float(np.max(freqs)))
        freq_init = float(
            np.clip(
                encode_frequency(initializer["freq"]),
                freq_lower + 1e-9,
                freq_upper - 1e-9,
            )
        )
        phi_limit = np.pi / 2.0 - 1e-7
        initial = [
            freq_init,
            np.log(max(initializer["Ql"], 1.0)),
            np.log(max(abs(initializer["Qc"]), 1.0)),
            np.clip(initializer["phi"], -phi_limit, phi_limit),
            initializer["a0"].real / amp_scale,
            initializer["a0"].imag / amp_scale,
        ]
        lower = [
            freq_lower,
            np.log(1.0),
            np.log(1.0),
            -phi_limit,
            -1e3,
            -1e3,
        ]
        upper = [
            freq_upper,
            np.log(1e9),
            np.log(1e9),
            phi_limit,
            1e3,
            1e3,
        ]
        parameter_names = [
            "freq_offset",
            "log_Ql",
            "log_Qc_abs",
            "phi",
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
            (
                freq,
                Ql,
                Qc_abs,
                phi,
                a0,
                delay_offset,
                bg_amp_slope,
                bg_phase_curvature,
            ) = decode(values)
            fitted = cls.calc_signals(
                freqs,
                freq,
                Ql,
                Qc_abs,
                phi,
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
            model_name="hanger",
            parameter_names=parameter_names,
        )
        freq, Ql, Qc_abs, phi, a0, delay_offset, bg_amp_slope, bg_phase_curvature = (
            decode(result)
        )
        a0 *= complex(np.exp(2j * np.pi * center * delay_offset))
        return (
            freq,
            Ql,
            Qc_abs,
            phi,
            a0,
            init_edelay + delay_offset,
            bg_amp_slope,
            bg_phase_curvature,
        )

    @classmethod
    # tolerated: fit_resonance selects delay/seed separately; public radius/background keywords stay independent.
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
    ) -> HangerParams:
        """Fit a hanger response on a finite, strictly monotonic frequency grid.

        freqs and the 1-D complex signals must have equal lengths of at least
        four; frequency units are normally MHz and delay uses inverse frequency
        units. A supplied edelay is fixed. Otherwise delay is fitted, optionally
        starting on edelay_branch_seed's alias branch. For background fitting,
        that seed also initializes the joint fit, but does not fix its delay.
        The two fit_bg options independently enable log-amplitude slope and
        quadratic phase curvature; disabled terms remain zero.

        The optional search radii bound automatic delay branch selection and
        cannot be combined with edelay_branch_seed. With both background options
        off, the sequential circle/phase fit is unchanged. Returns HangerParams;
        invalid inputs raise ValueError. Background refinement runs from a circle
        fit and from the magnitude dip, and keeps the smaller residual. When both
        end in optimizer failure, non-finite results or active parameter bounds,
        it raises ValueError with the model and cause, never an unrefined fit.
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

        # Circle loss assumes no background; keep the supplied branch seed as
        # the joint fit's delay starting point rather than its biased refinement.
        initializer_delay = (
            edelay_branch_seed
            if refine_edelay and edelay_branch_seed is not None
            else edelay
        )
        starts: list[HangerStart] = [
            cls._initializer_for_refinement(freqs, signals, initializer_delay),
            cls._magnitude_start(freqs, signals, initializer_delay),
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
        freq, Ql, Qc_abs, phi, a0, edelay, bg_amp_slope, bg_phase_curvature = refined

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
        theta0 = align_phase_to_data(
            float(np.angle(-a0 * np.exp(1j * phi))),
            freqs,
            data_phases,
            freq,
        )
        Qc = complex(Qc_abs * np.exp(1j * phi))
        Qi, qi_status = cls._resolve_qi(Ql, Qc)

        return HangerParams(
            freq=freq,
            fwhm=freq / Ql,
            Ql=Ql,
            Qc=Qc,
            Qi=Qi,
            qi_status=qi_status,
            phi=phi,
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
        param_dict: HangerParams,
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
        magnitude_notes_outside puts the magnitude parameter box to the right
        of the axes and labels nonphysical internal Q in plain language.
        dense_model samples the phase and magnitude models on a dense grid
        without changing the data points. Unknown layout keys raise TypeError.
        This does not refit IQ; background correction and plotting errors propagate.
        """
        model_freqs = model_plot_grid(freqs, layout)
        freq = param_dict["freq"]
        fwhm = param_dict["fwhm"]
        theta0 = param_dict["theta0"]
        Ql = param_dict["Ql"]
        Qc = param_dict["Qc"]
        Qi = param_dict["Qi"]
        qi_status = param_dict["qi_status"]
        a0 = param_dict["a0"]
        edelay = param_dict["edelay"]
        bg_amp_slope = param_dict["bg_amp_slope"]
        bg_phase_curvature = param_dict["bg_phase_curvature"]
        circle_params = param_dict["circle_params"]

        fit_signals = cls.calc_signals(model_freqs, **param_dict)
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
        xc, yc, _ = circle_params
        norm_xc, norm_yc, norm_r0 = norm_circle_params

        notes_outside = layout.get("magnitude_notes_outside", False)
        # The tight extent of Text does not include the parameter box border.
        figure.set_layout_engine("constrained", w_pad=0.10 if notes_outside else None)
        spec = figure.add_gridspec(2, 2)
        ax1 = figure.add_subplot(spec[0, 0])
        ax2 = figure.add_subplot(spec[0, 1])
        ax3 = figure.add_subplot(spec[1, :])

        base_info = "freq = " + f"{freq:.1f} MHz\n" + r"$FWHM = $" + f"{fwhm:.1f} MHz"
        qi_text = "not physical" if notes_outside else qi_status
        if Qi is not None:
            qi_text = f"{Qi:.0f}"
        Q_info = (
            r"$Q_l = $"
            + f"{Ql:.0f}\n"
            + r"$|Q_c| = $"
            + f"{np.abs(Qc):.0f}\n"
            + r"$Q_i = $"
            + qi_text
        )
        if fit_bg_amp_slope:
            Q_info += "\n" + r"$g = $" + f"{bg_amp_slope:.4g} MHz$^{{-1}}$"
        if fit_bg_phase_curvature:
            Q_info += "\n" + r"$c = $" + f"{bg_phase_curvature:.4g} rad/MHz$^2$"

        _draw_corrected_iq(ax1, norm_signals, norm_xc, norm_yc, norm_r0)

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
        draw_magnitude_parameters(ax3, Q_info, outside=notes_outside)
        ax3.grid()
        ax3.legend(loc="lower left", fontsize=10)
        ax3.set(xlabel="Frequency (MHz)", ylabel="Magnitude (a.u.)")

        return figure
