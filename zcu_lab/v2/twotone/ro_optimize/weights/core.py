from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from numpy.typing import NDArray
from pydantic import Field, field_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass
from scipy.interpolate import BSpline, make_lsq_spline
from scipy.optimize import root_scalar
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.core.waveform_format import WaveformSamples, validate_samples
from zcu_tools.datafile import Variable
from zcu_tools.experiment import (
    BaseResult,
    DataMeta,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.experiment.v2.runtime import RunOptions, run_acquire_decimated
from zcu_tools.experiment.v2.runtime.schedule import Schedule, SignalBuffer
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import Pulse, PulseReadout, Reset, TimelineBuilder

from zcu_lab.v2.support import live_line, live_scatter

_PREPARATIONS = (0, 1)


@dataclass(frozen=True)
class GELookbackResult(BaseResult):
    """ADC times from trigger (µs) and raw mean IQ (π off/on, time), shape (2, N)."""

    times: Annotated[NDArray[np.float64], DataMeta("Time", unit="us")]
    signals: Annotated[
        NDArray[np.complex128],
        DataMeta("Signal", dims=("Prepared State", "Time"), unit="a.u."),
    ]
    prepared: Annotated[tuple[int, ...], DataMeta("Prepared State")] = _PREPARATIONS

    def __post_init__(self) -> None:
        if self.prepared != _PREPARATIONS:
            raise ValueError("Prepared State must be [0, 1] (π off, π on).")


@pydantic_dataclass(frozen=True)
class GELookbackAnalyzeOptions:
    """Request SNR fraction in (0, 1] and Auto (0) or 4..min(64, N−1) bases.

    Invalid scalar ranges or types raise at construction. The spline range
    for the saved sample count is checked when analyzing.
    """

    snr_fraction: Annotated[
        float,
        FieldMeta(
            label="Matched SNR fraction",
            decimals=5,
            description="Keep this fraction of the full-window model SNR (0 < fraction ≤ 1).",
        ),
        Field(gt=0, le=1, strict=True),
    ] = 0.99
    n_basis: Annotated[
        int,
        FieldMeta(
            label="Spline bases",
            unit="count",
            description="Use 0 for Auto (minimum GCV) or 4 to min(64, samples − 1) for Manual.",
        ),
        Field(ge=0, le=64, strict=True),
    ] = 0

    @field_validator("n_basis")
    @classmethod
    def _require_cubic_or_auto(cls, value: int) -> int:
        if value in (1, 2, 3):
            raise ValueError("Use 0 for Auto or at least 4 bases for a cubic spline.")
        return value


@dataclass(frozen=True)
class GELookbackAnalysis:
    """Cubic fit of π-on minus π-off and the shortest matched ADC window.

    mode and n_basis report the actual choice. snr_fraction is the target;
    retained_fraction is the model SNR fraction at n_samples out of total_samples.
    ro_length and sample_interval are in µs. improvement_pct compares matched
    with uniform SNR over that prefix (None for zero uniform response).
    bandwidth_mhz is the first half-energy projection frequency (None if absent
    through Nyquist). gcv and constant_gcv compare complex mean-square prediction
    errors for the selected spline and a constant, respectively.
    coefficients are complex IQ amplitudes on an open uniform knot grid.
    """

    mode: Literal["Auto", "Manual"]
    n_basis: int
    snr_fraction: float
    n_samples: int
    ro_length: float
    retained_fraction: float
    improvement_pct: float | None
    bandwidth_mhz: float | None
    gcv: float
    constant_gcv: float
    total_samples: int
    sample_interval: float
    coefficients: tuple[complex, ...]

    def weight_samples(self) -> WaveformSamples:
        """Return peak-normalized conjugate weights, with a duration endpoint in µs.

        Only the first n_samples enter the integral. Repeat the last weight at
        the excluded right boundary so resampling reproduces the same prefix.
        """
        spline = BSpline(_knots(self.n_basis), np.asarray(self.coefficients), 3)
        grid = np.linspace(0, 1, self.total_samples)[: self.n_samples]
        weights = np.conj(spline(grid))
        # Leave one rounding step below the waveform format's strict unit ceiling.
        peak = np.max(np.hypot(weights.real, weights.imag))
        weights = np.append(weights, weights[-1]) / np.nextafter(peak, np.inf)
        return validate_samples(
            time=np.linspace(0, self.ro_length, self.n_samples + 1),
            idata=weights.real,
            qdata=weights.imag,
        )


def _knots(n_basis: int) -> NDArray[np.float64]:
    """Return open uniform knots with four copies of each cubic endpoint."""
    return np.concatenate((np.zeros(3), np.linspace(0, 1, n_basis - 2), np.ones(3)))


def _on_minus_off(signals: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Preserve the signed preparation difference in both plots and the fit."""
    return np.asarray(signals[1] - signals[0], dtype=np.complex128)


def _difference(data: GELookbackResult) -> NDArray[np.complex128]:
    """Return π-on minus π-off IQ or reject incomplete traces and invalid ADC times."""
    times = data.times
    if times.ndim != 1 or times.size < 5 or not np.isfinite(times).all():
        raise ValueError("GE Lookback requires at least five finite ADC times.")
    if (
        times[0] != 0
        or times[1] <= 0
        or not np.allclose(np.diff(times), times[1], rtol=1e-9, atol=0)
    ):
        raise ValueError("ADC times must start at zero and increase uniformly.")
    if data.signals.shape != (2, len(times)) or not np.isfinite(data.signals).all():
        raise ValueError("Both preparations need complete, finite IQ traces.")
    delta = _on_minus_off(data.signals)
    power = np.mean(np.abs(delta) ** 2)
    if not np.isfinite(power) or power <= 0:
        raise ValueError("The preparation difference has no usable signal energy.")
    return delta


def _fit_spline(
    grid: NDArray[np.float64], delta: NDArray[np.complex128], n_basis: int
) -> tuple[BSpline, float]:
    """Fit one open cubic spline and score its complex residuals by GCV."""
    fit = make_lsq_spline(grid, delta, _knots(n_basis))
    mse = np.mean(np.abs(fit(grid) - delta) ** 2)
    if not np.isfinite(mse):
        raise ValueError("The cubic fit did not yield finite residuals.")
    # Numerically exact fits tie; do not select extra bases on QR roundoff.
    if mse <= (8 * np.finfo(float).eps) ** 2 * np.mean(np.abs(delta) ** 2):
        return fit, 0.0
    return fit, float(mse / (1 - n_basis / len(grid)) ** 2)


def _half_power_mhz(grid: NDArray[np.float64], fit: BSpline, dt: float) -> float | None:
    """Find the first half-energy tone on the sampled spline space, or None by Nyquist."""
    design = BSpline.design_matrix(grid, fit.t, fit.k).toarray()
    basis, _ = np.linalg.qr(design)
    phases = 2j * np.pi * np.arange(len(grid)) * dt

    def excess(freq: float) -> float:
        """Measure projected energy above half the input tone energy at freq in MHz."""
        projection = np.einsum("nk,n->k", basis, np.exp(phases * freq))
        return float(np.sum(np.abs(projection) ** 2) / len(grid) - 0.5)

    # Resolve each Fourier bin before refining the first crossing.
    previous = 0.0
    for freq in np.linspace(0, 0.5 / dt, 8 * len(grid) + 1)[1:]:
        if excess(freq) <= 0:
            crossing = root_scalar(excess, bracket=(previous, freq), method="brentq")
            return float(crossing.root) if crossing.converged else None
        previous = freq
    return None


def _show_live(
    plots: Plots, times: NDArray[np.float64]
) -> Callable[[NDArray[np.complex128]], None]:
    """Show the mean traces and Δs plane; return their two-row IQ update callback."""
    fig, off = plots.subplots(num="measurement", figsize=(12, 9), layout="constrained")
    fig.suptitle("GE Lookback · unweighted mean IQ")
    grid = fig.add_gridspec(2, 2)
    off.set_subplotspec(grid[0, 0])
    on = fig.add_subplot(grid[1, 0])
    plane = fig.add_subplot(grid[:, 1])
    clock = "Time from ADC start (µs)"
    # A principal-axis projection would hide the phase that sets the complex weights.
    traces = []
    for ax, label in ((off, "π off"), (on, "π on")):
        ax.set(title=label, xlabel=clock, ylabel="Mean IQ (a.u.)")
        traces.append(live_line(ax, num_lines=2))
        ax.lines[0].set_label("I")
        ax.lines[1].set_label("Q")
        ax.legend(loc="upper right", ncols=2)

    plane.set(title="Δs = π on − π off", xlabel="ΔI (a.u.)", ylabel="ΔQ (a.u.)")
    plane.set_aspect("equal", adjustable="datalim")
    cloud = live_scatter(plane)
    missing = np.full_like(times, np.nan)
    (points,) = cloud.set(missing, missing, colors=times)
    points.set_cmap("viridis")
    points.set_sizes(np.array([48.0]))
    fig.colorbar(points, ax=plane, label=clock, location="bottom")
    waiting = plane.text(
        0.5,
        0.5,
        "Waiting for π on",
        transform=plane.transAxes,
        ha="center",
        va="center",
    )

    @plots.on_plot_thread
    def update(data: NDArray[np.complex128]) -> tuple[Artist, ...]:
        """Show the current averages and only compare paired ADC samples."""
        artists = []
        for trace, row in zip(traces, data, strict=True):
            # A missing complex sample can be NaN + 0j. Hide both quadratures.
            iq = np.stack((row.real, row.imag))
            iq[:, ~np.isfinite(row)] = np.nan
            artists.extend(trace.set(times, iq))
        delta = _on_minus_off(data)
        valid = np.isfinite(delta)
        delta[~valid] = complex(np.nan, np.nan)
        artists.extend(cloud.set(delta.real, delta.imag, colors=times))
        waiting.set_visible(not valid.any())
        artists.append(waiting)
        return tuple(artists)

    fig.show()
    return update


def _plot_fit(
    components: tuple[Axes, Axes, Axes],
    iq: Axes,
    times: NDArray[np.float64],
    delta: NDArray[np.complex128],
    fit: BSpline,
    result: GELookbackAnalysis,
) -> None:
    """Show the unsmoothed IQ difference and its cubic fit on the ADC time axis."""
    real, imag, magnitude = components
    fig = iq.figure
    bandwidth = (
        "N/A through Nyquist"
        if result.bandwidth_mhz is None
        else f"{result.bandwidth_mhz:.4g} MHz"
    )
    fig.suptitle(
        f"GE Lookback · π on − π off · {result.mode} K = {result.n_basis} · "
        f"half-power = {bandwidth}\n"
        f"GCV = {result.gcv:.4g} · Constant GCV = {result.constant_gcv:.4g}"
    )
    clock = "Time from ADC start (µs)"
    path = iq.scatter(delta.real, delta.imag, c=times, cmap="viridis", s=12)
    iq.set(title="Measured ΔIQ", xlabel="ΔI (a.u.)", ylabel="ΔQ (a.u.)")
    iq.set_aspect("equal", adjustable="datalim")
    fig.colorbar(path, ax=iq, label=clock)

    grid = np.linspace(0, 1, max(200, len(times)))
    fitted = fit(grid)
    for ax, measured, model, label in (
        (real, delta.real, fitted.real, "ΔI"),
        (imag, delta.imag, fitted.imag, "ΔQ"),
        (magnitude, np.abs(delta), np.abs(fitted), "|Δs|"),
    ):
        ax.plot(times, measured, ".", markersize=4, label="Measured")
        ax.plot(grid * times[-1], model, label="Cubic fit")
        ax.axvline(result.ro_length, color="0.3", linestyle="--", label="Window end")
        ax.set(xlabel=clock, ylabel=f"{label} (a.u.)")
    handles, labels = real.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)


def _plot_window(
    weights: Axes,
    rate: Axes,
    result: GELookbackAnalysis,
    uniform_snr: NDArray[np.float64],
    energy: NDArray[np.float64],
) -> None:
    """Show exactly the active weight samples and compare model SNR rates at each duration."""
    gain = (
        "N/A (uniform = 0)"
        if result.improvement_pct is None
        else f"{result.improvement_pct:+.3g}%"
    )
    samples = result.weight_samples()
    qdata = np.zeros_like(samples.idata) if samples.qdata is None else samples.qdata
    for values, label in ((samples.idata, "Re W"), (qdata, "Im W")):
        weights.plot(
            samples.time[:-1], values[:-1], marker=".", markersize=3, label=label
        )
    weights.set(
        xlabel="Time from ADC start (µs)",
        ylabel="Normalized weight (a.u.)",
        title=f"Window = {result.ro_length:.6g} µs · {result.n_samples} samples",
    )

    duration = np.arange(1, result.total_samples + 1) * result.sample_interval
    reference = np.sqrt(energy[-1] * duration)
    rate.plot(duration, np.sqrt(energy) / reference, label="Matched")
    rate.plot(duration, uniform_snr / reference, label="Uniform")
    rate.set(
        xlabel="ADC window duration T (µs)",
        ylabel="Relative SNR / √T (µs⁻¹ᐟ²)",
        title=(
            f"Full SNR retained = {result.retained_fraction:.2%} (target {result.snr_fraction:.2%})\n"
            f"Predicted gain vs uniform = {gain}"
        ),
    )
    for ax in (weights, rate):
        ax.axvline(result.ro_length, color="0.3", linestyle="--")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))


class GELookbackCfg(ConfigBase):
    """One shot per round per preparation, using an unweighted pulse readout."""

    reset: Annotated[
        Reset.Cfg | None,
        FieldMeta(
            label="Reset",
            description="Select the reset before each preparation, or leave blank to skip it.",
        ),
    ] = None
    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(
            label="Qubit π pulse",
            description="Select the calibrated Xπ pulse for the second preparation.",
        ),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Select an unweighted pulse readout and set its ADC window for both traces.",
        ),
    ]
    rounds: Annotated[
        int,
        FieldMeta(
            label="Rounds",
            unit="count",
            description="Enter the number of single shots to average per preparation.",
        ),
    ] = Field(default=1, ge=1)
    relax_delay: Annotated[
        float,
        FieldMeta(
            label="Qubit relaxation wait",
            unit="µs",
            decimals=3,
            description="Enter the wait after each readout.",
        ),
    ]


_TRACES_LABBER = VariableSpec(
    variable="data",
    axes=(
        VariableAxisSpec(field_name="times", label="Time", unit="s", scale=1e-6),
        VariableAxisSpec(
            values=_PREPARATIONS,
            label="Prepared State",
            unit="",
            dtype=np.int64,
        ),
    ),
    z=VariableZSpec("signals", label="Signal", unit="a.u.", dtype=np.complex128),
)


def _labber_traces(result: GELookbackResult) -> dict[str, Variable]:
    return {"data": _TRACES_LABBER.variable_from_result(result, context="GE Lookback")}


def _restore_traces(data: GroupedLoadData[GELookbackCfg]) -> GELookbackResult:
    """Reject reordered or mislabeled rows before discarding the fixed axis."""
    traces = data.variable("data")
    times, prepared = traces.axes
    if not np.array_equal(prepared, _PREPARATIONS):
        raise ValueError("Prepared State must be [0, 1] (π off, π on).")
    return GELookbackResult(times=times, signals=traces.z)


class GELookbackExp(Experiment[GELookbackResult, GELookbackCfg]):
    """Measure the complex readout response with the qubit π pulse off and on."""

    Options: ClassVar[type[GELookbackAnalyzeOptions]] = GELookbackAnalyzeOptions
    RUN_SPEC: ClassVar[RunSpec[GELookbackResult, GELookbackCfg]] = RunSpec(
        tag="twotone/ge/ro_optimize/weights",
        result_type=GELookbackResult,
        cfg_type=GELookbackCfg,
        cfg_schema_version="3.0",
        labber_builder=_labber_traces,
        native_v3=GroupedAxesSpec(
            variables=(_TRACES_LABBER,),
            result_builder=_restore_traces,
            result_type=GELookbackResult,
            cfg_type=GELookbackCfg,
            cfg_schema_version="3.0",
            tag="twotone/ge/ro_optimize/weights",
        ),
    )

    def run(self, cfg: GELookbackCfg, *, context: RunContext) -> GELookbackResult:
        """Reset if selected, omit or play Xπ, then average one ADC window per shot.

        Return π-off and π-on IQ on the same ADC-relative time axis, without
        smoothing or ADC offset subtraction.
        Active weights or invalid single-window acquisition fail; stopping leaves
        incomplete preparations as NaN, not calibration data.
        """
        # 1. Compile both preparations before acquisition to fix the common time base.
        cfg = deepcopy(cfg)
        if cfg.readout.weights is not None:
            raise ValueError("Clear readout weights in this run before GE Lookback.")
        programs = []
        for pi_on in (False, True):
            builder = TimelineBuilder(
                context.soccfg, reps=1, relax_delay=cfg.relax_delay
            )
            if cfg.reset is not None:
                builder.emit(cfg.reset.build("reset"))
            if pi_on:
                builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
            builder.emit(PulseReadout("readout", cfg.readout))
            programs.append(builder.build())

        times = np.asarray(programs[0].get_time_axis(ro_index=0), dtype=np.float64)
        if not np.array_equal(times, programs[1].get_time_axis(ro_index=0)):
            raise ValueError("The two preparations require identical ADC sample times.")

        # 2. Keep both preparations beside their time-colored difference.
        update = _show_live(context.plots, times)

        # 3. Take one continuous decimated trace per preparation, never stitch windows.
        buffer = SignalBuffer((2, len(times)), on_update=update)
        with Schedule(buffer, scope=context.scope) as sched:
            for program, step in sched.scan("Preparation", programs):
                run_acquire_decimated(
                    step,
                    program,
                    context.soc,
                    rounds=cfg.rounds,
                    remove_offset=False,
                    options=RunOptions(on_stop=sched.set_stop),
                )
                if sched.is_stop():
                    step.array_data.fill(np.nan)
                    buffer.trigger_update(flush=True)
                    break
        return GELookbackResult(times=times, signals=buffer.array)

    def analyze(
        self,
        source: RunRecord[GELookbackCfg, GELookbackResult],
        options: GELookbackAnalyzeOptions,
        *,
        plots: Plots,
    ) -> GELookbackAnalysis:
        """Fit the unfiltered π-on minus π-off IQ and predict a matched window.

        Only saved data are needed. Return the replayable fit and white-noise
        SNR predictions, not a measurement of classification fidelity. Reject
        incomplete or nonuniform traces, invalid basis counts and unresolved fits.
        """
        # 1. Fit I and Q on a shared basis, independent of the ADC clock.
        times = source.result.times
        delta = _difference(source.result)
        grid = np.linspace(0, 1, len(times))
        limit = min(64, len(times) - 1)
        if options.n_basis:
            if options.n_basis > limit:
                raise ValueError(
                    f"Use 0 (Auto) or 4 to {limit} spline bases for this trace."
                )
            fit, gcv = _fit_spline(grid, delta, options.n_basis)
        else:
            candidates = range(4, limit + 1)
            fit, gcv = min(
                (_fit_spline(grid, delta, k) for k in candidates),
                key=lambda pair: pair[1],
            )
        # Constants project exactly onto every spline space. QR roundoff can
        # otherwise shift a constant trace's exact crossing by one sample.
        mu = delta if np.all(delta == delta[0]) else fit(grid)

        # 2. Choose by SNR, not SNR per square root of duration.
        energy = np.cumsum(np.abs(mu) ** 2)
        if not np.isfinite(energy[-1]) or energy[-1] <= (
            8 * np.finfo(float).eps
        ) ** 2 * np.sum(np.abs(delta) ** 2):
            raise ValueError(
                "No resolved difference energy in the selected spline fit."
            )
        target = options.snr_fraction**2 * energy[-1]
        n = int(np.searchsorted(energy, target)) + 1
        dt = float(times[1])
        matched = np.sqrt(energy[n - 1])
        cumulative_iq = np.cumsum(mu)
        # The fit includes a constant, so residuals sum to zero. Use the data
        # sum at the full window to avoid QR noise masking exact cancellation.
        cumulative_iq[-1] = np.sum(delta)
        uniform_snr = np.abs(cumulative_iq) / np.sqrt(np.arange(1, len(mu) + 1))
        uniform = uniform_snr[n - 1]
        result = GELookbackAnalysis(
            mode="Manual" if options.n_basis else "Auto",
            n_basis=len(fit.c),
            snr_fraction=options.snr_fraction,
            n_samples=n,
            ro_length=n * dt,
            retained_fraction=float(matched / np.sqrt(energy[-1])),
            improvement_pct=float(100 * (matched / uniform - 1))
            if uniform > 0
            else None,
            bandwidth_mhz=_half_power_mhz(grid, fit, dt),
            gcv=gcv,
            constant_gcv=float(np.var(delta) / (1 - 1 / len(grid)) ** 2),
            total_samples=len(times),
            sample_interval=dt,
            coefficients=tuple(fit.c),
        )

        # 3. Keep the fit and its proposed window in one full-width GUI tile.
        fig, _ = plots.subplots(3, 2, num="fit", figsize=(12, 9), layout="constrained")
        real, iq, imag, weights, magnitude, rate = fig.axes
        _plot_fit((real, imag, magnitude), iq, times, delta, fit, result)
        _plot_window(weights, rate, result, uniform_snr, energy)
        return result
