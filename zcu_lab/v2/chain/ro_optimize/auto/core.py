"""Search for five-read repeatability over frequency, gain and ADC window."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Annotated, ClassVar, Self

import numpy as np
from matplotlib.artist import Artist
from numpy.typing import NDArray
from pydantic import Field, field_validator, model_validator
from zcu_tools.analysis.readout_search import ReadoutSearch
from zcu_tools.analysis.readout_tuning import score_readout_tuning
from zcu_tools.cfg_model import ConfigBase, FieldMeta
from zcu_tools.datafile import DataArray, DataVariable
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
from zcu_tools.experiment.v2.runtime import (
    RunOptions,
    Schedule,
    SignalBuffer,
    run_acquire_reduced,
)
from zcu_tools.plotting.plots import Plots
from zcu_tools.program.v2 import (
    Pulse,
    PulseReadout,
    RangeCfg,
    TimelineBuilder,
    TimelineProgramV2,
)

from zcu_lab.v2.chain.ro_optimize.storage import FiveReadResult
from zcu_lab.v2.support.auto_search import (
    AutoSearchAnalysis,
    AutoSearchAxes,
    AutoSearchView,
    SearchConfirmation,
    auto_search_notes,
    auto_search_summary_lines,
    draw_auto_search,
    initial_point,
    recorded_search_view,
    search_space,
)
from zcu_lab.v2.support.readout_tuning import (
    SUM_COUNT,
    require_tuning_waveform,
    resized_pulse_length,
    tuning_reducer,
)


@dataclass(frozen=True)
class _SearchCoordinates(BaseResult):
    """Store each column of the heterogeneous search coordinates in its own unit."""

    freq: Annotated[
        NDArray[np.float64], DataMeta("point_freq", dims=("Search point",), unit="MHz")
    ]
    gain: Annotated[
        NDArray[np.float64], DataMeta("point_gain", dims=("Search point",), unit="a.u.")
    ]
    length: Annotated[
        NDArray[np.float64], DataMeta("point_length", dims=("Search point",), unit="us")
    ]
    confirm_freq: Annotated[float | None, DataMeta("confirm_freq", dims=(), unit="MHz")]
    confirm_gain: Annotated[
        float | None, DataMeta("confirm_gain", dims=(), unit="a.u.")
    ]
    confirm_length: Annotated[
        float | None, DataMeta("confirm_length", dims=(), unit="us")
    ]


@dataclass(frozen=True)
class ReadoutTuneAutoResult(FiveReadResult):
    """Completed length programs and search decisions, followed by confirmation.

    points: (n, 3) float64 array of frequency (MHz), signed gain and ADC window (µs).
    iterations: (n,) int64 array, with iteration zero denoting the coarse look.
    sums: (n, 56) float64 array of normalized five-read sums in acquisition order.
    confirm_point: (3,) float64 endpoint in the same units, or None without one.
    confirm_sums: (56,) float64 confirmation sums, all NaN if stopped during
        confirmation, or None without an endpoint.
    coarse: (6,) float64 CoarseLook row, all NaN if the coarse look did not finish.
    rounds: (k, 24) float64 SearchRound rows, including only completed rounds.
    """

    points: NDArray[np.float64]
    iterations: Annotated[
        NDArray[np.int64], DataMeta("iterations", dims=("Search point",))
    ]
    sums: Annotated[
        NDArray[np.float64], DataMeta("sums", dims=("Search point", "Statistic"))
    ]
    confirm_point: NDArray[np.float64] | None
    confirm_sums: Annotated[
        NDArray[np.float64] | None, DataMeta("confirm_sums", dims=("Statistic",))
    ]
    coarse: Annotated[NDArray[np.float64], DataMeta("coarse", dims=("Coarse column",))]
    rounds: Annotated[
        NDArray[np.float64], DataMeta("rounds", dims=("Round", "Round column"))
    ]

    def save(self) -> dict[str, DataArray]:
        """Save search and endpoint coordinates separately by physical unit."""
        _validate_result(self)
        self._validate_native_shapes()
        freq, gain, length = self.points.T
        endpoint = self.confirm_point
        if endpoint is None:
            confirm = (None, None, None)
        else:
            if endpoint.dtype != np.float64:
                raise ValueError("Confirmation coordinates must have dtype float64")
            confirm = (float(endpoint[0]), float(endpoint[1]), float(endpoint[2]))
        # Labber exports the selected channels in insertion order, coordinates first.
        return _SearchCoordinates(freq, gain, length, *confirm).save() | super().save()

    @classmethod
    def load(cls, data: Mapping[str, DataArray], /, **custom_fields: object) -> Self:
        """Restore the recorded search; reject incomplete endpoint coordinates."""
        coords = _SearchCoordinates.load(data)
        endpoint = (coords.confirm_freq, coords.confirm_gain, coords.confirm_length)
        if any(value is None for value in endpoint):
            if not all(value is None for value in endpoint):
                raise ValueError("Confirmation requires all three endpoint coordinates")
            confirm_point = None
        else:
            confirm_point = np.array(endpoint, dtype=np.float64)
        result = super().load(
            data,
            points=np.column_stack((coords.freq, coords.gain, coords.length)),
            confirm_point=confirm_point,
            **custom_fields,
        )
        _validate_result(result)
        result._validate_native_shapes()
        return result

    def _validate_native_shapes(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("Search points require three coordinates each")
        if self.coarse.shape != (6,) or self.rounds.shape[1:] != (24,):
            raise ValueError(
                "Expected a six-column coarse record and 24-column round records"
            )


class ReadoutTuneAutoCfg(ConfigBase):
    """Configure the five-read pulses, search bounds and blocks per point.

    Readout must be const or flat_top. The ranges must have distinct finite
    bounds, with positive lengths and same-sign nonzero gains in [-1, 1].
    Kappa and all three acquisition counts must be positive.
    """

    qub_pulse: Annotated[
        Pulse.Cfg,
        FieldMeta(label="X pulse", description="Play before every five-read block."),
    ]
    readout: Annotated[
        PulseReadout.Cfg,
        FieldMeta(
            label="Readout",
            description="Use const or flat_top for the five reads.",
        ),
    ]
    init_freq: Annotated[
        float | None,
        FieldMeta(
            label="Initial frequency",
            unit="MHz",
            decimals=3,
            description="Enter a start in MHz, or leave all three initial values blank.",
        ),
    ] = None
    init_gain: Annotated[
        float | None,
        FieldMeta(
            label="Initial gain",
            unit="a.u.",
            decimals=5,
            description="Enter a signed start in a.u., or leave all three initial values blank.",
        ),
    ] = None
    init_length: Annotated[
        float | None,
        FieldMeta(
            label="Initial length",
            unit="µs",
            description="Enter an ADC window in µs, or leave all three initial values blank.",
        ),
    ] = None
    freq: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout frequency",
            unit="MHz",
            decimals=3,
            description="Search bounds in MHz.",
        ),
    ]
    gain: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout gain",
            unit="a.u.",
            decimals=5,
            description="Search bounds in a.u. with the same nonzero sign.",
        ),
    ]
    length: Annotated[
        RangeCfg,
        FieldMeta(
            label="Readout length",
            unit="µs",
            description="Search bounds for the ADC window in µs, changing the pulse by the same amount.",
        ),
    ]
    kappa: Annotated[
        float,
        Field(gt=0, allow_inf_nan=False),
        FieldMeta(
            label="Resonator kappa",
            unit="MHz",
            description="Enter the linewidth from a resonator fit.",
        ),
    ]
    reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Reps", unit="count", description="Five-read blocks per search point."
        ),
    ]
    max_iterations: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Max iterations",
            unit="count",
            description="Maximum number of search rounds after the coarse look.",
        ),
    ]
    confirm_reps: Annotated[
        int,
        Field(gt=0),
        FieldMeta(
            label="Confirm reps",
            unit="count",
            description="Five-read blocks to measure again at the endpoint.",
        ),
    ]

    _validate_readout = field_validator("readout")(require_tuning_waveform)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ReadoutTuneAutoCfg:
        """Reject bounds unsuitable for the search before acquisition."""
        space = search_space(self.freq, self.gain, self.length, self.kappa)
        initial_point(space, self.init_freq, self.init_gain, self.init_length)
        return self


def _restore(data: GroupedLoadData[ReadoutTuneAutoCfg]) -> ReadoutTuneAutoResult:
    """Rebuild the search arrays in working units without replaying the search."""
    points = np.column_stack(
        tuple(
            data.variable(name).z
            for name in ("point_freq", "point_gain", "point_length")
        )
    )
    confirm_coordinates = [
        data.variable(f"confirm_{name}").z.item()
        for name, *_ in _COORDINATES
        if DataVariable(f"confirm_{name}") in data.variables
    ]
    confirm_sums = data.variables.get(DataVariable("confirm_sums"))
    return ReadoutTuneAutoResult(
        points=points,
        iterations=data.variable("iterations").z,
        sums=data.variable("sums").z,
        confirm_point=np.array(confirm_coordinates) if confirm_coordinates else None,
        confirm_sums=None if confirm_sums is None else confirm_sums.z,
        coarse=data.variable("coarse").z,
        rounds=data.variable("rounds").z,
    )


def _validate_result(result: ReadoutTuneAutoResult) -> None:
    if (result.confirm_point is None) != (result.confirm_sums is None):
        raise ValueError("Confirmation requires both coordinates and five-read sums")
    if result.confirm_point is not None and result.confirm_point.shape != (3,):
        raise ValueError("Confirmation requires all three endpoint coordinates")


_POINT = VariableAxisSpec.generated_arange(label="Search point", unit="")
_STAT = VariableAxisSpec.generated_arange(label="Statistic", unit="")
_COLUMN = VariableAxisSpec.generated_arange(label="Column", unit="")
_COORDINATES = (
    ("freq", "frequency", "Hz", 1e6),
    ("gain", "gain", "a.u.", 1.0),
    ("length", "length", "s", 1e-6),
)


class ReadoutTuneAutoExp(Experiment[ReadoutTuneAutoResult, ReadoutTuneAutoCfg]):
    """Find and separately confirm a high-r² readout setting."""

    _NATIVE_V3: ClassVar[GroupedAxesSpec[ReadoutTuneAutoResult, ReadoutTuneAutoCfg]] = (
        GroupedAxesSpec(
            variables=(
                VariableSpec(
                    "point_freq",
                    (_POINT,),
                    VariableZSpec(
                        "points",
                        label="Readout frequency",
                        unit="Hz",
                        scale=1e6,
                        index=0,
                        index_axis=1,
                    ),
                ),
                VariableSpec(
                    "point_gain",
                    (_POINT,),
                    VariableZSpec(
                        "points",
                        label="Readout gain",
                        unit="a.u.",
                        index=1,
                        index_axis=1,
                    ),
                ),
                VariableSpec(
                    "point_length",
                    (_POINT,),
                    VariableZSpec(
                        "points",
                        label="Readout length",
                        unit="s",
                        scale=1e-6,
                        index=2,
                        index_axis=1,
                    ),
                ),
                VariableSpec(
                    "iterations",
                    (_POINT,),
                    VariableZSpec(
                        "iterations", label="Iteration", unit="", dtype=np.int64
                    ),
                ),
                VariableSpec(
                    "sums",
                    (_STAT, _POINT),
                    VariableZSpec("sums", label="Five-read sums", unit=""),
                ),
                *(
                    VariableSpec(
                        f"confirm_{name}",
                        (),
                        VariableZSpec(
                            "confirm_point",
                            label=f"Endpoint {label}",
                            unit=unit,
                            scale=scale,
                            index=i,
                        ),
                        required=False,
                    )
                    for i, (name, label, unit, scale) in enumerate(_COORDINATES)
                ),
                VariableSpec(
                    "confirm_sums",
                    (_STAT,),
                    VariableZSpec("confirm_sums", label="Confirmation sums", unit=""),
                    required=False,
                ),
                VariableSpec(
                    "coarse",
                    (_COLUMN,),
                    VariableZSpec("coarse", label="Coarse look record", unit=""),
                ),
                VariableSpec(
                    "rounds",
                    (
                        _COLUMN,
                        VariableAxisSpec.generated_arange(label="Round", unit=""),
                    ),
                    VariableZSpec("rounds", label="Search round record", unit=""),
                ),
            ),
            result_type=ReadoutTuneAutoResult,
            cfg_type=ReadoutTuneAutoCfg,
            cfg_schema_version="3.0",
            tag="readout_tune_auto",
            result_builder=_restore,
            result_validator=_validate_result,
            labber_variables=("point_freq", "point_gain", "point_length", "iterations"),
        )
    )

    RUN_SPEC: ClassVar[RunSpec[ReadoutTuneAutoResult, ReadoutTuneAutoCfg]] = RunSpec(
        tag=_NATIVE_V3.tag,
        result_type=ReadoutTuneAutoResult,
        cfg_type=ReadoutTuneAutoCfg,
        cfg_schema_version="3.0",
        labber_variables=("point_freq", "point_gain", "point_length", "iterations"),
        native_v3=_NATIVE_V3,
    )

    def run(
        self, cfg: ReadoutTuneAutoCfg, /, *, context: RunContext
    ) -> ReadoutTuneAutoResult:
        """Play X followed by five reads per block without added inter-block wait.

        Pass the three initial form fields to the coarse look as the initial point.
        If all three are blank, the coarse look chooses the starting point.
        Scan frequency × gain on hardware at each ADC window, changing pulse
        length by the same amount; normalize using up to four blocks from the
        first coarse point for the entire Run. Return sums only for complete
        programs and decisions only for complete batches; acquisition, compile
        and invalid normalization-scale errors propagate.
        """
        # 1. Set up the search and one shared normalization reference.
        space = search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa)
        initial = initial_point(space, cfg.init_freq, cfg.init_gain, cfg.init_length)
        search = ReadoutSearch(
            space,
            initial=initial,
            sigma=_sigma(cfg.reps),
            max_iterations=cfg.max_iterations,
        )
        reducer = tuning_reducer(cfg.readout.ro_ch)
        draw = _search_figure(context.plots, "measurement")
        view = AutoSearchView(
            kind="chain_r2",
            space=space,
            points=np.empty((0, 3), dtype=np.float64),
            iterations=np.empty(0, dtype=np.int64),
            scores=np.empty(0, dtype=np.float64),
            coarse=None,
            rounds=(),
            endpoint=None,
            confirmed=None,
            batch=None,
            measuring=None,
            finished=False,
            max_iterations=cfg.max_iterations,
        )
        sums = np.empty((0, SUM_COUNT), dtype=np.float64)
        stopped = False

        def mark_stopped() -> None:
            """Discard the active program even when only its acquire was stopped."""
            nonlocal stopped
            stopped = True

        # 2. Acquire X and five reads at each window; advance only after a full batch.
        options = RunOptions(on_stop=mark_stopped)
        iteration = 0
        while (batch := search.next_points()) is not None:
            grid = batch.reshape(3, 3, -1, 3)
            buffer = SignalBuffer((*grid.shape[:-1], SUM_COUNT), dtype=np.float64)
            start = len(view.points)
            with Schedule(buffer, scope=context.scope) as sched:
                for index, (length, step) in enumerate(
                    sched.scan("length", grid[:, 0, 0, 2].tolist())
                ):
                    length_grid = grid[index]
                    active = length_grid.reshape(-1, 3)
                    draw(replace(view, batch=batch, measuring=active))
                    program = _five_read_program(
                        cfg,
                        context,
                        length,
                        cfg.reps,
                        length_grid[:, 0, 0].tolist(),
                        length_grid[0, :, 1].tolist(),
                    )
                    run_acquire_reduced(
                        step,
                        program,
                        context.soc,
                        rounds=1,
                        reducer=reducer,
                        options=options,
                    )
                    if stopped:
                        break
                    measured = buffer.array[index].reshape(-1, SUM_COUNT)
                    sums = np.concatenate((sums, measured))
                    view = replace(
                        view,
                        points=np.concatenate((view.points, active)),
                        iterations=np.concatenate(
                            (
                                view.iterations,
                                np.full(len(active), iteration, dtype=np.int64),
                            )
                        ),
                        scores=np.concatenate((view.scores, _scores(measured))),
                    )
            if len(view.points) - start != len(batch):
                break
            search.tell(np.log(view.scores[start:]))
            view = replace(
                view, coarse=search.result.coarse, rounds=search.result.rounds
            )
            iteration += 1

        # 3. Keep the endpoint even if a stop prevents its independent acquisition.
        state = search.result
        confirm_point = None
        confirm_sums = None
        if state.endpoint is not None:
            freq, gain, length = state.endpoint
            confirm_point = np.array(state.endpoint, dtype=np.float64)
            confirm = SignalBuffer(SUM_COUNT, dtype=np.float64)
            with Schedule(confirm, scope=context.scope) as sched:
                if not sched.is_stop():
                    draw(
                        replace(
                            view,
                            endpoint=state.endpoint,
                            measuring=confirm_point[None, :],
                        )
                    )
                    program = _five_read_program(
                        cfg, context, length, cfg.confirm_reps, [freq], [gain]
                    )
                    run_acquire_reduced(
                        sched,
                        program,
                        context.soc,
                        rounds=1,
                        reducer=reducer,
                        options=options,
                    )
            confirm_sums = np.full(SUM_COUNT, np.nan) if stopped else confirm.array

        result = ReadoutTuneAutoResult(
            view.points,
            view.iterations,
            sums,
            confirm_point,
            confirm_sums,
            np.full(6, np.nan) if state.coarse is None else state.coarse.as_row(),
            np.array([rnd.as_row() for rnd in state.rounds], dtype=np.float64).reshape(
                -1, 24
            ),
        )
        draw(_result_view(cfg, result))
        return result

    def analyze(
        self,
        source: RunRecord[ReadoutTuneAutoCfg, ReadoutTuneAutoResult],
        options: None,
        *,
        plots: Plots,
    ) -> AutoSearchAnalysis:
        """Draw the saved search and return endpoint, confirmation, counts and notes.

        Pass None for options. Missing cfg raises ValueError; analysis does not
        rerun the search or take another measurement.
        """
        # 1. Restore the final view from measured sums and recorded decisions.
        del options
        if source.cfg is None:
            raise ValueError(
                "Readout auto tuning needs the original Run configuration."
            )
        view = _result_view(source.cfg, source.result)
        _search_figure(plots, "fit")(view)

        # 2. Keep only operator-facing summary values.
        score, se = (None, None) if view.confirmed is None else view.confirmed
        return AutoSearchAnalysis(
            view.endpoint,
            score,
            se,
            len(view.rounds),
            len(view.points),
            auto_search_notes(view),
        )

    def summary_lines(
        self, source: RunRecord[ReadoutTuneAutoCfg, ReadoutTuneAutoResult]
    ) -> tuple[str, ...]:
        """Return the search summary and acquisition settings, or none without saved cfg."""
        cfg = source.cfg
        if cfg is None:
            return ()
        return auto_search_summary_lines(
            _result_view(cfg, source.result),
            reps=cfg.reps,
            confirm_reps=cfg.confirm_reps,
        )


def _five_read_program(
    cfg: ReadoutTuneAutoCfg,
    context: RunContext,
    length: float,
    reps: int,
    freqs: list[float],
    gains: list[float],
) -> TimelineProgramV2:
    """Compile X and five reads at one ADC window in µs.

    Use frequency × gain table loops for a search grid, or scalar controls
    when both lists contain a single confirmation value. Build errors propagate.
    """
    builder = TimelineBuilder(
        context.soccfg, reps=reps, relax_delay=0.0, reps_innermost=True
    )
    # Coarse frequency spacing can be asymmetric when the initial point is off-center.
    freq = freqs[0] if len(freqs) == 1 else builder.add_table_sweep("freq", freqs)
    gain = gains[0] if len(freqs) == 1 else builder.add_table_sweep("gain", gains)
    readout = PulseReadout(
        "readout",
        cfg.readout,
        ro_length=length,
        length=resized_pulse_length(cfg.readout, length),
        freq=freq,
        gain=gain,
    )
    builder.emit(Pulse("qub_pulse", cfg.qub_pulse))
    for _ in range(5):
        builder.emit(readout)
        builder.delay_by_timeline()
        builder.delay_auto()
    return builder.build()


def _sigma(reps: int) -> float:
    """Scale the per-point ln(r²) noise bound from 2,000 five-read blocks."""
    return 0.055 * np.sqrt(2000 / reps)


def _scores(sums: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return linear r² values with invalid scores replaced by NaN."""
    scored = score_readout_tuning(sums)
    return np.where(scored.valid, scored.r2, np.nan)


def _result_view(
    cfg: ReadoutTuneAutoCfg, result: ReadoutTuneAutoResult
) -> AutoSearchView:
    """Rebuild the same terminal view for Run, Analyze and the GUI summary."""
    return recorded_search_view(
        result,
        kind="chain_r2",
        space=search_space(cfg.freq, cfg.gain, cfg.length, cfg.kappa),
        scores=_scores(result.sums),
        confirmation=SearchConfirmation(
            result.confirm_sums, _scores, _sigma(cfg.confirm_reps)
        ),
        max_iterations=cfg.max_iterations,
    )


def _search_figure(plots: Plots, name: str) -> Callable[[AutoSearchView], None]:
    """Create the four panels and return an owner-thread update for one search view."""
    fig, _ = plots.subplots(2, 2, num=name, figsize=(12, 9))
    fig.set_layout_engine("none")
    freq_gain, iterations, freq_length, gain_length = fig.axes
    colorbar = fig.add_axes((0.90, 0.19, 0.015, 0.68))
    axes = AutoSearchAxes(freq_gain, freq_length, gain_length, iterations, colorbar)
    fig.subplots_adjust(
        left=0.075, right=0.85, bottom=0.14, top=0.87, wspace=0.28, hspace=0.36
    )
    freq_gain.set(xlabel="Readout frequency (MHz)", ylabel="Readout gain (a.u.)")
    freq_length.set(xlabel="Readout frequency (MHz)", ylabel="Readout length (µs)")
    gain_length.set(xlabel="Readout gain (a.u.)", ylabel="Readout length (µs)")
    iterations.set(xlabel="Iteration (0 = coarse look)", ylabel="Consecutive-read r²")
    colorbar.set_ylabel("Consecutive-read r²")
    fig.suptitle("Readout auto tuning", y=0.98)
    notes = fig.text(0.5, 0.935, "", ha="center", fontsize=10)

    @plots.on_plot_thread
    def update(view: AutoSearchView) -> tuple[Artist, ...]:
        """Redraw the panels and replace the legend and labels with the visible ones."""
        notes.set_text(" · ".join(auto_search_notes(view)))
        for legend in tuple(fig.legends):
            legend.remove()
        handles = draw_auto_search(axes, view)
        if handles:
            fig.legend(
                handles=handles, loc="lower center", ncols=2, fontsize=10, frameon=False
            )
        return (fig,)

    def show(view: AutoSearchView) -> None:
        """Paint the first frame before showing it, then refresh it in place."""
        nonlocal shown
        update(view)
        if not shown:
            fig.show()
            shown = True

    shown = False
    return show
