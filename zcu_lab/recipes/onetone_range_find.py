"""Wide absolute-frequency survey with static analysis and optional writeback."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field
from zcu_tools.analysis.dips import SurveyDip
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    Overrides,
    RecipeInputs,
    RecipeSession,
    ReuseTabId,
    SingleTarget,
    recipe,
)
from zcu_tools.mcp.measure.session import GuiRpcError

from zcu_lab.v2.onetone.range_find.core import (
    RangeFindGates,
    RangeFindOptions,
    RangeFindSummary,
    RejectedDipSummary,
    ResonatorDip,
)

from .mux_helpers import ToneRangeInputs

type _PositiveGate = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]


class OnetoneRangeFindInputs(RecipeInputs):
    """Absolute MHz endpoints, names in frequency order and optional dip gates.

    Omitted gates keep the analysis owner's values. Supplied gates must be
    positive finite numbers and do not change the acquisition grid.
    """

    target: Annotated[
        SingleTarget,
        Field(
            description="Resonator binding for the survey readout; omit or pass null to keep the current alias."
        ),
    ]
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    freq: ToneRangeInputs = Field(
        description="Set Readout RF frequency › Start and Stop (MHz) to absolute RF endpoints, not mixer offsets."
    )
    n: int = Field(
        strict=True,
        ge=2,
        description="Set Readout RF frequency › Expts (count); use at least 11 samples for dip selection.",
    )
    resonators: Annotated[
        list[str], AfterValidator(RangeFindOptions.unique_nonblank_names)
    ] = Field(
        description="Unique, nonblank, comma-free names in ascending RF order. Use [] for no writeback."
    )
    min_snr: _PositiveGate | Keep = Field(
        KEEP, description="Minimum prominence/noise ratio; omit to keep (initially 8)."
    )
    max_fwhm: _PositiveGate | Keep = Field(
        KEEP, description="Maximum dip width (MHz); omit to keep (initially 25)."
    )
    min_separation: _PositiveGate | Keep = Field(
        KEEP, description="Minimum dip spacing (MHz); omit to keep (initially 1)."
    )
    reps: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        KEEP,
        description="Set Reps (count), shots per frequency per round; omit to retain it, or pass null to the Form.",
    )
    rounds: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), sweeps to average; omit to keep; null goes to the Form.",
    )


class OnetoneRangeFindReport(BaseModel):
    """The owner summary and writeback outcome; failed analysis has no summary."""

    resonators: tuple[ResonatorDip, ...] = Field(
        default=(), description="Named dips in ascending RF order (MHz)."
    )
    unnamed: tuple[SurveyDip, ...] = Field(
        default=(), description="Up to ten passing dips without names."
    )
    unnamed_omitted: int = Field(default=0, description="Unlisted passing dips.")
    rejected: tuple[RejectedDipSummary, ...] = Field(
        default=(),
        description="Up to three dips per failed gate, with value and limit.",
    )
    edges: tuple[Literal["low", "high"], ...] = Field(
        default=(), description="Scan ends where a dip may lie beyond the window."
    )
    unused_names: tuple[str, ...] = Field(
        default=(), description="Names left unmatched by passing dips."
    )
    gates: RangeFindGates | None = Field(
        default=None, description="Applied gates; null when no summary is available."
    )
    identity_diagnostic: str | None = Field(
        default=None, description="Owner warning about uncertain dip/name pairing."
    )
    writeback_applied: bool = Field(
        default=False, description="Whether the owner confirmed a selected writeback."
    )
    analysis_failure: str | None = Field(
        default=None, description="Owner analysis failure or cancellation reason."
    )


@recipe(
    "onetone_range_find",
    description="Survey absolute MHz bounds, report dip candidates and rejections, and ask before writing named frequencies.",
)
async def onetone_range_find(
    session: RecipeSession, inputs: OnetoneRangeFindInputs
) -> OnetoneRangeFindReport:
    """Acquire the requested RF sweep, analyze once, then save raw and artifacts.

    Missing Form values stop before Run. The names (possibly empty) and gates
    update only analysis. Ask about selected frequency writeback only when
    the summary has named dips. A failed or child-cancelled analysis returns
    its reason without writeback. Other recipe errors and root cancellation
    propagate. Save once after Run even if analysis fails.
    """
    tab = session.open_tab(
        "onetone/range_find",
        target={"resonator": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.set("freq.start", inputs.freq.start)
    tab.set("freq.stop", inputs.freq.stop)
    tab.set("freq.n", inputs.n)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    try:
        try:
            analysis = await tab.analyze(
                "primary",
                result=RangeFindSummary,
                updates={
                    "resonators": ", ".join(inputs.resonators),
                    "min_snr": inputs.min_snr,
                    "max_fwhm": inputs.max_fwhm,
                    "min_separation": inputs.min_separation,
                },
            )
        except GuiRpcError as error:
            if error.reason != "operation_failed":
                raise
            return OnetoneRangeFindReport(analysis_failure=error.message)

        summary = analysis.result
        if summary is None:
            return OnetoneRangeFindReport(analysis_failure=analysis.reason)

        applied = False
        if summary.resonators:
            answer = await tab.ask_writeback(stage="primary")
            if answer.accepted:
                receipt = tab.accept_writeback(answer.items)
                receipt.raise_for_error()
                applied = bool(receipt.items)

        return OnetoneRangeFindReport(
            resonators=summary.resonators,
            unnamed=summary.unnamed,
            unnamed_omitted=summary.unnamed_omitted,
            rejected=summary.rejected,
            edges=summary.edges,
            unused_names=summary.unused_names,
            gates=summary.gates,
            identity_diagnostic=summary.identity_diagnostic,
            writeback_applied=applied,
        )
    finally:
        tab.save()


DEFINITION = onetone_range_find
