"""Wide absolute-frequency survey with static analysis and optional writeback."""

from typing import Annotated

from pydantic import AfterValidator, Field
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    Overrides,
    RecipeInputs,
    RecipeReport,
    RecipeSession,
    ReuseTabId,
    SingleTarget,
    recipe,
)

from zcu_lab.recipes.mux_helpers import ToneRangeInputs
from zcu_lab.v2.onetone.range_find.core import (
    RangeFindGateValue,
    RangeFindOptions,
    RangeFindSummary,
)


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
        description="Up to 64 distinct nonblank, comma-free names in ascending RF order. Use [] to skip naming."
    )
    min_snr: RangeFindGateValue | Keep = Field(
        KEEP,
        description="Set Analyze › Min SNR (a.u.), prominence / noise; omit to keep (initially 8).",
    )
    max_fwhm: RangeFindGateValue | Keep = Field(
        KEEP, description="Set Analyze › Max FWHM (MHz); omit to keep (initially 25)."
    )
    min_separation: RangeFindGateValue | Keep = Field(
        KEEP,
        description="Set Analyze › Min separation (MHz); omit to keep (initially 1).",
    )
    reps: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        KEEP,
        description="Set Reps (count), shots per frequency per round; omit to retain it, or pass null to the Form.",
    )
    rounds: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), sweeps to average; omit to keep; null goes to the Form.",
    )


class OnetoneRangeFindReport(RecipeReport):
    """Range-find summary and writeback outcome.

    summary is the owner result, or None when the child analysis was cancelled.
    """

    summary: RangeFindSummary | None


@recipe(
    "onetone_range_find",
    description="Survey absolute MHz bounds, report dip candidates and rejections, and ask before writing named frequencies.",
)
async def onetone_range_find(
    session: RecipeSession, inputs: OnetoneRangeFindInputs
) -> OnetoneRangeFindReport:
    """Sweep absolute RF in MHz (n → freq.expts), analyze once, then save.

    Omitted reps, rounds and gates keep current values. Null reps or rounds
    clear the Form; unresolved fields fail Run readiness after overrides.
    Names (possibly empty) and gates only affect Analyze. Ask about writeback
    only for named dips. Report child analysis cancellation without a summary.
    Analysis exceptions and root cancellation propagate; once Run returns,
    save the acquired data and any completed analysis even if Analyze fails.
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
    with tab.save_on_exit():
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
        summary = analysis.result
        if summary is None:
            return OnetoneRangeFindReport(
                summary=None, analysis_failure=analysis.reason
            )

        applied = False
        if summary.resonators:
            answer = await tab.ask_writeback(stage="primary")
            if answer.accepted:
                receipt = tab.accept_writeback(answer.selections)
                receipt.raise_for_error()
                applied = bool(receipt.items)

        return OnetoneRangeFindReport(summary=summary, writeback_applied=applied)


DEFINITION = onetone_range_find
