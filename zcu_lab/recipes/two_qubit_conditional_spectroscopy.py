"""Compare the transition frequencies from gg, ge, eg and ee at the present coupler bias."""

from typing import Annotated, Literal

from pydantic import Field
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    Overrides,
    RecipeInputs,
    RecipeReport,
    RecipeSession,
    ReuseTabId,
    recipe,
)

from zcu_lab.recipes.two_qubit_helpers import TwoQubitTarget
from zcu_lab.v2.two_qubit.conditional_spectroscopy import DipFit, SpectroscopyAnalysis


class ConditionalSpectroscopyInputs(RecipeInputs):
    """Scan inputs shared by both variants. Overrides apply after named edits."""

    target: TwoQubitTarget | None = Field(
        default=None,
        description="Position bindings for this Reset. Omitted or null positions keep the current aliases.",
    )
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    gain_scale: float | None | Keep = Field(
        KEEP,
        description="Form Gain scale: multiplies both CZ gains for the probe. Lower it if a dip is split, raise it if a dip is too shallow.",
    )
    frequency_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Start and Stop (MHz) of Form Common probe RF frequency; null clears both.",
    )
    frequency_points: int | None | Keep = Field(
        KEEP, description="Expts (count) under Form Common probe RF frequency."
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Form Reps (count): shots per frequency and prepared state (heralded: X mask) in one round.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Form Rounds (count): how many times to repeat the whole scan.",
    )
    expected_centers: (
        dict[Literal["gg", "ge", "eg", "ee"], float | None] | None | Keep
    ) = Field(
        KEEP,
        description="Analyze Expected center (MHz) per prepared state, for a spectrum with several dips. A state that is null or left out takes its most prominent dip.",
    )


class ConditionalSpectroscopyReport(RecipeReport):
    """The fitted dip of each prepared state; states name Qubit1, then Qubit2."""

    gg: DipFit | None = Field(
        default=None,
        description="Analyze gg: dip center, FWHM and their fit errors (MHz), or the reason for no fit.",
    )
    ge: DipFit | None = Field(default=None, description="Analyze ge, as for gg.")
    eg: DipFit | None = Field(default=None, description="Analyze eg, as for gg.")
    ee: DipFit | None = Field(default=None, description="Analyze ee, as for gg.")


@recipe(
    "two_qubit_conditional_spectroscopy",
    description="Scan a two-line probe from gg, ge, eg and ee, fit one dip per state and save. No writeback.",
)
async def two_qubit_conditional_spectroscopy(
    session: RecipeSession, inputs: ConditionalSpectroscopyInputs
) -> ConditionalSpectroscopyReport:
    """Scan the common probe RF after four preparations and fit one dip for each.

    See [Read the figures](../v2/two_qubit/conditional_spectroscopy/guide.md#read-the-figures).
    The coupler bias is not touched. Omission keeps the Reset value. Null
    frequency_range clears both endpoints; other nulls go to the Form. Use
    overrides for the gate and reset. A state without a fit reports its reason.
    Save after a completed Run, even if analysis fails.
    """
    tab = session.open_tab(
        "two_qubit/conditional_spectroscopy",
        target=inputs.target.aliases() if inputs.target is not None else None,
        reuse=inputs.reuse_tab_id,
    )
    tab.set("gain_scale", inputs.gain_scale)
    if inputs.frequency_range is None:
        tab.set("frequency.start", None)
        tab.set("frequency.stop", None)
    elif not isinstance(inputs.frequency_range, Keep):
        start, stop = inputs.frequency_range
        tab.set("frequency.start", start)
        tab.set("frequency.stop", stop)
    tab.set("frequency.n", inputs.frequency_points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    centers = (
        inputs.expected_centers if isinstance(inputs.expected_centers, dict) else {}
    )
    await tab.run()
    with tab.save_on_exit():
        analysis = await tab.analyze(
            "primary",
            result=SpectroscopyAnalysis,
            updates={
                f"expected_center_{state}": center for state, center in centers.items()
            },
        )
        dips = analysis.result
        if dips is None:
            return ConditionalSpectroscopyReport(analysis_failure=analysis.reason)

        return ConditionalSpectroscopyReport(
            gg=dips.gg, ge=dips.ge, eg=dips.eg, ee=dips.ee
        )


DEFINITION = two_qubit_conditional_spectroscopy
