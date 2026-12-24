"""Map the transitions from gg, ge, eg and ee over the coupler bias and calibrate the coupler's flux."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    Overrides,
    RecipeInputs,
    RecipeReport,
    RecipeSession,
    ReuseTabId,
    recipe,
    report_number,
)

from zcu_lab.recipes.flux_align_helpers import HalfGuess, IntegerGuess
from zcu_lab.recipes.two_qubit_helpers import TwoQubitTarget, apply_selected_writeback
from zcu_lab.v2.support.flux_alignment import FluxLines

MISSING_GUESS = (
    "No alignment without both guesses: give them, or calibrate the coupler's flux"
)


class ConditionalSpectroscopyFluxDepInputs(RecipeInputs):
    """Scan inputs shared by both variants. Overrides apply after named edits."""

    target: TwoQubitTarget | None = Field(
        default=None,
        description="Position bindings for this Reset, including coupler. Omitted or null positions keep the current aliases.",
    )
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    gain_scale: float | None | Keep = Field(
        KEEP,
        description="Form Gain scale: multiplies both CZ gains for the probe.",
    )
    dc_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Start and Stop of Form Coupler bias in dc_unit, 0.001 for 1 mA in A; needs dc_unit. The source stays at Stop after the Run. Null clears both.",
    )
    dc_unit: Literal["A", "V", "native"] | None | Keep = Field(
        KEEP,
        description="Form DC source unit. It must match the source's mode; values are not converted. Null is refused with dc_range.",
    )
    dc_points: int | None | Keep = Field(
        KEEP, description="Expts (count) under Form Coupler bias."
    )
    frequency_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Start and Stop (MHz) of Form Common probe RF frequency. Reset leaves them blank, so supply them. Null clears both.",
    )
    frequency_points: int | None | Keep = Field(
        KEEP, description="Expts (count) under Form Common probe RF frequency."
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Form Reps (count): shots per frequency and prepared state (heralded: X mask) in one round at each bias.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Form Rounds (count): how many times to repeat the RF scan at each bias.",
    )
    integer_guess: IntegerGuess = KEEP
    half_guess: HalfGuess = KEEP

    @model_validator(mode="after")
    def require_unit(self) -> Self:
        """Reject bias endpoints without the unit they are written in."""
        if isinstance(self.dc_range, list) and not isinstance(self.dc_unit, str):
            raise ValueError("dc_range needs dc_unit")
        return self


class ConditionalSpectroscopyFluxDepReport(RecipeReport):
    """The coupler's integer and half flux, or why there are none."""

    flux_half: float | None = Field(
        default=None,
        description="Coupler bias at half flux in dc_unit; null means none was found.",
    )
    flux_integer: float | None = Field(
        default=None,
        description="Coupler bias at integer flux in dc_unit; null means none was found.",
    )
    flux_period: float | None = Field(
        default=None,
        description="Flux period in dc_unit, twice the distance between the two; null means none was found.",
    )
    alignment_failure: str | None = Field(
        default=None,
        description="Why there is no integer and half flux, including a missing guess; null when both were found. The data is saved, so repeat only the analysis with other guesses.",
    )


@recipe(
    "two_qubit_conditional_spectroscopy_flux_dep",
    description="Map the spectra from gg, ge, eg and ee over the coupler bias, find the coupler's integer and half flux, ask before selected writeback and save. Leaves the coupler source at the last bias.",
)
async def two_qubit_conditional_spectroscopy_flux_dep(
    session: RecipeSession, inputs: ConditionalSpectroscopyFluxDepInputs
) -> ConditionalSpectroscopyFluxDepReport:
    """Repeat the four-state probe scan at each coupler bias and align the maps.

    See [Read the figures](../v2/two_qubit/conditional_spectroscopy_flux_dep/guide.md#read-the-figures).
    The Run leaves the coupler source at the last bias, so note its value first.
    Omission keeps the Reset value. A null range clears both endpoints; other
    nulls go to the Form, but dc_range needs a unit. Use overrides for the gate,
    reset and source. Ask about the coupler's flux calibration only if both
    fluxes are found. Save after a completed Run, even if analysis fails.
    """
    tab = session.open_tab(
        "two_qubit/conditional_spectroscopy_flux_dep",
        target=inputs.target.aliases() if inputs.target is not None else None,
        reuse=inputs.reuse_tab_id,
    )
    tab.set("gain_scale", inputs.gain_scale)
    tab.set("dc_unit", inputs.dc_unit)
    if inputs.dc_range is None:
        tab.set("dc.start", None)
        tab.set("dc.stop", None)
    elif not isinstance(inputs.dc_range, Keep):
        start, stop = inputs.dc_range
        tab.set("dc.start", start)
        tab.set("dc.stop", stop)
    tab.set("dc.n", inputs.dc_points)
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

    await tab.run()
    with tab.save_on_exit():
        analysis = await tab.analyze(
            "primary",
            result=FluxLines,
            updates={
                "integer_guess": inputs.integer_guess,
                "half_guess": inputs.half_guess,
            },
        )
        found = analysis.result
        if found is None:
            return ConditionalSpectroscopyFluxDepReport(
                analysis_failure=analysis.reason
            )
        if found.lines is None:
            # The analysis names no failure when a guess was missing.
            return ConditionalSpectroscopyFluxDepReport(
                alignment_failure=found.failure or MISSING_GUESS
            )

        decision = await tab.ask_writeback(stage="primary")
        applied = apply_selected_writeback(tab, decision)

        return ConditionalSpectroscopyFluxDepReport(
            flux_half=report_number(found.lines.flux_half),
            flux_integer=report_number(found.lines.flux_int),
            flux_period=report_number(found.lines.flux_period),
            writeback_applied=applied,
        )


DEFINITION = two_qubit_conditional_spectroscopy_flux_dep
