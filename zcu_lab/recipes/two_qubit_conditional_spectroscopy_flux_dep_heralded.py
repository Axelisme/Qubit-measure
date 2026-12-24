"""Map the transitions from gg, ge, eg and ee over the coupler bias, naming each shot's state by a mux herald."""

from zcu_tools.mcp.measure.recipe_api import Keep, RecipeSession, recipe, report_number

from zcu_lab.recipes.two_qubit_conditional_spectroscopy_flux_dep import (
    MISSING_GUESS,
    ConditionalSpectroscopyFluxDepInputs,
    ConditionalSpectroscopyFluxDepReport,
)
from zcu_lab.recipes.two_qubit_helpers import apply_selected_writeback
from zcu_lab.v2.support.flux_alignment import FluxLines


@recipe(
    "two_qubit_conditional_spectroscopy_flux_dep_heralded",
    description="Map the spectra from gg, ge, eg and ee over the coupler bias after a mux herald and X mask, find the coupler's integer and half flux, ask before selected writeback and save. Leaves the coupler source at the last bias.",
)
async def two_qubit_conditional_spectroscopy_flux_dep_heralded(
    session: RecipeSession, inputs: ConditionalSpectroscopyFluxDepInputs
) -> ConditionalSpectroscopyFluxDepReport:
    """Repeat the heralded probe scan at each coupler bias and align the maps.

    See [Sequence and key settings](../v2/two_qubit/conditional_spectroscopy_flux_dep_heralded/guide.md#sequence-and-key-settings).
    The Run leaves the coupler source at the last bias, so note its value first.
    Omission keeps the Reset value. A null range clears both endpoints; other
    nulls go to the Form, but dc_range needs a unit. Use overrides for the gate,
    an ordinary reset before the herald, and the source. Ask about the coupler's
    flux calibration only if both fluxes are found. Save after a completed Run,
    even if analysis fails.
    """
    tab = session.open_tab(
        "two_qubit/conditional_spectroscopy_flux_dep_heralded",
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


DEFINITION = two_qubit_conditional_spectroscopy_flux_dep_heralded
