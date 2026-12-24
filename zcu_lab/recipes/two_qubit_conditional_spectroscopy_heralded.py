"""Compare the transition frequencies from gg, ge, eg and ee, naming each shot's state by a mux herald."""

from zcu_tools.mcp.measure.recipe_api import Keep, RecipeSession, recipe

from zcu_lab.recipes.two_qubit_conditional_spectroscopy import (
    ConditionalSpectroscopyInputs,
    ConditionalSpectroscopyReport,
)
from zcu_lab.v2.two_qubit.conditional_spectroscopy_heralded import SpectroscopyAnalysis


@recipe(
    "two_qubit_conditional_spectroscopy_heralded",
    description="Scan a two-line probe after a mux herald and X mask, fit one dip per state and save. No writeback.",
)
async def two_qubit_conditional_spectroscopy_heralded(
    session: RecipeSession, inputs: ConditionalSpectroscopyInputs
) -> ConditionalSpectroscopyReport:
    """Scan the common probe RF after a herald and X mask and fit one dip per state.

    See [Sequence and key settings](../v2/two_qubit/conditional_spectroscopy_heralded/guide.md#sequence-and-key-settings).
    The coupler bias is not touched. Omission keeps the Reset value. Null
    frequency_range clears both endpoints; other nulls go to the Form. Use
    overrides for the gate and an ordinary reset before the herald. A state
    without a fit reports its reason. Save after a completed Run, even if
    analysis fails.
    """
    tab = session.open_tab(
        "two_qubit/conditional_spectroscopy_heralded",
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


DEFINITION = two_qubit_conditional_spectroscopy_heralded
