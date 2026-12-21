"""Find the 180° conditional phase frequency with a mux herald on every shot."""

from zcu_tools.mcp.measure.recipe_api import Keep, RecipeSession, recipe, report_number

from zcu_lab.recipes.two_qubit_conditional_phase import (
    ConditionalPhaseInputs,
    ConditionalPhaseReport,
)
from zcu_lab.recipes.two_qubit_helpers import apply_selected_writeback
from zcu_lab.v2.two_qubit.conditional_phase_heralded import ConditionalPhaseAnalysis


@recipe(
    "two_qubit_conditional_phase_heralded",
    description="Scan the common CZ frequency after a mux herald and X mask, review the frequency of 180° conditional phase per CZ for writeback and save. Save even if there is none.",
)
async def two_qubit_conditional_phase_heralded(
    session: RecipeSession, inputs: ConditionalPhaseInputs
) -> ConditionalPhaseReport:
    """Scan the CZ frequency with a mux herald and use all four prepared states.

    See [Read the figures](../v2/two_qubit/conditional_phase_heralded/guide.md#read-the-figures).
    Set ramsey_role (Form target), positive gate_count values, frequency_range
    in MHz and frequency_points (frequency.n → Expts). Omission keeps the Reset
    value. Null frequency_range clears both endpoints; other nulls go to the Form.
    Use overrides for the gate and an ordinary reset before the herald.
    Ask for selected Primary writeback only when there is a 180° frequency.
    Save after a completed Run, even if analysis fails.
    """
    tab = session.open_tab(
        "two_qubit/conditional_phase_heralded",
        target=inputs.target.aliases() if inputs.target is not None else None,
        reuse=inputs.reuse_tab_id,
    )
    tab.set("target", inputs.ramsey_role)
    tab.set("gate_count", inputs.gate_count)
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
        analysis = await tab.analyze("primary", result=ConditionalPhaseAnalysis)
        if analysis.result is None:
            return ConditionalPhaseReport(analysis_failure=analysis.reason)

        crossing = analysis.result
        applied = False
        if crossing.frequency_mhz is not None:
            decision = await tab.ask_writeback(stage="primary")
            applied = apply_selected_writeback(tab, decision)

        return ConditionalPhaseReport(
            frequency_mhz=report_number(crossing.frequency_mhz),
            frequency_error_mhz=report_number(crossing.frequency_error_mhz),
            frequency_reason=crossing.frequency_reason,
            distance_deg=report_number(crossing.distance_deg),
            analysis_failure=crossing.frequency_reason,
            writeback_applied=applied,
        )


DEFINITION = two_qubit_conditional_phase_heralded
