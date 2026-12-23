"""Sweep readout frequency and gain at fixed length."""

from pydantic import Field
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

from zcu_lab.v2.chain.ro_optimize.freq_gain.core import ReadoutTuneFreqGainAnalysis


class ReadoutTuneFreqGainInputs(RecipeInputs):
    """Set the frequency and gain sweeps for one qubit."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    x_ref: str | None | Keep = Field(
        KEEP,
        description="Select the X pulse library module. The pulse need not be calibrated. Null is invalid.",
    )
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select Readout by library key for fixed settings. Use const or flat_top. Null is invalid.",
    )
    freq_start_mhz: float | None | Keep = Field(
        KEEP,
        description="Set Readout frequency › Start (MHz), first frequency of the linear sweep. Null is invalid.",
    )
    freq_stop_mhz: float | None | Keep = Field(
        KEEP,
        description="Set Readout frequency › Stop (MHz), last frequency of the linear sweep. Null is invalid.",
    )
    freq_points: int | None | Keep = Field(
        KEEP,
        description="Set Readout frequency › Expts (count), the number of sweep cells. Null is invalid.",
    )
    gain_start: float | None | Keep = Field(
        KEEP,
        description="Set Readout gain (log) › Start (a.u.). Same sign as Stop, nonzero, magnitude ≤ 1. Null is invalid.",
    )
    gain_stop: float | None | Keep = Field(
        KEEP,
        description="Set Readout gain (log) › Stop (a.u.). Same sign as Start, nonzero, magnitude ≤ 1. Null is invalid.",
    )
    gain_points: int | None | Keep = Field(
        KEEP,
        description="Set Readout gain (log) › Expts (count), the number of sweep cells. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps, the number of five-read blocks per cell per round. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds, the number of acquisitions to pool at each cell. Null is invalid.",
    )


class ReadoutTuneFreqGainReport(RecipeReport):
    """Return the Analyze selection and say whether confirmed writeback was applied."""

    analysis: ReadoutTuneFreqGainAnalysis | None = Field(
        description="Selected frequency (MHz), gain (a.u.), r², valid and total cell counts, and boundary notes; null if Analyze produced no result.",
    )


@recipe(
    "readout_tune_freq_gain",
    description="Sweep readout frequency and gain at fixed length. Pick by consecutive-read repeatability and review writeback.",
)
async def readout_tune_freq_gain(
    session: RecipeSession, inputs: ReadoutTuneFreqGainInputs
) -> ReadoutTuneFreqGainReport:
    """Play X then five reads per block and pick by smoothed r².

    Omitted optional fields retain Form values; explicit null passes to the
    field owner. Frequency is linear and gain is logarithmic; freq_points and
    gain_points set their respective Expts (counts). Overrides run last and
    invalid Form values stop acquisition. Propose only the selected frequency
    and gain for the point's readout module. Apply confirmed items only.
    Save after Run even if analysis is cancelled.
    """
    tab = session.open_tab(
        "chain/ro_optimize/freq_gain",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("qub_pulse", inputs.x_ref)
    tab.select("readout", inputs.readout_ref)
    tab.set("freq.start", inputs.freq_start_mhz)
    tab.set("freq.stop", inputs.freq_stop_mhz)
    tab.set("freq.n", inputs.freq_points)
    tab.set("gain.start", inputs.gain_start)
    tab.set("gain.stop", inputs.gain_stop)
    tab.set("gain.expts", inputs.gain_points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutTuneFreqGainAnalysis)
        if analyzed.result is None:
            return ReadoutTuneFreqGainReport(
                analysis=None, analysis_failure=analyzed.reason
            )

        writeback_applied = False
        if analyzed.result.freq is not None:
            decision = await tab.ask_writeback(stage="primary")
            if decision.accepted:
                receipt = tab.accept_writeback(decision.selections)
                receipt.raise_for_error()
                writeback_applied = bool(receipt.items)
        return ReadoutTuneFreqGainReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_tune_freq_gain
