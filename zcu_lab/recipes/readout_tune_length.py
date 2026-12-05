"""Sweep the ADC window and readout pulse together at fixed gain and frequency."""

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

from zcu_lab.v2.readout_tune_length.core import ReadoutTuneLengthAnalysis


class ReadoutTuneLengthInputs(RecipeInputs):
    """Set the ADC window length sweep and fixed readout settings for one qubit."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    x_ref: str | None | Keep = Field(
        KEEP,
        description="Select the X pulse library module. The pulse need not be calibrated. Null is invalid.",
    )
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select the single-tone Readout module library key. Null is invalid.",
    )
    length_start_us: float | None | Keep = Field(
        KEEP,
        description="Set Length start (µs), the first ADC window in the log sweep. Null is invalid.",
    )
    length_stop_us: float | None | Keep = Field(
        KEEP,
        description="Set Length stop (µs), the last ADC window in the log sweep. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Set Length points, the number of sweep cells (at least 31). Null is invalid.",
    )
    readout_gain: float | None | Keep = Field(
        KEEP,
        description="Set Readout gain (a.u.) for all length cells. Null is invalid.",
    )
    readout_freq_mhz: float | None | Keep = Field(
        KEEP,
        description="Set Readout frequency (MHz) for all length cells. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps, the number of five-read blocks per cell per round. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds, the number of acquisition rounds per cell. Null is invalid.",
    )


class ReadoutTuneLengthReport(RecipeReport):
    """Return the Analyze selection and say whether confirmed writeback was applied."""

    analysis: ReadoutTuneLengthAnalysis | None = Field(
        description="Selected ADC window length (µs), r² and sweep coverage; null if Analyze produced no result.",
    )


@recipe(
    "readout_tune_length",
    description="Sweep the ADC window and readout pulse together at fixed gain and frequency. Pick by consecutive-read repeatability and review writeback.",
)
async def readout_tune_length(
    session: RecipeSession, inputs: ReadoutTuneLengthInputs
) -> ReadoutTuneLengthReport:
    """Play X then five reads per block and pick by smoothed r².

    Omitted optional fields retain Form values; explicit null passes to the
    field owner. Points sets the sweep count. Overrides run last and invalid
    Form values stop acquisition. Propose only the window and pulse lengths
    for the point's readout captured at Run time, keeping that module's margin.
    Leave any shared waveform unchanged. An asset-backed arbitrary waveform
    on the point's module prevents a proposal, not analysis of a valid sweep.
    Apply confirmed items only. Save after Run even if analysis is cancelled.
    """
    tab = session.open_tab(
        "readout_tune_length",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("qub_pulse", inputs.x_ref)
    tab.select("readout", inputs.readout_ref)
    tab.set("length_start", inputs.length_start_us)
    tab.set("length_stop", inputs.length_stop_us)
    tab.set("length_expts", inputs.points)
    tab.set("readout_gain", inputs.readout_gain)
    tab.set("readout_freq", inputs.readout_freq_mhz)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    try:
        analyzed = await tab.analyze("primary", result=ReadoutTuneLengthAnalysis)
        if analyzed.result is None:
            return ReadoutTuneLengthReport(
                analysis=None, analysis_failure=analyzed.reason
            )

        writeback_applied = False
        if analyzed.result.selection.index is not None:
            decision = await tab.ask_writeback(stage="primary")
            if decision.accepted:
                receipt = tab.accept_writeback(decision.selections)
                receipt.raise_for_error()
                writeback_applied = bool(receipt.items)
        return ReadoutTuneLengthReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )
    finally:
        tab.save()


DEFINITION = readout_tune_length
