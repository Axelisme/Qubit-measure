"""Search readout frequency, gain and length using five-read repeatability."""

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

from zcu_lab.v2.support.auto_search import AutoSearchAnalysis


class ReadoutTuneAutoInputs(RecipeInputs):
    """Set the readout search form for one qubit; omission keeps the form value."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    x_ref: str | None | Keep = Field(
        KEEP, description="Select X pulse by library key. Null is invalid."
    )
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select Readout module by library key. Use const or flat_top. Null is invalid.",
    )
    init_freq_mhz: float | None | Keep = Field(
        KEEP, description="Set Initial frequency (MHz). Null clears the field."
    )
    init_gain: float | None | Keep = Field(
        KEEP, description="Set Initial gain (a.u.). Null clears the field."
    )
    init_length_us: float | None | Keep = Field(
        KEEP, description="Set Initial length (µs). Null clears the field."
    )
    freq_start_mhz: float | None | Keep = Field(
        KEEP, description="Set Readout frequency › Start (MHz). Null is invalid."
    )
    freq_stop_mhz: float | None | Keep = Field(
        KEEP, description="Set Readout frequency › Stop (MHz). Null is invalid."
    )
    gain_start: float | None | Keep = Field(
        KEEP, description="Set Readout gain › Start (a.u.). Null is invalid."
    )
    gain_stop: float | None | Keep = Field(
        KEEP, description="Set Readout gain › Stop (a.u.). Null is invalid."
    )
    length_start_us: float | None | Keep = Field(
        KEEP, description="Set Readout length › Start (µs). Null is invalid."
    )
    length_stop_us: float | None | Keep = Field(
        KEEP, description="Set Readout length › Stop (µs). Null is invalid."
    )
    kappa_mhz: float | None | Keep = Field(
        KEEP,
        description="Set Resonator kappa (MHz), the linewidth that sets the frequency box size. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps, the number of five-read blocks at each search point. Null is invalid.",
    )
    max_iterations: int | None | Keep = Field(
        KEEP,
        description="Set Max iterations, the cap on local search rounds. Null is invalid.",
    )
    confirm_reps: int | None | Keep = Field(
        KEEP,
        description="Set Confirm reps, the number of five-read blocks at the endpoint. Null is invalid.",
    )


class ReadoutTuneAutoReport(RecipeReport):
    """Return the search result and whether confirmed writeback was applied."""

    analysis: AutoSearchAnalysis | None = Field(
        description="Endpoint (MHz, a.u., µs), confirmed r² ± standard error, iterations, points and short labels.",
    )


@recipe(
    "readout_tune_auto",
    description="Search readout frequency, gain and length by consecutive-read repeatability. Confirm the endpoint and review writeback.",
)
async def readout_tune_auto(
    session: RecipeSession, inputs: ReadoutTuneAutoInputs
) -> ReadoutTuneAutoReport:
    """Search the readout settings, then independently measure the endpoint.

    Set the X pulse and readout module by library key. Set continuous bounds
    and optional initial values in MHz, a.u. and µs, and the linewidth in MHz.
    Reps and Confirm reps count five-read blocks per search point and at the
    endpoint, respectively. Max iterations caps the local rounds.

    Omission keeps each Form value. Explicit null goes to the field owner;
    clear all three initials to let the coarse look choose the start. Apply
    overrides last; invalid Form values stop Run. Report the endpoint and its
    confirmed r² ± one standard error, local rounds, points and short labels.
    Only a valid confirmation prompts for writeback, and only accepted items
    are written to the captured readout module. Save the Run even if Analyze
    is cancelled, in which case report the reason instead of a result.
    """
    tab = session.open_tab(
        "chain/ro_optimize/auto",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("qub_pulse", inputs.x_ref)
    tab.select("readout", inputs.readout_ref)
    tab.set("init_freq", inputs.init_freq_mhz)
    tab.set("init_gain", inputs.init_gain)
    tab.set("init_length", inputs.init_length_us)
    tab.set("freq.start", inputs.freq_start_mhz)
    tab.set("freq.stop", inputs.freq_stop_mhz)
    tab.set("gain.start", inputs.gain_start)
    tab.set("gain.stop", inputs.gain_stop)
    tab.set("length.start", inputs.length_start_us)
    tab.set("length.stop", inputs.length_stop_us)
    tab.set("kappa", inputs.kappa_mhz)
    tab.set("reps", inputs.reps)
    tab.set("max_iterations", inputs.max_iterations)
    tab.set("confirm_reps", inputs.confirm_reps)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=AutoSearchAnalysis)
        if analyzed.result is None:
            return ReadoutTuneAutoReport(
                analysis=None, analysis_failure=analyzed.reason
            )

        writeback_applied = False
        if (
            analyzed.result.endpoint is not None
            and analyzed.result.confirmed_score is not None
        ):
            decision = await tab.ask_writeback(stage="primary")
            if decision.accepted:
                receipt = tab.accept_writeback(decision.selections)
                receipt.raise_for_error()
                writeback_applied = bool(receipt.items)
        return ReadoutTuneAutoReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_tune_auto
