"""Measure refocused coherence with consecutive read pairs and no equilibrium reset."""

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

from zcu_lab.v2.chain.t2echo.core import ReadoutChainT2EchoAnalysis


class ReadoutChainT2EchoInputs(RecipeInputs):
    """Select π and π/2 pulses, readout and delay sweep, or keep the Form values."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP, description="Select single-tone Readout; null fails at module selection."
    )
    pi_ref: str | None | Keep = Field(
        KEEP, description="Select Pi Pulse; null fails at module selection."
    )
    pi2_ref: str | None | Keep = Field(
        KEEP, description="Select Pi/2 Pulse; null fails at module selection."
    )
    max_delay_us: float | None | Keep = Field(
        KEEP,
        description="Set Total echo delay › Stop (µs); null fails at Run readiness.",
    )
    detune_ratio: float | None | Keep = Field(
        KEEP,
        description="Set Detune ratio (fringes/step); null fails at Run readiness.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Set Free-evolution delay › Expts (count), including endpoints.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (cycles per delay per round); null fails at Run readiness.",
    )
    rounds: int | None | Keep = Field(
        KEEP, description="Set Rounds (count); null fails at Run readiness."
    )


class ReadoutChainT2EchoReport(RecipeReport):
    """Echo fit and whether the confirmed calibration was written."""

    analysis: ReadoutChainT2EchoAnalysis | None = Field(
        description="Primary fit; null if Analyze returned no result."
    )


@recipe(
    "readout_chain_t2echo",
    description="Measure T2 echo using consecutive read pairs.",
)
async def readout_chain_t2echo(
    session: RecipeSession, inputs: ReadoutChainT2EchoInputs
) -> ReadoutChainT2EchoReport:
    """Sweep π/2–half delay–π–half delay–π/2–read–read in eight-segment cycles.

    Omitted fields keep Form values; null fails as described by the input fields.
    Points → Expts sets the number of delays. Invalid Form values stop before
    acquisition. Analyze returns T2 echo in µs with its standard error
    using the saved phase ramp. Apply only confirmed proposals; save the read-pair
    sums and counts even if Analyze has no result.
    """
    tab = session.open_tab(
        "chain/t2echo", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.select("pi_pulse", inputs.pi_ref)
    tab.select("pi2_pulse", inputs.pi2_ref)
    tab.set("delay.stop", inputs.max_delay_us)
    tab.set("delay.n", inputs.points)
    tab.set("detune_ratio", inputs.detune_ratio)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutChainT2EchoAnalysis)
        if analyzed.result is None:
            return ReadoutChainT2EchoReport(
                analysis=None, analysis_failure=analyzed.reason, writeback_applied=False
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)
        return ReadoutChainT2EchoReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_chain_t2echo
