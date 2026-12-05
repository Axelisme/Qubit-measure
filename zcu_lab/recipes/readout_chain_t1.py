"""Measure g/e relaxation and thermal transitions without a qubit drive."""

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
from zcu_tools.mcp.measure.session import GuiRpcError

from zcu_lab.v2.readout_chain_t1.core import ReadoutChainT1Analysis


class ReadoutChainT1Inputs(RecipeInputs):
    """Set the readout and wait sweep for one qubit, or keep the Form values."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select the single-tone Readout library module. Null is invalid; readout is required.",
    )
    max_delay_us: float | None | Keep = Field(
        KEEP,
        description="Set Wait before each read pair › Stop (µs), about 1.5 times the expected T1. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Set Wait before each read pair › Expts (count), endpoints included. Use ≥31; null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (count), the cycles per wait per round. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), the number of software acquisition rounds. Null is invalid.",
    )


class ReadoutChainT1Report(RecipeReport):
    """Report the same fit shown by Analyze and whether confirmed items were written."""

    analysis: ReadoutChainT1Analysis | None = Field(
        description="Primary T1, thermal fraction, rates and diagnostics; null if analysis did not produce a result.",
    )


@recipe(
    "readout_chain_t1",
    description="Measure T1 and thermal transition rates from repeated read pairs, without a qubit drive.",
)
async def readout_chain_t1(
    session: RecipeSession, inputs: ReadoutChainT1Inputs
) -> ReadoutChainT1Report:
    """Sweep the wait in cycles of eight wait–read–read segments and fit all 90 statistics.

    Open Readout-chain T1 for the qubit. Omitted fields keep Form values;
    explicit null passes to the field owner. Points → Expts sets the sample
    count. Invalid Form values stop before acquisition. Write only confirmed
    proposals; save the completed Run even if analysis has no result.
    """
    tab = session.open_tab(
        "readout_chain_t1", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.set("delay.stop", inputs.max_delay_us)
    tab.set("delay.n", inputs.points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    try:
        try:
            analyzed = await tab.analyze("primary", result=ReadoutChainT1Analysis)
        except GuiRpcError as exc:
            if exc.reason != "operation_failed":
                raise
            return ReadoutChainT1Report(
                analysis=None, analysis_failure=str(exc), writeback_applied=False
            )
        if analyzed.result is None:
            return ReadoutChainT1Report(
                analysis=None, analysis_failure=analyzed.reason, writeback_applied=False
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)
        return ReadoutChainT1Report(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )
    finally:
        tab.save()


DEFINITION = readout_chain_t1
