"""Measure read-pair correlations across a wait without a qubit drive."""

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

from zcu_lab.v2.chain.t1.core import ReadoutChainT1Analysis
from zcu_lab.v2.support.readout_chain_t1 import T1Sampling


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
        description="Set Wait before each read pair › Stop (µs), about 5 times the expected T1. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Set Wait before each read pair › Expts (count), endpoints included. Null is invalid.",
    )
    sampling: T1Sampling | None | Keep = Field(
        KEEP,
        description="Set Sampling: linear spaces waits evenly; decay concentrates points early. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (count), the cycles per wait per round. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), the number of acquisitions to pool at each wait. Null is invalid.",
    )


class ReadoutChainT1Report(RecipeReport):
    """Report the same fit shown by Analyze and whether confirmed items were written."""

    analysis: ReadoutChainT1Analysis | None = Field(
        description="Primary Readout-chain T1 analysis; null if Analyze did not produce a result.",
    )


@recipe(
    "readout_chain_t1",
    description="Measure read-pair correlations across a wait, without a qubit drive.",
)
async def readout_chain_t1(
    session: RecipeSession, inputs: ReadoutChainT1Inputs
) -> ReadoutChainT1Report:
    """Sweep the wait in cycles of eight wait–read–read segments without a qubit drive.

    Omitted fields keep Form values; explicit null passes to the field owner.
    Points → Expts sets the number of waits. Invalid Form values stop before
    acquisition. Analyze reports T1 in µs and thermal populations as fractions,
    with standard errors. Write only confirmed proposals. Save the 49 sums
    and their counts even if analysis has no result.
    """
    tab = session.open_tab(
        "chain/t1", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.set("delay.stop", inputs.max_delay_us)
    tab.set("delay.n", inputs.points)
    tab.set("sampling", inputs.sampling)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutChainT1Analysis)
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


DEFINITION = readout_chain_t1
