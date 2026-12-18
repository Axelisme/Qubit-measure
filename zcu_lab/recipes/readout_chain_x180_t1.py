"""Measure T1 and X180 flip probability using consecutive read pairs."""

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

from zcu_lab.v2.chain.x180_t1.core import ReadoutChainX180T1Analysis
from zcu_lab.v2.support.readout_chain_t1 import T1Sampling


class ReadoutChainX180T1Inputs(RecipeInputs):
    """Set the X180, readout and wait sweep, or keep the Form values."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select the single-tone Readout module. Omit to keep Form. Null is invalid.",
    )
    pi_ref: str | None | Keep = Field(
        KEEP,
        description="Select the calibrated π pulse. Omit to keep Form. Null is invalid.",
    )
    max_delay_us: float | None | Keep = Field(
        KEEP,
        description="Relaxation delay › Stop (µs). Omit to keep Form. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Relaxation delay › Expts (count), endpoints included. Omit to keep Form. Null is invalid.",
    )
    sampling: T1Sampling | None | Keep = Field(
        KEEP,
        description="Sampling: linear spaces waits; decay favors early waits. Omit to keep Form. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Reps (cycles per wait per round). Omit to keep Form. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Rounds (acquisition count). Omit to keep Form. Null is invalid.",
    )


class ReadoutChainX180T1Report(RecipeReport):
    """Primary fit and whether confirmed T1 proposals were written."""

    analysis: ReadoutChainX180T1Analysis | None = Field(
        description="Primary fit; null if Analyze produced no result."
    )


@recipe(
    "readout_chain_x180_t1",
    description="Fit T1 and X180 flip probability from a pulse–wait–read–read cycle.",
)
async def readout_chain_x180_t1(
    session: RecipeSession, inputs: ReadoutChainX180T1Inputs
) -> ReadoutChainX180T1Report:
    """Sweep the wait after X180 and use both reads per segment to fit relaxation.

    Omitted inputs keep Form values; null passes through to the field owner.
    Points → Expts sets the number of waits. Invalid Form values stop before Run.
    Analyze reports T1 in µs, flip probability and, with f and zero wait, leakage
    as fractions. Write only confirmed T1 proposals; save sums and counts even
    if Analyze produces no result.
    """
    tab = session.open_tab(
        "chain/x180_t1", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.select("pi_pulse", inputs.pi_ref)
    tab.set("delay.stop", inputs.max_delay_us)
    tab.set("delay.n", inputs.points)
    tab.set("sampling", inputs.sampling)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutChainX180T1Analysis)
        if analyzed.result is None:
            return ReadoutChainX180T1Report(
                analysis=None, analysis_failure=analyzed.reason, writeback_applied=False
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)
        return ReadoutChainX180T1Report(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_chain_x180_t1
