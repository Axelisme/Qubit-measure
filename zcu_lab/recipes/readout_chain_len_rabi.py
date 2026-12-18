"""Calibrate pulse lengths with consecutive read pairs and no equilibrium reset."""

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

from zcu_lab.v2.chain.len_rabi.core import ReadoutChainLenRabiAnalysis


class ReadoutChainLenRabiInputs(RecipeInputs):
    """Set drive, readout and length sweep, or keep the Form values."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select the single-tone Readout module. Omit to keep Form. Null is invalid.",
    )
    drive_ref: str | None | Keep = Field(
        KEEP,
        description="Select the Rabi Pulse module. Omit to keep Form. Null is invalid.",
    )
    frequency_mhz: float | None | Keep = Field(
        KEEP,
        description="Rabi Pulse carrier (MHz). Omit to keep Form. Null is invalid.",
    )
    gain: float | None | Keep = Field(
        KEEP,
        description="Fixed Rabi Pulse gain (full-scale fraction). Omit to keep Form. Null is invalid.",
    )
    max_length_us: float | None | Keep = Field(
        KEEP,
        description="Pulse length › Stop (µs), including both ramps. Omit to keep Form. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Pulse length › Expts (count), endpoints included. Omit to keep Form. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Reps (cycles per length per round). Omit to keep Form. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Rounds (acquisition count). Omit to keep Form. Null is invalid.",
    )


class ReadoutChainLenRabiReport(RecipeReport):
    """Analyze result and whether confirmed calibrations were written."""

    analysis: ReadoutChainLenRabiAnalysis | None = Field(
        description="Primary fit; null if Analyze returned no result."
    )


@recipe(
    "readout_chain_len_rabi",
    description="Sweep pulse length using consecutive read pairs and fit π and π/2 lengths.",
)
async def readout_chain_len_rabi(
    session: RecipeSession,
    inputs: ReadoutChainLenRabiInputs,
) -> ReadoutChainLenRabiReport:
    """Sweep drive length at fixed gain in eight drive–read–read segments per cycle.

    Omitted fields keep Form values; null clears the corresponding field.
    Points → Expts sets the number of lengths. Invalid Form values stop before
    acquisition. Run accepts const and flat_top drives. Analyze estimates π and
    π/2 length and Rabi frequency with standard errors. Apply only confirmed
    calibrations. Save the read-pair sums and counts even if Analyze has no result.
    """
    tab = session.open_tab(
        "chain/len_rabi", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.select("qub_pulse", inputs.drive_ref)
    if not isinstance(inputs.frequency_mhz, Keep) or not isinstance(inputs.gain, Keep):
        tab.command("qub_pulse", "to_inline")
    tab.set("qub_pulse.freq", inputs.frequency_mhz)
    tab.set("qub_pulse.gain", inputs.gain)
    tab.set("length.stop", inputs.max_length_us)
    tab.set("length.n", inputs.points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutChainLenRabiAnalysis)
        if analyzed.result is None:
            return ReadoutChainLenRabiReport(
                analysis=None, analysis_failure=analyzed.reason, writeback_applied=False
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)
        return ReadoutChainLenRabiReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_chain_len_rabi
