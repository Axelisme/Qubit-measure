"""Calibrate drive gain with consecutive read pairs and no equilibrium reset."""

from typing import Annotated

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

from zcu_lab.v2.chain.amp_rabi.core import ReadoutChainAmpRabiAnalysis


class ReadoutChainAmpRabiInputs(RecipeInputs):
    """Set drive, readout and gain sweep, or keep the Form values."""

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
    pulse_length_us: float | None | Keep = Field(
        KEEP,
        description="Fixed Rabi Pulse length (µs). Omit to keep Form. Null is invalid.",
    )
    gain_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Two gain endpoints (full-scale fractions). Omit to keep Form. Null is invalid.",
    )
    points: int | None | Keep = Field(
        KEEP,
        description="Number of gains (count), endpoints included. Omit to keep Form. Null is invalid.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Reps (cycles per gain per round). Omit to keep Form. Null is invalid.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Rounds (acquisition count). Omit to keep Form. Null is invalid.",
    )


class ReadoutChainAmpRabiReport(RecipeReport):
    """Analyze result and whether confirmed gain proposals were written."""

    analysis: ReadoutChainAmpRabiAnalysis | None = Field(
        description="Primary fit; null if Analyze returned no result."
    )


@recipe(
    "readout_chain_amp_rabi",
    description="Sweep gain using consecutive read pairs and fit π and π/2 gains.",
)
async def readout_chain_amp_rabi(
    session: RecipeSession,
    inputs: ReadoutChainAmpRabiInputs,
) -> ReadoutChainAmpRabiReport:
    """Sweep drive gain at fixed length in eight drive–read–read segments per cycle.

    Omitted fields keep Form values; null clears the corresponding field.
    Points → Expts sets the number of gains. Invalid Form values stop before
    acquisition. Analyze estimates π and π/2 gain with standard errors. Apply
    only confirmed calibrations. Save the read-pair sums and term counts even
    if Analyze has no result.
    """
    tab = session.open_tab(
        "chain/amp_rabi", target={"qubit": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.select("readout", inputs.readout_ref)
    tab.select("qub_pulse", inputs.drive_ref)
    if not isinstance(inputs.frequency_mhz, Keep) or not isinstance(
        inputs.pulse_length_us, Keep
    ):
        tab.command("qub_pulse", "to_inline")
    if not isinstance(inputs.pulse_length_us, Keep):
        tab.command("qub_pulse.waveform", "to_inline")
    tab.set("qub_pulse.freq", inputs.frequency_mhz)
    tab.set("qub_pulse.waveform.length", inputs.pulse_length_us)
    if inputs.gain_range is None:
        tab.set("gain.start", None)
        tab.set("gain.stop", None)
    elif not isinstance(inputs.gain_range, Keep):
        tab.set("gain.start", inputs.gain_range[0])
        tab.set("gain.stop", inputs.gain_range[1])
    tab.set("gain.n", inputs.points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analyzed = await tab.analyze("primary", result=ReadoutChainAmpRabiAnalysis)
        if analyzed.result is None:
            return ReadoutChainAmpRabiReport(
                analysis=None, analysis_failure=analyzed.reason, writeback_applied=False
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)
        return ReadoutChainAmpRabiReport(
            analysis=analyzed.result, writeback_applied=writeback_applied
        )


DEFINITION = readout_chain_amp_rabi
