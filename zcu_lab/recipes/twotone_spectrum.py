"""Qubit drive-frequency sweep, transition fit and reviewed calibration.

Recipe points → expts: scan sample counts map to the GUI sweep Expts field.
"""

from typing import Literal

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
    report_number,
)

from zcu_lab.v2.twotone.freq.gui import TwotoneSpectrumSummary


class TwotoneSpectrumInputs(RecipeInputs):
    """Inputs for twotone spectrum; all units and null policies are declared per
    field."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Readout library key. Sources are chosen by the Form.",
    )
    drive_ref: str | None | Keep = Field(
        KEEP,
        description="Set Probe Pulse to the drive library key; this does not require a calibrated π pulse.",
    )
    use_reset: str | None | Keep = Field(
        KEEP,
        description="Set Reset to the selected module option.",
    )
    center_mhz: float = Field(
        description="Set the midpoint (MHz) of Probe RF frequency › Start and Stop."
    )
    span_mhz: float = Field(
        gt=0,
        description="Set Probe RF frequency › Start and Stop (MHz) to center minus or plus half this span.",
    )
    gain: float | None | Keep = Field(
        KEEP,
        description="Set Probe Pulse › Gain (a.u.) for the whole RF sweep.",
    )
    pulse_length_us: float | None | Keep = Field(
        KEEP,
        description="Set Probe Pulse › Waveform › Length (µs).",
    )
    points: int = Field(
        ge=2,
        description="Set Probe RF frequency › Expts (count), the number of RF settings.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (count), the number of shots per RF point in each round.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), the requested number of averaging passes.",
    )

    model_type: Literal["lor", "sinc"] | None | Keep = Field(
        KEEP,
        description="Set Analyze › Model type to Lorentzian (lor) or sinc.",
    )


class TwotoneSpectrumReport(RecipeReport):
    """Twotone spectrum results and failure reason; cancellation returns no report."""

    frequency_mhz: float | None = Field(
        description="Qubit frequency (MHz); null when not estimable."
    )
    frequency_err_mhz: float | None = Field(
        description="Fit error of Qubit frequency (MHz); null when not estimable."
    )
    linewidth_mhz: float | None = Field(
        description="FWHM (MHz); null when not estimable."
    )
    linewidth_err_mhz: float | None = Field(
        description="Fit error of FWHM (MHz); null when not estimable."
    )


@recipe(
    "twotone_spectrum",
    description="Run one two-tone spectrum and save raw data and Primary analysis.",
)
async def twotone_spectrum(
    session: RecipeSession, inputs: TwotoneSpectrumInputs
) -> TwotoneSpectrumReport:
    """Sweep qubit drive frequency to locate a transition.

    Apply optional reset, a fixed-length/gain qubit pulse, then readout. Primary
    fits the averaged IQ response to estimate transition frequency and
    linewidth. Ask before applying it, then save raw data and analysis.

    points → expts sets the sweep sample count.
    model_type selects the lor/sinc fit. The fitted curve is always shown.
    Omission retains the analysis value; null is passed to its owner.
    Missing Form values stop before acquisition; completed Run data is saved even if analysis fails.
    """
    tab = session.open_tab(
        "twotone/freq",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("readout", inputs.readout_ref)
    tab.select("reset", inputs.use_reset)
    tab.select("qub_pulse", inputs.drive_ref)
    if not isinstance(inputs.gain, Keep) or not isinstance(
        inputs.pulse_length_us, Keep
    ):
        tab.command("qub_pulse", "to_inline")
    if not isinstance(inputs.pulse_length_us, Keep):
        tab.command("qub_pulse.waveform", "to_inline")
    tab.set("freq.start", inputs.center_mhz - inputs.span_mhz / 2)
    tab.set("freq.stop", inputs.center_mhz + inputs.span_mhz / 2)
    tab.set("freq.n", inputs.points)
    tab.set("qub_pulse.gain", inputs.gain)
    tab.set("qub_pulse.waveform.length", inputs.pulse_length_us)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    try:
        analysis = await tab.analyze(
            "primary",
            result=TwotoneSpectrumSummary,
            updates={"model_type": inputs.model_type},
        )
        if analysis.result is None:
            return TwotoneSpectrumReport(
                frequency_mhz=None,
                frequency_err_mhz=None,
                linewidth_mhz=None,
                linewidth_err_mhz=None,
                writeback_applied=False,
                analysis_failure=analysis.reason,
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)

        return TwotoneSpectrumReport(
            frequency_mhz=report_number(analysis.result.freq),
            frequency_err_mhz=report_number(analysis.result.freq_err),
            linewidth_mhz=report_number(analysis.result.fwhm),
            linewidth_err_mhz=report_number(analysis.result.fwhm_err),
            writeback_applied=writeback_applied,
        )
    finally:
        tab.save()


DEFINITION = twotone_spectrum
