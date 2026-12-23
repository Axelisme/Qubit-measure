"""Resonator frequency/flux map and flux calibration.

Recipe freq_points → freq.expts; flux_points → flux.expts.
Both scan counts appear as Expts in the GUI.
"""

from typing import Annotated

from pydantic import Field
from zcu_tools.cfg_model import DeviceName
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
from zcu_tools.mcp.measure.recipe_contracts import (
    MissingParameter,
    RecipeNeedsParameters,
)
from zcu_tools.mcp.measure.session import GuiRpcError

from zcu_lab.recipes.flux_align_helpers import (
    AlignmentFailure,
    AlignOn,
    AutoAlign,
    HalfGuess,
    IntegerGuess,
)
from zcu_lab.v2.support.flux_alignment import FluxLines


class OnetoneSpectrumOverFluxInputs(RecipeInputs):
    """Inputs for onetone spectrum over flux; all units and null policies are
    declared per field."""

    target: Annotated[
        SingleTarget,
        Field(
            description="Qubit binding used to resolve its resonator; omit or pass null to keep the current alias."
        ),
    ]
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select the Readout pulse and ADC window by library key; omit to retain the Form selection.",
    )
    center_mhz: float | None | Keep = Field(
        KEEP,
        description="Set Readout RF frequency › Start and Stop around this RF center (MHz); pair with span_mhz.",
    )
    span_mhz: Annotated[float, Field(gt=0)] | None | Keep = Field(
        KEEP,
        description="Set Readout RF frequency › Start and Stop (MHz) to center_mhz minus/plus half this full span.",
    )
    gain: float | None | Keep = Field(
        KEEP,
        description="Set Readout › Gain (a.u.), the fraction of DAC full-scale pulse amplitude.",
    )
    flux_device: DeviceName = Field(
        description="Set Flux-bias device to the registered bias source; its cached unit must match Bias unit."
    )
    flux_unit: str = Field(
        description="Set Bias unit to the exact cached device unit (A, V or native); no coordinate conversion occurs."
    )
    freq_points: Annotated[int, Field(ge=2)] | None | Keep = Field(
        KEEP,
        description="Set Readout RF frequency › Expts (count), the number of frequencies at each outer sweep setting.",
    )
    flux_points: int = Field(
        ge=2, description="Set Flux bias › Expts (count) to at least two bias settings."
    )
    flux_range: list[float] = Field(
        min_length=2,
        max_length=2,
        description="Set Flux bias › Start and Stop to distinct endpoints in Bias unit; either order is allowed.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (count), shots per frequency per round.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), sweeps to average at each outer setting.",
    )
    integer_guess: IntegerGuess = KEEP
    half_guess: HalfGuess = KEEP
    auto_align: AutoAlign = KEEP
    align_signal: AlignOn = KEEP


class OnetoneSpectrumOverFluxReport(RecipeReport):
    """Onetone spectrum over flux results and failure reason; cancellation returns no report."""

    flux_half: float | None = Field(
        description="Half-flux bias in Bias unit; null means none was found."
    )
    flux_integer: float | None = Field(
        description="Integer-flux bias in Bias unit; null means none was found."
    )
    flux_period: float | None = Field(
        description="Bias period in Bias unit; null means none was found."
    )
    alignment_failure: AlignmentFailure = None


@recipe(
    "onetone_spectrum_over_flux",
    description="Run one frequency/flux survey with explicit native flux range/count. Save raw and Primary analysis. flux_unit must match the cached device snapshot.",
)
async def onetone_spectrum_over_flux(
    session: RecipeSession, inputs: OnetoneSpectrumOverFluxInputs
) -> OnetoneSpectrumOverFluxReport:
    """Map the resonator spectrum across a native flux range.

    At each flux value, sweep the readout frequency and average IQ. Primary
    aligns half and integer flux near the guesses, which start from this Run's
    calibration. If it finds both, ask before applying the calibration. Otherwise
    alignment_failure says why. Save the raw map and analysis in either case.

    freq_points → freq.expts; flux_points → flux.expts.
    Missing Form values stop before acquisition; completed Run data is saved even if analysis fails.
    """
    tab = session.open_tab(
        "onetone/flux_dep",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("readout", inputs.readout_ref)
    if not isinstance(inputs.gain, Keep):
        tab.command("readout", "to_inline")
    if isinstance(inputs.center_mhz, Keep) != isinstance(inputs.span_mhz, Keep):
        missing = "span_mhz" if isinstance(inputs.span_mhz, Keep) else "center_mhz"
        raise RecipeNeedsParameters(
            (MissingParameter(missing, "Supply center_mhz and span_mhz together"),)
        )
    if inputs.center_mhz is None or inputs.span_mhz is None:
        tab.set("freq.start", None)
        tab.set("freq.stop", None)
    elif not isinstance(inputs.center_mhz, Keep) and not isinstance(
        inputs.span_mhz, Keep
    ):
        tab.set("freq.start", inputs.center_mhz - inputs.span_mhz / 2)
        tab.set("freq.stop", inputs.center_mhz + inputs.span_mhz / 2)
    tab.set("freq.n", inputs.freq_points)
    unit = session.device_unit(inputs.flux_device)
    if not unit.strip() or unit == "none" or unit != inputs.flux_unit:
        raise GuiRpcError(
            "Flux unit must match a usable cached device coordinate",
            reason="invalid_device",
        )
    tab.set("flux_dev", inputs.flux_device)
    tab.set("flux_unit", unit)
    if inputs.flux_range[0] == inputs.flux_range[1]:
        raise ValueError("flux endpoints must be distinct")
    tab.set("flux.start", inputs.flux_range[0])
    tab.set("flux.stop", inputs.flux_range[1])
    tab.set("flux.n", inputs.flux_points)
    tab.set("readout.gain", inputs.gain)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analysis = await tab.analyze(
            "primary",
            result=FluxLines,
            updates={
                "integer_guess": inputs.integer_guess,
                "half_guess": inputs.half_guess,
                "auto_align": inputs.auto_align,
                "align_signal": inputs.align_signal,
            },
        )
        found = analysis.result
        if found is None or found.lines is None:
            return OnetoneSpectrumOverFluxReport(
                flux_half=None,
                flux_integer=None,
                flux_period=None,
                writeback_applied=False,
                analysis_failure=analysis.reason,
                alignment_failure=None if found is None else found.failure,
            )

        decision = await tab.ask_writeback()
        writeback_applied = False
        if decision.accepted:
            receipt = tab.accept_writeback(decision.selections)
            receipt.raise_for_error()
            writeback_applied = bool(receipt.items)

        return OnetoneSpectrumOverFluxReport(
            flux_half=report_number(found.lines.flux_half),
            flux_integer=report_number(found.lines.flux_int),
            flux_period=report_number(found.lines.flux_period),
            writeback_applied=writeback_applied,
        )


DEFINITION = onetone_spectrum_over_flux
