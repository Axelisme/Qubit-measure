"""Qubit frequency/flux map and flux calibration."""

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
from zcu_tools.mcp.measure.session import GuiRpcError

from zcu_lab.recipes.flux_align_helpers import (
    AlignmentFailure,
    AlignOn,
    AutoAlign,
    HalfGuess,
    IntegerGuess,
)
from zcu_lab.v2.support.flux_alignment import FluxLines


class TwotoneFluxDepInputs(RecipeInputs):
    """Inputs for two-tone spectrum over flux; all units and null policies are
    declared per field."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    readout_ref: str | None | Keep = Field(
        KEEP,
        description="Select Readout, the calibrated resonator readout after each probe; omit to keep the form source.",
    )
    center_mhz: float = Field(
        description="Set the midpoint between Probe RF frequency › Start and Stop (MHz)."
    )
    span_mhz: float = Field(
        gt=0,
        description="Set the full span of Probe RF frequency (MHz); Start and Stop are center minus/plus half the span.",
    )
    gain: float | None | Keep = Field(
        KEEP,
        description="Set Probe Pulse › Gain (a.u.), the fixed probe amplitude across the map.",
    )
    flux_device: DeviceName = Field(
        description="Set Flux Device, the connected DC bias source to step; this reads its cache without connecting."
    )
    flux_unit: str = Field(
        description="Set Flux unit to the source's cached unit (A, V, or native); the sweep is not converted."
    )
    freq_points: int = Field(
        ge=2,
        strict=True,
        description="Set Probe RF frequency › Expts (count), the RF points per spectrum.",
    )
    flux_points: int = Field(
        ge=2,
        strict=True,
        description="Set DC bias › Expts (count), the number of bias spectra.",
    )
    flux_range: list[float] = Field(
        min_length=2,
        max_length=2,
        description="Set DC bias › Start and Stop in the chosen Flux unit; the endpoints must differ and may descend.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Set Reps (count), the shots per RF point per round.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Set Rounds (count), the averaging passes at each bias.",
    )
    integer_guess: IntegerGuess = KEEP
    half_guess: HalfGuess = KEEP
    auto_align: AutoAlign = KEEP
    align_signal: AlignOn = KEEP


class TwotoneFluxDepReport(RecipeReport):
    """Two-tone spectrum over flux results and failure reason; cancellation returns no report."""

    flux_half: float | None = Field(
        description="Half flux in the selected device unit; null means none was found."
    )
    flux_integer: float | None = Field(
        description="Integer flux in the selected device unit; null means none was found."
    )
    flux_period: float | None = Field(
        description="Flux period in the selected device unit, twice the distance between the two; null means none was found."
    )
    alignment_failure: AlignmentFailure = None


@recipe(
    "twotone_flux_dep",
    description="Run one frequency/flux survey with explicit native flux range/count. Save raw and Primary analysis. flux_unit must match the cached device snapshot.",
)
async def twotone_flux_dep(
    session: RecipeSession, inputs: TwotoneFluxDepInputs
) -> TwotoneFluxDepReport:
    """Map the qubit spectrum across a native flux range.

    At each flux value, sweep the qubit drive frequency and average IQ. Primary
    aligns half and integer flux near the guesses, which start from this Run's
    calibration. If it finds both, ask before applying the calibration. Otherwise
    alignment_failure says why. Save the raw map and analysis in either case.

    freq_points → freq.expts; flux_points → flux.expts.
    Missing Form values stop before acquisition; completed Run data is saved even if analysis fails.
    """
    tab = session.open_tab(
        "twotone/flux_dep",
        target={"qubit": inputs.target},
        reuse=inputs.reuse_tab_id,
    )
    tab.select("readout", inputs.readout_ref)
    if not isinstance(inputs.gain, Keep):
        tab.command("qub_pulse", "to_inline")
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
    tab.set("qub_pulse.gain", inputs.gain)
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
            return TwotoneFluxDepReport(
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

        return TwotoneFluxDepReport(
            flux_half=report_number(found.lines.flux_half),
            flux_integer=report_number(found.lines.flux_int),
            flux_period=report_number(found.lines.flux_period),
            writeback_applied=writeback_applied,
        )


DEFINITION = twotone_flux_dep
