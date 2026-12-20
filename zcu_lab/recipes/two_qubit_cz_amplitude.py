"""Scan the common CZ gain multiplier and review the first-return calibration."""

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
    recipe,
    report_number,
)

from zcu_lab.recipes.two_qubit_helpers import TwoQubitTarget, apply_selected_writeback
from zcu_lab.v2.two_qubit.cz_amplitude.core import CZAmplitudeAnalysis


class CZAmplitudeInputs(RecipeInputs):
    """Four-role target and scan inputs. Overrides apply after named edits."""

    target: TwoQubitTarget | None = Field(
        default=None,
        description="Point bindings for Qubit1, Qubit2, CZ pulse owner and Mux readout. Omit to keep aliases.",
    )
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    scale_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Common CZ gain multiplier → Start/Stop (a.u.). Include 0 and one full cycle; null clears bounds.",
    )
    scale_points: int | None | Keep = Field(
        KEEP,
        description="Common CZ gain multiplier → Expts (count), including both endpoints.",
    )
    reps: int | None | Keep = Field(
        KEEP,
        description="Form Reps (count): attempted shots at each multiplier in one round.",
    )
    rounds: int | None | Keep = Field(
        KEEP,
        description="Rounds (count): complete sweeps to accumulate. Omit to keep the Form value; null passes through.",
    )


class CZAmplitudeReport(RecipeReport):
    """Owner's first-return fit, with null for unavailable or nonfinite values."""

    scale: float | None = Field(
        default=None,
        description="First positive return (a.u.), within the measured span; null when no proposal.",
    )
    period: float | None = Field(
        default=None,
        description="Fitted period (a.u.), even without a valid first return.",
    )
    error: float | None = Field(
        default=None,
        description="Fitted period standard error (a.u.), not point shot SEM.",
    )
    offset: float | None = Field(default=None, description="Fitted probability offset.")
    contrast: float | None = Field(
        default=None, description="Signed cosine coefficient."
    )
    reason: str | None = Field(
        default=None,
        description="Owner reason when the fit cannot propose a return scale.",
    )


@recipe(
    "two_qubit_cz_amplitude",
    description="Sweep both signed CZ gains by the Common CZ gain multiplier, fit P(g,g) after double Xπ, review the first positive return and optionally apply pulse writeback. Save even if no return is selected.",
)
async def two_qubit_cz_amplitude(
    session: RecipeSession, inputs: CZAmplitudeInputs
) -> CZAmplitudeReport:
    """Sweep both CZ gains by one multiplier and fit the joint return.

    See [Fit the first complete return](../v2/two_qubit/cz_amplitude/guide.md#fit-the-first-complete-return).
    Set scale_range in a.u. and scale_points (Common CZ gain multiplier → Expts).
    Omission keeps the Reset value. Null endpoints clear the sweep bounds;
    other nulls pass to the Form. Use overrides for pulses, readout and reset.
    Ask before writing the selected Primary candidates when a return exists.
    Save after a completed Run, including when analysis cannot find a return.
    """
    tab = session.open_tab(
        "two_qubit/cz_amplitude",
        target=inputs.target.aliases() if inputs.target is not None else None,
        reuse=inputs.reuse_tab_id,
    )
    if inputs.scale_range is None:
        tab.set("scale.start", None)
        tab.set("scale.stop", None)
    elif not isinstance(inputs.scale_range, Keep):
        start, stop = inputs.scale_range
        tab.set("scale.start", start)
        tab.set("scale.stop", stop)
    tab.set("scale.n", inputs.scale_points)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    await tab.run()
    with tab.save_on_exit():
        analysis = await tab.analyze("primary", result=CZAmplitudeAnalysis)
        if analysis.result is None:
            return CZAmplitudeReport(analysis_failure=analysis.reason)

        fit = analysis.result.fit
        applied = False
        if fit.scale is not None:
            decision = await tab.ask_writeback(stage="primary")
            applied = apply_selected_writeback(tab, decision)

        return CZAmplitudeReport(
            scale=report_number(fit.scale),
            period=report_number(fit.period),
            error=report_number(fit.error),
            offset=report_number(fit.offset),
            contrast=report_number(fit.contrast),
            reason=fit.reason,
            fit_quality=fit.fit_quality,
            analysis_failure=fit.reason,
            writeback_applied=applied,
        )


DEFINITION = two_qubit_cz_amplitude
