"""Scan the common CZ gain multiplier and review the gains of one full turn."""

from typing import Annotated, Literal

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
    """Four-role target and multiplier sweep inputs. Overrides apply last."""

    target: TwoQubitTarget | None = Field(
        default=None,
        description="Position bindings for this Reset. Omitted or null positions keep the current aliases.",
    )
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    target_state: Literal["gg", "ge", "eg", "ee"] | None | Keep = Field(
        KEEP,
        description="Form Target state: Qubit1, then Qubit2, before the two-line drive.",
    )
    scale_range: (
        Annotated[list[float], Field(min_length=2, max_length=2)] | None | Keep
    ) = Field(
        KEEP,
        description="Common CZ gain multiplier → Start/Stop (a.u.). Start at 0 and cover one full turn; null clears bounds.",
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
    """Owner's full-turn fit, with null for unavailable or nonfinite values."""

    scale: float | None = Field(
        default=None,
        description="Gain multiplier of one full turn (a.u.), within the measured scan; null when no proposal.",
    )
    period: float | None = Field(
        default=None,
        description="Fitted multiplier per turn (a.u.), even beyond the measured scan.",
    )
    error: float | None = Field(
        default=None,
        description="Fitted period standard error (a.u.), not point shot SEM.",
    )
    offset: float | None = Field(
        default=None, description="Fitted return probability midway through the swing."
    )
    contrast: float | None = Field(
        default=None, description="Signed swing around offset at multiplier 0."
    )
    reason: str | None = Field(
        default=None,
        description="Owner reason when the fit cannot propose a multiplier.",
    )


@recipe(
    "two_qubit_cz_amplitude",
    description="Sweep both CZ gains by one common multiplier for the selected target state, fit the return after double Xπ, review the multiplier of one full turn and optionally apply gate writeback. Save even if no full turn is found.",
)
async def two_qubit_cz_amplitude(
    session: RecipeSession, inputs: CZAmplitudeInputs
) -> CZAmplitudeReport:
    """Sweep both CZ gains by one multiplier and fit the return of the target state.

    See [Find one full turn](../v2/two_qubit/cz_amplitude/guide.md#find-one-full-turn).
    Set target_state, scale_range in a.u. and scale_points (Common CZ gain multiplier
    → Expts).
    Omission keeps the Reset value. Null endpoints clear the sweep bounds;
    other nulls pass to the Form. Use overrides for the gate and reset.
    Ask before writing the selected Primary candidates when a full turn exists.
    Save after a completed Run, including when analysis cannot find a full turn.
    """
    tab = session.open_tab(
        "two_qubit/cz_amplitude",
        target=inputs.target.aliases() if inputs.target is not None else None,
        reuse=inputs.reuse_tab_id,
    )
    tab.set("target_state", inputs.target_state)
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

        fit = analysis.result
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
