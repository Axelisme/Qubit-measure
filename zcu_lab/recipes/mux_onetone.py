"""Common-offset mux resonator spectroscopy with reviewed writeback."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictInt, TypeAdapter
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    FitQuality,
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

from zcu_lab.recipes.mux_helpers import ToneRangeInputs
from zcu_lab.v2.mux.onetone.gui import (
    MuxOnetoneFailureSummary,
    MuxOnetoneSummary,
)


class MuxOnetoneInputs(RecipeInputs):
    """Omitted Form inputs retain values; null clears them; overrides apply last."""

    target: SingleTarget
    reuse_tab_id: ReuseTabId
    overrides: Overrides
    participants: list[StrictInt] | None | Keep = Field(
        default=KEEP,
        description="Sets Participants: original zero-based readout tone indices in acquisition order.",
    )
    df: ToneRangeInputs | None | Keep = Field(
        default=KEEP,
        description="Sets Frequency offset › Start and Stop (MHz), added to each base readout RF frequency.",
    )
    n: Annotated[int, Field(strict=True, ge=2)] | None | Keep = Field(
        default=KEEP,
        description="Sets Frequency offset › Expts (count), shared by the selected tones.",
    )
    reps: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        default=KEEP,
        description="Sets Reps (count), the repetitions per round.",
    )
    rounds: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        default=KEEP,
        description="Sets Rounds (count), the number of software averaging rounds.",
    )

    model_type: Literal["hm", "t", "auto"] | None | Keep = Field(
        default=KEEP,
        description="Sets Analysis › Model type to fit a hanger, transmission peak or automatic model.",
    )
    fit_bg_amp_slope: bool | None | Keep = Field(
        default=KEEP,
        description="Sets Analysis › Fit amplitude background slope to allow the baseline amplitude to vary with frequency.",
    )
    fit_bg_phase_curvature: bool | None | Keep = Field(
        default=KEEP,
        description="Sets Analysis › Fit phase curvature to include curvature in the phase background.",
    )
    edelay: float | None | Keep = Field(
        default=KEEP,
        description="Sets Analysis › Electrical delay seed (µs), the optional cable-delay fit seed.",
    )


class MuxOnetoneToneReport(BaseModel):
    """Original index/label, MHz estimates, core quality or the native fit reason."""

    index: int
    label: str
    status: Literal["success", "failed"]
    freq: float | None = None
    kappa: float | None = None
    fit_quality: FitQuality | None = None
    reason: str | None = None

    name: str | None = Field(
        description="Resonator bound to the original index in the fixed capture, never inferred from label."
    )


class MuxOnetoneReport(RecipeReport):
    """Native ordered estimates/failures and the confirmed writeback outcome."""

    tones: list[MuxOnetoneToneReport] = Field(
        description="Fits in native analysis order, retaining failed tones."
    )
    resonators_diagnostic: str | None = Field(
        default=None,
        description="Owner reason that resonator identity or scalar writeback is unavailable.",
    )


@recipe(
    "mux_onetone",
    description="Scan common MHz offsets for selected mux resonators, report fits and quality, and ask before writeback.",
)
async def mux_onetone(
    session: RecipeSession, inputs: MuxOnetoneInputs
) -> MuxOnetoneReport:
    """Common-offset mux resonator spectroscopy with reviewed writeback.

    Open captures Form sources; omitted inputs keep values and null clears them.
    Overrides run last. Active readout tones share a common frequency-offset scan.
    Readout identities remain required for every tone.
    n sets the common df Expts; df uses MHz offsets, reps/rounds set averaging.
    Labels are display-only. Participant indices retain original readout positions.
    Analyze the resonator model/background/delay settings, then ask before writeback.
    Save raw and completed artifacts after Run, including expected fit failures.
    Operation errors propagate without rolling back earlier edits or saves.
    """
    tab = session.open_tab(
        "mux/onetone", target={"mux": inputs.target}, reuse=inputs.reuse_tab_id
    )
    tab.set("participants", inputs.participants)
    if isinstance(inputs.df, ToneRangeInputs):
        tab.set("df.start", inputs.df.start)
        tab.set("df.stop", inputs.df.stop)
    elif inputs.df is None:
        tab.set("df.start", None)
        tab.set("df.stop", None)
    tab.set("df.n", inputs.n)
    tab.set("reps", inputs.reps)
    tab.set("rounds", inputs.rounds)
    tab.apply_overrides(inputs.overrides)
    tab.check_ready()

    names = TypeAdapter(list[str] | None).validate_python(
        tab.read_parameter("$mux.resonators", missing_ok=True)
    )

    await tab.run()
    with tab.save_on_exit():
        fit = await tab.analyze(
            "primary",
            updates={
                "model_type": inputs.model_type,
                "fit_bg_amp_slope": inputs.fit_bg_amp_slope,
                "fit_bg_phase_curvature": inputs.fit_bg_phase_curvature,
                "edelay": inputs.edelay,
            },
            result=MuxOnetoneSummary,
        )
        if fit.result is None:
            return MuxOnetoneReport(tones=[], analysis_failure=fit.reason)

        answer = await tab.ask_writeback()
        applied = False
        if answer.accepted:
            receipt = tab.accept_writeback(answer.selections)
            receipt.raise_for_error()
            applied = bool(receipt.items)

        tones: list[MuxOnetoneToneReport] = []
        for tone in fit.result.outcomes:
            name = None
            if (
                names is not None
                and fit.result.resonators_diagnostic is None
                and 0 <= tone.index < len(names)
            ):
                name = names[tone.index]
            if isinstance(tone, MuxOnetoneFailureSummary):
                tones.append(
                    MuxOnetoneToneReport(
                        index=tone.index,
                        label=tone.label,
                        status="failed",
                        reason=tone.reason,
                        name=name,
                    )
                )
                continue
            tones.append(
                MuxOnetoneToneReport(
                    index=tone.index,
                    label=tone.label,
                    status="success",
                    fit_quality=tone.fit.fit_quality,
                    freq=report_number(tone.fit.freq),
                    kappa=report_number(tone.fit.fwhm),
                    name=name,
                )
            )
        return MuxOnetoneReport(
            tones=tones,
            resonators_diagnostic=fit.result.resonators_diagnostic,
            writeback_applied=applied,
        )


DEFINITION = mux_onetone
