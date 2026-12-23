"""Shared inputs, reports and analysis settings for mux DC spectroscopy."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StrictInt, TypeAdapter
from typing_extensions import TypedDict
from zcu_tools.mcp.measure.recipe_api import (
    KEEP,
    Keep,
    RecipeInputs,
    RecipeReport,
    RecipeTab,
    ReuseTabId,
    SingleTarget,
    report_number,
)
from zcu_tools.mcp.measure.recipe_contracts import (
    MissingParameter,
    RecipeNeedsParameters,
)

from zcu_lab.recipes.flux_align_helpers import (
    AlignmentFailure,
    AlignOn,
    AutoAlign,
)
from zcu_lab.recipes.mux_helpers import ToneRangeInputs
from zcu_lab.v2.support.flux_alignment import MuxFluxLines


class MuxFluxInputs(RecipeInputs):
    """Omitted Form inputs retain values; null clears them; overrides apply last."""

    # Keep these first in the schema when concrete flux recipes declare them.
    target: SingleTarget
    reuse_tab_id: ReuseTabId
    participants: list[StrictInt] | None | Keep = Field(
        default=KEEP,
        description="Sets Participants: original zero-based readout tone indices in acquisition order.",
    )
    flux_unit: Literal["A", "V", "native"] | None | Keep = Field(
        default=KEEP,
        description="Sets Flux unit to the DC source's configured A, V or native label; no conversion.",
    )
    flux_n: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        default=KEEP,
        description="Sets DC bias › Expts (global) or Flux points (local), in count; local sweeps advance together.",
    )
    flux_half: dict[str, float] | None | Keep = Field(
        default=KEEP,
        description="Sets Analyze › Half-flux guess per participant Q (native DC); a missing Q uses this Run's calibration.",
    )
    flux_integer: dict[str, float] | None | Keep = Field(
        default=KEEP,
        description="Sets Analyze › Integer-flux guess per participant Q (native DC); a missing Q uses this Run's calibration.",
    )
    auto_align: AutoAlign = KEEP
    align_signal: AlignOn = KEEP


class MuxOnetoneFluxInputs(MuxFluxInputs):
    """Common MHz frequency offsets for all original readout tones; n → df Expts."""

    df: ToneRangeInputs | None | Keep = Field(
        default=KEEP,
        description="Sets Frequency offset › Start and Stop (MHz), added to each base readout RF frequency.",
    )
    n: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        default=KEEP,
        description="Sets Frequency offset › Expts (count), shared by the selected tones.",
    )


class MuxTwotoneFluxInputs(MuxFluxInputs):
    """Absolute MHz drive bounds for every original tone; n → expts."""

    participants: list[StrictInt] | None | Keep = Field(
        default=KEEP,
        description="Sets Participants: original tone indices (zero-based) for drives and readout, in run order.",
    )
    sweeps: list[ToneRangeInputs] | None | Keep = Field(
        default=KEEP,
        description="Sets Tones › Frequency › Start and Stop (MHz), the drive RF endpoints for every original tone.",
    )
    n: Annotated[int, Field(strict=True, gt=0)] | None | Keep = Field(
        default=KEEP,
        description="Sets Expts (count), the shared number of drive frequency points.",
    )


class FluxToneIdentity(BaseModel):
    """Decode the fixed complete-list Q identity from a Form observation."""

    name: str = Field(description="Q name at this original full-list position.")


class MuxFluxAnalysisUpdate(TypedDict, closed=True):
    """Analyze settings for one Q; a null guess uses this Q's Run calibration."""

    tone: int
    """Original index in the complete fixed tones list, not participant order."""
    integer_guess: float | None
    """Bias near integer flux in native DC units."""
    half_guess: float | None
    """Bias near half flux in native DC units."""
    auto_align: bool | Keep
    """False uses the guesses as the half and integer flux."""
    align_signal: Literal["iq", "magnitude"] | Keep
    """What Auto align compares."""


class MuxFluxToneReport(RecipeReport):
    """One Q's flux lines, or why there are none, and the confirmed writeback."""

    index: int = Field(description="Owner's original full-list tone index.")
    name: str = Field(description="Owner's captured Q name.")
    flux_half: float | None = Field(description="Half-flux value in native DC units.")
    flux_integer: float | None = Field(
        description="Integer-flux value in native DC units."
    )
    flux_period: float | None = Field(description="Period in native DC units.")
    alignment_failure: AlignmentFailure = None


class MuxFluxReport(RecipeReport):
    """Native ordered estimates/failures and the confirmed writeback outcome."""

    tones: list[MuxFluxToneReport] = Field(
        description="Analyzed participants in acquisition order, retaining original indices."
    )


def mux_flux_tone_report(
    found: MuxFluxLines, *, writeback_applied: bool = False
) -> MuxFluxToneReport:
    """Report one analyzed Q's lines, or its failure when there are none."""
    lines = found.lines
    return MuxFluxToneReport(
        index=found.tone,
        name=found.qubit,
        flux_half=None if lines is None else report_number(lines.flux_half),
        flux_integer=None if lines is None else report_number(lines.flux_int),
        flux_period=None if lines is None else report_number(lines.flux_period),
        alignment_failure=found.failure,
        writeback_applied=writeback_applied,
    )


def mux_flux_analysis_updates(
    tab: RecipeTab, inputs: MuxFluxInputs
) -> list[MuxFluxAnalysisUpdate]:
    """Read the final selection and build one Q's Analyze settings after another.

    Original indices come from the complete fixed tones list. A guess for a Q that
    is not selected raises needs_parameters before acquisition. Both guesses are
    always sent, because null restores this Run's calibration instead of keeping
    the previous Q's value. This never changes Run cfg or calibration.
    """
    tones = TypeAdapter(list[FluxToneIdentity]).validate_python(tab.read("tones").value)
    participants = TypeAdapter(list[int]).validate_python(
        tab.read("participants").value
    )
    names = [tones[index].name for index in participants]
    flux_half = None if isinstance(inputs.flux_half, Keep) else inputs.flux_half
    flux_integer = (
        None if isinstance(inputs.flux_integer, Keep) else inputs.flux_integer
    )
    for field, values in (
        ("flux_half", flux_half),
        ("flux_integer", flux_integer),
    ):
        unknown = set(values or ()) - set(names)
        if unknown:
            raise RecipeNeedsParameters(
                (
                    MissingParameter(
                        field,
                        f"Keys must name selected participants {names!r}; unknown keys: {sorted(unknown)!r}",
                    ),
                )
            )
    return [
        {
            "tone": index,
            "integer_guess": (flux_integer or {}).get(name),
            "half_guess": (flux_half or {}).get(name),
            "auto_align": inputs.auto_align,
            "align_signal": inputs.align_signal,
        }
        for index, name in zip(participants, names, strict=True)
    ]
