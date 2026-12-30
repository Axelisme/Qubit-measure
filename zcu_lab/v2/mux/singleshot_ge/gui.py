"""Mux GE primary/post hooks using paired raw shots and captured destinations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

import numpy as np
from pydantic import BaseModel, Field
from zcu_tools.analysis.fitting import FitQuality
from zcu_tools.cfg_model import CircleClassifier, FieldMeta
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    PostAnalysis,
    PostAnalyzeRequest,
    PostWritebackRequest,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.writeback import (
    calibrated_module_writeback,
    require_run_settings,
)
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.measure.mux_results import (
    MuxSummaryFailure,
    MuxSummaryTone,
    captured_qubits,
)
from zcu_lab.v2.support.measure.mux_save_names import mux_save_stem
from zcu_lab.v2.support.mux import MuxFitFailure
from zcu_lab.v2.support.singleshot.ge_review import (
    ge_calibration_review_note,
    ge_post_review_note,
)

from .core import (
    GEAnalysis,
    GEAnalyzeOptions,
    GEPostAnalyzeOptions,
    MuxGEAnalysis,
    MuxGEAnalyzeOptions,
    MuxGECfg,
    MuxGEExp,
    MuxGEPostAnalysis,
    MuxGEPostOptions,
    MuxGEResult,
)
from .form import make_form

MuxGERunResult: TypeAlias = RunRecord[MuxGECfg, MuxGEResult]


@dataclass
class GEAnalyzeParams:
    """GUI controls for fitting paired probe-off/on IQ clouds.

    initial_state identifies probe-off as predominantly ground or excited.
    backend selects PCA or center rotation for the primary rotation/threshold fit.
    logscale uses logarithmic histogram display; align_t1 enables T1 alignment.
    length_ratio is readout length / T1, or None to estimate it from the data.
    """

    initial_state: Annotated[
        Literal["ground", "excited"], FieldMeta(label="Initial State")
    ] = "ground"
    # ``backend`` selects the primary rotation/threshold fit. Post-analysis uses
    # the resulting centres and does not choose or run another fit backend.
    backend: Annotated[
        Literal["pca", "center"],
        FieldMeta(
            label="Backend",
            description="Rotate IQ along the pooled PCA axis (pca) or the line between the two clouds' medians (center).",
        ),
    ] = "pca"
    logscale: Annotated[bool, FieldMeta(label="Log Scale")] = False
    align_t1: Annotated[
        bool,
        FieldMeta(
            label="Align T1",
            description="Share one readout length / T1 ratio between the two preparations.",
        ),
    ] = True
    length_ratio: Annotated[
        float | None,
        FieldMeta(
            label="Length ratio",
            unit="a.u.",
            decimals=4,
            description="Enter readout length / T1, or leave blank to estimate it from the data.",
        ),
    ] = None


class GEConfusionSummary(BaseModel):
    """Consumed post-calibration JSON fields; nonfinite estimates arrive as null."""

    radius: float | None = Field(
        description="Classification radius in ADC units; null means unavailable."
    )
    matrix: list[list[float | None]] = Field(
        description="Prepared-to-measured confusion fractions; nonfinite entries are null."
    )
    condition_number: float | None = Field(
        description="Dimensionless matrix condition number; null means unavailable."
    )


class GEPostSummary(BaseModel):
    """Decode the consumed fields of the core post-analysis JSON object."""

    confusion: GEConfusionSummary = Field(
        description="Radius, confusion matrix and condition diagnostic from the core."
    )


class MuxGEPrimarySummary(BaseModel):
    """Native state, fidelity, radian rotation and normalized-ADC GE estimates.

    init_pops holds initial state populations. Null retains nonfinite estimates.
    fit_quality retains the fitting owner's metrics and native diagnostic paths.
    """

    initial_state: str
    fidelity: float | None
    theta: float | None
    threshold: float | None
    ge_s: float | None
    init_pops: list[list[float | None]]
    fit_quality: dict[str, FitQuality] | None


class MuxGEFitSummary(MuxSummaryTone):
    """Decode the native indexed primary result."""

    primary: MuxGEPrimarySummary


class MuxGESummary(BaseModel):
    """Primary GE outcomes in native order, preserving failures and identities."""

    outcomes: list[MuxGEFitSummary | MuxSummaryFailure]
    names: list[str] | None


class MuxGEPostFitSummary(MuxSummaryTone):
    """Normalized-ADC radius and single-qubit confusion matrix, not a joint matrix."""

    post: GEPostSummary


class MuxGEPostSummary(BaseModel):
    """Post GE outcomes in their own native order with original tone identities."""

    outcomes: list[MuxGEPostFitSummary | MuxSummaryFailure]
    names: list[str] | None


@dataclass(frozen=True)
class MuxGEAnalyzeResult:
    """Primary per-index outcomes and full source names, absent without cfg."""

    outcomes: tuple[MuxGEAnalysis | MuxFitFailure, ...]
    names: tuple[str, ...] | None


@dataclass(frozen=True)
class MuxGEPostAnalyzeResult:
    """Per-index single-qubit post diagnostics and names from the adopted primary."""

    outcomes: tuple[MuxGEPostAnalysis | MuxFitFailure, ...]
    names: tuple[str, ...] | None


def _analyze(
    req: AnalyzeRequest[MuxGERunResult, GEAnalyzeParams], *, plots: Plots
) -> MuxGEAnalyzeResult:
    """Use core GE options on the explicit source, publishing fit_i figures."""
    params = req.analyze_params
    outcomes = MuxGEExp().analyze(
        req.run_result,
        MuxGEAnalyzeOptions(
            default=GEAnalyzeOptions(
                initial_state=params.initial_state,
                backend=params.backend,
                logscale=params.logscale,
                align_t1=params.align_t1,
                length_ratio=params.length_ratio,
            )
        ),
        plots=plots,
    )
    snapshot = req.run_result.cfg
    names = None if snapshot is None else tuple(t.name for t in snapshot.tones)
    return MuxGEAnalyzeResult(outcomes, names)


def _post_analyze(
    req: PostAnalyzeRequest[MuxGERunResult, MuxGEAnalyzeResult, None], *, plots: Plots
) -> MuxGEPostAnalyzeResult:
    """Apply the same-source adopted primary via GE owner, publishing post_i."""
    outcomes = MuxGEExp().post_analyze(
        req.run_result,
        req.analyze_result.outcomes,
        MuxGEPostOptions(default=GEPostAnalyzeOptions()),
        plots=plots,
    )
    return MuxGEPostAnalyzeResult(outcomes, req.analyze_result.names)


def _fitted_primaries(
    source: MuxGERunResult, analysis: MuxGEAnalyzeResult
) -> dict[int, GEAnalysis]:
    """Map original tone index to its Analyze result, for fitted tones only.

    Tones whose fit failed or whose shots are incomplete are left out.
    """
    primaries: dict[int, GEAnalysis] = {}
    for row, outcome in enumerate(analysis.outcomes):
        if (
            isinstance(outcome, MuxFitFailure)
            or not np.isfinite(source.result.signals[row]).all()
        ):
            continue
        outcome.primary.validate_calibration()
        primaries[outcome.index] = outcome.primary
    return primaries


def _get_writeback_items(
    req: WritebackRequest[MuxGERunResult, MuxGEAnalyzeResult],
) -> Sequence[WritebackItem]:
    """Propose one complete module with all successful tones' circle centers.

    Write the readout this Run used to the slot bound in its capture, never the
    current Form. Replace metadata.fidelity in full tone order, with None for
    skipped tones. Failed/partial tones keep the classifiers the Run used.
    Review notes from any successful tone deselect the whole proposal for manual
    review. No Apply.
    """
    snapshot, parameters = require_run_settings(req.run_result.cfg, req.ctx.parameters)
    qubits = captured_qubits(parameters, tuple(t.name for t in snapshot.tones))
    if qubits is None:
        return []
    primaries = _fitted_primaries(req.run_result, req.analyze_result)
    if not primaries:
        return []
    updates: dict[str, CircleClassifier] = {}
    fidelities: list[float | None] = [None] * len(snapshot.readout.tones)
    notes: list[str] = []
    for index, primary in primaries.items():
        note = ge_calibration_review_note(primary.fit_quality)
        if note is not None:
            notes.append(f"{qubits[index]}: {note}")
        updates[f"tones.{index}.classifier"] = CircleClassifier(
            g_center=primary.g_center, e_center=primary.e_center
        )
        fidelities[index] = primary.fidelity
    item = calibrated_module_writeback(
        parameters,
        snapshot.readout,
        target="$mux.module.readout",
        description="Mux single-shot ground/excited centers",
        field_updates={**updates, "metadata.fidelity": fidelities},
    )
    item.selected, item.note = not notes, "\n".join(notes) or None
    return [item]


def _get_post_writeback_items(
    req: PostWritebackRequest[
        MuxGERunResult, MuxGEAnalyzeResult, MuxGEPostAnalyzeResult
    ],
) -> Sequence[WritebackItem]:
    """Propose one complete module with the Analyze results plus the Post ones.

    A tone that succeeded in both stages gets its Analyze centers with the Post
    radius/3x3 prepared-to-measured confusion matrix. A tone that failed only in
    Post keeps what Analyze proposes for it: a centers-only circle. Tones that
    failed in Analyze keep the classifiers the Run used. metadata.fidelity holds
    the Analyze score of every fitted tone and None for the others. Any review
    note deselects the whole proposal. No proposal if every tone failed in Post.
    No Apply.
    """
    snapshot, parameters = require_run_settings(req.run_result.cfg, req.ctx.parameters)
    qubits = captured_qubits(parameters, tuple(t.name for t in snapshot.tones))
    if qubits is None:
        return []
    primaries = _fitted_primaries(req.run_result, req.analyze_result)
    confusions = {
        outcome.index: outcome.post.confusion
        for outcome in req.post_analyze_result.outcomes
        if not isinstance(outcome, MuxFitFailure) and outcome.index in primaries
    }
    if not confusions:
        return []
    updates: dict[str, CircleClassifier] = {}
    fidelities: list[float | None] = [None] * len(snapshot.readout.tones)
    notes: list[str] = []
    for index, primary in primaries.items():
        classifier = CircleClassifier(
            g_center=primary.g_center, e_center=primary.e_center
        )
        confusion = confusions.get(index)
        if confusion is None:
            note = ge_calibration_review_note(primary.fit_quality)
        else:
            note = ge_post_review_note(primary.fit_quality, confusion.condition_number)
            classifier = classifier.with_updates(
                radius=confusion.radius,
                confusion_matrix=confusion.matrix.tolist(),
            )
        if note is not None:
            notes.append(f"{qubits[index]}: {note}")
        updates[f"tones.{index}.classifier"] = classifier
        fidelities[index] = primary.fidelity
    item = calibrated_module_writeback(
        parameters,
        snapshot.readout,
        target="$mux.module.readout",
        description="Mux single-shot centers, radius and confusion",
        field_updates={**updates, "metadata.fidelity": fidelities},
    )
    item.selected, item.note = not notes, "\n".join(notes) or None
    return [item]


def run(cfg: MuxGECfg, *, context: RunContext) -> RunRecord[MuxGECfg, MuxGEResult]:
    """Run the experiment and retain its actual configuration."""
    return RunRecord(cfg=cfg, result=MuxGEExp().run(cfg, context=context))


def _summary_lines(source: RunRecord[MuxGECfg, MuxGEResult]) -> tuple[str, ...]:
    cfg = source.cfg
    if cfg is None:
        return ()
    return (f"Reps×Rounds {cfg.shots}×1 per preparation",)


DEFINITION = Adapter(
    spec=replace(MuxGEExp.RUN_SPEC, save_stem=mux_save_stem),
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        summary_lines=_summary_lines,
        fn=_analyze,
        options=lambda source, env: GEAnalyzeParams(),
        writeback=_get_writeback_items,
    ),
    post_analysis=PostAnalysis(fn=_post_analyze, writeback=_get_post_writeback_items),
)
