from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeAlias

from pydantic import AliasPath, BaseModel, Field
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
from zcu_tools.gui.app.measure.writeback import calibrated_module_writeback
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.singleshot.ge.core import (
    GE_Cfg,
    GE_Exp,
    GE_Result,
    GEAnalysis,
    GEAnalyzeOptions,
    GEPostAnalysis,
    GEPostAnalyzeOptions,
)
from zcu_lab.v2.singleshot.ge.form import make_form
from zcu_lab.v2.support.singleshot.ge_review import (
    ge_calibration_review_note,
    ge_post_review_note,
)

GERunResult: TypeAlias = RunRecord[GE_Cfg, GE_Result]


@dataclass
class GEAnalyzeParams:
    initial_state: Annotated[
        Literal["ground", "excited"], FieldMeta(label="Initial State")
    ] = "ground"
    # Post-analysis uses the Primary fit without running another backend.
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


class GESummary(BaseModel):
    """Decode consumed scalar JSON fields; null retains an unavailable estimate."""

    fit_quality: dict[str, FitQuality] | None = Field(
        description="Owner joint, ground and excited fit diagnostics; null when unavailable."
    )
    fidelity: float | None = Field(
        description="Owner fidelity in dimensionless; null retains an unavailable estimate."
    )

    theta: float | None = Field(
        description="Owner theta in rad; null retains an unavailable estimate."
    )

    threshold: float | None = Field(
        description="Owner threshold in ADC units; null retains an unavailable estimate."
    )


@dataclass
class GEPostAnalyzeParams:
    """Set the classifier type to save from the adopted Primary analysis."""

    classifier: Annotated[
        Literal["circle", "linear"],
        FieldMeta(
            label="Classifier",
            description="Circle uses g/e centers and a radius; linear uses the Primary threshold.",
        ),
    ] = "circle"


class GEPostSummary(BaseModel):
    """Decode the radius and confusion matrix consumed by the GE recipe."""

    radius: float | None = Field(
        default=None,
        validation_alias=AliasPath("classifier", "radius"),
        description="Circle radius in ADC units; absent for linear.",
    )
    matrix: list[list[float | None]] = Field(
        validation_alias=AliasPath("classifier", "confusion_matrix"),
        description="True-to-measured confusion fractions in classifier state order.",
    )


def _analyze(
    req: AnalyzeRequest[GERunResult, GEAnalyzeParams], *, plots: Plots
) -> GEAnalysis:
    params = req.analyze_params
    return GE_Exp().analyze(
        req.run_result,
        GEAnalyzeOptions(
            initial_state=params.initial_state,
            backend=params.backend,
            logscale=params.logscale,
            align_t1=params.align_t1,
            length_ratio=params.length_ratio,
        ),
        plots=plots,
    )


def _post_analyze(
    req: PostAnalyzeRequest[GERunResult, GEAnalysis, GEPostAnalyzeParams],
    *,
    plots: Plots,
) -> GEPostAnalysis:
    return GE_Exp().post_analyze(
        req.run_result,
        req.analyze_result,
        GEPostAnalyzeOptions(classifier=req.post_analyze_params.classifier),
        plots=plots,
    )


def _writeback(
    req: WritebackRequest[GERunResult, GEAnalysis],
) -> Sequence[WritebackItem]:
    result = req.analyze_result
    result.validate_calibration()
    note = ge_calibration_review_note(result.fit_quality)
    if req.ctx.parameters is None or req.run_result.cfg is None:
        raise ValueError("GE writeback requires captured parameters and readout cfg")
    item = calibrated_module_writeback(
        req.ctx.parameters,
        req.run_result.cfg.readout,
        target="$resonator.module.readout",
        description="Single-shot ground/excited centers",
        field_updates={
            "classifier": CircleClassifier(
                g_center=result.g_center,
                e_center=result.e_center,
            ),
            "metadata.fidelity": result.fidelity,
        },
    )
    item.selected, item.note = note is None, note
    return [item]


def _post_writeback(
    req: PostWritebackRequest[GERunResult, GEAnalysis, GEPostAnalysis],
) -> Sequence[WritebackItem]:
    result = req.post_analyze_result
    note = ge_post_review_note(req.analyze_result.fit_quality, result.condition_number)
    if req.ctx.parameters is None or req.run_result.cfg is None:
        raise ValueError("GE writeback requires captured parameters and readout cfg")
    item = calibrated_module_writeback(
        req.ctx.parameters,
        req.run_result.cfg.readout,
        target="$resonator.module.readout",
        description=(
            "Single-shot centers, radius and prepared-to-measured confusion"
            if isinstance(result.classifier, CircleClassifier)
            else "Single-shot angle, threshold and prepared-to-measured confusion"
        ),
        field_updates={
            "classifier": result.classifier,
            "metadata.fidelity": req.analyze_result.fidelity,
        },
    )
    item.selected, item.note = note is None, note
    return [item]


def _run(cfg: GE_Cfg, *, context: RunContext) -> RunRecord[GE_Cfg, GE_Result]:
    return RunRecord(cfg=cfg, result=GE_Exp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=GE_Exp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze, options=lambda source, env: GEAnalyzeParams(), writeback=_writeback
    ),
    post_analysis=PostAnalysis(
        fn=_post_analyze,
        options=lambda source, primary, env: GEPostAnalyzeParams(),
        writeback=_post_writeback,
    ),
)
