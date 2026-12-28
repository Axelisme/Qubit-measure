"""Measure attachment for two-qubit single-shot GE and its readout writeback."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

from pydantic import JsonValue
from zcu_tools.cfg_model import CfgInputValue
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    WritebackItem,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.writeback import calibrated_module_writeback
from zcu_tools.plotting.plots import Plots

from zcu_lab.v2.support.singleshot.ge_review import ge_post_review_note

from .core import (
    PREPARATIONS,
    QubitReadout,
    SingleshotGEAnalysis,
    SingleshotGECfg,
    SingleshotGEExp,
    SingleshotGEOptions,
    SingleshotGEResult,
)
from .form import SingleshotGEInput, make_form

SingleshotGERun: TypeAlias = RunRecord[SingleshotGECfg, SingleshotGEResult]

_READOUT_SLOT = "$mux.module.readout"
_MAX_CENTER_SHIFT = 0.1


def _analyze(
    req: AnalyzeRequest[SingleshotGERun, SingleshotGEOptions], *, plots: Plots
) -> SingleshotGEAnalysis:
    """Fit the saved IQ only; current aliases, Form and library are ignored."""
    return SingleshotGEExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _get_writeback_items(
    req: WritebackRequest[SingleshotGERun, SingleshotGEAnalysis],
) -> Sequence[WritebackItem]:
    """Propose one readout replacement with both qubits' new classifiers.

    Nothing is proposed unless both qubits have a calibration. Other tones keep
    their classifiers and fidelities. A poor fit deselects the proposal; a
    center shift above 10% only adds a warning.
    """
    cfg, parameters = req.run_result.cfg, req.ctx.parameters
    if cfg is None or parameters is None:
        return []
    saved = parameters.library.module_spec(parameters.library_key(_READOUT_SLOT))
    scores = saved.metadata.get("fidelity")
    fidelities: list[JsonValue] = (
        list(scores)
        if isinstance(scores, list) and len(scores) == len(cfg.readout.tones)
        else [None] * len(cfg.readout.tones)
    )
    updates: dict[str, CfgInputValue] = {}
    both_circle = True
    poor_fits: list[str] = []
    warnings: list[str] = []
    for index, (fitted, tone) in enumerate(
        zip(req.analyze_result.qubits, (cfg.qubit1_tone, cfg.qubit2_tone), strict=True)
    ):
        if not isinstance(fitted, QubitReadout):
            return []
        classifier = fitted.classifier
        both_circle = both_circle and classifier.mode == "circle"
        updates[f"tones.{tone}.classifier"] = classifier
        fidelities[tone] = fitted.fidelity
        note = ge_post_review_note(fitted.fit_quality, fitted.condition_number)
        if note is not None:
            poor_fits.append(f"Qubit{index + 1}: {note}")
        if fitted.center_shift > _MAX_CENTER_SHIFT:
            matrix_size = "3×3" if classifier.mode == "circle" else "2×2"
            warnings.append(
                f"Qubit{index + 1}: centers shift by {fitted.center_shift:.1%} of the "
                f"g–e distance when Qubit{2 - index} is e; above "
                f"{_MAX_CENTER_SHIFT:.0%} the {matrix_size} correction is inaccurate"
            )
    item = calibrated_module_writeback(
        parameters,
        cfg.readout,
        target=_READOUT_SLOT,
        description=(
            "Qubit1 and Qubit2 single-shot centers, radii and 3×3 matrices"
            if both_circle
            else "Qubit1 and Qubit2 single-shot classifiers and confusion matrices"
        ),
        field_updates={**updates, "metadata.fidelity": fidelities},
    )
    item.selected = not poor_fits
    item.note = "\n".join([*poor_fits, *warnings]) or None
    return [item]


def run(inp: SingleshotGEInput, *, context: RunContext) -> SingleshotGERun:
    """Run the settings the Form built and retain them with the shots."""
    if inp.cfg is None:
        raise ValueError("Two-qubit single-shot GE input must come from its Form")
    result = SingleshotGEExp().run(inp.cfg, context=context)
    return RunRecord(cfg=inp.cfg, result=result)


def _summary_lines(source: SingleshotGERun) -> tuple[str, ...]:
    """Display how many shots each preparation kept out of those attempted."""
    result = source.result
    counts = " · ".join(
        f"{name} {kept}"
        for name, kept in zip(PREPARATIONS, result.kept_shots(), strict=True)
    )
    return (f"Kept shots {counts} of {result.shot_indices.size} each",)


DEFINITION = Adapter(
    spec=SingleshotGEExp.AXES_SPEC,
    make_form=make_form,
    run=run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: SingleshotGEOptions(),
        writeback=_get_writeback_items,
        summary_lines=_summary_lines,
    ),
)
