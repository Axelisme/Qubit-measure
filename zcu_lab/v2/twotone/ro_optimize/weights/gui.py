"""Measure entry for the two-preparation readout weight preview."""

import logging
from pathlib import Path
from uuid import uuid4

from zcu_tools.cfg_model import ArbWaveformCfg
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import (
    Adapter,
    Analysis,
    AnalyzeRequest,
    Guide,
    WritebackRequest,
)
from zcu_tools.gui.app.measure.writeback import (
    ArbAssetWriteback,
    WritebackItem,
    calibrated_module_writeback,
)
from zcu_tools.gui.expected_error import InvalidInputError
from zcu_tools.gui.session.context_types import ContextSourceUnavailableError
from zcu_tools.gui.session.parameters import ModuleSlotError
from zcu_tools.plotting.plots import Plots
from zcu_tools.resources.context.library import LibraryFormatError

from zcu_lab.v2.twotone.ro_optimize.weights.core import (
    GELookbackAnalysis,
    GELookbackAnalyzeOptions,
    GELookbackCfg,
    GELookbackExp,
    GELookbackResult,
)
from zcu_lab.v2.twotone.ro_optimize.weights.form import make_form

logger = logging.getLogger(__name__)


def _run(
    cfg: GELookbackCfg, *, context: RunContext
) -> RunRecord[GELookbackCfg, GELookbackResult]:
    """Keep the two traces paired with the unweighted readout used to acquire them."""
    return RunRecord(cfg=cfg, result=GELookbackExp().run(cfg, context=context))


def _analyze(
    req: AnalyzeRequest[
        RunRecord[GELookbackCfg, GELookbackResult], GELookbackAnalyzeOptions
    ],
    *,
    plots: Plots,
) -> GELookbackAnalysis:
    """Preview a window and weights from the retained Run or Load, even without cfg."""
    return GELookbackExp().analyze(req.run_result, req.analyze_params, plots=plots)


def _summary_lines(
    source: RunRecord[GELookbackCfg, GELookbackResult],
) -> tuple[str, ...]:
    """Report configured averaging per preparation when the saved cfg is available."""
    if source.cfg is None:
        return ()
    return (f"Reps × Rounds per preparation: 1 × {source.cfg.rounds}",)


def _writeback(
    req: WritebackRequest[
        RunRecord[GELookbackCfg, GELookbackResult], GELookbackAnalysis
    ],
) -> list[WritebackItem]:
    cfg = req.run_result.cfg
    parameters = req.ctx.parameters
    if cfg is None or parameters is None:
        return []

    fit = req.analyze_result
    key = f"ge_weights_{uuid4().hex}"
    try:
        module = calibrated_module_writeback(
            parameters,
            cfg.readout,
            target="$resonator.module.readout",
            description="GE integration weights and ADC window",
            field_updates={
                "weights": ArbWaveformCfg(data=key),
                "ro_length": fit.ro_length,
            },
        )
    except LibraryFormatError:
        raise  # The draft owner keeps the analysis and displays the format error.
    except (OSError, ContextSourceUnavailableError):
        logger.exception("GE Lookback writeback failed to read the captured readout")
        return []
    except (ModuleSlotError, InvalidInputError, ValueError, KeyError) as exc:
        logger.info("GE Lookback writeback skipped: %s", exc)
        return []

    note = (
        "Apply both rows together. Check board support and weight memory first. "
        "Recalibrate the classifier and remeasure fidelity with SingleShot GE."
    )
    module.note = note
    asset = ArbAssetWriteback(
        target_name=key,
        description=f"GE weights: {fit.n_samples} samples over {fit.ro_length:g} µs",
        samples=fit.weight_samples(),
        note=note,
    )
    return [asset, module]


DEFINITION = Adapter(
    spec=GELookbackExp.AXES_SPEC,
    make_form=make_form,
    run=_run,
    guide=Guide(markdown=Path(__file__).with_name("guide.md")),
    analysis=Analysis(
        fn=_analyze,
        options=lambda source, env: GELookbackAnalyzeOptions(),
        writeback=_writeback,
        summary_lines=_summary_lines,
    ),
)
