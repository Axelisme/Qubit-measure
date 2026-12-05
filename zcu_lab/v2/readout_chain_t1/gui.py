"""Wire the T1 readout-chain form and acquisition to Measure."""

from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure.adapter import Adapter

from .core import ReadoutChainT1Cfg, ReadoutChainT1Exp, ReadoutChainT1Result
from .form import make_form


def _run(
    cfg: ReadoutChainT1Cfg, *, context: RunContext
) -> RunRecord[ReadoutChainT1Cfg, ReadoutChainT1Result]:
    return RunRecord(cfg=cfg, result=ReadoutChainT1Exp().run(cfg, context=context))


DEFINITION = Adapter(
    spec=ReadoutChainT1Exp.AXES_SPEC, make_form=make_form, run=_run, guide=None
)
