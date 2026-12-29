"""Immutable value and generated-options declaration seams."""

from dataclasses import FrozenInstanceError, dataclass

import pytest
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.gui.app.measure import adapter
from zcu_tools.gui.app.measure.registry import Registry
from zcu_tools.gui.form_adapter import Form, FormContext
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingResult


def saving_form(context: FormContext) -> Form[SavingCfg]:
    del context
    return Form(SavingCfg, {})


def saving_run(
    cfg: SavingCfg, *, context: RunContext
) -> RunRecord[SavingCfg, SavingResult]:
    return RunRecord(cfg=cfg, result=NamedSavingCore().run(cfg, context=context))


@dataclass(frozen=True)
class Options:
    scale: float


@dataclass(frozen=True)
class Numeric:
    value: float


def analyze(
    req: adapter.AnalyzeRequest[RunRecord[SavingCfg, SavingResult], Options],
    *,
    plots: Plots,
) -> Numeric:
    del plots
    return Numeric(
        float(req.run_result.result.signal.real.sum()) * req.analyze_params.scale
    )


def post_analyze(
    req: adapter.PostAnalyzeRequest[
        RunRecord[SavingCfg, SavingResult], Numeric, Options
    ],
    *,
    plots: Plots,
) -> Numeric:
    del plots
    return Numeric(req.analyze_result.value + req.post_analyze_params.scale)


def test_registry_publishes_an_immutable_value_and_rejects_invalid_registrations() -> (
    None
):
    definition = adapter.Adapter(
        spec=NamedSavingCore.RUN_SPEC,
        make_form=saving_form,
        run=saving_run,
        guide=None,
        analysis=adapter.Analysis(fn=analyze, options=lambda source, env: Options(3.0)),
    )
    registry = Registry()
    registry.register("saving", definition)
    registry.validate()

    assert registry.create("saving") is definition
    assert definition.experiment_tag == "test/saving"
    assert definition.capabilities.analysis is adapter.AnalysisMode.FIT
    assert definition.capabilities.load_data
    assert definition.guide().resource_dir is None
    pytest.raises(TypeError, adapter.Adapter)
    pytest.raises(
        FrozenInstanceError, setattr, definition, "run", NamedSavingCore().run
    )
    with pytest.raises(ValueError, match="already registered"):
        registry.register("saving", definition)
    with pytest.raises(ValueError, match="Invalid adapter name"):
        registry.register("", definition)
    with pytest.raises(TypeError, match="Adapter value"):
        registry.register("invalid", object())


def test_generated_options_and_post_options_use_the_declared_source_and_primary() -> (
    None
):
    definition = adapter.Adapter(
        spec=NamedSavingCore.RUN_SPEC,
        make_form=saving_form,
        run=saving_run,
        guide=None,
        analysis=adapter.Analysis(fn=analyze, options=lambda source, env: Options(3.0)),
        post_analysis=adapter.PostAnalysis(
            fn=post_analyze,
            options=lambda source, primary, env: Options(primary.value / 9.0),
        ),
    )
    cfg = SavingCfg()
    source = RunRecord(cfg, NamedSavingCore().run(cfg, context=None))
    env = adapter.SessionEnv(parameters=None, soc=None, soccfg=None)
    options = definition.get_analyze_params(source, env)
    if options is None:
        pytest.fail("Declared options generator did not produce inputs")
    edited = adapter.reconstruct_params(type(options), {"scale": 4.0})
    plots = Plots(NonPresentingHost())
    try:
        primary = definition.analyze(
            adapter.AnalyzeRequest(source, edited, None), plots=plots
        )
        assert primary.value == 36.0
        post_options = definition.get_post_analyze_params(source, primary, env)
        if post_options is None:
            pytest.fail("Declared post options generator did not produce inputs")
        result = definition.post_analyze(
            adapter.PostAnalyzeRequest(source, primary, post_options, None),
            plots=plots,
        )
        assert result.value == 40.0
    finally:
        plots.finish()
        plots.release()
