"""Run-stage contracts through caller-owned synthetic experiments."""

from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
from matplotlib import image as mpl_image
from zcu_tools.experiment import (
    Experiment,
    GroupedAxesSpec,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
    probe,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.records import RunRecord
from zcu_tools.plotting.plots import Plots
from zcu_tools.simulators.environment import SimulationEnvironment, white_noise

from tests.experiment._optional_variables_support import (
    DiagnosticCfg,
    DiagnosticResult,
    diagnostic_record,
    diagnostic_spec,
)
from tests.experiment._probe_support import ProbeExperiment
from tests.experiment._saving_support import NamedSavingCore, SavingCfg, SavingResult
from tests.program._profiles import load_soccfg


@pytest.fixture
def environment():
    supplied = white_noise(load_soccfg(), std_adc=1.0, seed=17, routes=((0, 0),))
    try:
        with matplotlib.rc_context():
            yield supplied
    finally:
        supplied.devices.close_all_devices()


def test_named_run_stage_preserves_the_declared_tag(
    environment: SimulationEnvironment,
) -> None:
    stage = probe.run_stage(NamedSavingCore(), SavingCfg(), environment)
    assert stage.record.metadata["experiment"] == NamedSavingCore.RUN_SPEC.tag
    np.testing.assert_array_equal(stage.record.result.frequency, [1000, 1001, 1002])


def test_run_returns_record_and_in_memory_live_png_without_save_or_analysis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment: SimulationEnvironment,
):
    class RunOnly(ProbeExperiment):
        def run(self, config: SavingCfg, *, context: RunContext) -> SavingResult:
            assert context.soc is environment.soc
            assert context.soccfg is environment.soccfg
            result = super().run(config, context=context)
            config.gain = 99

            @context.plots.on_plot_thread
            def resize(size: tuple[float, float]):
                figure = context.plots["signal/trace"]
                figure.set_size_inches(*size)
                return (figure,)

            resize((9, 3))
            return result

        def analyze(
            self,
            source: RunRecord[SavingCfg, SavingResult],
            options: Any,
            *,
            plots: Plots,
        ) -> dict[str, object]:
            raise AssertionError("run_stage must not analyze")

    cfg = SavingCfg(gain=2)
    monkeypatch.chdir(tmp_path)
    with matplotlib.rc_context({"savefig.bbox": "tight"}):
        outcome = probe.run_stage(RunOnly(), cfg, environment)
    assert outcome.record.cfg == cfg
    assert cfg.gain == 2
    np.testing.assert_array_equal(outcome.record.result.signal[:2], [2 + 4j, 6 - 8j])
    assert outcome.record.metadata["experiment"] == "test/saving"
    assert outcome.elapsed_seconds >= 0
    assert set(outcome.pngs) == {"live-signal%2Ftrace.png"}
    assert mpl_image.imread(BytesIO(outcome.pngs["live-signal%2Ftrace.png"])).shape[
        :2
    ] == (300, 900)
    assert list(tmp_path.iterdir()) == []


def test_run_rejects_result_shape_that_disagrees_with_axes(
    environment: SimulationEnvironment,
):
    class WrongShape(ProbeExperiment):
        def run(self, config: SavingCfg, *, context: RunContext) -> SavingResult:
            result = super().run(config, context=context)
            result.signal = result.signal[:2]
            return result

    with pytest.raises(ValueError, match="shape|dimensions"):
        probe.run_stage(WrongShape(), SavingCfg(), environment)


@pytest.mark.parametrize(
    "field, dtype", [("frequency", "float32"), ("signal", "complex64")]
)
def test_run_rejects_result_dtype_that_disagrees_with_axes(
    environment: SimulationEnvironment,
    field: str,
    dtype: str,
):
    class WrongDtype(ProbeExperiment):
        def run(self, config: SavingCfg, *, context: RunContext) -> SavingResult:
            result = super().run(config, context=context)
            setattr(result, field, getattr(result, field).astype(dtype))
            return result

    with pytest.raises(ValueError, match=rf"{field}.*dtype|dtype.*{field}"):
        probe.run_stage(WrongDtype(), SavingCfg(), environment)


@dataclass(frozen=True)
class Totals:
    sums: np.ndarray


@dataclass(frozen=True)
class NestedResult:
    stats: Totals


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_run_checks_the_dtype_of_data_inside_a_result_field(
    environment: SimulationEnvironment, dtype: str
):
    class Nested(Experiment[NestedResult, SavingCfg]):
        AXES_SPEC = GroupedAxesSpec(
            variables=(
                VariableSpec(
                    variable="counts",
                    axes=(VariableAxisSpec.generated_arange(label="Class", unit=""),),
                    z=VariableZSpec("stats.sums", label="Counts", unit="count"),
                ),
            ),
            result_type=NestedResult,
            cfg_type=SavingCfg,
            tag="test/nested",
            result_builder=lambda data: NestedResult(Totals(data.variable("counts").z)),
        )

        def run(self, config: SavingCfg, *, context: RunContext) -> NestedResult:
            return NestedResult(Totals(np.ones(3, dtype=dtype)))

    if dtype == "float64":
        outcome = probe.run_stage(Nested(), SavingCfg(), environment)
        np.testing.assert_array_equal(outcome.record.result.stats.sums, np.ones(3))
    else:
        with pytest.raises(ValueError, match=r"stats\.sums.*float32"):
            probe.run_stage(Nested(), SavingCfg(), environment)


@pytest.mark.parametrize(
    "case", ["absent", "valid", "wrong-optional", "wrong-required"]
)
def test_run_checks_exact_dtypes_only_for_present_optional_variables(
    environment: SimulationEnvironment,
    case: str,
) -> None:
    class OptionalDiagnostic(Experiment[DiagnosticResult, DiagnosticCfg]):
        AXES_SPEC = diagnostic_spec()

        def run(
            self, cfg: DiagnosticCfg, /, *, context: RunContext
        ) -> DiagnosticResult:
            del cfg, context
            result = diagnostic_record(
                present=case in {"valid", "wrong-optional"}
            ).result
            if case == "wrong-optional":
                assert result.diagnostics is not None
                return replace(
                    result, diagnostics=result.diagnostics.astype(np.float32)
                )
            if case == "wrong-required":
                return replace(result, signal=result.signal.astype(np.complex64))
            return result

    experiment = OptionalDiagnostic()
    if case.startswith("wrong"):
        field = "diagnostics" if case == "wrong-optional" else "signal"
        with pytest.raises(ValueError, match=rf"{field}.*dtype"):
            probe.run_stage(experiment, DiagnosticCfg(), environment)
    else:
        run = probe.run_stage(experiment, DiagnosticCfg(), environment)
        assert (run.record.result.diagnostics is None) == (case == "absent")


@pytest.mark.parametrize("failure", ["run", "live"])
def test_run_propagates_original_run_or_live_update_error(
    environment: SimulationEnvironment,
    failure: str,
):
    error = RuntimeError("synthetic stage error")

    class Broken(ProbeExperiment):
        def run(self, config: SavingCfg, *, context: RunContext) -> SavingResult:
            if failure == "run":
                raise error
            result = super().run(config, context=context)

            @context.plots.on_plot_thread
            def broken_draw(_payload: None):
                raise error

            broken_draw(None)
            return result

    with pytest.raises(RuntimeError) as caught:
        probe.run_stage(Broken(), SavingCfg(), environment)
    assert caught.value is error
