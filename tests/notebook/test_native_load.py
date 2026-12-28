"""Notebook native restore through synthetic cores, without hardware or widgets."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.cfg_model import ConfigBase
from zcu_tools.datafile import load, load_labber_data, save
from zcu_tools.device import DeviceManager
from zcu_tools.experiment import (
    AxesSpec,
    Axis,
    CfgUnavailableWarning,
    Experiment,
    GroupedAxesSpec,
    GroupedLoadData,
    RunRecord,
    VariableAxisSpec,
    VariableSpec,
    VariableZSpec,
    ZSpec,
)
from zcu_tools.experiment.context import RunContext
from zcu_tools.experiment.native_persistence import (
    metadata_from_container,
    restore_run,
    save_run,
)
from zcu_tools.notebook import NotebookAdapter
from zcu_tools.plotting.plots import NonPresentingHost, Plots

from tests._native_support import native_metadata
from tests.experiment._saving_support import NamedSavingCore, SavingCfg


class NativeCfg(ConfigBase):
    gain: float = 1.0


@dataclass
class NativeResult:
    frequency: NDArray[np.float64]
    signal: NDArray[np.complex128]
    delay: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    decay: NDArray[np.float64] = field(default_factory=lambda: np.array([]))


class NativeCore(Experiment[NativeResult, NativeCfg]):
    AXES_SPEC: ClassVar[AxesSpec[NativeResult, NativeCfg]] = AxesSpec(
        axes=(Axis("frequency", "Frequency", "Hz", scale=1e6),),
        z=ZSpec("signal", "Signal", "V", scale=1e-3),
        result_type=NativeResult,
        cfg_type=NativeCfg,
        tag="test/notebook-native",
    )

    def run(self, config: NativeCfg, *, context: RunContext) -> NativeResult:
        return NativeResult(
            np.array([4000.0, 5000.0]),
            np.array([2 + 3j, 4 - 5j], dtype=np.complex128) * config.gain,
        )

    def analyze(
        self, source: RunRecord[NativeCfg, NativeResult], options: None, *, plots: Plots
    ) -> float:
        return float(source.result.signal.real.sum())


def build_grouped(data: GroupedLoadData[NativeCfg]) -> NativeResult:
    signal, decay = data.variable("signal"), data.variable("decay")
    return NativeResult(signal.axes[0], signal.z, decay.axes[0], decay.z)


class GroupedCore(NativeCore):
    AXES_SPEC: ClassVar[GroupedAxesSpec[NativeResult, NativeCfg]] = GroupedAxesSpec(
        variables=(
            VariableSpec(
                "signal",
                (
                    VariableAxisSpec(
                        label="Frequency", unit="Hz", field_name="frequency", scale=1e6
                    ),
                ),
                VariableZSpec(
                    "signal", label="Signal", unit="V", scale=1e-3, dtype=np.complex128
                ),
            ),
            VariableSpec(
                "decay",
                (
                    VariableAxisSpec(
                        label="Delay", unit="s", field_name="delay", scale=1e-6
                    ),
                ),
                VariableZSpec("decay", label="Decay", unit="", dtype=np.float64),
            ),
        ),
        result_type=NativeResult,
        cfg_type=NativeCfg,
        tag="test/notebook-grouped-native",
        result_builder=build_grouped,
    )

    def run(self, config: NativeCfg, *, context: RunContext) -> NativeResult:
        result = super().run(config, context=context)
        return replace(
            result, delay=np.array([1.0, 2.0, 3.0]), decay=np.array([0.5, 0.3, 0.1])
        )


def assert_loaded_result(result: NativeResult, *, grouped: bool) -> None:
    """Check the synthetic experiment's known memory-unit data."""
    np.testing.assert_allclose(result.frequency, [4000.0, 5000.0])
    np.testing.assert_allclose(result.signal, [4 + 6j, 8 - 10j])
    if grouped:
        np.testing.assert_allclose(result.delay, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(result.decay, [0.5, 0.3, 0.1])


@pytest.mark.parametrize("grouped", [False, True], ids=["single", "grouped"])
@pytest.mark.parametrize("cfg_unavailable", [False, True], ids=["typed-cfg", "no-cfg"])
def test_native_load_publishes_shared_restore_and_retains_previous_on_failure(
    tmp_path: Path, grouped: bool, cfg_unavailable: bool
) -> None:
    core = GroupedCore() if grouped else NativeCore()
    adapter = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(core)
    previous = adapter.run(NativeCfg(gain=2.0))
    analysis = adapter.analyze(None)
    evidence = adapter.acquisition_for(previous)
    path = tmp_path / "data.h5"
    save_run(
        replace(
            previous,
            metadata=native_metadata(core.AXES_SPEC.tag).model_dump(mode="json"),
        ),
        path,
        spec=core.AXES_SPEC,
    )
    stored = load(path)
    if cfg_unavailable:
        stored = replace(
            stored,
            docs={**stored.docs, "cfg": {**stored.docs["cfg"], "values": {"gain": []}}},
        )
        save(path, stored, replace=True)

    with pytest.raises(FileNotFoundError):
        adapter.load(tmp_path / "missing.h5")
    assert adapter.last_run is previous
    assert adapter.analysis is analysis
    assert adapter.acquisition_for(previous) == evidence

    if cfg_unavailable:
        with pytest.warns(CfgUnavailableWarning) as core_warning:
            expected = restore_run(stored, spec=core.AXES_SPEC).record
        with pytest.warns(CfgUnavailableWarning) as notebook_warning:
            try:
                loaded = adapter.load(path)
            except ValueError as error:
                pytest.fail(f"Notebook rejected valid native data: {error}")
        assert str(notebook_warning[0].message) == str(core_warning[0].message)
        assert loaded.cfg is None
    else:
        expected = restore_run(stored, spec=core.AXES_SPEC).record
        try:
            loaded = adapter.load(path)
        except ValueError as error:
            pytest.fail(f"Notebook rejected valid native data: {error}")
        assert loaded.cfg == NativeCfg(gain=2.0)

    assert adapter.last_run is loaded
    assert adapter.analysis is None
    assert adapter.run_presentation is None
    assert adapter.analysis_presentation is None
    with pytest.raises(ValueError, match="No acquisition evidence"):
        adapter.acquisition_for(loaded)
    for name in ("frequency", "signal", "delay", "decay"):
        np.testing.assert_allclose(
            getattr(loaded.result, name), getattr(expected.result, name)
        )
    assert_loaded_result(loaded.result, grouped=grouped)

    offline = NotebookAdapter(host=NonPresentingHost())(core)
    analyzed = offline.analyze(None, source=loaded)
    assert analyzed.source is loaded
    assert analyzed.result == 12.0
    assert offline.last_run is None

    with pytest.raises(ValueError, match="No acquisition evidence"):
        adapter.acquisition_for(previous)


def test_unknown_historical_evidence_loads_without_inventing_acquisition(
    tmp_path: Path,
) -> None:
    core = NativeCore()
    path = tmp_path / "unknown.h5"
    source = RunRecord(
        cfg=NativeCfg(gain=2.0),
        result=NativeResult(np.array([4000.0, 5000.0]), np.array([4 + 6j, 8 - 10j])),
    )
    metadata = native_metadata(core.AXES_SPEC.tag).model_copy(
        update={"started_at": None, "completion": "unknown"}
    )
    try:
        save_run(
            replace(source, metadata=metadata.model_dump(mode="json")),
            path,
            spec=core.AXES_SPEC,
        )
        adapter = NotebookAdapter(host=NonPresentingHost())(core)
        loaded = adapter.load(path)
    except ValueError as error:
        pytest.fail(
            f"Unknown historical evidence must not prevent offline load: {error}"
        )
    assert adapter.last_run is loaded
    assert loaded.cfg == NativeCfg(gain=2.0)
    assert_loaded_result(loaded.result, grouped=False)
    assert adapter.analyze(None).result == 12.0
    with pytest.raises(ValueError, match="No acquisition evidence"):
        adapter.acquisition_for(loaded)
    assert metadata_from_container(load(path)) == metadata


def test_labber_save_selects_explicit_or_latest_source_and_exact_or_unique_path(
    tmp_path: Path,
) -> None:
    adapter = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(NativeCore())
    first = adapter.run(NativeCfg(gain=2.0))
    current = adapter.run(NativeCfg(gain=3.0))
    analysis = adapter.analyze(None, source=first)
    destination = tmp_path / "data.hdf5"
    destination.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        adapter.save(destination, source=first)
    assert destination.read_text(encoding="utf-8") == "existing"

    unique = adapter.save(
        destination, source=first, unique=True, comment="measurement A", tag="trial"
    )
    assert unique == tmp_path / "data_1.hdf5"
    exported = load_labber_data(str(unique))
    np.testing.assert_allclose(exported.z, [0.004 + 0.006j, 0.008 - 0.010j])
    assert json.loads(exported.comment)["comment"] == "measurement A"
    assert exported.tags == ["trial"]

    exact = adapter.save(tmp_path / "exact.h5")
    assert exact == tmp_path / "exact.hdf5"
    np.testing.assert_allclose(
        load_labber_data(str(exact)).z, [0.006 + 0.009j, 0.012 - 0.015j]
    )
    assert adapter.last_run is current
    assert adapter.analysis is analysis
    assert analysis.source is first


def test_named_array_notebook_reuses_loaded_configuration_for_export(
    tmp_path: Path,
) -> None:
    core = NamedSavingCore()
    adapter = NotebookAdapter()(core)
    path = tmp_path / "run.h5"
    cfg = SavingCfg(gain=2)
    metadata = native_metadata(core.RUN_SPEC.tag).model_dump(mode="json")
    save_run(
        RunRecord(cfg, core.run(cfg, context=None), metadata), path, spec=core.RUN_SPEC
    )
    restored = adapter.load(path)
    assert restored.cfg == cfg
    assert restored.metadata == metadata
    exported = load_labber_data(str(adapter.save(tmp_path / "signal")))
    np.testing.assert_array_equal(exported.z, [2 + 4j, 6 - 8j, 10 + 12j])
    np.testing.assert_array_equal(exported.axes[0].values, [1e9, 1.001e9, 1.002e9])


def test_offline_load_analyze_save_do_not_query_devices(tmp_path: Path) -> None:
    manager = Mock(spec=DeviceManager)
    manager.get_all_devices.side_effect = AssertionError("Offline device query")
    manager.get_all_info.side_effect = AssertionError("Offline device query")
    factory = NotebookAdapter(device_manager=manager, host=NonPresentingHost())
    first, second = factory(NativeCore()), factory(NativeCore())
    source = RunRecord(
        NativeCfg(gain=2.0),
        NativeResult(np.array([4000.0, 5000.0]), np.array([4 + 6j, 8 - 10j])),
    )
    path = tmp_path / "data.h5"
    save_run(
        replace(
            source,
            metadata=native_metadata(NativeCore.AXES_SPEC.tag).model_dump(mode="json"),
        ),
        path,
        spec=NativeCore.AXES_SPEC,
    )
    loaded = first.load(path)
    analysis = first.analyze(None)
    exported = first.save(tmp_path / "offline")
    assert analysis.source is loaded
    np.testing.assert_allclose(
        load_labber_data(str(exported)).z, [0.004 + 0.006j, 0.008 - 0.010j]
    )
    assert second.last_run is None
    assert second.analysis is None


def test_labber_only_export_is_rejected_without_replacing_notebook_results(
    tmp_path: Path,
) -> None:
    adapter = NotebookAdapter(
        soc=object(),
        soccfg=object(),
        device_manager=DeviceManager(),
        host=NonPresentingHost(),
    )(NativeCore())
    previous = adapter.run(NativeCfg())
    analysis = adapter.analyze(None)
    evidence = adapter.acquisition_for(previous)
    exported = adapter.save(tmp_path / "export.hdf5")

    with pytest.raises(ValueError, match="format"):
        adapter.load(exported)

    assert adapter.last_run is previous
    assert adapter.analysis is analysis
    assert adapter.acquisition_for(previous) == evidence
