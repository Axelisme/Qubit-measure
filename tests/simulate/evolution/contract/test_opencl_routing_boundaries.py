"""OpenCL routing, fallback and execution lifetime contracts."""

import gc
import sys
import weakref
from collections.abc import Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from zcu_tools.simulate import routing
from zcu_tools.simulate.evolution import (
    Engine,
    EnvelopeSpec,
    TimelineBatch,
    merge_path_diagnostics,
    warmup_opencl,
)

from tests.simulators import _warmup_opencl as driver

from .accuracy_cases import (
    accuracy_case,
    coherent_source,
    cpu_dp54_case,
    drive_track,
    timeline,
)
from .reference import density_error
from .synthetic_models import synthetic_model


@pytest.fixture
def stub_opencl(monkeypatch: pytest.MonkeyPatch) -> str:
    """Install a working device at the optional OpenCL runner boundary."""
    from zcu_tools.simulate.evolution.kernels import _dop853_opencl

    class DeviceStub:
        execution_device = "opencl:stub/driver/kernel/pyopencl"

        def check_device(self) -> None:
            pass

        def cached_build_failure(self, dimension: int, *, dp54: bool) -> None:
            return None

        def compile_variant(self, dimension: int, *, dp54: bool) -> None:
            return None

        def advance(
            self,
            data: object,
            row_models: object,
            states: np.ndarray,
            budget: float,
            *,
            dp54: bool,
        ) -> np.ndarray:
            # Encode the device's actual tableau argument in a normalized endpoint.
            endpoints = np.zeros_like(states)
            marker = 1 if dp54 else 0
            endpoints[:, marker, marker] = 1
            return endpoints

        def close(self) -> None:
            pass

    # The optional GPU numerical collaborator is outside the routing contract.
    # CPU CI has no public way to supply a device, so replace just its runner.
    monkeypatch.setattr(_dop853_opencl, "OpenCLDOP853", DeviceStub)
    return DeviceStub.execution_device


@pytest.mark.parametrize(
    ("budget", "dp54"),
    [
        pytest.param(0.999e-3, False, id="under-budget"),
        pytest.param(1e-3, True, id="inclusive-budget"),
    ],
)
@pytest.mark.parametrize("case_name", ["sampled_gaussian_9", "cpu_dp54_two_tone_960"])
def test_opencl_dop853_selects_tableau_by_budget(
    stub_opencl: str, budget: float, dp54: bool, case_name: str
) -> None:
    case = (
        accuracy_case(case_name)
        if case_name == "sampled_gaussian_9"
        else cpu_dp54_case(case_name)
    )
    with (
        closing(case.source),
        closing(Engine(1, backend="opencl")) as engine,
    ):
        result = routing.evolve(
            engine,
            case.source,
            (case.batch,),
            budget=budget,
            telemetry=True,
            families=case.families,
        )

    assert result.paths.execution_device == stub_opencl
    report = result.paths.routing["dop853"]
    assert report.opencl_rows == len(case.batch.points)
    assert report.dp54_rows == (report.opencl_rows if dp54 else 0)
    assert report.dop853_rows == (0 if dp54 else report.opencl_rows)
    # Telemetry alone can agree with the plan while the runner gets the wrong flag.
    marker = 1 if dp54 else 0
    np.testing.assert_array_equal(result.densities[:, marker, marker], 1)


def test_explicit_collapse_stays_on_cpu_with_an_eligible_opencl_control(
    stub_opencl: str,
) -> None:
    case = accuracy_case("sampled_gaussian_9")
    model = case.source.model((0,))
    jump = np.zeros_like(model.eigenvectors)
    jump[0, 1] = 0.2j
    with (
        closing(case.source),
        closing(coherent_source(replace(model, collapse_operators=(jump,)))) as full,
        closing(Engine(1, backend="opencl")) as engine,
    ):
        control = routing.evolve(
            engine,
            case.source,
            (case.batch,),
            budget=1e-3,
            telemetry=True,
            families=case.families,
        )
        result = routing.evolve(
            engine,
            full,
            (case.batch,),
            budget=1e-3,
            telemetry=True,
            families=case.families,
        )

    count = len(case.batch.points)
    assert control.paths.execution_device == stub_opencl
    assert control.paths.routing["dop853"].opencl_rows == count
    assert result.paths.execution_device == "cpu"
    report = result.paths.routing["dop853"]
    assert report.opencl_rows == report.dp54_rows == 0
    assert report.dop853_rows == count


def test_explicit_opencl_raises_during_construction_without_a_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Replace only the optional loader's discovery boundary; no driver needed.
    try:
        import pyopencl as cl
    except ImportError:
        monkeypatch.setitem(
            sys.modules, "pyopencl", SimpleNamespace(get_platforms=list)
        )
    else:
        monkeypatch.setattr(cl, "get_platforms", list)
    with pytest.raises(RuntimeError, match="cl_khr_fp64"):
        Engine(1, backend="opencl")


@pytest.mark.requires_opencl
def test_explicit_opencl_raises_during_construction_when_probe_build_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyopencl as cl

    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))

    def reject_build(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected probe compiler rejection")

    monkeypatch.setattr(cl.Program, "build", reject_build)
    with (
        pytest.raises(RuntimeError, match="probe build failed.*compiler rejection"),
        closing(Engine(1, backend="opencl")),
    ):
        pass


def test_auto_probes_only_on_eligible_work_and_retains_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    def no_platforms() -> list[object]:
        nonlocal attempts
        attempts += 1
        return []

    # Observe discovery at the third-party boundary, without requiring pyopencl.
    monkeypatch.setitem(
        sys.modules, "pyopencl", SimpleNamespace(get_platforms=no_platforms)
    )
    case = accuracy_case("sampled_gaussian_9")
    clipped = replace(
        case.batch,
        tracks=tuple(
            replace(track, duration_ns=track.duration_ns + 10)
            for track in case.batch.tracks
        ),
    )
    with (
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(2)) as auto,
    ):
        routing.evolve(
            auto, case.source, (clipped,), telemetry=True, families=case.families
        )
        expected = routing.evolve(
            cpu, case.source, (case.batch,), telemetry=True, families=case.families
        )
        assert attempts == 0
        for _ in range(2):
            actual = routing.evolve(
                auto, case.source, (case.batch,), telemetry=True, families=case.families
            )
            assert actual.densities.tobytes() == expected.densities.tobytes()
            report = actual.paths.routing["dop853"]
            assert report.opencl_rows == 0
            assert report.opencl_detection_error is not None
            assert "cl_khr_fp64" in report.opencl_detection_error
    assert attempts == 1


@pytest.mark.requires_opencl
def test_auto_rejects_a_wrong_device_endpoint_and_remembers_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyopencl as cl

    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    case = accuracy_case("sampled_gaussian_9")
    copy = cl.enqueue_copy

    def corrupt_download(
        queue: cl.CommandQueue,
        dest: np.ndarray | cl.Buffer,
        src: np.ndarray | cl.Buffer,
        *,
        is_blocking: bool,
    ) -> cl.Event:
        if isinstance(dest, cl.Buffer) and isinstance(src, np.ndarray):
            return copy(queue, dest, src, is_blocking=is_blocking)
        if isinstance(dest, np.ndarray) and isinstance(src, cl.Buffer):
            event = copy(queue, dest, src, is_blocking=is_blocking)
            if dest.dtype == np.complex64:
                dest.fill(0)
                dest[:, 0, 0] = 1
            return event
        raise AssertionError("expected host/device transfer")

    with closing(Engine(1, backend="cpu")) as cpu:
        expected = routing.evolve(
            cpu, case.source, (case.batch,), families=case.families
        )
    with monkeypatch.context() as driver:
        driver.setattr(cl, "enqueue_copy", corrupt_download)
        with closing(Engine(1)) as auto:
            first = routing.evolve(
                auto, case.source, (case.batch,), telemetry=True, families=case.families
            )
    with closing(Engine(1)) as restarted:
        second = routing.evolve(
            restarted,
            case.source,
            (case.batch,),
            telemetry=True,
            families=case.families,
        )
    for result in (first, second):
        report = result.paths.routing["dop853"]
        assert report.opencl_detection_error is not None
        assert "self-test" in report.opencl_detection_error
        assert report.opencl_rows == 0
        assert result.densities.tobytes() == expected.densities.tobytes()
    assert (
        first.paths.routing["dop853"].opencl_detection_error
        == second.paths.routing["dop853"].opencl_detection_error
    )


@pytest.mark.requires_opencl
def test_auto_keeps_gpu_when_the_detection_result_cannot_be_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    replace_file = Path.replace
    blocked = 0

    def reject_detection_write(path: Path, target: str | Path) -> Path:
        nonlocal blocked
        destination = Path(target)
        if destination.parent.name == "detection" and destination.is_relative_to(
            tmp_path
        ):
            blocked += 1
            raise OSError("injected detection cache write failure")
        return replace_file(path, target)

    source = coherent_source(synthetic_model(32))
    batch = _dense_batch(1)
    with closing(source), closing(Engine(2)) as auto:
        with monkeypatch.context() as filesystem:
            filesystem.setattr(Path, "replace", reject_detection_write)
            device = auto.detect_execution_device()
        assert blocked == 1
        assert device.startswith("opencl:")
        result = routing.evolve(
            auto, source, (batch,), telemetry=True, families=("dop853",)
        )
    assert result.paths.execution_device == device
    assert result.paths.routing["dop853"].opencl_rows == 1


def _dense_batch(count: int) -> TimelineBatch:
    dense = timeline(count, 100.0)
    knots = np.linspace(0, 100.0, 960)
    envelope = EnvelopeSpec(
        "sampled", np.sin(np.pi * knots / 100).astype(complex), knots
    )
    return replace(
        dense,
        tracks=(
            drive_track(dense, envelope, frequency=0.129, gain=0.003),
            drive_track(dense, envelope, frequency=0.17, gain=-0.007),
        ),
    )


def test_auto_retries_transient_warmup_build_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from zcu_tools.simulate.evolution.kernels import _dop853_opencl

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "pyopencl", driver)
    # This driver double builds but does not execute kernels. Keep discovery,
    # probe build, cache lookup and prepare intact; replace only the numerics.
    monkeypatch.setattr(_dop853_opencl, "endpoint_error", lambda *a, **kw: 0.0)
    monkeypatch.setattr(
        _dop853_opencl.OpenCLDOP853,
        "advance",
        lambda self, data, rows, states, *a, **kw: states,
    )
    reject = tmp_path / "fail-dop853"
    reject.touch()
    failures = warmup_opencl(32)
    assert len(failures) == 1 and "temporary compiler rejection" in failures[0]
    reject.unlink()

    batch = _dense_batch(1)
    source = coherent_source(synthetic_model(32))
    with closing(source), closing(Engine(1, backend="auto")) as engine:
        result = routing.evolve(
            engine,
            source,
            (batch,),
            budget=0.999e-3,
            telemetry=True,
            families=("dop853",),
        )
    report = result.paths.routing["dop853"]
    assert report.opencl_detection_error is None
    assert report.opencl_rows == 1
    builds = (tmp_path / "opencl-builds").read_text().splitlines()
    assert sum("-DD=32 " in line and line.endswith("-DDP54=0") for line in builds) == 2


def test_auto_reprices_the_dp54_cpu_alternative(stub_opencl: str) -> None:
    # For one dense 13-level endpoint the GPU launch/trial floor dominates.
    # Its price sits between the DOP853 and calibrated DP5(4) CPU prices.
    batch = _dense_batch(1)
    with (
        closing(coherent_source(synthetic_model(13))) as source,
        closing(Engine(1, backend="auto")) as engine,
    ):
        tight = routing.evolve(
            engine,
            source,
            (batch,),
            budget=0.999e-3,
            telemetry=True,
            families=("dop853",),
        )
        loose = routing.evolve(
            engine, source, (batch,), budget=1e-3, telemetry=True, families=("dop853",)
        )

    assert tight.paths.execution_device == "cpu"
    assert tight.paths.routing["dop853"].dop853_rows == 1
    assert loose.paths.execution_device == stub_opencl
    assert loose.paths.routing["dop853"].opencl_rows == 1


def test_auto_reprices_the_dp54_opencl_alternative(stub_opencl: str) -> None:
    # A sparse 20-level endpoint is cheaper on CPU with the old GPU price,
    # even with CPU DP5(4). The lower GPU compute price tips the comparison.
    case = cpu_dp54_case("cpu_dp54_short_sampled")
    with (
        closing(case.source),
        closing(coherent_source(synthetic_model(20))) as source,
        closing(Engine(1)) as engine,
    ):
        tight = routing.evolve(
            engine,
            source,
            (case.batch,),
            budget=0.999e-3,
            telemetry=True,
            families=case.families,
        )
        loose = routing.evolve(
            engine,
            source,
            (case.batch,),
            budget=1e-3,
            telemetry=True,
            families=case.families,
        )

    assert tight.paths.routing["dop853"].opencl_rows == 0
    assert loose.paths.execution_device == stub_opencl
    assert loose.paths.routing["dop853"].opencl_rows == 1


@pytest.mark.requires_opencl
def test_auto_prices_small_and_wide_dense_acquires(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    small = accuracy_case("sampled_gaussian_9")
    dense = _dense_batch(12)
    source = coherent_source(synthetic_model(32))
    with (
        closing(Engine(2, backend="cpu")) as cpu,
        closing(Engine(2)) as auto,
    ):
        small_cpu = routing.evolve(
            cpu, small.source, (small.batch,), families=small.families
        )
        small_auto = routing.evolve(
            auto, small.source, (small.batch,), telemetry=True, families=small.families
        )
        assert small_auto.paths.routing["dop853"].opencl_rows == 0
        assert small_auto.paths.routing["dop853"].opencl_detection_error is None
        assert small_auto.densities.tobytes() == small_cpu.densities.tobytes()
        dense_cpu = routing.evolve(cpu, source, (dense,), families=small.families)
        dense_auto = routing.evolve(
            auto, source, (dense,), telemetry=True, families=small.families
        )
        assert dense_auto.paths.routing["dop853"].opencl_rows == len(dense.points)
        assert density_error(dense_auto.densities, dense_cpu.densities) < 1e-3


@pytest.mark.requires_opencl
def test_opencl_price_does_not_depend_on_engine_or_disk_warmth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyopencl as cl

    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    source = coherent_source(synthetic_model(32))
    narrow, wide = _dense_batch(1), _dense_batch(12)
    with closing(Engine(2)) as auto:
        cold = routing.evolve(
            auto, source, (narrow,), telemetry=True, families=("dop853",)
        )
        routing.evolve(auto, source, (wide,), families=("dop853",))
        warm = routing.evolve(
            auto, source, (narrow,), telemetry=True, families=("dop853",)
        )
    with closing(Engine(2)) as restarted:
        again = routing.evolve(
            restarted, source, (narrow,), telemetry=True, families=("dop853",)
        )
    for result in (cold, warm, again):
        assert result.paths.routing["dop853"].opencl_rows == 1
        assert result.densities.tobytes() == cold.densities.tobytes()

    def bad_launch(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected GPU execution failure")

    monkeypatch.setattr(cl, "Kernel", bad_launch)
    with (
        closing(Engine(2)) as restarted,
        pytest.raises(RuntimeError, match="injected GPU execution failure"),
    ):
        routing.evolve(restarted, source, (wide,), families=("dop853",))


@pytest.mark.requires_opencl
def test_auto_routing_and_density_do_not_depend_on_chunk_count() -> None:
    source = coherent_source(synthetic_model(32))
    batch = _dense_batch(12)
    with (
        closing(Engine(2, chunks_per_worker=1)) as coarse,
        closing(Engine(2, chunks_per_worker=6)) as fine,
    ):
        coarse_result = routing.evolve(
            coarse, source, (batch,), telemetry=True, families=("dop853",)
        )
        fine_result = routing.evolve(
            fine, source, (batch,), telemetry=True, families=("dop853",)
        )
    for result in (coarse_result, fine_result):
        assert result.paths.routing["dop853"].opencl_rows == len(batch.points)
    assert fine_result.paths.execution_device == coarse_result.paths.execution_device
    assert fine_result.densities.tobytes() == coarse_result.densities.tobytes()


@pytest.mark.requires_opencl
def test_auto_isolates_a_failing_dimension_tableau_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyopencl as cl

    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    build = cl.Program.build
    failures = 0

    def build_device_program(
        program: cl.Program,
        options: str | Sequence[str] | None = None,
        devices: Sequence[cl.Device] | None = None,
        cache_dir: str | None = None,
    ) -> cl.Program:
        nonlocal failures
        defines = options.split() if isinstance(options, str) else options or ()
        if "-DD=32" in defines and "-DDP54=1" in defines:
            failures += 1
            raise RuntimeError("injected d32 DP5(4) compiler rejection")
        return build(program, options=options, devices=devices, cache_dir=cache_dir)

    monkeypatch.setattr(cl.Program, "build", build_device_program)
    source = coherent_source(synthetic_model(32))
    good_source = coherent_source(synthetic_model(24))
    batch = _dense_batch(12)
    with (
        closing(Engine(2)) as auto,
        closing(Engine(2, backend="cpu")) as cpu,
    ):
        expected = routing.evolve(cpu, source, (batch,), families=("dop853",))
        declined = routing.evolve(
            auto, source, (batch,), telemetry=True, families=("dop853",)
        )
        tight = routing.evolve(
            auto,
            source,
            (batch,),
            budget=0.999e-3,
            telemetry=True,
            families=("dop853",),
        )
        supported = routing.evolve(
            auto, good_source, (_dense_batch(24),), telemetry=True, families=("dop853",)
        )
    with closing(Engine(2)) as restarted:
        cached = routing.evolve(
            restarted, source, (batch,), telemetry=True, families=("dop853",)
        )
    for result in (declined, cached):
        assert result.paths.execution_device == "cpu"
        assert result.densities.tobytes() == expected.densities.tobytes()
        report = result.paths.routing["dop853"]
        assert report.opencl_rows == 0
        assert report.opencl_detection_error is not None
        assert "dimension 32" in report.opencl_detection_error
        assert "injected d32 DP5(4) compiler rejection" in report.opencl_detection_error
    assert failures == 1
    tight_report = tight.paths.routing["dop853"]
    assert tight_report.opencl_rows == tight_report.dop853_rows == len(batch.points)
    assert tight_report.opencl_detection_error is None
    assert supported.paths.routing["dop853"].opencl_rows == 24
    assert supported.paths.routing["dop853"].opencl_detection_error is None
    with (
        closing(Engine(2, backend="opencl")) as forced,
        pytest.raises(RuntimeError, match=r"injected d32 DP5\(4\) compiler rejection"),
    ):
        routing.evolve(forced, source, (batch,), families=("dop853",))


@pytest.mark.requires_opencl
def test_opencl_engine_close_releases_its_context() -> None:
    import pyopencl as cl

    def contexts() -> set[weakref.ReferenceType[cl.Context]]:
        return {
            weakref.ref(obj) for obj in gc.get_objects() if isinstance(obj, cl.Context)
        }

    case = accuracy_case("sampled_gaussian_9")
    before = contexts()
    with closing(Engine(1, backend="opencl")) as gpu:
        result = routing.evolve(
            gpu, case.source, (case.batch,), telemetry=True, families=case.families
        )
        assert result.paths.routing["dop853"].opencl_rows == len(case.batch.points)
        created = contexts() - before
        assert len(created) == 1
    gc.collect()
    assert all(context() is None for context in created)


@pytest.mark.requires_opencl
def test_opencl_limits_the_union_of_both_tone_grids() -> None:
    case = accuracy_case("sampled_gaussian_9")
    # The grids share only their endpoints. Each tone stays well below the
    # limit, but their union reaches 960 knots and then exceeds it by one.
    grid = np.linspace(0, 100.0, 481)
    other = np.r_[0.0, (grid[:-2] + grid[1:-1]) / 2, 100.0]

    def sampled(times: np.ndarray) -> EnvelopeSpec:
        return EnvelopeSpec(
            "sampled", np.sin(np.pi * times / 100).astype(np.complex128), times
        )

    first, second = case.batch.tracks
    batches = tuple(
        replace(
            case.batch,
            points=case.batch.points + 2 * i,
            tracks=(
                replace(first, envelopes=(sampled(grid),)),
                replace(second, envelopes=(sampled(times),)),
            ),
        )
        for i, times in enumerate((other, np.r_[other[:-1], 99.9, 100.0]))
    )
    with (
        closing(Engine(1, backend="cpu")) as cpu,
        closing(Engine(1, backend="opencl")) as gpu,
    ):
        expected = routing.evolve(cpu, case.source, batches, families=case.families)
        actual = routing.evolve(
            gpu, case.source, batches, telemetry=True, families=case.families
        )
    assert actual.paths.routing["dop853"].opencl_rows == len(case.batch.points)
    assert actual.densities[2:].tobytes() == expected.densities[2:].tobytes()
    assert density_error(actual.densities[:2], expected.densities[:2]) < 1e-3


@pytest.mark.requires_opencl
def test_opencl_keeps_clipped_pulses_and_touching_dop853_chains_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pyopencl as cl

    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    case = accuracy_case("sampled_gaussian_9")
    full = case.batch
    clipped = replace(
        full,
        points=full.points + 2,
        tracks=tuple(replace(t, duration_ns=t.duration_ns + 10) for t in full.tracks),
    )
    split = replace(full, points=full.points + 4, segment_boundaries=((50.0,), (50.0,)))
    batches = (full, clipped, split)
    with (
        closing(Engine(2, backend="cpu")) as cpu,
        closing(Engine(2, backend="opencl")) as gpu,
    ):
        expected = routing.evolve(cpu, case.source, batches, families=case.families)
        actual = routing.evolve(
            gpu, case.source, batches, telemetry=True, families=case.families
        )
    assert actual.paths.segments_by_kernel == {"dop853": 8}
    assert actual.paths.routing["dop853"].opencl_rows == len(full.points)
    np.testing.assert_array_equal(actual.points, expected.points)
    assert actual.densities[2:].tobytes() == expected.densities[2:].tobytes()
    assert density_error(actual.densities[:2], expected.densities[:2]) < 1e-3
    assert expected.paths.execution_device == "cpu"
    identity = actual.paths.execution_device
    assert identity.startswith("opencl:")
    name, driver, kernel, binding = identity.removeprefix("opencl:").rsplit("/", 3)
    assert (name, driver) in {
        (device.name, device.driver_version)
        for platform in cl.get_platforms()
        for device in platform.get_devices(device_type=cl.device_type.GPU)
    }
    assert kernel
    assert binding == cl.VERSION_TEXT
    reused = actual.paths.for_reuse(telemetry=False)
    assert reused.execution_device == actual.paths.execution_device
    assert (
        merge_path_diagnostics((expected.paths, actual.paths, reused)).execution_device
        == actual.paths.execution_device
    )
