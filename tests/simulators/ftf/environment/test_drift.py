"""Acquisition-frozen FTF loss streams through public source and binding seams."""

import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from zcu_tools.device import DeviceManager
from zcu_tools.program.v2.simulation import SimulationClock
from zcu_tools.simulate.boundary import RoundSignals
from zcu_tools.simulate.numeric_cache import NumericCache
from zcu_tools.simulators.ftf.config import parse_ftf
from zcu_tools.simulators.ftf.environment import FTFAcquisitionOptions, FTFSource, ftf
from zcu_tools.simulators.ftf.environment.drift import FTFCoherenceDrift

from tests.core._simulation import TIME_BASE
from tests.program._profiles import profile_soccfg
from tests.simulators.ftf.environment._templates import (
    expect_statistics,
    herald_template,
    request,
    settings,
    snapshot,
    template,
)

pytestmark = pytest.mark.sim


@pytest.fixture(autouse=True)
def bounded_blas_threads():
    # These small matrix seams do not benefit from serial-run BLAS fan-out.
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def test_projective_rounds_keep_acquisition_effective_losses_and_facts(tmp_path):
    now = [100.0]
    configuration = drift_settings()
    configuration = configuration.model_copy(
        update={"chip": configuration.chip.model_copy(update={"temperature_k": 1.0})}
    )
    template, readout = herald_template(controlled=True)
    source = FTFSource(
        configuration,
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        readout=readout,
        acquisition=FTFAcquisitionOptions(
            clock=SimulationClock(monotonic=lambda: now[0]),
            truth_log=tmp_path / "truth.jsonl",
        ),
    )
    try:
        source.begin_acquire(seed=123)
        effective = source.effective_settings
        facts = source.model_facts(snapshot())
        session = source.open_acquire(request(templates=(template,)))
        for index in range(2):
            now[0] += 2
            result = expect_statistics(session.sample_round(snapshot(), index))
            np.testing.assert_array_equal(
                result.state_counts.sum(axis=-1), session.request.reps
            )
            assert source.effective_settings == effective
            assert source.model_facts(snapshot()) is facts
            assert source.evaluations[0].projection_continued_states == ((2,), (2,))
        assert len((tmp_path / "truth.jsonl").read_text().splitlines()) == 3
    finally:
        source.close()


def drift_settings(*, sigma: float = 0.3):
    document = settings().model_dump(mode="json")
    for loop in ("f1", "coupler", "f2"):
        document["chip"][loop].update(q_cap=1e6, aphi=1e-6)
        if loop != "coupler":
            document["chip"][loop].update(xqp=1e-7, q_ind=1e8)
    document["drift"] = {
        loop: {
            name: {"sigma": sigma, "tau_s": 10.0}
            for name in (
                ("q_cap", "aphi") if loop == "coupler" else ("q_cap", "xqp", "aphi")
            )
        }
        for loop in ("f1", "coupler", "f2")
    }
    return parse_ftf(document).with_telemetry(enabled=False)


@contextmanager
def source_at(configuration, now, truth):
    source = FTFSource(
        configuration,
        DeviceManager(),
        soccfg=profile_soccfg("ftf"),
        acquisition=FTFAcquisitionOptions(
            clock=SimulationClock(monotonic=lambda: now[0]), truth_log=truth
        ),
    )
    try:
        yield source
    finally:
        source.close()


@pytest.mark.parametrize("selected_losses", [False, True], ids=["empty", "selected"])
@pytest.mark.parametrize(
    "invalid_time",
    [99.0, float("nan"), float("inf"), float("-inf")],
    ids=["backward", "nan", "positive-infinity", "negative-infinity"],
)
def test_sample_rejects_invalid_time_without_appending_truth(
    tmp_path: Path, selected_losses: bool, invalid_time: float
):
    document = drift_settings().model_dump(mode="json")
    if not selected_losses:
        document["drift"] = {}
    truth = tmp_path / "truth.jsonl"
    drift = FTFCoherenceDrift(parse_ftf(document), seed=123, truth_log=truth)
    drift.sample(100.0)
    previous_truth = truth.read_bytes()

    with pytest.raises(ValueError, match=r".+"):
        drift.sample(invalid_time)

    assert truth.read_bytes() == previous_truth
    drift.sample(100.0)
    drift.sample(101.0)
    rows = [json.loads(line) for line in truth.read_text().splitlines()]
    assert [row["sim_now"] for row in rows] == [100.0] * 6 + [101.0] * 3


def test_loop_streams_rebuild_from_seed_and_time_and_log_nullable_squid_losses(
    tmp_path: Path,
):
    configuration = drift_settings()
    sequences = []
    sessions = []
    for run in range(2):
        now = [100.0]
        truth = tmp_path / f"run-{run}.jsonl"
        with source_at(configuration, now, truth) as source:
            sequence = []
            identities = []
            for now[0] in (100.0, 103.0, 125.0):
                source.begin_acquire(seed=123)
                effective = source.effective_settings
                assert effective.drift is None
                identities.append(source.identity)
                sequence.append(effective.chip)
            assert len(set(identities)) == 3
            rows = [json.loads(line) for line in truth.read_text().splitlines()]
            assert [row["qubit"] for row in rows] == ["f1", "coupler", "f2"] * 3
            assert [row["sim_now"] for row in rows] == [100.0] * 3 + [103.0] * 3 + [
                125.0
            ] * 3
            assert len({row["session"] for row in rows}) == 1
            sessions.append(rows[0]["session"])
            assert all(row["wall_time"].endswith("+00:00") for row in rows)
            assert all(
                row["q_ind"] is None and row["xqp"] is None for row in rows[1::3]
            )
            for index, chip in enumerate(sequence):
                for offset, loop in enumerate(("f1", "coupler", "f2")):
                    for name in (
                        ("q_cap", "aphi")
                        if loop == "coupler"
                        else ("q_cap", "q_ind", "xqp", "aphi")
                    ):
                        assert rows[index * 3 + offset][name] == getattr(
                            getattr(chip, loop), name
                        )
            assert sequence[0] == configuration.chip
            for loop in ("f1", "coupler", "f2"):
                for name in (
                    ("q_cap", "aphi") if loop == "coupler" else ("q_cap", "xqp", "aphi")
                ):
                    assert getattr(getattr(sequence[1], loop), name) != getattr(
                        getattr(sequence[0], loop), name
                    )
            assert (
                len(
                    {
                        getattr(sequence[1], loop).q_cap
                        for loop in ("f1", "coupler", "f2")
                    }
                )
                == 3
            )
            sequences.append(sequence)
    assert sequences[0] == sequences[1]
    assert sessions[0] != sessions[1]


def test_begin_invalidates_previous_session_before_new_request(tmp_path: Path):
    now = [100.0]
    with source_at(drift_settings(), now, tmp_path / "truth.jsonl") as source:
        old = source.open_acquire(request())
        now[0] += 10.0
        source.begin_acquire(seed=123)
        with pytest.raises(RuntimeError, match="no longer active"):
            old.sample_round(snapshot(), 0)


def test_reopened_source_reuses_only_fixed_loss_photon_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    # The same transfer can come from RAM, a disk read, or a new calculation.
    reads: list[bool] = []
    writes: list[bytes] = []
    lookup = NumericCache.get
    publish = NumericCache.put

    def record_read(cache: NumericCache, key: bytes) -> bytes | None:
        data = lookup(cache, key)
        reads.append(data is not None)
        return data

    def record_write(cache: NumericCache, key: bytes, data: bytes) -> None:
        writes.append(key)
        publish(cache, key, data)

    monkeypatch.setattr(NumericCache, "get", record_read)
    monkeypatch.setattr(NumericCache, "put", record_write)
    fixed = settings().model_copy(update={"drift": None})
    now = [100.0]
    truth = tmp_path / "truth.jsonl"
    with source_at(fixed, now, truth) as source:
        facts = source.model_facts(snapshot())
        args = (facts.joint, facts.resonators, 0)
        low = source.photon_transitions(*args, 4)
        source.begin_acquire(seed=123)
        assert source.photon_transitions(*args, 0.25) is low
        high = source.photon_transitions(*args, 4.01)
        assert reads == [False, False]
    with pytest.raises(RuntimeError, match="closed"):
        source.photon_transitions(*args, 4)

    with source_at(fixed, now, truth) as reopened:
        other = reopened.model_facts(snapshot())
        for peak, expected in ((16, high), (4, low)):
            table = reopened.photon_transitions(other.joint, other.resonators, 0, peak)
            assert table is not expected
            counts = np.full((1, 2), peak)
            dt = np.array([2100.0])
            np.testing.assert_array_equal(
                table.transfer(counts, dt), expected.transfer(counts, dt)
            )
    assert reads == [False, False, True, True]

    with source_at(drift_settings(sigma=0), now, truth) as drifting:
        drifting.begin_acquire(seed=123)
        sample = drifting.model_facts(snapshot())
        for peak in (4, 16):
            drifting.photon_transitions(sample.joint, sample.resonators, 0, peak)
    assert reads == [False, False, True, True]
    assert len(writes) == 2


@pytest.mark.parametrize("fixed_losses", [True, False])
def test_source_can_build_a_new_tier_after_blas_settings_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_losses: bool
) -> None:
    monkeypatch.setenv("ZCU_TOOLS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("ZCU_TOOLS_SIM_CACHE", "on")
    cfg = (
        settings().model_copy(update={"drift": None})
        if fixed_losses
        else drift_settings(sigma=0)
    )
    with source_at(cfg, [100.0], tmp_path / "truth.jsonl") as source:
        source.begin_acquire(seed=123)
        facts = source.model_facts(snapshot())
        args = (facts.joint, facts.resonators, 0)
        source.photon_transitions(*args, 4)
        with threadpool_limits(limits=2, user_api="blas"):
            table = source.photon_transitions(*args, 16)
            assert source.photon_transitions(*args, 16) is table


def test_acquisition_freezes_losses_and_rebuilds_rates_at_fixed_flux(tmp_path: Path):
    now = [100.0]
    truth = tmp_path / "truth.jsonl"
    with source_at(drift_settings(), now, truth) as source:
        rates = []
        for acquisition_index in range(2):
            source.begin_acquire(seed=123)
            frozen = source.effective_settings
            rates.append(
                source.model_facts(snapshot())
                .joint.rates(np.array([0.3, 0.22, 0.4]))
                .copy()
            )
            now[0] += 10.0
            acquire = request(templates=(template(tones=1),))
            session = source.open_acquire(acquire)
            with source_at(frozen, now, tmp_path / "disabled.jsonl") as reference:
                expected = reference.open_acquire(acquire)
                for index in range(2):
                    now[0] += 10.0
                    actual_result = expect_statistics(
                        session.sample_round(snapshot(), index)
                    )
                    expected_result = expect_statistics(
                        expected.sample_round(snapshot(), index)
                    )
                    np.testing.assert_array_equal(
                        actual_result.channels[0].sums, expected_result.channels[0].sums
                    )
                    assert source.effective_settings == frozen
            assert len(truth.read_text().splitlines()) == (acquisition_index + 1) * 3
        assert not np.array_equal(rates[0], rates[1])
        assert not (tmp_path / "disabled.jsonl").exists()


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_disabled_and_zero_amplitude_drift_preserve_every_sample(tmp_path: Path, mode):
    configuration = drift_settings(sigma=0)
    outputs = []
    for drift in ("omitted", None, configuration.drift):
        document = configuration.model_dump(mode="json")
        if drift == "omitted":
            del document["drift"]
        else:
            document["drift"] = None if drift is None else drift.model_dump(mode="json")
        now = [100.0]
        truth = tmp_path / f"{len(outputs)}.jsonl"
        with source_at(parse_ftf(document), now, truth) as source:
            session = source.open_acquire(request(mode))
            result = session.sample_round(snapshot(), 0)
            if mode == "integrated":
                statistics = expect_statistics(result)
                arrays = [
                    statistics.state_counts,
                    *(channel.sums for channel in statistics.channels),
                ]
            else:
                if not isinstance(result, RoundSignals):
                    raise AssertionError(
                        "decimated acquisition must return channel traces"
                    )
                arrays = [channel.iq for channel in result.channels]
            outputs.append(arrays)
        assert truth.exists() == (drift is not None and drift != "omitted")
    for output in outputs[1:]:
        for expected, actual in zip(outputs[0], output, strict=True):
            np.testing.assert_array_equal(expected, actual)


def test_builder_admission_and_rounds_share_one_physical_clock(tmp_path: Path):
    now = [100.0]
    clock = SimulationClock(monotonic=lambda: now[0])
    truth = tmp_path / "truth.jsonl"
    env = ftf(
        drift_settings(),
        soccfg=profile_soccfg("ftf"),
        time_scale=0,
        acquisition=FTFAcquisitionOptions(clock=clock, truth_log=truth),
    )
    try:
        binding = env.soc.binding
        duration = 3 * 2 * (125000 + 0.030) / 1e6
        with binding.acquire() as sequence:
            assert len(truth.read_text().splitlines()) == 3
            acquire = replace(
                request(), sequence=sequence, relax_delay_ticks=TIME_BASE.ticks(125000)
            )
            for index in range(2):
                binding.sample_round(acquire, index)
                assert clock.now() == pytest.approx(100 + (index + 1) * duration)
        assert len(truth.read_text().splitlines()) == 3
        with binding.acquire():
            pass
        rows = [json.loads(line) for line in truth.read_text().splitlines()]
        assert [row["sim_now"] for row in rows[3:]] == pytest.approx(
            [100 + 2 * duration] * 3
        )
        assert rows[0]["q_cap"] != rows[3]["q_cap"]
        assert binding.rounds == ()
    finally:
        env.close()
