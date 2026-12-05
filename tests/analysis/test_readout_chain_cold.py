"""Replay fixed research sweeps through the cold-start analysis interface."""

import json
from collections.abc import Iterator
from itertools import count
from math import isfinite, isnan, sqrt
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits
from zcu_tools.analysis import _readout_chain_stages as stages
from zcu_tools.analysis import readout_chain_cold
from zcu_tools.analysis.readout_chain_cold import (
    ColdReadoutChainFit,
    ReadoutChainStatus,
    fit_readout_chain_cold,
)
from zcu_tools.analysis.readout_chain_fit import ReadoutChainSweep
from zcu_tools.analysis.readout_chain_model import ReadoutChainParams

_DATA = Path(__file__).with_name("readout_chain_cold_data")


class _Reference(TypedDict):
    status: str
    selected: str
    residual_warning: bool
    residual_j: float
    dof: int
    t1_us: float
    t1_se_us: float
    thermal_e: float
    thermal_e_se: float | None
    thermal_e_upper95: float | None


@pytest.fixture(scope="module", autouse=True)
def single_blas_thread() -> Iterator[None]:
    # Keep serial pytest and xdist workers on the same one-core budget.
    with threadpool_limits(limits=1, user_api="blas"):
        yield


def _sweep(name: str) -> ReadoutChainSweep:
    with np.load(_DATA / f"{name}.npz", allow_pickle=False) as data:
        return ReadoutChainSweep(
            data["waits_us"], data["n90_means"], data["cycle_counts"]
        )


def _reference(name: str) -> _Reference:
    return json.loads((_DATA / "reference.json").read_text(encoding="utf-8"))[name]


@pytest.mark.parametrize(
    "sample",
    [
        pytest.param("s170", id="insignificant-f"),
        pytest.param("s267", id="residual-warning"),
        pytest.param("s118", id="second-three-state-seed", marks=pytest.mark.slow),
        pytest.param("s232", id="first-three-state-seed", marks=pytest.mark.slow),
        pytest.param("s134", id="boundary-population", marks=pytest.mark.slow),
    ],
)
def test_cold_fit_matches_research_result(sample: str) -> None:
    result = fit_readout_chain_cold(_sweep(sample))

    assert result is not None
    _assert_matches_reference(result, _reference(sample))


def _assert_matches_reference(
    result: ColdReadoutChainFit, expected: _Reference
) -> None:
    assert result.status.value == expected["status"]
    assert result.selected == expected["selected"]
    assert result.residual_warning is expected["residual_warning"]
    assert result.dof == expected["dof"]
    assert result.residual_j == pytest.approx(expected["residual_j"], rel=0.01)
    assert result.residual_line == pytest.approx(result.dof + 3 * sqrt(2 * result.dof))
    assert isfinite(result.standard_errors.t1_us)
    assert isfinite(result.standard_errors.up_rate)
    assert isfinite(result.standard_errors.down_rate)
    assert abs(result.estimates.t1_us - expected["t1_us"]) < 0.1 * expected["t1_se_us"]
    assert (result.f_parameters is not None) is (
        result.status is ReadoutChainStatus.COMPLETED
    )

    thermal_e_se = expected["thermal_e_se"]
    if thermal_e_se is None:
        assert result.estimates.up_rate == 0.0
        assert result.estimates.thermal_e_population == 0.0
        assert isnan(result.standard_errors.thermal_e_population)
        assert result.thermal_e_upper95 is not None
        assert result.thermal_e_upper95 == pytest.approx(
            expected["thermal_e_upper95"], rel=0.02
        )
    else:
        assert result.thermal_e_upper95 is None
        assert isfinite(result.standard_errors.thermal_e_population)
        assert (
            abs(result.estimates.thermal_e_population - expected["thermal_e"])
            < 0.1 * thermal_e_se
        )


@pytest.mark.slow
@pytest.mark.parametrize("sample", ["s137", "s165"])
def test_cold_fit_completes_after_reweighting_near_disconnected_cycles(
    sample: str,
) -> None:
    result = fit_readout_chain_cold(_sweep(sample))

    assert result is not None
    _assert_matches_reference(result, _reference(sample))


@pytest.mark.parametrize("cpu_expires", [False, True])
def test_deadline_counts_fit_cpu_not_wall_time(
    monkeypatch: pytest.MonkeyPatch, *, cpu_expires: bool
) -> None:
    ticks = count()
    # Replace the clocks to model a stalled wall interval without actually waiting.
    monkeypatch.setattr(readout_chain_cold, "monotonic", lambda: 100.0 * next(ticks))
    cpu = count()
    monkeypatch.setattr(
        readout_chain_cold,
        "thread_time",
        lambda: 100.0 * next(cpu) if cpu_expires else 0.0,
        raising=False,
    )

    result = fit_readout_chain_cold(_sweep("s170"))

    if cpu_expires:
        assert result is None
    else:
        assert result is not None
        assert result.status is ReadoutChainStatus.F_NOT_SIGNIFICANT
        assert result.selected == "A"


@pytest.mark.parametrize(
    "after_first_solve", [True, False], ids=["first-a", "refined-a"]
)
def test_reweighting_failure_returns_available_a(
    monkeypatch: pytest.MonkeyPatch, *, after_first_solve: bool
) -> None:
    # Public inputs cannot force the linear algebra to fail at one selected pass.
    owner = stages if after_first_solve else readout_chain_cold
    original = owner.whiten_n90
    successful_weights = 0

    def fail_reweighting(
        sweep: ReadoutChainSweep, params: ReadoutChainParams
    ) -> NDArray[np.float64]:
        nonlocal successful_weights
        if after_first_solve and successful_weights == 0:
            successful_weights += 1
            return original(sweep, params)
        raise np.linalg.LinAlgError("Injected reweighting failure after A solved.")

    monkeypatch.setattr(owner, "whiten_n90", fail_reweighting)

    result = fit_readout_chain_cold(_sweep("s170"))

    assert result is not None
    assert result.status is ReadoutChainStatus.THREE_STATE_INCOMPLETE
    assert result.selected == "A"
    assert result.f_parameters is None
    assert isfinite(result.estimates.t1_us)
    assert isfinite(result.residual_j)


def test_expiry_after_a_returns_two_state_fallback() -> None:
    ticks = count()
    # A finishes within this synthetic minute; the f search does not.
    result = fit_readout_chain_cold(_sweep("s118"), clock=lambda: 0.4 * next(ticks))

    assert result is not None
    _assert_matches_reference(result, _reference("s118-deadline"))


def test_expiry_before_a_has_no_output() -> None:
    assert (
        fit_readout_chain_cold(_sweep("s170"), timeout_s=0.0, clock=lambda: 0.0) is None
    )


@pytest.mark.slow
def test_keeps_converged_three_state_fit_when_research_fell_back_to_a() -> None:
    result = fit_readout_chain_cold(_sweep("s295"))

    assert result is not None
    assert result.status is ReadoutChainStatus.COMPLETED
    assert result.f_parameters is not None
    assert not result.residual_warning
    assert result.residual_j < result.residual_line
