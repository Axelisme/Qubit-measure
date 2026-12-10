"""Analytic ladder checks with synthetic inputs, not circuit defaults."""

import json
from inspect import signature
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from tools import _readout_fock_sweep
from tools._readout_fock_branch import FockLadders, dressed_ladders
from tools._readout_fock_inputs import Cavity, NumericCase
from tools._readout_fock_sweep import SweepGrid, sweep_cavity
from tools.readout_fock_limits import main


def test_windowed_ladders_keep_absolute_photon_labels_and_matrix_elements():
    # A diagonal charge term displaces the oscillator. Away from the cutoff,
    # E(n) = E_parent + n*f - g**2/f and |<n|a|n+1>| = sqrt(n+1).
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))

    assert "window_photons" in signature(dressed_ladders).parameters, (
        "dressed ladders cannot yet use overlapping photon windows"
    )
    ladders = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    assert ladders.energies_ghz[1, 17:19] == pytest.approx(
        [19.299375, 20.299375], abs=1e-8
    )
    assert ladders.transitions[1, 17:19] == pytest.approx([sqrt(18), sqrt(19)])
    assert 0.97 < ladders.overlap[1, 17] < 0.99


def test_partial_photon_span_matches_whole_windowed_ladder():
    energies = np.array([0.0, 2.3, 4.7, 8.1])
    coupling = np.diag(np.array([0, 0.025, 0, 0], dtype=np.complex128))
    whole = dressed_ladders(energies, coupling, 1.0, 32, window_photons=12)

    segment = dressed_ladders(
        energies, coupling, 1.0, 32, window_photons=12, photon_span=(9, 21)
    )

    np.testing.assert_allclose(segment.energies_ghz, whole.energies_ghz[:, 9:21])
    np.testing.assert_allclose(segment.overlap, whole.overlap[:, 9:21])
    np.testing.assert_allclose(segment.transitions, whole.transitions[:, 9:21])


@pytest.fixture
def levels_with_fixed_pulls(monkeypatch):
    # The 0/1 and 1/2 couplings give n_crit = 100, 25, 25.
    case = NumericCase(
        Cavity(1.0, 2 * np.pi * 0.002, 0.0),
        np.array([0.0, 2.0, 4.0]),
        np.array([[0, 1, 0], [1, 0, 2], [0, 2, 0]], dtype=complex),
        0.05,
        3,
        np.array([1.0, 1.002, 1.0]),
    )
    monkeypatch.setattr(
        _readout_fock_sweep,
        "load_case",
        lambda *_: SimpleNamespace(numeric=lambda: case),
    )

    def set_pulls(errors_by_window):
        def fixed_pull_ladders(
            _energies, _coupling, _bare, cutoff, *, photon_span, window_photons
        ):
            first, last = photon_span or (0, cutoff)
            errors = np.array(errors_by_window.get(window_photons, [0.005] * 3))
            frequencies = case.dispersive_ghz + errors * 0.002
            energies = frequencies[:, None] * np.arange(first, last)
            return FockLadders(
                energies, np.ones_like(energies), np.ones((3, last - first - 1))
            )

        monkeypatch.setattr(_readout_fock_sweep, "dressed_ladders", fixed_pull_ladders)

    set_pulls({})
    return set_pulls


def test_cavity_calibrates_each_level_to_its_own_critical_number(
    levels_with_fixed_pulls, tmp_path, capsys
):
    levels_with_fixed_pulls({16: [0.06, 0.01, 0.02], 32: [0.06, 0.01, 0.02]})

    assert (
        main([str(tmp_path), "six", "Q1", "--cutoff", "180", "--window-photons", "16"])
        == 0
    )
    ground, first, second = json.loads(capsys.readouterr().out)["cells"]

    assert ground["scans"][-1]["crossing"] is not None
    assert not ground["scans"][-1]["reached_cap"]
    for cell in (first, second):
        for scan in cell["scans"]:
            assert scan["samples"][-1]["deviation"]["photons"] == pytest.approx(25)
            assert scan["crossing"] is None
            assert scan["reached_cap"]
        for check in (cell["comparison"], cell["window_comparison"]):
            assert check["converged"]
            assert check["ratio"] == 1.0


@pytest.mark.parametrize(
    ("small_error", "large_error", "accepted"),
    [(-0.0097, 0.0100, True), (0.02, 0.04, False)],
    ids=["leaves-headroom", "uses-up-headroom"],
)
def test_unfailed_window_doubling_needs_headroom_in_linewidths(
    levels_with_fixed_pulls, tmp_path, small_error, large_error, accepted
):
    levels_with_fixed_pulls({16: [small_error, 0, 0], 32: [large_error, 0, 0]})

    result = sweep_cavity(
        tmp_path, "six", "Q1", levels=(0,), grid=SweepGrid(100, 36, 16, 0.5)
    )
    (cell,) = json.loads(json.dumps(result))["cells"]

    assert all(s["reached_cap"] and s["crossing"] is None for s in cell["scans"])
    assert cell["comparison"]["converged"]
    assert cell["window_comparison"]["converged"] is accepted
    assert cell["window_comparison"]["lower_bound"]
    assert cell["window_comparison"]["ratio"] == 0.5


def test_censored_sweep_samples_the_exact_cap_above_a_log_grid_point(
    levels_with_fixed_pulls, tmp_path
):
    # The level's n_crit is 100 (to floating-point precision). This cap sits
    # just above the 10-photon log-grid point, even though log10 rounds to 1.
    exact_cap = 10.000000000000002
    result = sweep_cavity(
        tmp_path,
        "six",
        "Q1",
        levels=(0,),
        grid=SweepGrid(100, 36, ratio_cap=0.10000000000000002),
    )
    (cell,) = json.loads(json.dumps(result))["cells"]

    for scan in cell["scans"]:
        assert scan["samples"][-1]["deviation"]["photons"] == exact_cap
        assert scan["reached_cap"]
    assert cell["comparison"]["converged"]
    assert cell["comparison"]["lower_bound"]


def test_windowed_segment_resumes_each_level_at_its_own_ratio(
    levels_with_fixed_pulls, tmp_path, capsys
):
    exit_code = main(
        [
            str(tmp_path),
            "six",
            "Q1",
            "--levels",
            "0",
            "1",
            "--cutoff",
            "100",
            "--window-photons",
            "16",
            "--start-ratio",
            "0.25",
            "--ratio-cap",
            "0.5",
        ]
    )
    assert exit_code == 0
    cells = json.loads(capsys.readouterr().out)["cells"]
    endpoints = {}
    for cell in cells:
        points = cell["scans"][-1]["samples"]
        endpoints[cell["level"]] = tuple(
            p["deviation"]["photons"] for p in (points[0], points[-1])
        )
        assert cell["comparison"]["converged"]
    assert endpoints[0] == pytest.approx((25, 50))
    assert endpoints[1] == pytest.approx((6.25, 12.5))


def test_single_level_segment_uses_absolute_photons_and_includes_both_ends(
    monkeypatch, tmp_path
):
    # E1−E0=2.3 GHz, f_r=1 GHz, and g01=0.02 GHz give n_crit,0=1056.25.
    case = NumericCase(
        Cavity(1.0, 2 * np.pi, 0.0),
        np.array([0.0, 2.3, 4.7, 8.1]),
        np.array(
            [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=complex
        ),
        0.02,
        3,
        np.array([1.0, 1.0, 1.0]),
    )
    monkeypatch.setattr(
        _readout_fock_sweep,
        "load_case",
        lambda *_: SimpleNamespace(numeric=lambda: case),
    )
    exact_cap = 316.875

    def curve(grid):
        result = sweep_cavity(tmp_path, "six", "Q1", levels=(0,), grid=grid)
        return json.loads(json.dumps(result))["cells"][0]["scans"][-1]["samples"]

    whole = curve(SweepGrid(448, 36, 16, 0.30))
    part = curve(SweepGrid(448, 36, 16, 0.30, start_photons=280.0))

    assert part[0]["deviation"]["photons"] == 280.0
    assert part[-1]["deviation"]["photons"] == pytest.approx(exact_cap)
    expected = {
        row["deviation"]["photons"]: row["fock_pull_ghz"]
        for row in whole
        if row["deviation"]["photons"] > 280
    }
    actual = {row["deviation"]["photons"]: row["fock_pull_ghz"] for row in part[1:]}
    assert actual == pytest.approx(expected, abs=1e-10)
