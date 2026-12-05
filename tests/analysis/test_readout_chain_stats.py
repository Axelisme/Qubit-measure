import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from zcu_tools.analysis.readout_chain_stats import n90_sums


def _reference() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    fixture = json.loads(Path(__file__).with_name("n90_reference.json").read_text())
    return np.array(fixture["iq"], dtype=np.float64), np.array(
        fixture["sums"], dtype=np.float64
    )


def test_sums_match_all_research_statistics() -> None:
    iq, expected = _reference()

    sums = n90_sums(iq)

    assert sums.dtype == np.dtype(np.float64)
    np.testing.assert_allclose(sums, expected, rtol=1e-12, atol=1e-12)


def test_round_sums_add_independently_at_each_waiting_point() -> None:
    iq, expected = _reference()
    other_iq = -2 * iq
    points = np.stack((iq, other_iq))
    rounds = np.split(points, [0, 1, 3], axis=-4)

    one_round = n90_sums(points)
    multiple_rounds = np.sum([n90_sums(chunk) for chunk in rounds], axis=0)
    cycle_count = sum(chunk.shape[-4] for chunk in rounds)

    expected_means = np.stack((expected, n90_sums(other_iq))) / iq.shape[-4]
    np.testing.assert_allclose(
        one_round / cycle_count, expected_means, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(multiple_rounds, one_round, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 4, 4, 2),  # Wrong segment axis, same total elements per cycle.
        (2, 8, 1, 4),  # Wrong shot axis, same total elements per cycle.
        (2, 16, 2),  # Missing segment axis.
        (2, 8, 2, 1),  # Missing Q.
        (0, 2, 8, 1, 2),  # Invalid cycle shape even when no batch points exist.
    ],
)
def test_rejects_incomplete_or_incorrectly_shaped_cycles(
    shape: tuple[int, ...],
) -> None:
    iq = np.zeros(shape)
    with pytest.raises(ValueError, match=r"\(\.\.\., cycles, 8, 2, 2\)"):
        n90_sums(iq)


def test_rejects_complex_values_in_explicit_real_iq_axes() -> None:
    iq = np.full((1, 8, 2, 2), 1j, dtype=np.complex128)
    # Invoke with an intentionally incompatible dtype through pytest's call form.
    pytest.raises(TypeError, n90_sums, iq).match("floating-point IQ")
