"""Readout IQ calibration uses only the first cell of the first round."""

import numpy as np
import pytest
from zcu_tools.analysis.readout_normalization import ReadoutNormalizer


@pytest.mark.parametrize(
    ("reps", "first_read", "other_cell"),
    [(2, (0.6, 0.8), (178.0, 176.0)), (5, (-9 / 13, 4 / 13), (878 / 13, 880 / 13))],
)
def test_reference_uses_up_to_four_blocks_from_the_first_cell(
    reps: int, first_read: tuple[float, float], other_cell: tuple[float, float]
) -> None:
    reads = np.full((2, reps, 5, 2), 900.0)
    # The first two blocks give center (10, 20) and RMS 5. The next two are
    # shifted by (24, 0), giving center (22, 20) and RMS sqrt(5² + 12²) = 13.
    blocks = np.array([[13.0, 24.0], [7.0, 16.0], [37.0, 24.0], [31.0, 16.0]])
    reads[0, :4] = blocks[:reps, None, :]
    original = ReadoutNormalizer(reference_reps=4)(reads)
    transformed = ReadoutNormalizer(reference_reps=4)(1000 * (reads + [300, -200]))
    np.testing.assert_allclose(original[0, 0, 0], first_read)
    np.testing.assert_allclose(original[1, 0, 0], other_cell)
    np.testing.assert_allclose(transformed, original)


def test_later_round_keeps_the_first_round_reference() -> None:
    normalize = ReadoutNormalizer(reference_reps=1)
    reads = np.array([[[[13.0, 24.0], [7.0, 16.0]], [[99.0, 100.0], [103.0, 106.0]]]])
    first = normalize(reads)
    np.testing.assert_allclose(first[0, 0], [[0.6, 0.8], [-0.6, -0.8]])

    later = normalize(reads + [50.0, -10.0])

    np.testing.assert_allclose(later[0, 0], [[10.6, -1.2], [9.4, -2.8]])


@pytest.mark.parametrize("value", [0.3, np.inf, np.nan])
def test_reference_requires_a_positive_finite_scale(value: float) -> None:
    normalize = ReadoutNormalizer(reference_reps=4)
    with pytest.raises(ValueError, match="scale"):
        normalize(np.full((1, 4, 5, 2), value))

    # A subsequent acquisition attempt can establish a valid reference.
    good = np.tile([[13.0, 24.0], [7.0, 16.0]], (10, 1)).reshape(1, 4, 5, 2)
    np.testing.assert_allclose(normalize(good)[0, 0, :2], [[0.6, 0.8], [-0.6, -0.8]])
