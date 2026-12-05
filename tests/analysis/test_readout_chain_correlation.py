import numpy as np
from zcu_tools.analysis.readout_chain_correlation import readout_chain_correlation
from zcu_tools.analysis.readout_chain_stats import n90_sums


def test_projects_across_wait_on_the_final_points_readout_axis() -> None:
    tracks = np.array(
        [
            [[2, 0], [2, 0], [-2, 0], [-2, 0], [2, 0], [2, 0], [-2, 0], [-2, 0]],
            [[3, 4], [-3, -4], [3, 4], [-3, -4], [3, 4], [-3, -4], [3, 4], [-3, -4]],
        ],
        dtype=np.float64,
    )
    # Cyclic shifts give every segment the same marginal at each wait.
    cycles = np.stack([np.roll(tracks, shift, axis=1) for shift in range(8)], axis=1)
    iq = cycles[..., None, :] + np.array([[1, -2], [2, 3]])
    expected_axis = np.array([0.6, 0.8])
    projected = iq @ expected_axis
    centered = projected - projected.mean(axis=(1, 2), keepdims=True)
    covariance = (centered[:, :, :-1, 1] * centered[:, :, 1:, 0]).mean(axis=(1, 2))
    variance = np.square(centered).mean(axis=(1, 2, 3))

    result = readout_chain_correlation(n90_sums(iq), np.array([8, 8], dtype=np.int64))

    np.testing.assert_allclose(np.abs(result.axis @ expected_axis), 1.0)
    np.testing.assert_allclose(result.covariance, covariance, atol=1e-13)
    np.testing.assert_allclose(result.values, covariance / variance, atol=1e-13)


def test_constant_nonzero_iq_has_no_correlation() -> None:
    iq = np.broadcast_to(np.array([1 / 13, 1 / 15]), (1, 300, 8, 2, 2))

    result = readout_chain_correlation(n90_sums(iq), np.array([300], dtype=np.int64))

    assert np.isnan(result.values[0])
