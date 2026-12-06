import numpy as np
from zcu_tools.analysis import readout_chain_correlation as correlation
from zcu_tools.analysis.readout_chain_correlation import readout_chain_correlation
from zcu_tools.analysis.readout_chain_model import ReadoutChainParams, WaitRates
from zcu_tools.analysis.readout_chain_stats import n90_sums


def test_projects_across_wait_on_the_cycle_weighted_readout_axis() -> None:
    first = np.array([[2, 0], [-2, 0]] * 4, dtype=np.float64)
    last = np.array([[1, 3], [-1, 3], [1, -3], [-1, -3]] * 2, dtype=np.float64)
    first_cycles = np.stack([np.roll(first, shift, axis=0) for shift in range(8)])
    last_cycles = np.stack([np.roll(last, shift, axis=0) for shift in range(8)])

    # Each same-pair read is identical. Per-wait covariance diagonals are
    # (4, 0) and (1, 9), even with different wait means. The last wait
    # alone or equal weighting would select Q; weighting 24:8 gives
    # (3.25, 2.25) and selects I, which flips sign across every wait.
    first_iq = np.repeat(np.tile(first_cycles, (3, 1, 1))[:, :, None, :], 2, axis=2)
    last_iq = np.repeat(last_cycles[:, :, None, :], 2, axis=2) + [5.0, 60.0]
    sums = np.stack((n90_sums(first_iq), n90_sums(last_iq), np.full(90, np.nan)))

    result = readout_chain_correlation(sums, np.array([24, 8, 0], dtype=np.int64))

    np.testing.assert_allclose(np.abs(result.axis), [1.0, 0.0])
    np.testing.assert_allclose(result.covariance, [-4.0, -1.0, np.nan])
    np.testing.assert_allclose(result.values, [-1.0, -1.0, np.nan])


def test_fixed_axis_projects_on_a_different_direction_than_the_model_axis() -> None:
    track = np.array([[2, 1], [-2, 1], [2, -1], [-2, -1]] * 2, dtype=np.float64)
    cycles = np.stack([np.roll(track, shift, axis=0) for shift in range(8)])
    reads = np.repeat(cycles[None, :, :, None, :], 2, axis=3)
    sums, counts = n90_sums(reads), np.array([8], dtype=np.int64)

    fixed = readout_chain_correlation(sums, counts, axis=np.array([0.0, 1.0]))

    # I alternates every segment; the Q lag products average to zero.
    np.testing.assert_allclose(readout_chain_correlation(sums, counts).values, [-1.0])
    np.testing.assert_allclose(fixed.values, [0.0], atol=1e-13)


def test_model_sem_for_independent_gaussian_reads_uses_seven_pairs_per_cycle() -> None:
    # An absorbing g state gives IID reads with nonzero IQ offset and variance.
    no_jumps = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    parameters = ReadoutChainParams(
        g_iq=(2.0, 3.0),
        e_iq=(0.0, 0.0),
        f_iq=(0.0, 0.0),
        ge_sigma=0.5,
        f_sigma=0.0,
        during_readout=no_jumps,
        after_readout=no_jumps,
        wait_rates=WaitRates(ge=0.0, eg=0.1, fg=0.0, fe=0.0),
    )
    counts = np.array([100, 400], dtype=np.int64)

    errors = correlation.readout_chain_correlation_sem(
        np.array([5.0, 10.0]), counts, parameters, axis=np.array([0.6, 0.8])
    )

    # There are seven disjoint products, so they contribute 1/7 in units
    # of the squared read variance. RDR excludes two boundary reads while
    # the single-read moment and centering use all 16. The resulting square
    # weights (+1/112 interior, -1/16 boundary) contribute 1/56. The IQ
    # offset gives linear weights (+mean/28, -mean/4), contributing
    # (mean / width)^2 / 7. Gaussian linear, square and product terms are
    # mutually uncorrelated.
    projected_mean, width = 3.6, 0.5
    variance_per_cycle = 1 / 7 + 1 / 56 + (projected_mean / width) ** 2 / 7
    np.testing.assert_allclose(errors, np.sqrt(variance_per_cycle / counts), rtol=1e-8)


def test_constant_nonzero_iq_has_no_correlation() -> None:
    iq = np.broadcast_to(np.array([1 / 13, 1 / 15]), (1, 300, 8, 2, 2))

    result = readout_chain_correlation(n90_sums(iq), np.array([300], dtype=np.int64))

    assert np.isnan(result.values[0])
