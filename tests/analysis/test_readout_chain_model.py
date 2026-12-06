import json
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from zcu_tools.analysis.readout_chain_model import (
    ReadoutChainParams,
    WaitRates,
    expected_n90,
    f_mode_share,
    t1_from_wait_rates,
)


def test_expected_means_match_every_research_statistic() -> None:
    reference = json.loads(
        Path(__file__).with_name("readout_chain_expectation.json").read_text()
    )
    p = reference["parameters"]
    parameters = ReadoutChainParams(
        g_iq=(p[0], p[1]),
        e_iq=(p[2], p[3]),
        f_iq=(p[4], p[5]),
        ge_sigma=p[6],
        f_sigma=p[7],
        during_readout=(p[8], p[9], p[10], p[11], p[12], p[13]),
        after_readout=(p[14], p[15], p[16], p[17], p[18], p[19]),
        wait_rates=WaitRates(p[20], p[21], p[22], p[23]),
    )

    means = expected_n90(np.array(reference["waits_us"]), parameters)

    np.testing.assert_allclose(means, reference["n90"], rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("f_out", [0.12, 0.03, 1e-14, 0.0])
def test_t1_follows_the_ge_mode_as_f_outflow_crosses_it(f_out: float) -> None:
    # g/e decay has eigenvalue -0.03, even when the f decay is slower or zero.
    wait_rates = WaitRates(ge=0.01, eg=0.02, fg=0.25 * f_out, fe=0.75 * f_out)

    assert t1_from_wait_rates(wait_rates) == pytest.approx(100.0 / 3.0)


_RATES = WaitRates(ge=0.004, eg=0.03, fg=0.05, fe=0.2)


def _gf_only_readout(
    gf_jump: float,
    f_iq: tuple[float, float] = (2.0, 0.0),
    wait_rates: WaitRates = _RATES,
) -> ReadoutChainParams:
    # Each readout ends with a g→f jump of probability gf_jump and nothing else.
    return ReadoutChainParams(
        g_iq=(0.0, 0.0),
        e_iq=(1.0, 0.0),
        f_iq=f_iq,
        ge_sigma=0.3,
        f_sigma=0.3,
        during_readout=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        after_readout=(0.0, gf_jump, 0.0, 0.0, 0.0, 0.0),
        wait_rates=wait_rates,
    )


def test_f_share_splits_the_same_state_population_correlation() -> None:
    gf_jump = 0.2
    share = f_mode_share(_gf_only_readout(gf_jump))
    assert share is not None

    # Long-wait start: thermal g/e, then two readouts that each move g to f.
    g, e = _RATES.eg / (_RATES.ge + _RATES.eg), _RATES.ge / (_RATES.ge + _RATES.eg)
    start = np.array([g * (1 - gf_jump) ** 2, e, g * (1 - (1 - gf_jump) ** 2)])
    covariance = np.diag(start) - np.outer(start, start)
    generator = np.array(
        [
            [-_RATES.ge, _RATES.ge, 0.0],
            [_RATES.eg, -_RATES.eg, 0.0],
            [_RATES.fg, _RATES.fe, -(_RATES.fg + _RATES.fe)],
        ]
    )
    total = np.trace(covariance)
    for wait in (0.0, 3.0, 20.0, 90.0):
        same_state = np.trace(covariance @ expm(wait * generator))
        split = total * (
            (1 - share.share) * np.exp(-(_RATES.ge + _RATES.eg) * wait)
            + share.share * np.exp(-(_RATES.fg + _RATES.fe) * wait)
        )
        assert same_state == pytest.approx(split, rel=1e-12)
    assert share.f_decay_time_us == pytest.approx(1 / (_RATES.fg + _RATES.fe))


def test_f_share_is_zero_without_f_population() -> None:
    share = f_mode_share(_gf_only_readout(0.0))

    assert share is not None
    assert share.share == 0.0


def test_f_share_ignores_where_f_sits_in_iq() -> None:
    near = f_mode_share(_gf_only_readout(0.1, f_iq=(1.1, 0.0)))
    far = f_mode_share(_gf_only_readout(0.1, f_iq=(5.0, 4.0)))

    assert near is not None and far is not None
    assert near.share == far.share


@pytest.mark.parametrize(
    "wait_rates",
    [
        WaitRates(ge=0.004, eg=0.03, fg=0.0, fe=0.0),
        WaitRates(ge=0.004, eg=0.03, fg=0.01, fe=0.024),
        WaitRates(ge=0.0, eg=0.0, fg=0.05, fe=0.2),
    ],
    ids=["f does not decay", "f and g/e decay together", "g/e does not decay"],
)
def test_f_share_is_none_when_the_modes_cannot_be_separated(
    wait_rates: WaitRates,
) -> None:
    assert f_mode_share(_gf_only_readout(0.2, wait_rates=wait_rates)) is None
