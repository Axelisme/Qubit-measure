import json
from pathlib import Path

import numpy as np
import pytest
from zcu_tools.analysis.readout_chain_model import (
    ReadoutChainParams,
    WaitRates,
    expected_n90,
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
