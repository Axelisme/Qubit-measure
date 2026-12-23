"""Simulation validates compiled uploads without serializing unused transport data."""

from pathlib import Path

import numpy as np
import pytest
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import ArbWaveformCfg, ConstWaveformCfg
from zcu_tools.simulators.environment import white_noise

from tests.program._profiles import load_soccfg
from tests.program._timeline import compile_modules


class ObservedData(np.ndarray):
    """Observe the external NumPy serialization boundary, not frontend internals."""

    def tolist(self):
        raise AssertionError("simulation must not serialize a no-op DAC upload")


def test_integrated_upload_skips_lists_and_still_rejects_invalid_dtype():
    env = white_noise(load_soccfg(), std_adc=0, seed=1, routes=((0, 0),))
    try:
        program = compile_modules(
            env.soccfg,
            modules=[
                PulseReadoutCfg(
                    gen_ch=0,
                    ro_ch=0,
                    nqz=1,
                    freq=100,
                    gain=0.1,
                    waveform=ConstWaveformCfg(length=0.1),
                    ro_length=0.1,
                ).build("readout")
            ],
            reps=2,
        )
        # Extra compiled DAC data is irrelevant to this const readout, but QICK
        # still validates it when uploads are requested.
        contents = program.envelopes[0]["envs"]
        assert isinstance(contents, dict)
        contents["extra"] = {
            "data": np.zeros((16, 2), dtype=np.int16).view(ObservedData),
            "addr": 0,
        }
        result = program.acquire(env.soc, progress=False)
        assert result is not None
        assert np.all(result[0] == 0)
        contents["extra"] = {"data": np.zeros((16, 2), dtype=np.float64), "addr": 0}
        with pytest.raises(AssertionError):
            program.acquire(env.soc, progress=False)
    finally:
        env.devices.close_all_devices()


@pytest.mark.parametrize("mode", ["integrated", "decimated"])
def test_simulation_runs_uniform_integration_but_rejects_weights(
    tmp_path: Path, mode: str
) -> None:
    soccfg = load_soccfg()
    soccfg["readouts"][0].update(has_weights=True, wgt_maxlen=1024)
    env = white_noise(soccfg, std_adc=0, seed=1, routes=((0, 0),))
    path = tmp_path / "weights.npz"
    np.savez(path, time=[0.0, 0.1], idata=[1.0, 1.0], qdata=[0.0, 0.0])
    cfg = PulseReadoutCfg(
        gen_ch=0,
        ro_ch=0,
        nqz=1,
        freq=100,
        gain=0.1,
        waveform=ConstWaveformCfg(length=0.1),
        ro_length=0.1,
    )

    def acquire(cfg: PulseReadoutCfg) -> object:
        program = compile_modules(env.soccfg, modules=[cfg.build("readout")])
        run = program.acquire if mode == "integrated" else program.acquire_decimated
        return run(env.soc, progress=False)

    try:
        assert acquire(cfg) is not None
        cfg.weights = ArbWaveformCfg(data="weights", path=path.as_posix())
        with pytest.raises(ValueError, match="ADC 0: simulation does not support"):
            acquire(cfg)
    finally:
        env.devices.close_all_devices()
