"""Resolve static ADC demodulation parameters using QICK's compiled config."""

from qick.asm_v2 import AveragerProgramV2


def static_readout_parameters(
    prog: AveragerProgramV2, channel: int
) -> tuple[float, float]:
    """Return resolved static ADC demodulation MHz/degrees without hardware I/O.

    channel indexes a declared non-tProc-controlled ADC; its ro_config must have
    been compiled by QICK. As in QICK's config_readouts, use the matched
    generator's rounded mixer if declared, or zero otherwise. This match
    affects demodulation, not the environment's physical route.
    """
    ro = prog.ro_chs[channel]
    gen = ro["gen_ch"]
    mixer_mhz = prog.gen_chs.get(gen, {}).get("mixer_freq", {}).get("rounded", 0)
    registers = ro["ro_config"].copy()
    config = prog.soccfg["readouts"][channel]
    prog.soccfg.calc_ro_freq(
        config,
        ro,
        registers,
        prog.ABSOLUTE_FREQS,
        mixer_mhz,
        prog.FLIP_DOWNCONVERSION,
    )
    phase = float(registers["phase_rounded"]) if "b_phase" in config else 0.0
    return float(registers["f_rounded"]), phase
