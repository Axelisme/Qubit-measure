---
jupyter:
  jupytext:
    cell_metadata_filter: tags,-all
    notebook_metadata_filter: language_info
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.19.4
  kernelspec:
    display_name: zcu-tools
    language: python
    name: python3
  language_info:
    codemirror_mode:
      name: ipython
      version: 3
    file_extension: .py
    mimetype: text/x-python
    name: python
    nbconvert_exporter: python
    pygments_lexer: ipython3
    version: 3.13.11
---

# Single-qubit measurement notebook

**Readers:** operator, lab-author. Calibrate one qubit and keep the original working notes and settings for each experiment.

Run [Imports](#import-module) and open [the working point](#open-the-working-point). Select the cells for the measurement you need. Check the board, wiring and bias before acquiring data. Inspect each fit before running its `accept` cell. The [Notebook adapter documentation](../lib/zcu_tools/notebook/README.md) describes native results and writeback.

The original workflow and parameters come from `edcc74672`. The original cells render as Python snippets in Jupyter. They use the older flat metadata/library or older experiment interfaces. Use them as reference when adapting JPA, reset, readout optimization, MIST and fast flux.

# Import Module

Run this cell once per kernel to register the lab's component definitions.

```python
from pathlib import Path

from zcu_lab.components import register_all
from zcu_tools.device import DeviceManager
from zcu_tools.experiment.utils import make_sweep
from zcu_tools.notebook import NotebookAdapter
from zcu_tools.program.v2.modules import ModuleCfgFactory
from zcu_tools.program.v2.modules.pulse import PulseCfg
from zcu_tools.program.v2.modules.readout import PulseReadoutCfg
from zcu_tools.program.v2.modules.waveform import (
    ConstWaveformCfg,
    CosineWaveformCfg,
    FlatTopWaveformCfg,
)
from zcu_tools.qick_remote import make_soc_proxy, release_soc_proxy
from zcu_tools.resources.entry import ResultEntry, component_registry

register_all(component_registry)
```

**Original cells**

```python .noeval
%load_ext autoreload
import os
import time
from pathlib import Path
from pprint import pprint

import matplotlib.pyplot as plt
import numpy as np

%autoreload 2
import zcu_lab.v2 as ze
import zcu_tools.program.v2 as zp
from zcu_tools.resources.context import (
    ContextManager,
    MetaDict,
    ModuleLibrary,
)
from zcu_tools.analysis.flux import FluxFrame, flux_from_device_values
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.experiment.utils import make_sweep
from zcu_tools.notebook.utils import dump_device_info, gc_collect, savefig
from zcu_tools.datafile import create_datafolder
from zcu_tools.experiment.cfg_assembler import CfgEnv, make_cfg
from zcu_tools.notebook import NotebookAdapter
```

# Create data/result folder

```python .noeval
chip_name = "Q5_2D"
res_name = "R1"
qub_name = "Q1"
# 4 2 5 1 3

result_dir = os.path.join("..", "result", chip_name, qub_name)
database_path = create_datafolder(
    database_dir=os.path.join("..", "Database"),
    name=os.path.join(chip_name, qub_name),
)

em = ContextManager(os.path.join(result_dir, "exps"))
ml = ModuleLibrary()
md = MetaDict()
```

# Connect to zcu216

```python .noeval
from zcu_tools.qick_remote import make_soc_proxy

soc, soccfg = make_soc_proxy("192.168.10.179", 8887)
print(soccfg)
```

```python .noeval
soc.get_sample_rates()
# soc.valid_sample_rates(tiletype='dac', tile=2)
```

# Predefine parameters

```python .noeval
md.res_ch = 0
# md.qub_0_1_ch = 11
# md.qub_1_4_ch = 2
md.qub_4_5_ch = 1
# md.qub_5_6_ch = 5
# md.lo_flux_ch = 15

md.ro_ch = 0
```

# Initialize devices

```python .noeval
import pyvisa
from zcu_tools.device import DeviceManager

device_manager = DeviceManager()
resource_manager = pyvisa.ResourceManager()
nb_adapter = NotebookAdapter(
    soc=soc, soccfg=soccfg, device_manager=device_manager
)
```

## YOKOGS200

```python .noeval

```

### Qubit Flux

```python .noeval
from zcu_tools.device.yoko import YOKOGS200

device_manager.close_device("flux_yoko", ignore_missing=True)

flux_yoko = YOKOGS200(
    address="USB0::0x0B21::0x0039::91WB18859::INSTR", rm=resource_manager
)
device_manager.register_device("flux_yoko", flux_yoko)

flux_yoko.set_mode("current", rampstep=1e-6)
# flux_yoko.set_mode("voltage", rampstep=1e-3)
```

```python .noeval
cur_value = flux_yoko.get_current()
cur_value * 1e3
```

```python .noeval
cur_value = 0.0e-3
cur_value = flux_yoko.set_current(cur_value)
cur_value * 1e3
```

### JPA Flux

```python .noeval
from zcu_tools.device.yoko import YOKOGS200

device_manager.close_device("jpa_yoko", ignore_missing=True)

jpa_yoko = YOKOGS200(
    address="USB0::0x0B21::0x0039::91T810992::INSTR", rm=resource_manager
)
device_manager.register_device("jpa_yoko", jpa_yoko)

jpa_yoko.set_mode("current", rampstep=1e-6)
```

```python .noeval
md.cur_jpa_A = jpa_yoko.get_current()
md.cur_jpa_A
```

```python .noeval
md.cur_jpa_A = jpa_yoko.set_current(0.0e-3)
md.cur_jpa_A * 1e3
```

## RF Source

```python .noeval

```

### JPA Pump

```python .noeval
from zcu_tools.device.sgs100a import RohdeSchwarzSGS100A

device_manager.close_device("jpa_sgs", ignore_missing=True)

jpa_sgs = RohdeSchwarzSGS100A(
    address="TCPIP0::192.168.10.89::inst0::INSTR", rm=resource_manager
)
device_manager.register_device("jpa_sgs", jpa_sgs)
```

```python .noeval
# jpa_sgs.set_power(-20)  # dBm
# jpa_sgs.IQ_off()
jpa_sgs.output_on()
# jpa_sgs.output_off()
```

```python .noeval
jpa_sgs.get_info()
```

# Initial Experiment Folder

### Open the working point

Open the existing native entry before connecting to hardware. Set both roots and the migrated entry name for this chip. The original point label and component names are shown below. See the [storage migration guide](../docs/storage-migration.md) and [parameter upgrades](../docs/parameter-upgrades.md) for legacy files.

```python
repo_root = Path.cwd()
if repo_root.name == "notebook":
    repo_root = repo_root.parent

entry_name = "Q1"  # Set the entry name used by the storage migration.
point_label = "051115_2.000mA"
qub_name = "Q1"
res_name = "R1"

entry = ResultEntry.open(
    entry_name,
    result_root=repo_root / "result",
    database_root=repo_root / "Database",
)
point = entry.documents(point=point_label)
save_point = point
qubit = point.parameters[qub_name]
resonator = point.parameters[res_name]
library = point.library
# Use the concrete keys in this point's library.yaml.
readout_key = f"{res_name}.readout_dpm"
pi_key = f"{qub_name}.pi_amp"
pi2_key = f"{qub_name}.pi2_amp"
drive_ch = 1  # Original qub_4_5_ch. Verify the selected transition and wiring.
```

The Save cells use `save_point`, which starts at the working point. To file an existing run under another point, edit and run the next cell before Save. The run keeps its acquired configuration and device readings. Accept writes back to the point bound by that Save.

```python
# save_point = entry.documents(point="another_point")
```

```python
def calibrated_readout() -> PulseReadoutCfg:
    """Materialize the selected point's pulse readout for a new experiment cfg."""
    modules = library.snapshot()
    readout = ModuleCfgFactory.from_core(
        modules.get_module(readout_key), context=modules.validation_context(),
    )
    if not isinstance(readout, PulseReadoutCfg):
        raise ValueError(f"{readout_key} must select a pulse readout")
    return readout


def calibrated_pulse(key: str) -> PulseCfg:
    """Materialize the concrete pulse-library key for a new experiment cfg."""
    modules = library.snapshot()
    pulse = ModuleCfgFactory.from_core(
        modules.get_module(key), context=modules.validation_context(),
    )
    if not isinstance(pulse, PulseCfg):
        raise ValueError(f"{key} must select a pulse")
    return pulse
```

```python
# Run this cell when ready to connect to the selected board.
soc, soccfg = make_soc_proxy("192.168.10.179", 8887)
device_manager = DeviceManager()
resource_manager = None
nb_adapter = NotebookAdapter(soc=soc, soccfg=soccfg, device_manager=device_manager)
```

If you plan to run [Save Sample](#save-sample), connect the flux source before acquiring T1. Confirm the VISA address and current instrument settings. This cell registers the source under the name in the qubit's calibration and reads its settings.

```python
from pyvisa import ResourceManager

from zcu_tools.cfg_model.device_name import validate_device_name
from zcu_tools.device.yoko import YOKOGS200

flux_name = qubit.flux_dev
if not isinstance(flux_name, str):
    raise ValueError("Set the qubit's flux_dev before connecting the flux source")
validate_device_name(flux_name)
if resource_manager is not None:
    raise RuntimeError("The VISA resource manager is already open")
resource_manager = ResourceManager()
flux_source = YOKOGS200(
    address="USB0::0x0B21::0x0039::91WB18859::INSTR", rm=resource_manager,
)
device_manager.register_device(flux_name, flux_source)
flux_source.get_info()
```

**Original cells**

```python .noeval
# ml, md = em.new_flux(label="20260504", clone_from=(ml, md))
# ml, md = em.new_flux(cur_value, unit="A")
# ml, md = em.new_flux(cur_value, clone_from=(ml, md), unit="A")
# ml, md = em.new_flux(cur_value, clone_from="032600_1.800mA", unit="A")
ml, md = em.use_flux(label="051115_2.000mA")
env = CfgEnv(md=md, ml=ml, device_manager=device_manager)
ml, md
```

# Lookback

Use the pulse and ADC settings from the original working script. Check gain, channels, and the leading edge before accepting the estimated flight time.

```python
from zcu_lab.v2.lookback.core import LookbackCfg, LookbackExp

flight_time_guess_us = 0.5
cfg = LookbackCfg(
    readout=PulseReadoutCfg(
        gen_ch=resonator.wiring.ch,
        ro_ch=resonator.wiring.ro_ch,
        nqz=2,
        freq=6717,
        gain=1.0,
        waveform=ConstWaveformCfg(length=1.0),
        ro_length=1.5,
        trig_offset=flight_time_guess_us - 0.1,
    ),
    rounds=500,
    relax_delay=0.0,
)
lookback_exp = nb_adapter(LookbackExp())
lookback_run = lookback_exp.run(cfg)
```

```python
lookback_fit = lookback_exp.analyze(
    LookbackExp.Options(ratio=0.1, smooth=1.0), source=lookback_run,
)
lookback_saved = lookback_exp.save_run(
    save_point, source=lookback_run, figures=lookback_fit.figures,
)
lookback_fit.result.predict_offset
```

```python
# Run after checking the ADC trace for a quiet baseline and a clear edge.
lookback_saved.accept(
    source=lookback_fit.source,
    parameter={f"{res_name}.time_of_fly": lookback_fit.result.predict_offset},
)
```

**Original cells**

```python .noeval
md.timeFly = 0.5
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "readout": {
            "type": "readout/pulse",
            "pulse_cfg": {
                "waveform": {"style": "const", "length": 1.0},
                "ch": md.res_ch,
                "nqz": 2,
                "gain": 1.0,
                "freq": 6717,
                # "freq": md.r_f,
            },
            "ro_cfg": {
                "ro_ch": md.ro_ch,
                "ro_length": 1.5,  # us
                "trig_offset": md.timeFly - 0.1,  # us
            },
        },
    },
    "relax_delay": 0.0,  # us
}
cfg = make_cfg(exp_cfg, ze.lookback.core.LookbackCfg, env, overrides={'rounds': 500})


lookback_exp = nb_adapter(ze.lookback.core.LookbackExp())
_ = lookback_exp.run(cfg)
```

```python .noeval
lookback_analysis = lookback_exp.analyze(
    ze.lookback.core.LookbackExp.Options(ratio=0.1, smooth=1.0)
)
predict_offset = lookback_analysis.result.predict_offset
fig = lookback_analysis.figures["fit"]
predict_offset
```

```python .noeval
md.timeFly = float(predict_offset)
md.timeFly
```

```python .noeval
filename = f"lookback_{time.strftime('%H%M')}"
savefig(lookback_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lookback_filepath = lookback_exp.save(
    Path(database_path) / f"{filename}@{em.label}.hdf5",
    unique=True,
    comment=f"timeFly = {md.timeFly}us",
)
```

# OneTone

```python .noeval
md.res_probe_len = 5.0  # us
ml.register_waveform(
    ro_waveform={
        "style": "flat_top",
        "raise_waveform": {"style": "cosine", "length": 0.1},
        "length": md.res_probe_len,  # us
    }
)
```

## Resonator Frequency

Center the scan on the point's stored resonator frequency and linewidth.

```python
from zcu_lab.v2.onetone.freq.core import FreqCfg, FreqExp

r_f = resonator.freq
rf_w = resonator.kappa
tof = resonator.time_of_fly
res_probe_len = 5.0
cfg = FreqCfg(
    readout=PulseReadoutCfg(
        gen_ch=resonator.wiring.ch,
        ro_ch=resonator.wiring.ro_ch,
        nqz=2,
        freq=r_f,
        gain=0.05,
        waveform=FlatTopWaveformCfg(
            raise_waveform=CosineWaveformCfg(length=0.1), length=res_probe_len,
        ),
        ro_length=res_probe_len - 0.1,
        trig_offset=tof + 0.05,
    ),
    freq=make_sweep(r_f - 1.5 * rf_w, r_f + 1.5 * rf_w, 301),
    relax_delay=1.0,
    reps=100,
    rounds=100,
)
res_freq_exp = nb_adapter(FreqExp())
res_freq_run = res_freq_exp.run(cfg)
```

```python
res_freq_fit = res_freq_exp.analyze(
    FreqExp.Options(model_type="hm", fit_bg_amp_slope=True),
    source=res_freq_run,
)
res_freq_saved = res_freq_exp.save_run(
    save_point, source=res_freq_run, figures=res_freq_fit.figures,
)
res_freq_fit.result.freq, res_freq_fit.result.fwhm
```

```python
# Run after checking the fit.
res_freq_saved.accept(
    source=res_freq_fit.source,
    parameter={
        f"{res_name}.freq": res_freq_fit.result.freq,
        f"{res_name}.kappa": res_freq_fit.result.fwhm,
    },
)
```

**Original cells**

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "readout": {
            "type": "readout/pulse",
            "pulse_cfg": {
                "waveform": "ro_waveform",
                "ch": md.res_ch,
                "nqz": 2,
                "gain": 0.05,
                # "gain": 1.0,
                "freq": 0.0,  # not used
            },
            "ro_cfg": {
                "ro_ch": md.ro_ch,
                "ro_length": md.res_probe_len - 0.1,  # us
                "trig_offset": md.timeFly + 0.05,  # us
            },
        }
    },
    # "sweep": make_sweep(5000, 6000, 1001),
    # "sweep": make_sweep(5540, 5562, 301),
    "sweep": make_sweep(md.r_f - 1.5 * md.rf_w, md.r_f + 1.5 * md.rf_w, 301),
    "relax_delay": 1.0,  # us
}
cfg = make_cfg(exp_cfg, ze.onetone.freq.core.FreqCfg, env, overrides={'reps': 100, 'rounds': 100})


res_freq_exp = nb_adapter(ze.onetone.freq.core.FreqExp())
_ = res_freq_exp.run(cfg)
```

```python .noeval
res_freq_analysis = res_freq_exp.analyze(
    ze.onetone.freq.core.FreqExp.Options(model_type="hm", fit_bg_amp_slope=True)
)
f = res_freq_analysis.result.freq
kappa = res_freq_analysis.result.fwhm
params = res_freq_analysis.result.params
fig = res_freq_analysis.figures["fit"]
```

```python .noeval
md.r_f = f
md.rf_w = kappa
```

```python .noeval
filename = f"{res_name}_freq_{time.strftime('%m%d')}"
savefig(res_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
res_freq_filepath = res_freq_exp.save(
    Path(database_path) / f"{filename}@{em.label}.hdf5",
    unique=True,
    comment=str(params),
)
```

## Power Dependence

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "init_pulse": "pi_amp",
        "readout": {
            "type": "readout/pulse",
            "pulse_cfg": {
                "waveform": ml.get_waveform("ro_waveform").with_updates(length=1.0),
                "ch": md.res_ch,
                "nqz": 2,
                "freq": 0.0,  # not used
                "gain": 0.0,  # not used
            },
            "ro_cfg": {
                "ro_ch": md.ro_ch,
                "ro_length": 1.0 - 0.1,  # us
                "trig_offset": md.timeFly + 0.05,  # us
            },
        },
    },
    "sweep": {
        "gain": make_sweep(0.001, 0.5, 101),
        "freq": make_sweep(md.r_f - 1.5 * md.rf_w, md.r_f + 1.5 * md.rf_w, 201),
        # "freq": make_sweep(5450, 5480, 201),
    },
    "relax_delay": 10.0,  # us
}
cfg = make_cfg(
    exp_cfg, ze.onetone.power_dep.core.PowerDepCfg, env,
    overrides={"reps": 100, "rounds": 10, "earlystop_snr": 100.0},
)

res_gain_exp = nb_adapter(ze.onetone.power_dep.core.PowerDepExp())
_ = res_gain_exp.run(cfg)
```

```python .noeval
filename = f"{res_name}_gain_{time.strftime('%H%M')}"
res_gain_filepath = res_gain_exp.save(
    Path(database_path) / f"{filename}@{em.label}.hdf5",
    unique=True,
)
```

## Flux dependence

```python .noeval
cur_value = flux_yoko.set_current(-5e-3)
cur_value * 1e3
```

```python .noeval
flux_yoko.get_current()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "readout": {
            "type": "readout/pulse",
            "pulse_cfg": {
                "waveform": "ro_waveform",
                "ch": md.res_ch,
                "nqz": 2,
                "gain": 0.005,
                "freq": 0.0,  # not used
            },
            "ro_cfg": {
                "ro_ch": md.ro_ch,
                "ro_length": md.res_probe_len - 0.1,  # us
                "trig_offset": md.timeFly + 0.05,  # us
            },
        },
    },
    "dev": {"flux_yoko": {"label": "flux_dev", "mode": "current"}},
    "sweep": {
        "flux": make_sweep(3.57e-3, 3.61e-3, 101),
        # "flux": make_sweep(5.0, -5.0, 101),
        "freq": make_sweep(md.r_f - 1.0 * md.rf_w, md.r_f + 1.0 * md.rf_w, 101),
        # "freq": make_sweep(5755, 5775, 101),
    },
    "relax_delay": 1.0,  # us
}
cfg = make_cfg(exp_cfg, ze.onetone.flux_dep.core.FluxDepCfg, env, overrides={'reps': 1000, 'rounds': 1})

from zcu_lab.v2.onetone.flux_dep.core import FluxDepExp
from zcu_tools.notebook import NotebookAdapter
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs
from zcu_tools.notebook.flux_dep import FluxDepAnalyzer, FluxDepPickerOptions

res_flux_exp = nb_adapter(FluxDepExp())
flux_run = res_flux_exp.run(cfg)
```

```python .noeval
flux_filepath = res_flux_exp.save(
    Path(database_path) / f"{res_name}_flux",
    unique=True,
)
```

```python .noeval
spectrum = flux_run.result
flux_pick = FluxDepAnalyzer().start(
    flux_run,
    FluxPickInputs(spectrum.signals, spectrum.values, spectrum.freqs * 1e-3),
    FluxDepPickerOptions(onetone=True),
)
# Select the two lines, then click Done before running the next cell.
```

```python .noeval
flux_record = flux_pick.record
if flux_record is None:
    raise RuntimeError("Select the two flux lines and click Done first")
flux_fig = flux_record.figures["pick"]
md.flx_half = flux_record.result.flux_half
md.flx_int = flux_record.result.flux_int
md.flx_period = flux_record.result.flux_period
md.flx_half, md.flx_int, md.flx_period
```

```python .noeval
flx_value = (1.0 - 0.5) * (md.flx_int - md.flx_half) / 0.5 + md.flx_half
cur_value = flux_yoko.set_current(flx_value)
cur_value * 1e3
```

## Set readout pulse

Save the low-power readout on the point using the fitted resonator frequency and flight time.

```python
from zcu_tools.cfg_model import ConstWaveformCfg as ConstWaveformSpec, PulseReadoutSpec

readout_rf = PulseReadoutSpec(
    gen_ch=resonator.wiring.ch,
    ro_ch=resonator.wiring.ro_ch,
    nqz=2,
    freq=resonator.freq,
    gain=0.2,
    waveform=ConstWaveformSpec(length=1.0),
    ro_length=0.9,
    trig_offset=resonator.time_of_fly + 0.01,
    metadata={"desc": "Lower power readout at the fitted resonator frequency"},
)
with library.edit() as draft:
    draft.modules[f"{res_name}.readout_rf"] = readout_rf
```

**Original cells**

```python .noeval
ro_pulse_len = 1.0  # us
ml.register_module(
    readout_rf={
        "type": "readout/pulse",
        "pulse_cfg": {
            "waveform": {"style": "const", "length": ro_pulse_len},
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.r_f,
            "gain": 0.2,
        },
        "ro_cfg": {
            "ro_ch": md.ro_ch,
            "ro_length": ro_pulse_len - 0.1,  # us
            "trig_offset": md.timeFly + 0.01,  # us
        },
        "desc": "lower power readout with exact resonator frequency",
    }
)
```

# JPA

```python .noeval
jpa_sgs.IQ_off()
jpa_sgs.set_power(-15)  # dBm
jpa_sgs.set_frequency(1e6 * (md.r_f * 2 + 200))  # Hz
jpa_sgs.output_on()
jpa_sgs.get_info()
```

## JPA Flux by Onetone

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "readout": "readout_rf",
    },
    "dev": {
        "jpa_yoko": {
            "label": "jpa_flux_dev",
            "mode": "current",
        },
    },
    "sweep": {
        "jpa_flux": make_sweep(-7.0e-3, 7.0e-3, 301),
        # "freq": make_sweep(md.r_f - 2 * md.rf_w, md.r_f + 2 * md.rf_w, 101),
        "freq": make_sweep(5000, 5500, 501),
    },
    "relax_delay": 0.1,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.flux_onetone.core.OneToneFluxCfg, env, overrides={'reps': 100, 'rounds': 10})


jpa_flux_onetone_exp = nb_adapter(ze.jpa.flux_onetone.core.OneToneFluxExp())
_ = jpa_flux_onetone_exp.run(cfg)
```

```python .noeval
jpa_flux_onetone_exp.save(
    Path(os.path.join(database_path, "JPA_flux_onetone")),
    unique=True,
)
```

## JPA frequency

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_len",
        "readout": "readout_rf",
    },
    "dev": {"jpa_sgs": {"label": "jpa_rf_dev"}},
    # "sweep": make_sweep(2 * md.r_f + 100, 2 * md.r_f + 500, step=0.25),
    "sweep": make_sweep(11750, 11800, 501),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.freq.core.FreqCfg, env, overrides={'reps': 10000, 'rounds': 1})

jpa_freq_exp = nb_adapter(ze.jpa.freq.core.FreqExp())
_ = jpa_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline
jpa_freq_analysis = jpa_freq_exp.analyze(None)
md.best_jpa_freq = jpa_freq_analysis.result.best_freq
fig = jpa_freq_analysis.figures["fit"]
md.best_jpa_freq
```

```python .noeval
filename = f"JPA_freq_{time.strftime('%m%d')}"
savefig(jpa_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
jpa_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
jpa_sgs.set_frequency(1e6 * md.best_jpa_freq)  # Hz
```

## JPA Flux

```python .noeval
jpa_sgs.get_info()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        "readout": "readout_rf",
    },
    "dev": {
        "jpa_yoko": {
            "label": "jpa_flux_dev",
            "mode": "current",
        },
    },
    "sweep": make_sweep(-5.0e-3, 5.0e-3, 1001),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.flux.core.FluxCfg, env, overrides={'reps': 10000, 'rounds': 1})

jpa_flux_exp = nb_adapter(ze.jpa.flux.core.FluxExp())
_ = jpa_flux_exp.run(cfg)
```

```python .noeval
%matplotlib inline
jpa_flux_analysis = jpa_flux_exp.analyze(None)
md.best_jpa_flux = jpa_flux_analysis.result.best_flux
fig = jpa_flux_analysis.figures["fit"]
md.best_jpa_flux * 1e3
```

```python .noeval
filename = f"JPA_flux_{time.strftime('%m%d')}"
savefig(jpa_flux_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
jpa_flux_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
md.cur_jpa_A = jpa_yoko.set_current(md.best_jpa_flux)
md.cur_jpa_A * 1e3
```

## JPA Power

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "pi_pulse": "pi_len",
        "readout": "readout_rf",
    },
    "dev": {"jpa_sgs": {"label": "jpa_rf_dev"}},
    "sweep": make_sweep(-20, 1, 501),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.power.core.PowerCfg, env, overrides={'reps': 10000, 'rounds': 1})

jpa_pdr_exp = nb_adapter(ze.jpa.power.core.PowerExp())
_ = jpa_pdr_exp.run(cfg)
```

```python .noeval
%matplotlib inline
jpa_pdr_analysis = jpa_pdr_exp.analyze(None)
md.best_jpa_power = jpa_pdr_analysis.result.best_power
fig = jpa_pdr_analysis.figures["fit"]
md.best_jpa_power
```

```python .noeval
filename = f"JPA_power_{time.strftime('%m%d')}"
savefig(jpa_pdr_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
jpa_pdr_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
jpa_sgs.set_power(md.best_jpa_power)  # dBm
```

## Auto Optimize

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        "readout": "readout_dpm",
    },
    "dev": {
        "jpa_sgs": {"label": "jpa_rf_dev", "output": "on"},
        "jpa_yoko": {"label": "jpa_flux_dev", "mode": "current"},
    },
    "sweep": {
        "jpa_flux": make_sweep(-2.75e-3, -2e-3, 100),
        "jpa_freq": make_sweep(2 * md.r_f + 50, 2 * md.r_f + 500, 100),
        # "jpa_freq": make_sweep(11750, 11850, 100),
        "jpa_power": make_sweep(-25, -5, 50),
    },
    "relax_delay": 30.5,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.auto_optimize.core.JPAOptCfg, env, overrides={'reps': 1000, 'rounds': 1, 'num_points': 10000})

jpa_opt_exp = nb_adapter(ze.jpa.auto_optimize.core.AutoOptimizeExp())
_ = jpa_opt_exp.run(cfg)
```

```python .noeval
%matplotlib inline
jpa_opt_analysis = jpa_opt_exp.analyze(None)
md.best_jpa_flux = jpa_opt_analysis.result.best_flux
md.best_jpa_freq = jpa_opt_analysis.result.best_freq
md.best_jpa_power = jpa_opt_analysis.result.best_power
fig = jpa_opt_analysis.figures["fit"]
1e3 * md.best_jpa_flux, 1e-3 * md.best_jpa_freq, md.best_jpa_power
```

```python .noeval
filename = f"JPA_opt_{time.strftime('%m%d')}"
savefig(jpa_opt_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
jpa_opt_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
jpa_sgs.set_frequency(1e6 * md.best_jpa_freq)  # Hz
jpa_sgs.set_power(md.best_jpa_power)  # dBm
md.cur_jpa_A = jpa_yoko.set_current(md.best_jpa_flux)
md.cur_jpa_A * 1e3
```

```python .noeval
jpa_sgs.output_on()
# jpa_sgs.output_off()
```

## JPA Check

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "readout": "readout_dpm",
    },
    "dev": {"jpa_sgs": {"label": "jpa_rf_dev"}},
    "sweep": make_sweep(md.r_f - 20, md.r_f + 20, 101),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.jpa.check.core.CheckCfg, env, overrides={'reps': 1000, 'rounds': 5})

jpa_check_exp = nb_adapter(ze.jpa.check.core.CheckExp())
_ = jpa_check_exp.run(cfg)
```

```python .noeval
%matplotlib inline
jpa_check_analysis = jpa_check_exp.analyze(None)
fig = jpa_check_analysis.figures["fit"]
```

```python .noeval
filename = f"JPA_check_{time.strftime('%m%d')}"
savefig(jpa_check_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
jpa_check_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
jpa_sgs.output_on()
# jpa_sgs.output_off()
jpa_sgs.get_info()
```

# TwoTone

```python .noeval
ml.register_waveform(
    qub_const={"style": "const", "length": 2.0},
    qub_flat={
        "style": "flat_top",
        "raise_waveform": {"style": "cosine", "length": 0.02},
        "length": 2.0,
    },
    qub_cos={
        "style": "cosine",
        "length": 2.0,
    },
)
```

```python .noeval
sample_table = entry.records(qub_name)
```

```python .noeval
# The Fluxdep GUI exports this file.
predictor_file = load_predictor_file(entry.result_path / "predictors" / f"{qub_name}.json")
predictor = predictor_file.params.build_predictor()
flux_frame = predictor_file.flux.to_frame()


def flux_at(value):  # Phi0, with every other instrument at zero
    return flux_from_device_values(flux_frame, {"flux_yoko": value})
```

# Twotone Frequency

Set the bias for this point and check the starting probe frequency before running. Set `readout_key` to the calibrated dispersive readout on the point, or choose the low-power readout explicitly. The scan keeps the original 0.2 MHz step.

```python
from zcu_lab.v2.twotone.freq.core import FreqCfg, FreqExp

q_f = qubit.freq
cfg = FreqCfg(
    qub_pulse=PulseCfg(
        ch=drive_ch, nqz=2, gain=0.05, freq=q_f,
        waveform=FlatTopWaveformCfg(
            raise_waveform=CosineWaveformCfg(length=0.02), length=0.1,
        ),
    ),
    readout=calibrated_readout(),
    freq=make_sweep(q_f - 20, q_f + 20, step=0.2),
    relax_delay=0.5,
    reps=1000,
    rounds=100,
)
qub_freq_exp = nb_adapter(FreqExp())
qub_freq_run = qub_freq_exp.run(cfg)
```

```python
qub_freq_fit = qub_freq_exp.analyze(FreqExp.Options(), source=qub_freq_run)
qub_freq_saved = qub_freq_exp.save_run(
    save_point, source=qub_freq_run, figures=qub_freq_fit.figures,
)
qub_freq_fit.result.freq, qub_freq_fit.result.fwhm
```

```python
# Run after checking the fit and the transition assignment.
qub_freq_saved.accept(
    source=qub_freq_fit.source,
    parameter={
        f"{qub_name}.freq": qub_freq_fit.result.freq,
        f"{qub_name}.kappa": qub_freq_fit.result.fwhm,
    },
)
```

**Original cells**

```python .noeval
cur_value = flux_yoko.set_current(2e-3)
print(f"{cur_value * 1e3:.2f} mA")

# ml, md = em.use_flux(label="031620_0.000mA")
ml, md = em.new_flux(value=cur_value, clone_from=(ml, md), unit="A")
```

```python .noeval
md.q_f = predictor.predict_freq(flux_at(cur_value), transition=(0, 1))
md.q_f
```

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        # "init_pulse": "pi_len",
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", dict(length=0.1)),
            "ch": md.qub_4_5_ch,
            "nqz": 2,
            "gain": 0.05,
            # "mixer_freq": md.q_f,
            "freq": 0.0,  # not used
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    # "sweep": make_sweep(md.q_f - 200, md.q_f + 200, step=0.25),
    "sweep": make_sweep(md.q_f - 20, md.q_f + 20, step=0.2),
    # "sweep": make_sweep(4000, 6000, step=1.00),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.freq.core.FreqCfg, env, overrides={'reps': 1000, 'rounds': 100})

qub_freq_exp = nb_adapter(ze.twotone.freq.core.FreqExp())
_ = qub_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline

qub_freq_analysis = qub_freq_exp.analyze(ze.twotone.freq.core.FreqExp.Options())
f = qub_freq_analysis.result.freq
kappa = qub_freq_analysis.result.fwhm
fig = qub_freq_analysis.figures["fit"]
f
```

```python .noeval
md.qf_w
```

```python .noeval
md.q_f = f
md.qf_w = kappa
```

```python .noeval
filename = f"{qub_name}_freq_{time.strftime('%m%d')}"
savefig(qub_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
qub_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"frequency = {f}MHz",
    unique=True,
)
```

```python .noeval
correction = predictor.calculate_offset_correction(flux_at(cur_value), md.q_f)
correction
```

```python .noeval
flux_frame = FluxFrame(flux_frame.offset + correction.offset_correction, flux_frame.devices)
```

# Rabi

```python .noeval
gc_collect()
```

## Length Rabi

Run at the fitted frequency and check the fitted π and π/2 lengths.

```python
from zcu_lab.v2.twotone.rabi.len_rabi.core import LenRabiCfg, LenRabiExp

cfg = LenRabiCfg(
    qub_pulse=PulseCfg(
        ch=drive_ch, nqz=2, freq=qubit.freq, gain=0.3,
        waveform=FlatTopWaveformCfg(
            raise_waveform=CosineWaveformCfg(length=0.02), length=2.0,
        ),
    ),
    readout=calibrated_readout(),
    length=make_sweep(0.03, 0.3, 101),
    relax_delay=10.5,
    reps=1000,
    rounds=100,
)
len_rabi_exp = nb_adapter(LenRabiExp())
len_rabi_run = len_rabi_exp.run(cfg)
```

```python
len_rabi_fit = len_rabi_exp.analyze(
    LenRabiExp.Options(decay=True, fit_phase=True), source=len_rabi_run,
)
len_rabi_saved = len_rabi_exp.save_run(
    save_point, source=len_rabi_run, figures=len_rabi_fit.figures,
)
len_fit = len_rabi_fit.result
len_fit.pi_len, len_fit.pi2_len, len_fit.rabi_f
```

```python
# Run after checking the length calibration.
len_rabi_saved.accept(
    source=len_rabi_fit.source,
    module={
        f"{qub_name}.pi_len": ModuleCfgFactory.to_spec(
            len_rabi_fit.source.cfg.qub_pulse,
            field_updates=(("waveform.length", len_fit.pi_len),),
        ),
        f"{qub_name}.pi2_len": ModuleCfgFactory.to_spec(
            len_rabi_fit.source.cfg.qub_pulse,
            field_updates=(("waveform.length", len_fit.pi2_len),),
        ),
    },
)
```

**Original cells**

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "qub_pulse": {
            "type": "pulse",
            "waveform": "qub_flat",
            "ch": md.qub_4_5_ch,
            "nqz": 2,
            "freq": md.q_f,
            "gain": 0.3,
            # "gain": md.pi_gain,
            # "mixer_freq": md.q_f,
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 10.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": make_sweep(0.03, 0.3, 101),
}
cfg = make_cfg(exp_cfg, ze.twotone.rabi.len_rabi.core.LenRabiCfg, env, overrides={'reps': 1000, 'rounds': 100})

qub_lenrabi_exp = nb_adapter(ze.twotone.rabi.len_rabi.core.LenRabiExp())
_ = qub_lenrabi_exp.run(cfg)
```

```python .noeval
%matplotlib inline

qub_lenrabi_analysis = qub_lenrabi_exp.analyze(ze.twotone.rabi.len_rabi.core.LenRabiExp.Options(decay=True))
md.pi_len = qub_lenrabi_analysis.result.pi_len
md.pi2_len = qub_lenrabi_analysis.result.pi2_len
md.rabi_f = qub_lenrabi_analysis.result.rabi_f
fig = qub_lenrabi_analysis.figures["fit"]
md.pi_len, md.pi2_len, md.rabi_f
```

```python .noeval
filename = f"{qub_name}_rabi_length_{time.strftime('%m%d')}"
savefig(qub_lenrabi_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
qub_lenrabi_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"pi len = {md.pi_len}us\npi/2 len = {md.pi2_len}us",
    unique=True,
)
```

```python .noeval
# pi_len = 1.0
# pi2_len = 0.5
qub_pulse = cfg.modules.qub_pulse
ml.register_module(
    pi_len=qub_pulse.with_updates(
        waveform={"length": md.pi_len},
        # pre_delay=0.005,
        # post_delay=0.005,
        desc="len pi pulse",
    ),
    pi2_len=qub_pulse.with_updates(
        waveform={"length": md.pi2_len},
        # pre_delay=0.005,
        # post_delay=0.005,
        desc="len pi/2 pulse",
    ),
)
```

## Amplitude Rabi

Use 1.01 times the length-calibrated π pulse for the cosine envelope. The gain sweep retains its signed endpoints. Native saves the full sweep and shot sums. Read mean IQ from `result.stats.iq.mean`; skipping points in analysis does not trim the saved sweep.

```python
from zcu_lab.v2.twotone.rabi.amp_rabi.core import AmpRabiCfg, AmpRabiExp

pi_len_pulse = calibrated_pulse(f"{qub_name}.pi_len")
cfg = AmpRabiCfg(
    qub_pulse=PulseCfg(
        ch=drive_ch, nqz=2, freq=qubit.freq, gain=0.0,
        waveform=CosineWaveformCfg(length=1.01 * pi_len_pulse.waveform.length),
    ),
    readout=calibrated_readout(),
    gain=make_sweep(-0.3, 0.6, 51),
    relax_delay=10.5,
    reps=1000,
    rounds=100,
)
amp_rabi_exp = nb_adapter(AmpRabiExp())
amp_rabi_run = amp_rabi_exp.run(cfg)
```

```python
mean_iq = amp_rabi_run.result.stats.iq.mean
amp_rabi_fit = amp_rabi_exp.analyze(AmpRabiExp.Options(skip=1), source=amp_rabi_run)
amp_rabi_saved = amp_rabi_exp.save_run(
    save_point, source=amp_rabi_run, figures=amp_rabi_fit.figures,
)
amp_fit = amp_rabi_fit.result
amp_fit.pi_amp, amp_fit.pi2_amp
```

```python
# Run after checking the gain calibration.
amp_rabi_saved.accept(
    source=amp_rabi_fit.source,
    module={
        pi_key: ModuleCfgFactory.to_spec(
            amp_rabi_fit.source.cfg.qub_pulse,
            field_updates=(("gain", amp_fit.pi_amp),),
        ),
        pi2_key: ModuleCfgFactory.to_spec(
            amp_rabi_fit.source.cfg.qub_pulse,
            field_updates=(("gain", amp_fit.pi2_amp),),
        ),
    },
)
```

**Original cells**

```python .noeval
%matplotlib widget
max_gain = min(5 * ml.get_module("pi_len", type=zp.PulseCfg).gain, 1.0)
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_cos", dict(length=1.01 * md.pi_len)),
            "ch": md.qub_4_5_ch,
            "nqz": 2,
            "freq": md.q_f,
            # "mixer_freq": md.q_f,
            # "mixer_freq": 0.5 * (reset_f + md.q_f),
            "gain": 0.0,  # not used
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 10.5,  # us
    # "relax_delay": 5 * t1,
    "sweep": make_sweep(-0.3, 0.6, 51),
    # "sweep": make_sweep(0.0, max_gain, 51),
}
cfg = make_cfg(exp_cfg, ze.twotone.rabi.amp_rabi.core.AmpRabiCfg, env, overrides={'reps': 1000, 'rounds': 100})

qub_amprabi_exp = nb_adapter(ze.twotone.rabi.amp_rabi.core.AmpRabiExp())
_ = qub_amprabi_exp.run(cfg)
```

```python .noeval
%matplotlib inline

qub_amprabi_analysis = qub_amprabi_exp.analyze(ze.twotone.rabi.amp_rabi.core.AmpRabiExp.Options(skip=1))
md.pi_gain = qub_amprabi_analysis.result.pi_amp
md.pi2_gain = qub_amprabi_analysis.result.pi2_amp
fig = qub_amprabi_analysis.figures["fit"]
md.pi_gain, md.pi2_gain
```

```python .noeval
filename = f"{qub_name}_rabi_amplitude_{time.strftime('%m%d')}"
savefig(qub_amprabi_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
qub_amprabi_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"pi gain = {md.pi_gain}\npi/2 gain = {md.pi2_gain}",
    unique=True,
)
```

```python .noeval
# pi_gain = 1.0
# pi2_gain = 0.5
qub_pulse = exp_cfg["modules"]["qub_pulse"]
ml.register_module(
    pi_amp={
        **qub_pulse,
        "gain": md.pi_gain,
        "desc": "amp pi pulse",
    },
    pi2_amp={
        **qub_pulse,
        "gain": md.pi2_gain,
        "desc": "amp pi/2 pulse",
    },
)
```

# Reset

```python .noeval
cur_value = flux_yoko.set_current(0.0e-3)
cur_value * 1e3
```

## One Pulse

```python .noeval
md.reset_f = md.r_f - md.q_f
md.reset_f
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "init_pulse": "pi_amp",
        "init_pulse": ml.get_module(
            "pi_amp",
            # dict(mixer_freq=0.5 * (md.reset_f + md.q_f)),
            type=zp.PulseCfg,
        ),
        "tested_reset": {
            "type": "reset/pulse",
            "pulse_cfg": {
                "waveform": ml.get_waveform("qub_flat").with_updates(length=5.0),
                "ch": md.qub_1_4_ch,
                "nqz": 2,
                "gain": 0.3,
                # "mixer_freq": md.reset_f,
                # "mixer_freq": 0.5 * (md.reset_f + md.q_f),
                "post_delay": 5 / (2 * np.pi * md.rf_w),
                "freq": 0.0,  # not used
            },
        },
        "readout": "readout_rf",
    },
    "sweep": make_sweep(md.reset_f - 50, md.reset_f + 50, step=0.5),
    # "sweep": make_sweep(50, 1500, 1001),
    # "relax_delay": 0.1,  # us
    "relax_delay": 1.0 * md.t1,
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.single_tone.freq.core.FreqCfg, env, overrides={'reps': 1000, 'rounds': 100})

single_reset_freq_exp = nb_adapter(ze.twotone.reset.single_tone.freq.core.FreqExp())
_ = single_reset_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline
single_reset_freq_analysis = single_reset_freq_exp.analyze(None)
f = single_reset_freq_analysis.result.freq
kappa = single_reset_freq_analysis.result.fwhm
fig = single_reset_freq_analysis.figures["fit"]
f
```

```python .noeval
md.reset_f = f
```

```python .noeval
filename = f"{qub_name}_sidereset_freq_{time.strftime('%m%d')}"
savefig(single_reset_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
single_reset_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"frequency = {f}MHz",
    unique=True,
)
```

### Reset Length

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "init_pulse": "pi_amp",
        "tested_reset": {
            "type": "reset/pulse",
            "pulse_cfg": {
                "waveform": "qub_flat",
                "ch": md.qub_1_4_ch,
                "nqz": 1,
                "gain": 1.0,
                "freq": md.reset_f,
                # "mixer_freq": reset_f,
                # "mixer_freq": 0.5 * (reset_f + q_f),
                "post_delay": 5 / (2 * np.pi * md.rf_w),
            },
        },
        "readout": "readout_rf",
    },
    "sweep": make_sweep(0.1, 20.0, 50),
    "relax_delay": 30.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.single_tone.length.core.LengthCfg, env, overrides={'reps': 1000, 'rounds': 100})

single_reset_length_exp = nb_adapter(ze.twotone.reset.single_tone.length.core.LengthExp())
_ = single_reset_length_exp.run(cfg)
```

```python .noeval
%matplotlib inline
single_reset_length_analysis = single_reset_length_exp.analyze(None)
fig = single_reset_length_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sidereset_length_{time.strftime('%m%d')}"
savefig(single_reset_length_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
single_reset_length_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Set Reset Pulse

```python .noeval
tested_reset = cfg.modules.tested_reset.with_updates(
    pulse_cfg={"waveform": {"length": 25.0}}
)  # us
ml.register_module(
    reset_10=tested_reset.with_updates(desc="Reset with one pulse from 1 to 0"),
)
```

### Check Reset

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "rabi_pulse": ml.get_module("pi_amp", type=zp.PulseCfg),
        # "rabi_pulse": {
        #     **ml.get_module("pi_amp"),
        #     # "mixer_freq": 0.5 * (md.reset_f + md.q_f),
        # },
        "tested_reset": "reset_10",
        # "tested_reset": ml.get_module(
        #     "reset_10",
        #     {
        #         "pulse_cfg": {
        #             # "mixer_freq": 0.5 * (md.reset_f + md.q_f),
        #         }
        #     },
        # ),
        "readout": "readout_rf",
    },
    "sweep": make_sweep(0.0, 1.0, 51),
    "relax_delay": 70.0,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.rabi_check.core.RabiCheckCfg, env, overrides={'reps': 1000, 'rounds': 10})

single_reset_check_exp = nb_adapter(ze.twotone.reset.rabi_check.core.RabiCheckExp())
_ = single_reset_check_exp.run(cfg)
```

```python .noeval
%matplotlib inline
single_reset_check_analysis = single_reset_check_exp.analyze(None)
reset_check_fit = single_reset_check_analysis.result
fig = single_reset_check_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sidereset_check_{time.strftime('%m%d')}"
savefig(single_reset_check_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
single_reset_check_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## Two pulse

```python .noeval
jpa_sgs.output_off()
```

### Reset Freq 1

```python .noeval
reset1_trans = (1, 2)
md.reset_f1 = predictor.predict_freq(flux_at(cur_value), transition=reset1_trans)
md.reset_f1
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "init_pulse": "pi_amp",
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", dict(length=5.0)),
            "ch": md.res_ch,
            "nqz": 2,
            "gain": 1.0,
            # "mixer_freq": md.reset_f1,
            # "mixer_freq": md.q_f,
            "freq": 0.0,  # not used
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": make_sweep(md.reset_f1 - 55, md.reset_f1 + 55, step=0.1),
    # "sweep": make_sweep(4680, 4710, step=0.1),
    "relax_delay": 30.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.freq.core.FreqCfg, env, overrides={'reps': 1000, 'rounds': 1000})

dualreset_freq1_exp = nb_adapter(ze.twotone.freq.core.FreqExp())
_ = dualreset_freq1_exp.run(cfg)
```

```python .noeval
%matplotlib inline
dualreset_freq1_analysis = dualreset_freq1_exp.analyze(ze.twotone.freq.core.FreqExp.Options())
f = dualreset_freq1_analysis.result.freq
kappa = dualreset_freq1_analysis.result.fwhm
fig = dualreset_freq1_analysis.figures["fit"]
f
```

```python .noeval
md.reset_f1 = f
md.resetf1_w = kappa
```

```python .noeval
filename = f"{qub_name}_dualreset_freq1_{time.strftime('%m%d')}"
savefig(dualreset_freq1_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
dualreset_freq1_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"frequency = {f}MHz",
    unique=True,
)
```

```python .noeval
correction = predictor.calculate_offset_correction(
    flux_at(cur_value), md.reset_f1, transition=reset1_trans
)
correction
```

```python .noeval
flux_frame = FluxFrame(flux_frame.offset + correction.offset_correction, flux_frame.devices)
```

### Reset Freq 2

```python .noeval
reset2_trans = (3, 1)
md.reset_f2 = abs(md.r_f + predictor.predict_freq(flux_at(cur_value), transition=reset2_trans))
md.reset_f2
```

```python .noeval
%matplotlib widget
dualreset_len = 5.0  # us
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        # "init_pulse": "pi_amp",
        "tested_reset": {
            "type": "reset/two_pulse",
            "pulse1_cfg": {
                "waveform": ml.get_waveform("qub_flat", dict(length=dualreset_len)),
                "ch": md.res_ch,
                "nqz": 1,
                "gain": 1.0,
                # "mixer_freq": md.reset_f1,
                # "mixer_freq": md.q_f,
                "freq": 0.0,  # not used
            },
            "pulse2_cfg": {
                "waveform": ml.get_waveform("qub_flat", dict(length=dualreset_len)),
                "ch": md.qub_1_4_ch,
                "nqz": 2,
                "gain": 1.0,
                # "mixer_freq": md.reset_f2,
                "post_delay": 5.0 / (2 * np.pi * md.rf_w),
                "freq": 0.0,  # not used
            },
        },
        "readout": "readout_rf",
    },
    "sweep": {
        "freq1": make_sweep(md.reset_f1 - 1.5, md.reset_f1 + 1.5, step=0.05),
        "freq2": make_sweep(md.reset_f2 - 15, md.reset_f2 - 3, step=0.05),
        # "freq1": make_sweep(1438, 1453, step=0.5),
        # "freq2": make_sweep(2610, 2620, step=0.1),
    },
    # "relax_delay": 5 / rf_w,  # us
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.dual_tone.freq.core.FreqCfg, env, overrides={'reps': 100, 'rounds': 1000, 'method': 'hard'})

dualreset_freq2_exp = nb_adapter(ze.twotone.reset.dual_tone.freq.core.FreqExp())
_ = dualreset_freq2_exp.run(cfg)
```

```python .noeval
%matplotlib inline
xlabal = f"|{reset1_trans[0]}, 0> - |{reset1_trans[1]}, 0>"
ylabal = f"|{reset2_trans[0]}, 0> - |{reset2_trans[1]}, 1>"

dualreset_freq2_analysis = dualreset_freq2_exp.analyze(ze.twotone.reset.dual_tone.freq.core.FreqExp.Options(smooth=0.5, xname=xlabal, yname=ylabal))
f1 = dualreset_freq2_analysis.result.freq1
f2 = dualreset_freq2_analysis.result.freq2
fig = dualreset_freq2_analysis.figures["fit"]
f1, f2
```

```python .noeval
reset_f1 = f1
reset_f2 = f2
```

```python .noeval
filename = f"{qub_name}_dualreset_both_freq_{time.strftime('%m%d')}"
savefig(dualreset_freq2_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
dualreset_freq2_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"frequency = ({reset_f1:.1f}, {reset_f2:.1f})MHz",
    unique=True,
)
```

### Set Dual Reset Pulse

```python .noeval
reset_f1 = 100
reset_f2 = 200
reset1_trans = (0, 3)
reset2_trans = (3, 1)
```

```python .noeval
dualreset_len = 30.0
tested_reset = cfg.modules.tested_reset
ml.register_module(
    reset_120=tested_reset.with_updates(
        pulse1_cfg={
            "waveform": {"length": dualreset_len},
            "freq": reset_f1,
        },
        pulse2_cfg={
            "waveform": {"length": dualreset_len},
            "freq": reset_f2,
        },
        desc=f"Reset with two pulse: {reset1_trans} and {reset2_trans}",
    ),
)
```

### Reset Gain

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        # "init_pulse": {
        #     **ml.get_waveform("qub_waveform"),
        #     "ch": qub_all_ch,
        #     "nqz": 2,
        #     "gain": 0.01,
        #     "mixer_freq": q_f,
        # },
        # "init_pulse": "pi_amp",
        "tested_reset": "reset_120",
        "readout": "readout_rf",
    },
    "sweep": {
        "gain1": make_sweep(0.0, 1.0, 51),
        "gain2": make_sweep(0.5, 1.0, 51),
    },
    "relax_delay": 0.5,  # us
    # "relax_delay": 3 * t1,
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.dual_tone.power.core.PowerCfg, env, overrides={'reps': 100, 'rounds': 100})

dualreset_gain_exp = nb_adapter(ze.twotone.reset.dual_tone.power.core.PowerExp())
_ = dualreset_gain_exp.run(cfg)
```

```python .noeval
%matplotlib inline
xlabal = f"|{reset1_trans[0]}, 0> - |{reset1_trans[1]}, 0>"
ylabal = f"|{reset2_trans[0]}, 0> - |{reset2_trans[1]}, 1>"

dualreset_gain_analysis = dualreset_gain_exp.analyze(ze.twotone.reset.dual_tone.power.core.PowerExp.Options(xname=xlabal, yname=ylabal))
gain1 = dualreset_gain_analysis.result.gain1
gain2 = dualreset_gain_analysis.result.gain2
fig = dualreset_gain_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_dualreset_gain_{time.strftime('%m%d')}"
savefig(dualreset_gain_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
dualreset_gain_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"best gain = ({gain1:.1f}, {gain2:.1f})",
    unique=True,
)
```

```python .noeval
# gain1 = 0.5
# gain2 = 0.5
ml.update_module(
    "reset_120",
    override_cfg={
        "pulse1_cfg": {"gain": gain1},
        "pulse2_cfg": {"gain": gain2},
    },
)
```

### Reset Time

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        # "init_pulse": "pi_amp",
        "tested_reset": "reset_120",
        "readout": "readout_rf",
    },
    "sweep": make_sweep(0.05, 40.0, 51),
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.dual_tone.length.core.LengthCfg, env, overrides={'reps': 100, 'rounds': 100})

dualreset_len_exp = nb_adapter(ze.twotone.reset.dual_tone.length.core.LengthExp())
_ = dualreset_len_exp.run(cfg)
```

```python .noeval
filename = f"{qub_name}_dualreset_time_{time.strftime('%H%M')}"
dualreset_len_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
dualreset_len = 4.0  # us
ml.update_module(
    "reset_120",
    override_cfg={
        "pulse1_cfg": {"waveform": {"length": dualreset_len}},
        "pulse2_cfg": {"waveform": {"length": dualreset_len}},
    },
)
```

### Check Reset

```python .noeval
exp_cfg = {
    "modules": {
        "reset": "reset_120",
        "rabi_pulse": "pi_amp",
        "tested_reset": "reset_120",
        "readout": "readout_rf",
    },
    "sweep": make_sweep(0.0, 1.0, 51),
    "relax_delay": 0.0,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.rabi_check.core.RabiCheckCfg, env, overrides={'reps': 1000, 'rounds': 10})

dualreset_check_exp = nb_adapter(ze.twotone.reset.rabi_check.core.RabiCheckExp())
_ = dualreset_check_exp.run(cfg)
```

```python .noeval
filename = f"{qub_name}_dualreset_check_{time.strftime('%H%M')}"
dualreset_check_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## Bath Reset

```python .noeval
gc_collect()
```

### Rabi frequency

```python .noeval
%matplotlib widget
pi_pulse = ml.get_module("pi_amp", type=zp.PulseCfg)
bathreset_qub_gain = min(1.0, 10 * pi_pulse.gain * pi_pulse.waveform.length * md.rf_w)

exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "qub_pulse": pi_pulse.with_updates(
            waveform="qub_flat",
            # gain=0.7,
            gain=bathreset_qub_gain,
        ),
        "readout": "readout_rf",
    },
    "relax_delay": 0.5,  # us
    # "relax_delay": 3 * md.t1,  # us
    "sweep": make_sweep(0.03, 2 / md.rf_w, 151),
}
cfg = make_cfg(exp_cfg, ze.twotone.rabi.len_rabi.core.LenRabiCfg, env, overrides={'reps': 100, 'rounds': 100})

rabifreq_exp = nb_adapter(ze.twotone.rabi.len_rabi.core.LenRabiExp())
_ = rabifreq_exp.run(cfg)
```

```python .noeval
%matplotlib inline
rabifreq_analysis = rabifreq_exp.analyze(ze.twotone.rabi.len_rabi.core.LenRabiExp.Options(decay=True))
md.rabi_f = rabifreq_analysis.result.rabi_f
fig = rabifreq_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_rabi_freq_{time.strftime('%m%d')}"
savefig(rabifreq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
rabifreq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"pi len = {md.pi_len}us\npi/2 len = {md.pi2_len}us",
    unique=True,
)
```

### bath frequency

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
probe_len = 10.0
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "init_pulse": "pi_amp",
        "tested_reset": {
            "type": "reset/bath",
            "cavity_tone_cfg": {
                "waveform": ml.get_waveform(
                    "qub_flat", dict(length=probe_len + 5.0 / (2 * np.pi * md.rf_w))
                ),
                "ch": md.res_ch,
                "nqz": 2,
                "post_delay": 5.0 / (2 * np.pi * md.rf_w),
                "freq": 0.0,  # not used
                "gain": 0.0,  # not used
            },
            "qubit_tone_cfg": ml.get_module(
                "pi_amp",
                {
                    "waveform": ml.get_waveform("qub_flat", {"length": probe_len}),
                    "gain": bathreset_qub_gain,
                    "pre_delay": 5.0 / (2 * np.pi * md.rf_w),
                },
            ),
            "pi2_cfg": ml.get_module(
                "pi2_amp",
                {
                    "phase": 90,
                },
            ),
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": {
        "freq": make_sweep(md.r_f - 1.2 * md.rabi_f, md.r_f - 0.8 * md.rabi_f, 51),
        "gain": make_sweep(0.4, 1.0, 51),
    },
    "relax_delay": 10.5,  # us
    # "relax_delay": 3 * md.t1,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.bath.FreqGainCfg, env, overrides={'reps': 1000, 'rounds': 100})

bathreset_freq_exp = nb_adapter(ze.twotone.reset.bath.FreqGainExp())
_ = bathreset_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline

bathreset_freq_analysis = bathreset_freq_exp.analyze(ze.twotone.reset.bath.FreqGainExp.Options(smooth=1))
md.bathreset_gain = bathreset_freq_analysis.result.gain
md.bathreset_freq = bathreset_freq_analysis.result.freq
fig = bathreset_freq_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_bathreset_freqgain_{time.strftime('%m%d')}"
savefig(bathreset_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
bathreset_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Length

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "init_pulse": "pi_amp",
        "tested_reset": {
            "type": "reset/bath",
            "cavity_tone_cfg": {
                "waveform": ml.get_waveform(
                    "qub_flat", {"length": 5.0 / (2 * np.pi * md.rf_w)}
                ),
                "ch": md.res_ch,
                "nqz": 2,
                "gain": md.bathreset_gain,
                "freq": md.bathreset_freq,
                "post_delay": 5.0 / (2 * np.pi * md.rf_w),
            },
            "qubit_tone_cfg": ml.get_module("pi_amp").with_updates(
                waveform=ml.get_waveform("qub_flat", {"length": 0.0}),
                gain=bathreset_qub_gain,
                pre_delay=5.0 / (2 * np.pi * md.rf_w),
            ),
            "pi2_cfg": ml.get_module(
                "pi2_amp",
                {
                    "phase": 90,
                },
            ),
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": make_sweep(0.05, 15.0, 201),
    "relax_delay": 10.5,  # us
    # "relax_delay": 3 * md.t1,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.bath.length.core.LengthCfg, env, overrides={'reps': 100, 'rounds': 1000})

bathreset_len_exp = nb_adapter(ze.twotone.reset.bath.length.core.LengthExp())
_ = bathreset_len_exp.run(cfg)
```

```python .noeval
%matplotlib inline
bathreset_len_analysis = bathreset_len_exp.analyze(None)
fig = bathreset_len_analysis.figures["fit"]
```

```python .noeval
bath_reset_len = 10.0  # us
```

```python .noeval
filename = f"{qub_name}_bathreset_len_{time.strftime('%m%d')}"
savefig(bathreset_len_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
bathreset_len_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Phase

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        # "init_pulse": "pi_amp",
        "tested_reset": {
            "type": "reset/bath",
            "cavity_tone_cfg": {
                "waveform": ml.get_waveform(
                    "qub_flat", {"length": bath_reset_len + 5.0 / (2 * np.pi * md.rf_w)}
                ),
                "ch": md.res_ch,
                "nqz": 2,
                "gain": md.bathreset_gain,
                "freq": md.bathreset_freq,
                "post_delay": 5.0 / (2 * np.pi * md.rf_w),
            },
            "qubit_tone_cfg": ml.get_module("pi_amp").with_updates(
                waveform=ml.get_waveform("qub_flat", {"length": bath_reset_len}),
                gain=bathreset_qub_gain,
                pre_delay=5.0 / (2 * np.pi * md.rf_w),
            ),
            "pi2_cfg": "pi2_amp",
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": make_sweep(-360.0, 360.0, 201),
    # "relax_delay": 10.5,  # us
    "relax_delay": 3 * md.t1,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.bath.phase.core.PhaseCfg, env, overrides={'reps': 100, 'rounds': 1000})

bathreset_phase_exp = nb_adapter(ze.twotone.reset.bath.phase.core.PhaseExp())
_ = bathreset_phase_exp.run(cfg)
```

```python .noeval
%matplotlib inline
bathreset_phase_analysis = bathreset_phase_exp.analyze(None)
max_phase = bathreset_phase_analysis.result.max_phase
min_phase = bathreset_phase_analysis.result.min_phase
fig = bathreset_phase_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_bathreset_phase_{time.strftime('%m%d')}"
savefig(bathreset_phase_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
bathreset_phase_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Set Bath reset pulse

```python .noeval
# bath_reset_len = 15.0  # us
tested_reset: zp.BathResetCfg = cfg.modules.tested_reset
ml.register_module(
    reset_bath=tested_reset.with_updates(
        pi2_cfg=dict(
            # "phase": 90,
            phase=max_phase,
        ),
        desc="Reset to Ground with cavity-assisted bath reset",
    ),
    reset_bath_e=tested_reset.with_updates(
        pi2_cfg=dict(
            # "phase": -90,
            phase=min_phase,
        ),
        desc="Reset to Excited with cavity-assisted bath reset",
    ),
)
```

### Check reset

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "rabi_pulse": "pi_amp",
        "tested_reset": "reset_bath",
        "pi_pulse": "pi_amp",
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": make_sweep(0.0, 0.4, 51),
    # "relax_delay": 0.5,  # us
    "relax_delay": 5 * md.t1,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.reset.rabi_check.core.RabiCheckCfg, env, overrides={'reps': 100, 'rounds': 100})

bathreset_rabicheck_exp = nb_adapter(ze.twotone.reset.rabi_check.core.RabiCheckExp())
_ = bathreset_rabicheck_exp.run(cfg)
```

```python .noeval
%matplotlib inline
bathreset_rabicheck_analysis = bathreset_rabicheck_exp.analyze(None)
reset_check_fit = bathreset_rabicheck_analysis.result
fig = bathreset_rabicheck_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_bathreset_check_{time.strftime('%m%d')}"
savefig(bathreset_rabicheck_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
bathreset_rabicheck_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

# TwoTone Flux Dependence

```python .noeval
cur_value = flux_yoko.set_current(-5e-3)
# cur_value = flux_yoko.set_current(md.flx_int)
cur_value * 1e3
```

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", dict(length=1.0)),
            "ch": md.qub_4_5_ch,
            "nqz": 2,
            "gain": 0.1,
            # "mixer_freq": md.q_f,
            "freq": 0.0,  # not used
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "dev": {
        "flux_yoko": {"label": "flux_dev", "mode": "current"},
    },
    "sweep": {
        "flux": make_sweep(-5.0e-3, 5e-3, 151),
        # "flux": make_sweep(md.flx_int, -2e-3, 81),
        "freq": make_sweep(4000, 6000, step=1.0),
    },
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.fluxdep.core.FreqFluxCfg, env, overrides={'reps': 2000, 'rounds': 40, 'fail_retry': 3})

qub_flux_exp = nb_adapter(ze.twotone.fluxdep.core.FreqFluxExp())
qub_flux_run = qub_flux_exp.run(cfg)
```

```python .noeval
filename = f"{qub_name}_flux_{time.strftime('%H%M')}"
qub_flux_exp.save(Path(database_path) / filename, unique=True)
```

```python .noeval
%matplotlib widget
from zcu_lab.v2.twotone.fluxdep.core import FreqFluxCfg, FreqFluxResult

qub_flux_analyzer = FluxDepAnalyzer[FreqFluxCfg, FreqFluxResult]()
qub_flux_picker = qub_flux_analyzer.start(
    qub_flux_run,
    FluxDepPickerOptions(
        # flux_half=md.flx_half,
        # flux_int=md.flx_int,
    ),
)
```

```python .noeval
# Click Done in the picker before reading the committed selection.
qub_flux_selection = qub_flux_picker.record
if qub_flux_selection is None:
    raise RuntimeError("Complete the flux picker with Done first")
md.flx_half = qub_flux_selection.result.flux_half
md.flx_int = qub_flux_selection.result.flux_int
md.flx_period = qub_flux_selection.result.flux_period
md.flx_half, md.flx_int
```

# Other TwoTone

```python .noeval
gc_collect()
```

## Power dependence

```python .noeval
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", {"length": 0.3}),
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            # "mixer_freq": md.q_f,
            "gain": 0.0,  # not used
            "freq": 0.0,  # not used
        },
        # "qub_pulse": "pi_amp",
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(0.1, 1.0, 30),
        # "freq": make_sweep(1700, 2000, 30),
        "freq": make_sweep(1000, 5000, step=1.5),
    },
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.power_dep.core.PowerCfg, env, overrides={'reps': 100, 'rounds': 100})

qub_pdr_exp = nb_adapter(ze.twotone.power_dep.core.PowerExp())
_ = qub_pdr_exp.run(cfg)
```

```python .noeval
qub_pdr_exp.save(
    Path(
        os.path.join(database_path, f"{qub_name}_pdr@{em.label}")
    ),
    unique=True,
)
```

## CKP

```python .noeval
%matplotlib widget
ckp_res_gain = 0.015
ckp_qub_len = 1.5
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        "res_pulse": ml.get_module(
            "readout_rf", type=zp.PulseReadoutCfg
        ).pulse_cfg.with_updates(
            waveform=dict(length=5.1 / (2 * np.pi * md.rf_w) + ckp_qub_len),
            gain=ckp_res_gain,
        ),
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", {"length": ckp_qub_len}),
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            "gain": 0.01,
            "pre_delay": 5.0 / (2 * np.pi * md.rf_w),
            "post_delay": 3.1 / (2 * np.pi * md.rf_w),
            "freq": 0.0,  # not used
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": {
        "res_freq": make_sweep(md.r_f - 1.5 * md.rf_w, md.r_f + 1.5 * md.rf_w, 101),
        "qub_freq": make_sweep(md.q_f - 10, md.q_f + 5, 101),
    },
    "relax_delay": 10.1,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.ckp.core.CKP_Cfg, env, overrides={'reps': 100, 'rounds': 100})

ckp_exp = nb_adapter(ze.twotone.ckp.core.CKP_Exp())
_ = ckp_exp.run(cfg)
```

```python .noeval
%matplotlib inline
ckp_analysis = ckp_exp.analyze(None)
chi = ckp_analysis.result.chi
kappa = ckp_analysis.result.kappa
center_freq = ckp_analysis.result.res_freq
fig = ckp_analysis.figures["fit"]
```

```python .noeval
md.chi = chi
md.rf_w = kappa
md.readout_f = center_freq
```

```python .noeval
filename = f"{qub_name}_ckp_{time.strftime('%m%d')}"
savefig(ckp_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
ckp_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## Dispersive Shift

```python .noeval
jpa_sgs.output_off()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "qub_pulse": "pi_amp",
        "readout": ml.get_module(
            "readout_rf",
            {
                "pulse_cfg": {
                    "gain": 0.01,
                }
            },
        ),
    },
    "sweep": make_sweep(md.r_f - 2.25 * md.rf_w, md.r_f + 2.0 * md.rf_w, step=0.1),
    "relax_delay": 30.5,  # us
    # "relax_delay": 2 * t1, # us
}
cfg = make_cfg(exp_cfg, ze.twotone.dispersive.core.DispersiveCfg, env, overrides={'reps': 1000, 'rounds': 1000})

dispersive_shift_exp = nb_adapter(ze.twotone.dispersive.core.DispersiveExp())
_ = dispersive_shift_exp.run(cfg)
```

```python .noeval
%matplotlib inline

dispersive_shift_analysis = dispersive_shift_exp.analyze(ze.twotone.dispersive.core.DispersiveExp.Options())
md.chi = dispersive_shift_analysis.result.chi
rf_w = dispersive_shift_analysis.result.avg_fwhm
fig = dispersive_shift_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_dispersive_gain{cfg.modules.readout.pulse_cfg.gain:.3f}_{time.strftime('%m%d')}"
savefig(dispersive_shift_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
dispersive_shift_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"chi = {md.chi:.3g} MHz, kappa = {rf_w:.3g} MHz",
    unique=True,
)
```

## AC Stark Shift

```python .noeval
%matplotlib widget
ac_qub_len = 5.0  # us
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "stark_pulse1": {
            "type": "pulse",
            "waveform": {
                "style": "const",
                "length": 5.1 / (2 * np.pi * md.rf_w) + ac_qub_len,
            },
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.r_f,
            "gain": 0.0,  # not used
        },
        "stark_pulse2": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", {"length": ac_qub_len}),
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            "gain": 0.01,
            # "mixer_freq": md.q_f,
            # "mixer_freq": 0.5 * (reset_f + q_f),
            "pre_delay": 5.0 / (2 * np.pi * md.rf_w),
            "post_delay": 3.1 / (2 * np.pi * md.rf_w),
            "freq": 0.0,  # not used
        },
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(0.0, 0.01, 101),
        "freq": make_sweep(md.q_f - 5.0, md.q_f + 1.0, step=0.05),
    },
    "relax_delay": 0.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.ac_stark.core.AcStarkCfg, env, overrides={'reps': 1000, 'rounds': 10, 'earlystop_snr': 50})

ac_stark_exp = nb_adapter(ze.twotone.ac_stark.core.AcStarkExp())
_ = ac_stark_exp.run(cfg)
```

```python .noeval
%matplotlib inline

ac_stark_analysis = ac_stark_exp.analyze(ze.twotone.ac_stark.core.AcStarkExp.Options(chi=md.chi, kappa=md.rf_w, deg=1, cutoff=0.01))
md.ac_stark_coeff = ac_stark_analysis.result.ac_coeff
fig = ac_stark_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_ac_stark_freq{cfg.modules.stark_pulse1.freq:.3f}MHz_{time.strftime('%m%d')}"
savefig(ac_stark_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
ac_stark_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    # comment=f"ac_stark_coeff = {md.ac_stark_coeff:.3g} MHz",
    unique=True,
)
```

## All XY

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "X180_pulse": "pi_amp",
        "X90_pulse": "pi2_amp",
        "Y180_pulse": ml.get_module("pi_amp", {"phase": 90}),
        "Y90_pulse": ml.get_module("pi2_amp", {"phase": 90}),
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 10.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.allxy.core.AllXYCfg, env, overrides={'reps': 1000, 'rounds': 1000})

allxy_exp = nb_adapter(ze.twotone.allxy.core.AllXY_Exp())
_ = allxy_exp.run(cfg)
```

```python .noeval
%matplotlib inline

allxy_analysis = allxy_exp.analyze(ze.twotone.allxy.core.AllXY_Exp.Options())
fig = allxy_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_allxy_{time.strftime('%m%d')}"
savefig(allxy_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
allxy_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## RB

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        "reset": "reset_bath",
        "X90_pulse": "pi2_amp",
        "X180_pulse": "pi_amp",
        "readout": "readout_dpm",
    },
    "sweep": make_sweep(0, 500, 50, force_int=True),
    "seed": 0,
    "n_seeds": 100,
    "relax_delay": 10.5,  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.rb.core.RBCfg, env, overrides={'reps': 100, 'rounds': 100})

rb_exp = nb_adapter(ze.twotone.rb.core.RB_Exp())
_ = rb_exp.run(cfg)
```

```python .noeval
%matplotlib inline
rb_analysis = rb_exp.analyze(None)
fig = rb_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_rb_{time.strftime('%m%d')}"
savefig(rb_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
rb_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## Zig-Zag

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "X90_pulse": "pi2_amp",
        # "X180_pulse": "pi_amp",
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "n_times": 10,
    "relax_delay": 30.5,  # us
}
repeat_on = "X90_pulse"
cfg = make_cfg(exp_cfg, ze.twotone.zigzag.core.ZigZagCfg, env, overrides={'reps': 1000, 'rounds': 100, 'repeat_on': repeat_on})

zigzag_exp = nb_adapter(ze.twotone.zigzag.core.ZigZagExp())
_ = zigzag_exp.run(cfg)
```

```python .noeval
filename = f"{qub_name}_zigzag_{repeat_on}_{time.strftime('%m%d')}"
zigzag_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Sweep parameters

```python .noeval
%matplotlib widget
repeat_on = "X180_pulse"

exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "X90_pulse": ml.get_module(
            "pi2_amp",
            {
                "freq": md.q_f,
                # "mixer_freq": md.q_f,
            },
        ),
        "X180_pulse": ml.get_module(
            "pi_amp",
            {
                "freq": md.q_f,
                # "mixer_freq": md.q_f,
            },
        ),
        "readout": "readout_rf",
        # "readout": "readout_dpm",
    },
    "sweep": {},
    "n_times": 6,
    "relax_delay": 100.5,  # us
}
if repeat_on == "X90_pulse":
    exp_cfg["sweep"].update(
        gain=make_sweep(md.pi2_gain * 0.8, md.pi2_gain * 1.2, 101)
        # gain=make_sweep(0.2, 0.7, 101)
    )
elif repeat_on == "X180_pulse":
    exp_cfg["sweep"].update(gain=make_sweep(md.pi_gain * 0.8, md.pi_gain * 1.2, 101))
else:
    raise ValueError(f"Invalid repeat_on: {repeat_on}")
cfg = make_cfg(exp_cfg, ze.twotone.zigzag_sweep.core.ZigZagScanCfg, env, overrides={'reps': 100, 'rounds': 100, 'repeat_on': repeat_on})


zigzag_scan_exp = nb_adapter(ze.twotone.zigzag_sweep.core.ZigZagScanExp())
_ = zigzag_scan_exp.run(cfg)
```

```python .noeval
%matplotlib inline

zigzag_scan_analysis = zigzag_scan_exp.analyze(ze.twotone.zigzag_sweep.core.ZigZagScanExp.Options(find_range=(None, None)))
best_x = zigzag_scan_analysis.result.min_value
fig = zigzag_scan_analysis.figures["fit"]
```

```python .noeval
gc_collect()
```

```python .noeval
filename = f"{qub_name}_zigzag_sweep_{repeat_on}_{time.strftime('%m%d')}"
savefig(zigzag_scan_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
zigzag_scan_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

```python .noeval
if repeat_on == "X90_pulse":
    md.pi2_gain = best_x
    ml.update_module(
        "pi2_amp",
        override_cfg={
            "gain": md.pi2_gain,
            "freq": md.q_f,
            # "mixer_freq": md.q_f,
        },
    )
elif repeat_on == "X180_pulse":
    md.pi_gain = best_x
    ml.update_module(
        "pi_amp",
        override_cfg={
            "gain": md.pi_gain,
            "freq": md.q_f,
            # "mixer_freq": md.q_f
        },
    )
else:
    raise ValueError("Invalid repeat_on value")
```

# Optimize Readout

```python .noeval
jpa_sgs.output_off()
# jpa_sgs.output_on()
jpa_sgs.get_info()
```

## Frequency tuning

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "qub_pulse": "pi_amp",
        "readout": ml.get_module(
            "readout_rf",
            {
                "pulse_cfg": {
                    "waveform": {"length": 1.1},
                    "gain": 0.02,
                },
                "ro_cfg": {
                    "ro_length": 1.0,
                },
            },
        ),
    },
    # "relax_delay": 10.5,  # us
    "relax_delay": 5 * md.t1,  # us
    "sweep": make_sweep(md.r_f - 1.5 * md.rf_w, md.r_f + 1.5 * md.rf_w, step=0.1),
    # "sweep": make_sweep(5450, 5460, step=0.1),
}
cfg = make_cfg(exp_cfg, ze.twotone.ro_optimize.freq.core.FreqCfg, env, overrides={'reps': 1000, 'rounds': 100})

opt_ro_freq_exp = nb_adapter(ze.twotone.ro_optimize.freq.core.FreqExp())
_ = opt_ro_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline

opt_ro_freq_analysis = opt_ro_freq_exp.analyze(ze.twotone.ro_optimize.freq.core.FreqExp.Options(smooth=2))
best_freq = opt_ro_freq_analysis.result.best_freq
fig = opt_ro_freq_analysis.figures["fit"]
best_freq
```

```python .noeval
md.best_ro_freq = best_freq
```

```python .noeval
filename = f"{qub_name}_ro_opt_freq_{time.strftime('%m%d')}"
savefig(opt_ro_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
opt_ro_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"optimal frequency = {best_freq:.1f}MHz",
    unique=True,
)
```

```python .noeval
# md.best_ro_freq = md.r_f
```

## Power tuning

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "qub_pulse": "pi_amp",
        "readout": ml.get_module(
            "readout_rf",
            {
                "pulse_cfg": {
                    "waveform": {"length": 1.1},
                    "freq": md.best_ro_freq,
                },
                "ro_cfg": {
                    "ro_length": 1.0,
                    "ro_freq": md.best_ro_freq,
                },
            },
        ),
    },
    # "relax_delay": 10.5,  # us
    "relax_delay": 5 * md.t1,  # us
    "sweep": make_sweep(0.001, 0.2, 101),
}
cfg = make_cfg(exp_cfg, ze.twotone.ro_optimize.power.core.PowerCfg, env, overrides={'reps': 1000, 'rounds': 100})

opt_ro_pdr_exp = nb_adapter(ze.twotone.ro_optimize.power.core.PowerExp())
_ = opt_ro_pdr_exp.run(cfg)
```

```python .noeval
%matplotlib inline

opt_ro_pdr_analysis = opt_ro_pdr_exp.analyze(ze.twotone.ro_optimize.power.core.PowerExp.Options(penalty_ratio=0.5))
best_gain = opt_ro_pdr_analysis.result.best_gain
fig = opt_ro_pdr_analysis.figures["fit"]
best_gain
```

```python .noeval
md.best_ro_gain = best_gain
```

```python .noeval
filename = f"{qub_name}_ro_opt_gain_{time.strftime('%m%d')}"
savefig(opt_ro_pdr_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
opt_ro_pdr_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"optimal power = {best_gain:.2f}",
    unique=True,
)
```

```python .noeval
# md.best_ro_gain = 0.2
```

## Freq-Power tuning

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "qub_pulse": "pi_amp",
        "readout": ml.get_module(
            "readout_rf",
            {
                "pulse_cfg": {
                    "waveform": {"length": 1.1},
                },
                "ro_cfg": {
                    "ro_length": 1.0,
                },
            },
        ),
    },
    # "relax_delay": 10.5,  # us
    "relax_delay": 5 * md.t1,  # us
    "sweep": {
        "freq": make_sweep(
            md.best_ro_freq - 0.5 * md.rf_w, md.best_ro_freq + 0.5 * md.rf_w, 31
        ),
        "gain": make_sweep(0.0, 0.2, 31),
    },
}
cfg = make_cfg(exp_cfg, ze.twotone.ro_optimize.freq_gain.core.FreqGainCfg, env, overrides={'reps': 100, 'rounds': 1000})

opt_ro_freq_pdr_exp = nb_adapter(ze.twotone.ro_optimize.freq_gain.core.FreqGainExp())
_ = opt_ro_freq_pdr_exp.run(cfg)
```

```python .noeval
%matplotlib inline

opt_ro_freq_pdr_analysis = opt_ro_freq_pdr_exp.analyze(ze.twotone.ro_optimize.freq_gain.core.FreqGainExp.Options())
best_freq = opt_ro_freq_pdr_analysis.result.best_freq
best_gain = opt_ro_freq_pdr_analysis.result.best_gain
fig = opt_ro_freq_pdr_analysis.figures["fit"]
best_freq, best_gain
```

```python .noeval
md.best_ro_freq = best_freq
md.best_ro_gain = best_gain
```

```python .noeval
filename = f"{qub_name}_ro_opt_gain_{time.strftime('%m%d')}"
savefig(opt_ro_freq_pdr_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
opt_ro_freq_pdr_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"optimal freq = {best_freq:.2f}, power = {best_gain:.2f}",
    unique=True,
)
```

## Readout Length tuning

```python .noeval
%matplotlib widget
# pdr_max = 0.6
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "qub_pulse": "pi_amp",
        "readout": ml.get_module(
            "readout_rf",
            {
                "pulse_cfg": {
                    "freq": md.best_ro_freq,
                    "gain": md.best_ro_gain,
                },
                "ro_cfg": {
                    "ro_freq": md.best_ro_freq,
                },
            },
        ),
    },
    # "relax_delay": 10.5,  # us
    "relax_delay": 5 * md.t1,  # us
    "sweep": make_sweep(0.01, 3.5, 51),
}
cfg = make_cfg(exp_cfg, ze.twotone.ro_optimize.length.core.LengthCfg, env, overrides={'reps': 10000, 'rounds': 1})

opt_ro_len_exp = nb_adapter(ze.twotone.ro_optimize.length.core.LengthExp())
_ = opt_ro_len_exp.run(cfg)
```

```python .noeval
%matplotlib inline

opt_ro_len_analysis = opt_ro_len_exp.analyze(ze.twotone.ro_optimize.length.core.LengthExp.Options(t0=5.0))
best_length = opt_ro_len_analysis.result.best_length
fig = opt_ro_len_analysis.figures["fit"]
best_length
```

```python .noeval
md.best_ro_length = best_length
```

```python .noeval
filename = f"{qub_name}_ro_opt_length_{time.strftime('%m%d')}"
savefig(opt_ro_len_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
opt_ro_len_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"optimal readout length = {best_length:.2f}us",
    unique=True,
)
```

```python .noeval
# ro_max = 1.5
ml.register_module(
    readout_dpm=ml.get_module(
        "readout_rf",
        {
            "pulse_cfg": {
                "freq": md.best_ro_freq,
                "gain": md.best_ro_gain,
                "waveform": {
                    "length": md.best_ro_length + 0.1,
                },
            },
            "ro_cfg": {
                "ro_length": md.best_ro_length,
                "ro_freq": md.best_ro_freq,
            },
            "desc": "Readout with largest dispersive shift",
        },
        type=zp.PulseReadoutCfg,
    )
)
```

## Auto Optimize

Set safe bounds for the carrier, signed gain, and ADC window. Fill all three initial settings, or omit all three to let the coarse look pick the start. The final confirmation is separate from the search points.

```python
from zcu_lab.v2.twotone.ro_optimize.auto.core import AutoOptExp
from zcu_lab.v2.twotone.ro_optimize.auto.data import AutoOptCfg
from zcu_tools.program.v2 import RangeCfg

readout = calibrated_readout()
if resonator.kappa is None or qubit.t1 is None:
    raise ValueError("Supply resonator kappa and qubit T1 before running")

# Example bounds for positive gain. Adjust the bounds and the start together.
auto_opt_ro_cfg = AutoOptCfg(
    qub_pulse=calibrated_pulse(pi_key),
    readout=readout,
    freq=RangeCfg(start=readout.freq - resonator.kappa, stop=readout.freq + resonator.kappa),
    gain=RangeCfg(start=0.1, stop=0.25),
    length=RangeCfg(start=0.5, stop=5.0),
    init_freq=float(readout.freq),
    init_gain=0.15,
    init_length=1.0,
    kappa=resonator.kappa,
    reps=500,
    max_iterations=8,
    confirm_reps=4500,
    relax_delay=5 * qubit.t1,
)
auto_opt_ro_exp = nb_adapter(AutoOptExp())
auto_opt_ro_run = auto_opt_ro_exp.run(auto_opt_ro_cfg)
```

```python
auto_opt_ro_fit = auto_opt_ro_exp.analyze(None, source=auto_opt_ro_run)
auto_opt_ro = auto_opt_ro_fit.result
fig = auto_opt_ro_fit.figures["fit"]
auto_opt_ro.endpoint, auto_opt_ro.confirmed_score, auto_opt_ro.confirmed_se, auto_opt_ro.notes
```

```python
auto_opt_ro_saved = auto_opt_ro_exp.save_run(
    save_point, source=auto_opt_ro_run, figures=auto_opt_ro_fit.figures,
)
auto_opt_ro_saved.paths
```

Use the Native run to recover the IQ sums and analyze again. Accept only after reviewing the confirmed setting.

```python
from zcu_lab.templates import READOUT_LENGTH_MARGIN_US

if auto_opt_ro.endpoint is None or auto_opt_ro.confirmed_score is None:
    raise ValueError("No confirmed readout setting to accept")

best_freq, best_gain, best_window = auto_opt_ro.endpoint
readout_dpm_key = f"{res_name}.readout_dpm"
readout_dpm = readout.with_updates(
    freq=best_freq,
    gain=best_gain,
    ro_length=best_window,
    waveform=readout.waveform.with_updates(length=best_window + READOUT_LENGTH_MARGIN_US),
)
auto_opt_ro_saved.accept(
    source=auto_opt_ro_run,
    parameter={
        f"{qub_name}.ext.best_ro_freq": best_freq,
        f"{qub_name}.ext.best_ro_gain": best_gain,
        f"{qub_name}.ext.best_ro_length": best_window,
        f"{res_name}.module.readout": readout_dpm_key,
    },
    module={readout_dpm_key: ModuleCfgFactory.to_spec(readout_dpm)},
)
```

# T1 & T2

```python .noeval
# t1 = 5.0
```

## T2Ramsey

Use the stored T1 for the relaxation wait. Check the signed detuning against the phase ramp that the run applied.

```python
from zcu_lab.v2.twotone.time_domain.t2ramsey.core import T2RamseyCfg, T2RamseyExp

ramsey_delay = make_sweep(0.0, 0.4, 101)
cfg = T2RamseyCfg(
    pi2_pulse=calibrated_pulse(pi2_key),
    readout=calibrated_readout(),
    delay=ramsey_delay,
    detune=0.05 / ramsey_delay.step,
    relax_delay=5 * qubit.t1,
    reps=1000,
    rounds=100,
)
ramsey_exp = nb_adapter(T2RamseyExp())
ramsey_run = ramsey_exp.run(cfg)
```

```python
ramsey_fit = ramsey_exp.analyze(
    T2RamseyExp.Options(fit_fringe=True), source=ramsey_run,
)
ramsey_saved = ramsey_exp.save_run(
    save_point, source=ramsey_run, figures=ramsey_fit.figures,
)
applied_detune = ramsey_run.result.true_activate_detune
if applied_detune is None:
    raise ValueError("The run did not return its applied detuning")
ramsey_frequency = ramsey_run.cfg.pi2_pulse.freq + applied_detune - ramsey_fit.result.detune
ramsey_fit.result.t2r, ramsey_frequency
```

```python
# Run after checking the fit. Use the corrected frequency to retune pulses separately.
ramsey_saved.accept(
    source=ramsey_fit.source,
    parameter={
        f"{qub_name}.t2r": (
            ramsey_fit.result.t2r,
            {"stderr": ramsey_fit.result.t2r_err},
        )
    },
)
```

**Original cells**

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi2_pulse": "pi2_amp",
        "readout": "readout_dpm",
    },
    # "relax_delay": 10.5,  # us
    "relax_delay": 5 * md.t1,  # us
    "sweep": make_sweep(0.0, 0.4, 101),  # us
    # "sweep": make_sweep(0.0, 1.5 * md.t2r, 101),  # us
}
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.t2ramsey.core.T2RamseyCfg, env, overrides={'reps': 1000, 'rounds': 100})

activate_detune = 0.05 / cfg.sweep.length.step

cfg = cfg.with_updates(detune=activate_detune)

t2ramsey_exp = nb_adapter(ze.twotone.time_domain.t2ramsey.core.T2RamseyExp())
t2ramsey_run = t2ramsey_exp.run(cfg)
true_detune = t2ramsey_run.result.true_activate_detune
if true_detune is None:
    raise ValueError("The run did not return its applied detuning")
```

```python .noeval
%matplotlib inline

t2ramsey_analysis = t2ramsey_exp.analyze(ze.twotone.time_domain.t2ramsey.core.T2RamseyExp.Options(fit_fringe=True))
md.t2r = t2ramsey_analysis.result.t2r
md.t2r_err = t2ramsey_analysis.result.t2r_err
detune = t2ramsey_analysis.result.detune
fig = t2ramsey_analysis.figures["fit"]
print(f"real detune: {(detune - true_detune) * 1e3:.1f}kHz")
```

```python .noeval
filename = f"{qub_name}_t2ramsey_{time.strftime('%m%d')}"
savefig(t2ramsey_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
t2ramsey_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"activate detune = {true_detune:.3f}MHz\nt2r = {md.t2r:.3f}us",
    unique=True,
)
```

```python .noeval
md.q_f = cfg.modules.pi2_pulse.freq + true_detune - detune
md.q_f
```

## T1

Use the nonuniform delay sampling from the original T1 cell and a 51-point window extending to five times the stored T1.

```python
from zcu_lab.v2.twotone.time_domain.t1.core import T1Cfg, T1Exp
from zcu_tools.resources.entry import snapshot

sample_qubit = snapshot(point.parameters).components[qub_name]
cfg = T1Cfg(
    pi_pulse=calibrated_pulse(pi_key),
    readout=calibrated_readout(),
    delay=make_sweep(0.01, 5 * qubit.t1, 51),
    sampling="decay",
    relax_delay=30.5,
    reps=1000,
    rounds=100,
)
t1_exp = nb_adapter(T1Exp())
t1_run = t1_exp.run(cfg)
```

```python
t1_fit = t1_exp.analyze(T1Exp.Options(dual_exp=False, skip=1), source=t1_run)
t1_saved = t1_exp.save_run(save_point, source=t1_run, figures=t1_fit.figures)
t1_fit.result.t1, t1_fit.result.t1_err, t1_saved.paths
```

```python
# Run after checking the relaxation fit.
t1_saved.accept(
    source=t1_fit.source,
    parameter={f"{qub_name}.t1": (t1_fit.result.t1, {"stderr": t1_fit.result.t1_err})},
)
```

```python
# To reopen a native T1 result, set the path to the run's data.h5 and run separately.
# offline_t1 = NotebookAdapter()(T1Exp())
# loaded_t1 = offline_t1.load(Path("/path/to/run/data.h5"))
# offline_t1.analyze(T1Exp.Options(dual_exp=False, skip=1), source=loaded_t1)
```

**Original cells**

調整等待時間的範圍與點數後執行量測，再選擇擬合要略過的資料點。以下分別示範一般 T1、With Tone 與 With Sweep Tone。

```python .noeval
from zcu_lab.v2.twotone.time_domain.t1.core import T1Exp
from zcu_tools.notebook import NotebookAdapter

exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        # "pi_pulse": {
        #     "waveform": ml.get_waveform("qub_flat", override_cfg={"length": 15.0}),
        #     "ch": qub_1_4_ch,
        #     "nqz": 1,
        #     "gain": 0.5,
        #     "freq": q_f,
        #     "mixer_freq": q_f,
        # },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 30.5,  # us
    # "relax_delay": 5 * md.t1,  # us
    # "sweep": make_sweep(0.01, 10.1, 101),
    "sweep": make_sweep(0.01, 5 * md.t1, 51),
    "uniform": False,
}
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.t1.core.T1Cfg, env, overrides={'reps': 1000, 'rounds': 100})

t1_exp = nb_adapter(T1Exp())
_ = t1_exp.run(cfg)
```

```python .noeval
t1_record = t1_exp.analyze(T1Exp.Options(dual_exp=False, skip=1))
analysis = t1_record.result
md.t1, md.t1err = analysis.t1, analysis.t1_err
fig = t1_record.figures["fit"]
md.t1
```

```python .noeval
filename = f"{qub_name}_t1_{time.strftime('%m%d')}"
savefig(fig, os.path.join(em.flux_dir, "image", f"{filename}.png"))
t1_filepath = t1_exp.save(
    Path(database_path) / f"{filename}@{em.label}",
    unique=True,
    comment=f"t1 = {md.t1:.3f}us",
)
```

### With Tone

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        "test_pulse": ml.get_module(
            "readout_dpm", type=zp.PulseReadoutCfg
        ).pulse_cfg.with_updates(post_delay=5.0 / (2 * np.pi * md.rf_w)),
        "readout": "readout_dpm",
    },
    "relax_delay": 50.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": make_sweep(1.0, 20, 101),
    # "sweep": make_sweep(0.01*t1, 5 * t1, 51),
}
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.T1WithToneCfg, env, overrides={'reps': 1000, 'rounds': 10})

t1_with_tone_exp = nb_adapter(ze.twotone.time_domain.T1WithToneExp())
_ = t1_with_tone_exp.run(cfg)
```

```python .noeval
%matplotlib inline

t1_with_tone_analysis = t1_with_tone_exp.analyze(ze.twotone.time_domain.T1WithToneExp.Options(dual_exp=False))
md.t1_with_tone = t1_with_tone_analysis.result.t1
fig = t1_with_tone_analysis.figures["fit"]
md.t1_with_tone
```

```python .noeval
filename = f"{qub_name}_t1_with_tone_gain{cfg.modules.test_pulse.gain:.2f}_{time.strftime('%m%d')}"
savefig(t1_with_tone_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
t1_with_tone_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"t1 = {md.t1_with_tone:.3f}us",
    unique=True,
)
```

### With Sweep Tone

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "pi_pulse": "pi_amp",
        "test_pulse": {
            "type": "pulse",
            "waveform": "mist_waveform",
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.r_f,
            "post_delay": 3.0 / (2 * np.pi * md.rf_w),
            "gain": 0.0,  # not used
        },
        "readout": "readout_dpm",
    },
    "relax_delay": 30.0,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": {
        "gain": make_sweep(0.0, 1.0, 301),
        "length": make_sweep(1.0, 30, 501),
    },
}
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.ScanT1WithToneCfg, env, overrides={'reps': 100, 'rounds': 100})

t1_with_tone_sweep_exp = nb_adapter(ze.twotone.time_domain.ScanT1WithToneExp())
_ = t1_with_tone_sweep_exp.run(cfg)
```

```python .noeval
%matplotlib inline
t1_with_tone_sweep_analysis = t1_with_tone_sweep_exp.analyze(None)
fig = t1_with_tone_sweep_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_t1_with_tone_sweep_{time.strftime('%m%d')}"
savefig(t1_with_tone_sweep_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
t1_with_tone_sweep_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## T2Echo

Use the stored echo time to set the delay window.

```python
from zcu_lab.v2.twotone.time_domain.t2echo.core import T2EchoCfg, T2EchoExp

echo_delay = make_sweep(0.0, 1.5 * qubit.t2e, 101)
cfg = T2EchoCfg(
    pi_pulse=calibrated_pulse(pi_key),
    pi2_pulse=calibrated_pulse(pi2_key),
    readout=calibrated_readout(),
    delay=echo_delay,
    detune=0.1 / echo_delay.step,
    relax_delay=5 * qubit.t1,
    reps=1000,
    rounds=100,
)
echo_exp = nb_adapter(T2EchoExp())
echo_run = echo_exp.run(cfg)
```

```python
echo_fit = echo_exp.analyze(T2EchoExp.Options(fit_method="fringe"), source=echo_run)
echo_saved = echo_exp.save_run(save_point, source=echo_run, figures=echo_fit.figures)
echo_fit.result.t2e, echo_fit.result.detune, echo_run.result.true_activate_detune
```

```python
# Run after checking the echo fit.
echo_saved.accept(
    source=echo_fit.source,
    parameter={
        f"{qub_name}.t2e": (echo_fit.result.t2e, {"stderr": echo_fit.result.t2e_err})
    },
)
```

**Original cells**

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "pi_pulse": "pi_amp",
        "pi2_pulse": "pi2_amp",
        "readout": "readout_dpm",
    },
    # "relax_delay": 40.0,  # us
    "relax_delay": 5 * md.t1,  # us
    # "sweep": make_sweep(0.0, 5 * md.t2r, 51),
    "sweep": make_sweep(0.0, 1.5 * md.t2e, 101),
    # "sweep": make_sweep(0.01, 5.0, 101),
}
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.t2echo.core.T2EchoCfg, env, overrides={'reps': 1000, 'rounds': 100})

activate_detune = 0.1 / cfg.sweep.length.step

cfg = cfg.with_updates(detune=activate_detune)

t2echo_exp = nb_adapter(ze.twotone.time_domain.t2echo.core.T2EchoExp())
t2echo_run = t2echo_exp.run(cfg)
true_detune = t2echo_run.result.true_activate_detune
if true_detune is None:
    raise ValueError("The run did not return its applied detuning")
```

```python .noeval
%matplotlib inline

t2echo_analysis = t2echo_exp.analyze(ze.twotone.time_domain.t2echo.core.T2EchoExp.Options(fit_method="fringe"))
md.t2e = t2echo_analysis.result.t2e
md.t2e_err = t2echo_analysis.result.t2e_err
detune = t2echo_analysis.result.detune
fig = t2echo_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_t2echo_{time.strftime('%m%d')}"
savefig(t2echo_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
t2echo_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"activate detune = {true_detune:.3f}MHz\nt2echo = {md.t2e:.3f}us",
    unique=True,
)
```

## CPMG

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
times = list(range(20, 0, -1))

exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "pi_pulse": "pi_len",
        "pi2_pulse": ml.get_module("pi2_len", {"phase": 90}),  # Y/2 gate
        "readout": "readout_dpm",
    },
    "sweep": {"times": times},
    "length_expts": 151,
    "length_range": [(0.1 * t, 5.0 * t) for t in times],
    # "relax_delay": 30.0,  # us
    "relax_delay": 5 * md.t1,  # us
}
detune_ratio = 0.1
cfg = make_cfg(exp_cfg, ze.twotone.time_domain.cpmg.core.CPMG_Cfg, env, overrides={'reps': 1000, 'rounds': 100, 'detune_ratio': detune_ratio})

cpmg_exp = nb_adapter(ze.twotone.time_domain.cpmg.core.CPMG_Exp())
_ = cpmg_exp.run(cfg)
```

```python .noeval

cpmg_analysis = cpmg_exp.analyze(ze.twotone.time_domain.cpmg.core.CPMG_Exp.Options(fit_fringe=True))
fig = cpmg_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_cpmg_{time.strftime('%m%d')}"
savefig(cpmg_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
cpmg_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

# Save Sample

Record the T1 fit against the original `t1_run`. Use the flux source registration cell under [Open the working point](#open-the-working-point) before acquiring T1 to capture its value and unit. This cell records T1 and the point's frequency captured before acquisition. Keep results from separate Ramsey and Echo runs on their own records.

```python
from copy import deepcopy

from zcu_lab.v2.support.flux import record_flux_frame

devices = deepcopy(dict(t1_exp.acquisition_for(t1_run).device_snapshot or {}))
if sample_qubit.flux_dev not in devices:
    raise ValueError("The T1 run needs a snapshot of the point's flux device")

t1_saved.accept(
    source=t1_fit.source,
    records={
        qub_name: {
            "experiment": T1Exp.RUN_SPEC.tag,
            "freq_mhz": sample_qubit.freq,
            "t1_us": t1_fit.result.t1,
            "t1_err_us": t1_fit.result.t1_err,
            "devices": devices,
            "flux_frame": record_flux_frame(sample_qubit.flux, devices),
        }
    },
)
```

**Original cells**

直接追加時，先把 `run_id` 設為這次 acquisition 的 ID。呼叫端明填量測時的儀器值與單位。這份 notebook 使用 current mode，單位為 A。`append` 自動記錄 UTC 時間與 manual source，不計算 flux。欄名見 [樣本欄名](../lib/zcu_tools/resources/record_table/README.md#樣本欄名)。分析時用 [`flux_from_frame`](../lib/zcu_tools/resources/record_table/README.md) 換算 flux，這一列沒有校準，要另給 `fallback_frame`。

```python .noeval
sample_table.append(
    run_id=run_id,
    devices={"flux_yoko": {"value": cur_value, "value_unit": "A"}},
    freq_mhz=md.q_f,
    t1_us=md.t1,
    t1_err_us=md.t1err,
    t2r_us=md.t2r,
    t2r_err_us=md.t2r_err,
    t2e_us=md.t2e,
    t2e_err_us=md.t2e_err,
    comment="Manual Added",
)
```

```python .noeval
device_cfg_path = os.path.join(em.flux_dir, "device_info.json")

dump_device_info(device_cfg_path, device_manager)
```

# Single shot

```python .noeval
jpa_sgs.get_info()
```

## Ground state & Excited state

Run the GE fit, then save the result. To include the confusion figure, run Post before Save. Check the IQ clouds and confusion matrix before accepting the circle calibration.

```python
from zcu_lab.v2.singleshot.ge.core import GE_Cfg, GE_Exp

cfg = GE_Cfg(
    probe_pulse=calibrated_pulse(pi_key),
    readout=calibrated_readout(),
    relax_delay=5 * qubit.t1,
    shots=100_000,
)
ge_exp = nb_adapter(GE_Exp())
ge_run = ge_exp.run(cfg)
```

```python
ge_fit = ge_exp.analyze(
    GE_Exp.Options(initial_state="ground", backend="center", logscale=True, align_t1=True),
    source=ge_run,
)
ge_fit.result.fidelity
```

```python
ge_post = ge_exp.post_analyze(
    ge_fit, GE_Exp.PostOptions(consider_other=False),
)
ge_post.result.classifier.confusion_matrix
```

```python
ge_figures = dict(ge_fit.figures)
ge_post = ge_exp.post_analysis
if ge_post is not None and ge_post.primary is ge_fit:
    ge_figures.update(ge_post.figures)
ge_saved = ge_exp.save_run(
    save_point, source=ge_fit.source, figures=ge_figures,
)
ge_saved.paths
```

```python
ge_post = ge_exp.post_analysis
if ge_post is None:
    raise ValueError("Run GE Post before accepting the circle calibration")

readout_cfg = ge_post.source.cfg.readout.with_updates(
    classifier=ge_post.result.classifier,
)
ge_saved.accept(
    source=ge_post.source,
    module={readout_key: ModuleCfgFactory.to_spec(readout_cfg)},
)
```

**Original cells**

先執行 GE 量測與 FIT，再執行 post analysis。Post analysis 使用前一格得到的校準結果，不需要重跑量測。

```python .noeval
from zcu_lab.v2.singleshot.ge.core import GE_Exp
from zcu_tools.notebook import NotebookAdapter
from zcu_lab.v2.singleshot.ge.notebook import GEPostAnalyzer

exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "probe_pulse": "pi_amp",
        # "probe_pulse": ml.get_module("readout_dpm")["pulse_cfg"],
        "readout": ml.get_module(
            # "readout_rf",
            "readout_dpm",
            {
                "pulse_cfg": {
                    "waveform": {
                        # "length": 0.1*md.t1_with_tone + 0.1,
                        # "length": 1.0 + 0.1,
                    },
                    # "gain": 0.05,
                    # "freq": 5350.64,
                },
                "ro_cfg": {
                    # "ro_length": 0.1*md.t1_with_tone,
                    # "ro_length": 1.0,
                },
            },
        ),
    },
    # "relax_delay": 70.5,  # us
    "relax_delay": 5 * md.t1,  # us
}
cfg = make_cfg(exp_cfg, ze.singleshot.ge.core.GE_Cfg, env, overrides={'shots': 100000})
print("readout length: ", cfg.modules.readout.ro_cfg.ro_length)

ge_core = GE_Exp()
sh_ge_exp = nb_adapter(ge_core)
_ = sh_ge_exp.run(cfg)
ge_post_analyzer = GEPostAnalyzer(ge_core)
```

```python .noeval
ge_primary = sh_ge_exp.analyze(
    GE_Exp.Options(
        initial_state="ground",
        backend="center",
        # length_ratio=cfg.modules.readout.ro_cfg.ro_length / md.t1_with_tone,
        logscale=True,
        align_t1=True,
    ),
)
ge_analysis = ge_primary.result
md.fid = ge_analysis.fidelity
fig = ge_primary.figures["fit"]
print(f"Optimal fidelity after rotation = {md.fid:.1%}")
```

```python .noeval
filename = f"{qub_name}_sh_ge_{time.strftime('%H%M')}"
savefig(fig, os.path.join(em.flux_dir, "image", f"{filename}.png"))
ge_filepath = sh_ge_exp.save(
    Path(database_path) / f"{filename}@{em.label}",
    unique=True,
    comment=str(ge_analysis),
)
```

```python .noeval
from zcu_tools.simulate.temp import effective_temperature

n_g = ge_analysis.init_pops[0][0]  # n_gg
n_e = ge_analysis.init_pops[0][1]  # n_ge

n_g, n_e = (n_g, n_e) if n_g > n_e else (n_e, n_g)  # ensure n_g >= n_e
n_g, n_e = n_g / (n_g + n_e), n_e / (n_g + n_e)  # normalize

eff_T, err_T = effective_temperature(population=[(n_g, 0.0), (n_e, md.q_f)])
eff_T, err_T
```

```python .noeval
md.g_center = ge_analysis.g_center
md.e_center = ge_analysis.e_center
md.ge_s = ge_analysis.ge_s
md.g_center, md.e_center, md.ge_s
```

```python .noeval
ge_post_record = ge_post_analyzer.analyze(
    ge_primary,
    GE_Exp.PostOptions(consider_other=False),
)
ge_post = ge_post_record.result
md.confusion_matrix = ge_post.confusion.matrix
md.ge_radius = ge_post.confusion.radius
post_fig = ge_post_record.figures["post"]
md.ge_radius / md.ge_s
```

## Confusion matrix

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        # "probe_pulse": "pi_amp",
        # "probe_pulse": {
        #     "waveform": ml.get_waveform(
        #         "mist_waveform",
        #         {
        #             # "length": 5.0 / (2 * np.pi * md.rf_w) + 50.0,
        #             "length": 5.0 / (2 * np.pi * md.rf_w) + 0.0,
        #         },
        #     ),
        #     "ch": res_ch,
        #     "nqz": 2,
        #     "freq": md.r_f,
        #     "post_delay": 10 / (2 * np.pi * md.rf_w),
        # },
        "readout": "readout_dpm",
    },
    "relax_delay": 70.5,  # us
}
cfg = make_cfg(exp_cfg, ze.singleshot.check.core.CheckCfg, env, overrides={'shots': 10000})

sh_exp = nb_adapter(ze.singleshot.check.core.CheckExp())
_ = sh_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_analysis = sh_exp.analyze(ze.singleshot.check.core.CheckExp.Options(md.g_center, md.e_center, md.ge_radius, max_point=10000))
fig = sh_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_g_{time.strftime('%H%M')}"
savefig(sh_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"g: {md.g_center:.3}, e: {md.e_center:.3}, radius: {md.ge_radius:.3}, ",
    unique=True,
)
```

## Length Rabi

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_120",
        "qub_pulse": {
            "type": "pulse",
            "waveform": "qub_flat",
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            "freq": md.q_f,
            "gain": 1.0,
            # "gain": md.pi_gain,
            # "mixer_freq": md.q_f,
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 50.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": make_sweep(0.03, 0.2, 51),
}
# Retain 1000 * 100 acquisitions as raw IQ shots for the joint fit.
cfg = make_cfg(exp_cfg, ze.singleshot.len_rabi.core.LenRabiCfg, env, overrides={'shots': 100000, 'reps': 100000, 'rounds': 1, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius})

sh_lenrabi_exp = nb_adapter(ze.singleshot.len_rabi.core.LenRabiExp())
_ = sh_lenrabi_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_lenrabi_analysis = sh_lenrabi_exp.analyze(ze.singleshot.len_rabi.core.LenRabiExp.Options())
fig = sh_lenrabi_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_rabi_length_{time.strftime('%H%M')}"
savefig(sh_lenrabi_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_lenrabi_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

## T1

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "pi_pulse": "pi_amp",
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "relax_delay": 50.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": make_sweep(0.01, 50.1, 101),
    # "sweep": make_sweep(0.01*t1, 5 * t1, 51),
}
cfg = make_cfg(exp_cfg, ze.singleshot.t1.t1.core.T1Cfg, env, overrides={'reps': 1000, 'rounds': 10, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius, 'uniform': True})

sh_t1_exp = nb_adapter(ze.singleshot.t1.t1.core.T1Exp())
_ = sh_t1_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_t1_analysis = sh_t1_exp.analyze(ze.singleshot.t1.t1.core.T1Exp.Options(confusion_matrix=md.confusion_matrix, skip=1))
fig = sh_t1_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_t1_{time.strftime('%H%M')}"
savefig(sh_t1_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_t1_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

### T1 with Tone

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "pi_pulse": "pi_amp",
        "probe_pulse": ml.get_module(
            "readout_dpm", type=zp.PulseReadoutCfg
        ).pulse_cfg.with_updates(post_delay=5.0 / (2 * np.pi * md.rf_w)),
        "readout": "readout_dpm",
    },
    "relax_delay": 50.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": make_sweep(0.03, 20, 101),
    # "sweep": make_sweep(0.01*t1, 5 * t1, 51),
}
cfg = make_cfg(exp_cfg, ze.singleshot.t1.t1_with_tone.core.T1WithToneCfg, env, overrides={'reps': 1000, 'rounds': 10, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius, 'uniform': True})

sh_t1_with_tone_exp = nb_adapter(ze.singleshot.t1.t1_with_tone.core.T1WithToneExp())
_ = sh_t1_with_tone_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_t1_with_tone_analysis = sh_t1_with_tone_exp.analyze(ze.singleshot.t1.t1_with_tone.core.T1WithToneExp.Options(confusion_matrix=md.confusion_matrix, skip=2))
t1 = sh_t1_with_tone_analysis.result.t1
t1_b = sh_t1_with_tone_analysis.result.t1_b
fig = sh_t1_with_tone_analysis.figures["fit"]
```

```python .noeval
md.t1_with_tone = t1
```

```python .noeval
filename = f"{qub_name}_sh_t1_with_tone_gain{cfg.modules.probe_pulse.gain:.3f}_{time.strftime('%H%M')}"
savefig(sh_t1_with_tone_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_t1_with_tone_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

### T1 with sweep tone

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "pi_pulse": "pi_amp",
        "probe_pulse": {
            "type": "pulse",
            "waveform": "mist_waveform",
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.readout_f,
            "post_delay": 10 / (2 * np.pi * md.rf_w),
            "gain": 0.0,  # not used
        },
        "readout": "readout_dpm",
    },
    "relax_delay": 40.5,  # us
    # "relax_delay": 5 * t1,  # us
    "sweep": {
        "gain": np.sqrt(np.linspace(0.0**2, 0.22**2, 201)),
        "length": make_sweep(0.01, 15, 501),
    },
}
cfg = make_cfg(exp_cfg, ze.singleshot.t1.t1_with_tone_sweep.core.T1WithToneSweepCfg, env, overrides={'reps': 1000, 'rounds': 1, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius})

sh_t1_with_tone_sweep_exp = nb_adapter(ze.singleshot.t1.t1_with_tone_sweep.core.T1WithToneSweepExp())
_ = sh_t1_with_tone_sweep_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_t1_with_tone_sweep_analysis = sh_t1_with_tone_sweep_exp.analyze(ze.singleshot.t1.t1_with_tone_sweep.core.T1WithToneSweepExp.Options(ac_coeff=md.ac_stark_coeff, confusion_matrix=md.confusion_matrix))
fig = sh_t1_with_tone_sweep_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_t1_with_tone_sweep_{time.strftime('%H%M')}"
savefig(sh_t1_with_tone_sweep_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_t1_with_tone_sweep_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"ac_stark_coeff: {md.ac_stark_coeff:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

## MIST

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        # "init_pulse": "pi_amp",
        "probe_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform(
                "mist_waveform",
                {
                    # "length": 5.0 / (2 * np.pi * md.rf_w) + 50.0,
                    "length": 5.0 / (2 * np.pi * md.rf_w) + 0.3,
                },
            ),
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.readout_f,
            "post_delay": 10 / (2 * np.pi * md.rf_w),
            "gain": 0.0,  # not used
        },
        "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(0.0, 0.2, 301),
    },
    "relax_delay": 20.5,  # us
}
cfg = make_cfg(exp_cfg, ze.singleshot.mist.power.core.PowerCfg, env, overrides={'reps': 1000, 'rounds': 100, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius})

sh_mist_exp = nb_adapter(ze.singleshot.mist.power.core.PowerExp())
_ = sh_mist_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_mist_analysis = sh_mist_exp.analyze(
    ze.singleshot.mist.power.core.PowerExp.Options(ac_coeff=md.ac_stark_coeff, confusion_matrix=md.confusion_matrix),
)
fig = sh_mist_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_mist_g_short_{time.strftime('%H%M')}"
# filename = f"{qub_name}_sh_mist_steady_{time.strftime('%H%M')}"
savefig(sh_mist_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_mist_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"ac_stark_coeff: {md.ac_stark_coeff:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

## MIST Shots

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_10",
        "init_pulse": "pi_amp",
        "probe_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform(
                "mist_waveform",
                {
                    # "length": 5.0 / (2 * np.pi * md.rf_w) + 50.0,
                    "length": 5.0 / (2 * np.pi * md.rf_w) + 0.3,
                },
            ),
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.readout_f,
            "gain": 0.132,
            "post_delay": 10 / (2 * np.pi * md.rf_w),
        },
        "readout": "readout_dpm",
    },
    "relax_delay": 50.5,  # us
}
cfg = make_cfg(exp_cfg, ze.singleshot.check.core.CheckCfg, env, overrides={'shots': 1000000})

sh_mist_check_exp = nb_adapter(ze.singleshot.check.core.CheckExp())
_ = sh_mist_check_exp.run(cfg)
```

```python .noeval
%matplotlib inline
sh_mist_check_analysis = sh_mist_check_exp.analyze(
    ze.singleshot.check.core.CheckExp.Options(md.g_center, md.e_center, md.ge_radius),
)
fig = sh_mist_check_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_mist_steady_gain{cfg.modules.probe_pulse.gain:.4f}_{time.strftime('%H%M')}"
# filename = f"{qub_name}_sh_e_mist_short_gain{cfg.modules.probe_pulse.gain:.4f}_{time.strftime('%H%M')}"
savefig(sh_mist_check_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_mist_check_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"g: {md.g_center:.3}, e: {md.e_center:.3}, radius: {md.ge_radius:.3}, ",
    unique=True,
)
```

## AC Stark shift

```python .noeval
%matplotlib widget
probe_len = 1 * ml.get_module("pi_amp", type=zp.PulseCfg).waveform.length
exp_cfg = {
    "modules": {
        # "reset": "reset_bath_e",
        # "init_pulse": "pi_amp",
        "stark_pulse1": {
            "type": "pulse",
            "waveform": ml.get_waveform(
                "mist_waveform", {"length": 5.1 / (2 * np.pi * md.rf_w) + probe_len}
            ),
            "ch": md.res_ch,
            "nqz": 2,
            "freq": md.readout_f,
            # "freq": md.r_f,
            "gain": 0.0,  # not used
        },
        "stark_pulse2": ml.get_module(
            "pi_amp",
            {
                "waveform": {"length": probe_len},
                # "gain": 0.1,
                "pre_delay": 5.0 / (2 * np.pi * md.rf_w),
                "post_delay": 3.1 / (2 * np.pi * md.rf_w),
            },
        ),
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(0.0, 0.22, 301),
        # "gain": make_sweep(0.0, 0.05, 51),
        "freq": make_sweep(md.q_f - 700.0, md.q_f + 100.0, step=0.1),
    },
    "relax_delay": 5.5,  # us
}
cfg = make_cfg(exp_cfg, ze.singleshot.ac_stark.core.AcStarkCfg, env, overrides={'reps': 1000, 'rounds': 2, 'g_center': md.g_center, 'e_center': md.e_center, 'radius': md.ge_radius})

sh_ac_stark_exp = nb_adapter(ze.singleshot.ac_stark.core.AcStarkExp())
_ = sh_ac_stark_exp.run(cfg)
```

```python .noeval
%matplotlib inline

sh_ac_stark_analysis = sh_ac_stark_exp.analyze(ze.singleshot.ac_stark.core.AcStarkExp.Options(chi=md.chi, kappa=md.rf_w, cutoff=0.05))
ac_stark_coeff = sh_ac_stark_analysis.result.ac_stark_coeff
fig = sh_ac_stark_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_sh_ac_stark_rf{cfg.modules.stark_pulse1.freq:.1f}MHz_{time.strftime('%H%M')}"
savefig(sh_ac_stark_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
sh_ac_stark_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=(
        f"g: {md.g_center:.3}, "
        f"e: {md.e_center:.3}, "
        f"radius: {md.ge_radius:.3}, "
        f"confusion:{md.confusion_matrix}"
    ),
    unique=True,
)
```

```python .noeval
md.ac_stark_coeff = ac_stark_coeff
```

# MIST

```python .noeval
mist_pulse_len = 1.0  # us
ml.register_waveform(
    mist_waveform={
        "style": "const",
        "length": mist_pulse_len,  # us
    },
)
```

## Single Trace

```python .noeval
cur_value = flux_yoko.set_current(-7e-3)
cur_value * 1e3
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "init_pulse": "pi_amp",
        "probe_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform(
                "mist_waveform",
                {
                    # "length": 5.0 / (2 * np.pi * md.rf_w) + 30.0,
                    "length": 5.0 / (2 * np.pi * md.rf_w) + 0.3,
                },
            ),
            "ch": md.res_ch,
            "nqz": 2,
            # "freq": r_f,
            # "post_delay": 10 / (2 * np.pi * rf_w),
            # "gain": 0.3,
            "freq": md.r_f,
            "post_delay": 3 / (2 * np.pi * md.rf_w),
            "gain": 0.0,  # not used
        },
        "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(0.0, 0.5, 301),
    },
    "relax_delay": 50.0,  # us
}
cfg = make_cfg(exp_cfg, ze.mist.power_dep.single_trace.core.PowerDepCfg, env, overrides={'reps': 100, 'rounds': 100})

mist_exp = nb_adapter(ze.mist.power_dep.single_trace.core.PowerDepExp())
_ = mist_exp.run(cfg)
```

```python .noeval
%matplotlib inline

mist_analysis = mist_exp.analyze(ze.mist.power_dep.single_trace.core.PowerDepExp.Options(ac_coeff=md.ac_stark_coeff))
fig = mist_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_mist_e_{time.strftime('%H%M')}"
savefig(mist_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
mist_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    comment=f"ac_stark_coeff: {md.ac_stark_coeff:.3}",
    unique=True,
)
```

# FastFlux

Notebook `save` exports the `data` channel to Labber. To reopen a Native `data.h5` in the notebook, call `load` on the matching FastFlux adapter. [Fastflux storage history](../docs/storage-format-history/2026-12-29-fastflux-native-arrays.md) lists the coordinate units and the Native versions each adapter accepts.

## Twotone

```python .noeval
%matplotlib widget
lf_qub_len = 0.2  # us
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "flux_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 0.01 + lf_qub_len},
            "ch": md.lo_flux_ch,
            "nqz": 1,
            "freq": 0.0,  # not used
            "mixer_freq": 0.0,  # not used
            "gain": 0.0,  # not used
        },
        "qub_pulse": {
            "type": "pulse",
            "waveform": ml.get_waveform("qub_flat", {"length": lf_qub_len}),
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            "gain": 0.3,
            "pre_delay": 0.005,
            "post_delay": 0.006,
            "freq": 0.0,  # not used
        },
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(-1.0, 1.0, 101),
        "freq": make_sweep(md.q_f - 70.0, md.q_f + 70.0, step=0.2),
        # "freq": make_sweep(5650, 5750, step=0.5),
    },
    "relax_delay": 0.1,  # us
}
cfg = make_cfg(exp_cfg, ze.fastflux.twotone.core.TwotoneCfg, env, overrides={'reps': 100, 'rounds': 1000})

lf_twotone_exp = nb_adapter(ze.fastflux.twotone.core.TwoToneExp())
_ = lf_twotone_exp.run(cfg)
```

```python .noeval
%matplotlib inline
lf_twotone_analysis = lf_twotone_exp.analyze(None)
fig = lf_twotone_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_fastflux_twotone_{time.strftime('%H%M')}"
savefig(lf_twotone_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lf_twotone_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## Distortion

```python .noeval

```

### Acc Phase

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "flux_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 0.3},
            "ch": md.lo_flux_ch,
            "nqz": 1,
            "gain": 0.3,
            "pre_delay": 0.4,
            "freq": 0.0,  # not used
            "mixer_freq": 0.0,  # not used
        },
        "pi2_pulse": "pi2_len",
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "sweep": {
        "length": make_sweep(0.05, 1.0, 351),
        "phase": make_sweep(-360, 360, 51),
    },
    "readout_t": 1.05,
    "relax_delay": 10.1,  # us
}
cfg = make_cfg(exp_cfg, ze.fastflux.distortion.acc_phase.core.AccPhaseCfg, env, overrides={'reps': 100, 'rounds': 500})

lf_dt_ap_exp = nb_adapter(ze.fastflux.distortion.acc_phase.core.AccPhaseExp())
_ = lf_dt_ap_exp.run(cfg)
```

```python .noeval
%matplotlib inline
lf_dt_ap_analysis = lf_dt_ap_exp.analyze(None)
fig = lf_dt_ap_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_flux_distortion_accphase_{time.strftime('%H%M')}"
savefig(lf_dt_ap_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lf_dt_ap_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Phase

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "flux_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 0.3},
            "ch": md.lo_flux_ch,
            "nqz": 1,
            "gain": 0.25,
            "pre_delay": 0.2,
            "freq": 0.0,  # not used
            "mixer_freq": 0.0,  # not used
        },
        "pi2_pulse": "pi2_len",
        "readout": "readout_dpm",
    },
    "sweep": {
        "length": make_sweep(0.0, 0.9, 151),
        "phase": make_sweep(-360, 360, 51),
    },
    "readout_t": 0.95,
    "relax_delay": 0.1,  # us
}
cfg = make_cfg(exp_cfg, ze.fastflux.distortion.phase.core.PhaseCfg, env, overrides={'reps': 1000, 'rounds': 1000})

lf_dt_p_exp = nb_adapter(ze.fastflux.distortion.phase.core.PhaseExp())
_ = lf_dt_p_exp.run(cfg)
```

```python .noeval
%matplotlib inline
lf_dt_p_analysis = lf_dt_p_exp.analyze(None)
fig = lf_dt_p_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_flux_distortion_phase_{time.strftime('%H%M')}"
savefig(lf_dt_p_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lf_dt_p_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

### Freq

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "flux_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 1.0},
            "ch": md.lo_flux_ch,
            "nqz": 1,
            "gain": 0.3,
            "pre_delay": 0.1,
            "freq": 0.0,  # not used
            "mixer_freq": 0.0,  # not used
        },
        "qub_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 0.05},
            "ch": md.qub_1_4_ch,
            "nqz": 2,
            "gain": 0.3,
            # "mixer_freq": md.q_f,
            "freq": 0.0,  # not used
        },
        "readout": "readout_dpm",
    },
    "sweep": {
        "length": make_sweep(0.05, 1.2, 41),
        "freq": make_sweep(md.q_f - 80, md.q_f + 20, step=1.0),
    },
    "readout_t": 1.25,
    "relax_delay": 0.1,  # us
}
cfg = make_cfg(exp_cfg, ze.fastflux.distortion.freq.core.FreqCfg, env, overrides={'reps': 100, 'rounds': 1000})

lf_dt_freq_exp = nb_adapter(ze.fastflux.distortion.freq.core.FreqExp())
_ = lf_dt_freq_exp.run(cfg)
```

```python .noeval
%matplotlib inline
lf_dt_freq_analysis = lf_dt_freq_exp.analyze(None)
fig = lf_dt_freq_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_flux_distortion_freq_{time.strftime('%H%M')}"
savefig(lf_dt_freq_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lf_dt_freq_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

## T1

```python .noeval
gc_collect()
```

```python .noeval
%matplotlib widget
exp_cfg = {
    "modules": {
        # "reset": "reset_bath",
        "flux_pulse": {
            "type": "pulse",
            "waveform": {"style": "const", "length": 0.0},  # not used
            "ch": md.lo_flux_ch,
            "nqz": 1,
            "pre_delay": 0.05,
            "post_delay": 0.05,
            "freq": 0.0,  # not used
            "mixer_freq": 0.0,  # not used
            "gain": 0.0,  # not used
        },
        "pi_pulse": ml.get_module("pi_amp"),
        # "readout": "readout_rf",
        "readout": "readout_dpm",
    },
    "sweep": {
        "gain": make_sweep(-1.0, 1.0, 101),
        "length": make_sweep(0.05, 5.0, 101),
    },
    "relax_delay": 10.1,  # us
}
cfg = make_cfg(exp_cfg, ze.fastflux.t1.core.T1Cfg, env, overrides={'reps': 100, 'rounds': 1000})

lf_t1_exp = nb_adapter(ze.fastflux.t1.core.T1Exp())
_ = lf_t1_exp.run(cfg)
```

```python .noeval
%matplotlib inline
lf_t1_analysis = lf_t1_exp.analyze(None)
fig = lf_t1_analysis.figures["fit"]
```

```python .noeval
filename = f"{qub_name}_fastflux_t1_{time.strftime('%H%M')}"
savefig(lf_t1_analysis.figures["fit"], os.path.join(em.flux_dir, "image", f"{filename}.png"))
lf_t1_exp.save(
    Path(
        os.path.join(database_path, f"{filename}@{em.label}")
    ),
    unique=True,
)
```

# Disconnect

Close the SoC proxy, any registered devices, and the optional VISA resource manager.

```python
try:
    device_manager.close_all_devices()
    if resource_manager is not None:
        resource_manager.close()
        resource_manager = None
finally:
    release_soc_proxy(soc)
```

**Original cells**

```python .noeval
if resource_manager is not None:
    device_manager.close_all_devices()
    resource_manager.close()
    resource_manager = None
```
