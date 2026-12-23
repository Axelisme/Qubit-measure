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
    display_name: .venv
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
    version: 3.9.23
---

**Readers:** operator, lab-author. Plot calibrated sample points alongside predicted fluxonium spectra, matrix elements and relaxation curves.

```python
%load_ext autoreload
import os
import numpy as np
import pandas as pd

%autoreload 2
import zcu_tools.notebook.analysis.plot as zp
from zcu_tools.notebook.analysis.fluxdep.utils import FreqFluxDependVisualizer
from zcu_tools.analysis.flux import DevicePeriod, FluxFrame, device_value_at_flux
from zcu_tools.resources.qubit_params import QubitParams
from zcu_tools.resources.record_table import (
    JsonlRecordTable,
    project_device_coordinates,
    resolve_record_flux,
    validate_record_table_v2,
)
from zcu_tools.simulate.fluxonium import calculate_energy_vs_flux
```

```python
qub_name = "Q12_2D[5]/Q1"

os.makedirs(f"../../result/{qub_name}/image/design", exist_ok=True)
os.makedirs(f"../../result/{qub_name}/web/design", exist_ok=True)
```

## Parameters

```python
loadpath = f"../../result/{qub_name}/params.json"
params_file = QubitParams(loadpath, readonly=True)
fit = params_file.require_fluxdep_fit()
dispersive = params_file.get_dispersive_fit()

params = fit.params
# v2 flux frame from the fit calibration: flux_int is the device value at
# flux=0 (flux_half was the device value at flux=0.5). The fit carries no unit
# metadata, so the calibration unit is declared explicitly here — this device
# is a current source, "A" — never inferred from column names or magnitudes.
# This same caller-declared frame also resolves sample rows that carry no
# explicit flux and no row frame (see the Load Sample Points cell).
frame = FluxFrame(
    offset=0.5 - fit.flux_half / fit.flux_period,
    devices={"bias_device": DevicePeriod(fit.flux_period, "A")},
)
allows = fit.plot_transitions
EJ, EC, EL = params

print(allows)

if dispersive is not None:
    g = dispersive.g
    r_f = dispersive.bare_rf
    print(f"g: {g}, r_f: {r_f}")
elif "r_f" in allows:
    r_f = allows["r_f"]
    g = 1e-3
    print(f"r_f: {r_f}")

if "sample_f" in allows:
    sample_f = allows["sample_f"]


flxs = np.linspace(0.5, 1.0, 100)
dev_values = np.array([
    device_value_at_flux(frame, {}, device_name="bias_device", flux=float(flux))
    for flux in flxs
])
```

```python
spectrum_data = None
```

## Load Sample Points

```python
# loading points
loadpath = f"../../result/{qub_name}/records/components/Q4.jsonl"
device_name = "bias_device"  # Select a captured Run device.
freqs_df = JsonlRecordTable(loadpath).read()
analysis_frame = project_device_coordinates(freqs_df, device_name=device_name)
# v2 contract: legacy coordinate tables (e.g. "calibrated mA") fail here
# before any plotting. The shared resolver returns per-row flux with
# explicit -> row-frame precedence; rows without either fall back to the
# fit-calibration frame declared above, and rows that still cannot be
# resolved fail with their indexes.
validate_record_table_v2(analysis_frame)
resolution = resolve_record_flux(analysis_frame, fallback_frame=frame)
s_flxs = resolution.values  # dimensionless flux
s_fpts = np.array(freqs_df["freq_mhz"].values) * 1e-3  # GHz
s_T1s = np.array(freqs_df["t1_us"].values)
s_T1errs = np.array(freqs_df["t1_err_us"].values)

# sort by flux
s_flxs, s_fpts, s_T1s, s_T1errs = tuple(
    np.array(a) for a in zip(*sorted(zip(s_flxs, s_fpts, s_T1s, s_T1errs)))
)

freqs_df.head(10)
```

# Matrix elements

```python
show_idxs = [(i, j) for i in range(2) for j in range(5) if j > i]

fig, _ = zp.plot_matrix_elements(
    params, flxs, show_idxs, dev_values=dev_values, spectrum_data=spectrum_data
)
fig.show()
```

```python
fig.write_html(f"../../result/{qub_name}/web/matrixelem.html", include_plotlyjs="cdn")
fig.write_image(f"../../result/{qub_name}/image/matrixelem.png", format="png")
```

# Dispersive

```python
fig = zp.plot_dispersive_shift(params, flxs, bare_rf=r_f, g=g, dev_values=dev_values, upto=1)
```

```python
fig.update_yaxes(range=[-1e1, 1e1])
fig.show()
```

# Flux dependence

```python
_, energies = calculate_energy_vs_flux(
    params, flxs, spectrum_data=spectrum_data, evals_count=30, cutoff=60
)
```

```python
fig = zp.plot_mist_condition(flxs, energies, r_f, max_level=29)
fig.update_layout(height=1200)
fig.show()
```

```python
v_allows = {
    # **allows,
    "transitions": [(0, 1), (1, 4), (4, 7), (7, 9), (1, 9)],
    # "transitions": [(i, j) for i in (0, 1) for j in range(i + 1, 15)],
    # "transitions2": [(i, j) for i in (0, 1) for j in range(i + 1, 20)],
    # "transitions3": [(i, j) for i in (0, 1) for j in range(i + 1, 25)],
    # "transitions4": [(i, j) for i in (0, 1) for j in range(i + 1, 30)],
    # "red side": [(i, j) for i in (0, 1) for j in range(i + 1, 4)],
    # "blue side": [(i, j) for i in (0, 1) for j in range(i + 1, 4)],
    # "red side": [(i, j) for i in (0, 1) for j in range(i + 1, 15)],
    # "mirror": [(i, j) for i in (0, 1, 2) for j in range(i + 1, 15)],
    # "mirror2": [(i, j) for i in (0, 1, 2) for j in range(i + 1, 20)],
    # "mirror3": [(i, j) for i in (0, 1, 2) for j in range(i + 1, 25)],
    # "mirror4": [(i, j) for i in (0, 1, 2) for j in range(i + 1, 30)],
    # "mirror red": [(i, j) for i in (0, 1, 2, 3) for j in range(i + 1, 15)],
    # "r_f": 7.520,
    "sample_f": 9.58464 / 2,
    "r_f": r_f,
    # "sample_f": sample_f,
}

fig = (
    FreqFluxDependVisualizer()
    .plot_simulation_lines(flxs, energies, v_allows)
    .plot_sample_points(freqs_df, device_name=device_name, fallback_frame=frame)
    .plot_constant_freq(v_allows["r_f"], "r_f")
    .plot_constant_freq(v_allows["sample_f"], "sample_f")
    .plot_constant_freq(
        2 * v_allows["sample_f"] - v_allows["r_f"], "mirror r_f"
    )
    .add_dev_values_ticks(flxs, dev_values)
    .get_figure()
)
fig.update_layout(
    title=f"EJ/EC/EL = ({params[0]:.2f}, {params[1]:.2f}, {params[2]:.2f})",
    title_x=0.501,
)
fig.update_yaxes(range=[3.7, 4.6])
fig.update_layout(height=1000)
fig.show()
```

# T1

```python
Temp = 120e-3
Q_cap = 7.0e5
# Q_ind = 1.0e7
# x_qp = 1.0e-8

noise_channels = [
    ("t1_capacitive", dict(Q_cap=Q_cap)),
    # ("t1_inductive", dict(Q_ind=Q_ind)),
    # ("t1_quasiparticle_tunneling", dict(x_qp=x_qp)),
]

fig, t1s = zp.plot_t1s(
    params,
    flxs,
    noise_channels=noise_channels,
    Temp=Temp,
    dev_values=dev_values,
)
title1 = f"EJ/EC/EL = {params[0]:.3f}/{params[1]:.3f}/{params[2]:.3f}"
title2 = ", ".join(
    ", ".join(f"{name} = {value:.1e}" for name, value in p_dict.items())
    for _, p_dict in noise_channels
)
fig.update_layout(
    title=dict(
        text=title1 + "<br>" + title2,
        xanchor="center",
        yanchor="top",
    ),
    yaxis_range=[np.log10(0.5 * t1s.min()), np.log10(1.5 * t1s.max())],
)
fig.show()
```

```python

```
