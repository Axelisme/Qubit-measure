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
import json
from pathlib import Path

import numpy as np
import pandas as pd

%autoreload 2
import zcu_tools.notebook.analysis.plot as zp
from zcu_tools.notebook.analysis.fluxdep.utils import FreqFluxDependVisualizer
from zcu_tools.resources.record_table import flux_from_frame
from zcu_tools.simulate.fluxonium import calculate_energy_vs_flux
```

## Read the entry

The Fluxdep and Dispersive GUIs export these two files. `device` is the instrument on the upper axis; its unit is the one recorded in the Fluxdep file.

```python
entry = Path("../../result/Q12_2D5")
qubit = "Q1"
device = "bias_device"
image_dir = entry / "analysis" / "plot" / qubit
image_dir.mkdir(parents=True, exist_ok=True)

fluxdep = json.loads((entry / "analysis/predictors" / f"{qubit}.json").read_text())
dispersive_file = json.loads((entry / "analysis/dispersive" / f"{qubit}.json").read_text())
versions = (fluxdep["version"], dispersive_file["version"])
assert versions == (2, 1), "unexpected file version; see migrations/README.md"
dispersive = dispersive_file["params"]
params = tuple(fluxdep["params"][name] for name in ("EJ", "EC", "EL"))  # GHz
flux_offset = fluxdep["flux"]["offset"]
flux_period = fluxdep["flux"]["period"][device]
r_f = dispersive["bare_rf"]  # GHz
g = dispersive["g"]  # GHz
print("EJ, EC, EL =", params, "GHz")
print("r_f, g =", r_f, g, "GHz")

flxs = np.linspace(0.5, 1.0, 100)
dev_values = (flxs - flux_offset) * flux_period  # the other instruments at zero
```

```python
spectrum_data = None
```

## Load sample points

Column names and units are listed in [sample columns](../../lib/zcu_tools/resources/record_table/README.md#樣本欄名). Rows recorded before the flux calibration have no flux and are not drawn. To place them, pass `fallback_frame` to `flux_from_frame`.

```python
samples = pd.read_json(entry / "samples" / f"{qubit}.jsonl", lines=True)
samples = samples.drop_duplicates("run_id", keep="last")
samples["flux"] = flux_from_frame(samples)
samples.head(10)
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
fig.write_html(image_dir / "matrixelem.html", include_plotlyjs="cdn")
fig.write_image(image_dir / "matrixelem.png", format="png")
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
}

fig = (
    FreqFluxDependVisualizer()
    .plot_simulation_lines(flxs, energies, v_allows)
    .plot_sample_points(samples[["run_id", "flux", "freq_mhz", "t1_us"]])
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
