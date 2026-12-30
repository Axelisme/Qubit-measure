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

**Readers:** operator, lab-author. Inspect reset data and fluxonium transition matrix elements across flux.

```python
%load_ext autoreload
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

%autoreload 2
from zcu_tools.simulate.fluxonium import (
    calculate_system_n_oper_vs_flux,
    calculate_n_oper_vs_flux,
    calculate_energy_vs_flux,
)
```

# Load the fits

The Fluxdep and Dispersive GUIs export these two files. `device` is the instrument on the horizontal axis. Other instruments count as zero.

```python
entry = Path("../../result/Q12_2D6")
qubit = "Q1"
device = "bias_device"
image_dir = entry / "analysis" / "reset" / qubit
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
```

# Matrix elements

```python
sweep = None
spectrum_data = None

return_dim = 7
mAs = np.linspace(-1.0, 3.0, 200, dtype=np.float64)
flxs = flux_offset + 1e-3 * mAs / flux_period
```

```python
spectrum_data, elements = calculate_n_oper_vs_flux(
    params, flxs, return_dim=return_dim, spectrum_data=spectrum_data
)
```

```python
spectrum_data, energies = calculate_energy_vs_flux(
    params, flxs, spectrum_data=spectrum_data
)
```

```python
sweep, side_elements = calculate_system_n_oper_vs_flux(
    params, flxs, r_f, g=g, return_dim=return_dim, sweep=sweep
)
```

```python
bypass_levels = [None, 2, 3]
```

```python
fig = go.Figure()

for f, t in [(0, 1), (1, 0)]:
    for bypass_level in bypass_levels:
        if bypass_level is None:
            m = np.abs(side_elements[:, f, t])
            label = f"{f}->{t}"
        else:
            m1 = np.abs(elements[:, f, bypass_level])
            m2 = np.abs(side_elements[:, bypass_level, t])
            # m = np.sqrt(m1 * m2)
            m = np.minimum(m1, m2)
            label = f"{f}->{bypass_level}->{t}"
        fig.add_trace(go.Scatter(x=mAs, y=m, mode="lines", name=label))

fig.update_layout(
    yaxis_range=[0, 0.05],
    xaxis_title="mA",
    yaxis_title="Matrix Elements",
    showlegend=True,
)
fig.show()
```

```python
fig.write_html(image_dir / "reset_element.html", include_plotlyjs="cdn")
fig.write_image(image_dir / "reset_element.png", format="png", width=800, height=400)
```

```python
fig = go.Figure()

for f, t in [(0, 1), (1, 0)]:
    for bypass_level in bypass_levels:
        if bypass_level is None:
            energy = energies[:, t] - energies[:, f]
            fig.add_trace(
                go.Scatter(
                    x=mAs, y=np.abs(r_f + energy), mode="lines", name=f"{f}->{t} red"
                )
            )
        else:
            energy1 = energies[:, bypass_level] - energies[:, f]
            energy2 = energies[:, t] - energies[:, bypass_level]
            fig.add_trace(
                go.Scatter(
                    x=mAs, y=np.abs(energy1), mode="lines", name=f"{f}->{bypass_level}"
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=mAs,
                    y=np.abs(r_f + energy2),
                    mode="lines",
                    name=f"{bypass_level}->{t} red",
                )
            )

fig.update_layout(
    yaxis_range=[0, 7.0],
    xaxis_title="Flux",
    yaxis_title="Energy",
    showlegend=True,
)
fig.show()
```

```python
fig.write_html(image_dir / "reset_energy.html", include_plotlyjs="cdn")
```

```python

```
