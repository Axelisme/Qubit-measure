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

**Readers:** operator, lab-author. Compare measured MIST power and flux dependence with dispersive and branch-population predictions.

```python
%load_ext autoreload
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


%autoreload 2
import zcu_lab.v2 as ze
from zcu_tools.notebook import NotebookAdapter
from zcu_lab.v2.mist.flux_dep.core import mist_signal2real

nb_adapter = NotebookAdapter()
```

```python
entry = Path("../../../result/Q12_2D6")
qubit = "Q1"
device = "bias_device"  # The instrument swept in the MIST runs.
image_dir = entry / "analysis" / "mist_data_analysis" / qubit / "-4.000mA"
image_dir.mkdir(parents=True, exist_ok=True)
```

```python
fluxdep = json.loads((entry / "analysis/predictors" / f"{qubit}.json").read_text())
assert fluxdep["version"] == 2, "unexpected file version; see migrations/README.md"
flux_offset = fluxdep["flux"]["offset"]
flux_period = fluxdep["flux"]["period"][device]
```

# Dispersive shift

Use the Native 4 `data.h5` for each Dispersive, CKP, and AC Stark run. The [notebook loader](../../../lib/zcu_tools/notebook/README.md#共用實驗入口) does not read older Native files or Labber logs.

```python
filepath = Path("path/to/two-tone-dispersive-run/data.h5")
exp = nb_adapter(ze.twotone.dispersive.core.DispersiveExp())
dispersive_run = exp.load(filepath)
dispersive_analysis = exp.analyze(ze.twotone.dispersive.core.DispersiveExp.Options())
chi, kappa = dispersive_analysis.result.chi, dispersive_analysis.result.avg_fwhm
fig = dispersive_analysis.figures["fit"]
fig.savefig(image_dir / "dispersive_shift.png")
```

# CKP

Load one canonical CKP file whose `data` array has the `Initial State` dimension. Replace the example path with a file saved by the current CKP experiment; the old pair of ground/excited files is not this schema.

```python
filepath = Path("path/to/ckp-run/data.h5")
exp = nb_adapter(ze.twotone.ckp.core.CKP_Exp())
ckp_run = exp.load(filepath)
ckp_analysis = exp.analyze(None)
chi, kappa, readout_f = ckp_analysis.result.chi, ckp_analysis.result.kappa, ckp_analysis.result.res_freq
fig = ckp_analysis.figures["fit"]
fig.savefig(image_dir / "dispersive_shift.png")
```

# AC stark shift

```python
filepath = Path("path/to/two-tone-ac-stark-run/data.h5")

exp = nb_adapter(ze.twotone.ac_stark.core.AcStarkExp())
ac_stark_run = exp.load(filepath)
ac_stark_analysis = exp.analyze(
    ze.twotone.ac_stark.core.AcStarkExp.Options(chi=chi, kappa=kappa, cutoff=0.1)
)
ac_coeff = ac_stark_analysis.result.ac_coeff
fig = ac_stark_analysis.figures["fit"]
fig.savefig(image_dir / "ac_stark.png")
```

# Power dep

Set `filepath` to a Native 4 `singleshot/mist/power` run with `Class counts`
and a labelled g/e/Other axis.
Analyze normalizes each point before optional confusion correction and
photon-number conversion. For older `data` or `signals` files containing only
fractions, acquire a new run rather than converting fractions to counts.

```python
%matplotlib inline
filepath = "./data/mist-power-counts.h5"

exp = nb_adapter(ze.singleshot.mist.power.core.PowerExp())
power_run = exp.load(Path(filepath))
power_analysis = exp.analyze(
    ze.singleshot.mist.power.core.PowerExp.Options(ac_coeff=ac_coeff, log_scale=True)
)
fig = power_analysis.figures["fit"]
fig.savefig(image_dir / (filepath.split("/")[-1].split("@")[0] + ".png"))
```

# Power dep over flux

```python
sim_filepath = Path("path/to/populations_over_flx.npz")

with np.load(sim_filepath) as data:
    sim_flxs = data["flxs"]
    sim_photons = data["photons"]
    branchs = data["branchs"]
    sim_populations = data["populations_over_flx"]
```

Set each list to the Native 4 `mist/flux_dep` runs for that preparation. Use an empty list for an unmeasured preparation. The heatmaps use the recorded flux values and gains.

```python
filepaths = [Path("path/to/ground-mist-flux-run/data.h5")]
e_filepaths = [Path("path/to/excited-mist-flux-run/data.h5")]

# ac_coeff = 1e4
map_flxs = 1 - sim_flxs

from zcu_tools.notebook.analysis.mist.branch import plot_cn_with_mist
from zcu_tools.notebook.analysis.fluxdep import add_secondary_xaxis
from plotly.subplots import make_subplots

mist_exp = nb_adapter(ze.mist.flux_dep.core.FluxDepExp())

# The notebook owns this Plotly composition; the core returns numerical records.
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.1)
for row, paths in enumerate((filepaths, e_filepaths), start=1):
    for filepath in paths:
        mist = mist_exp.load(filepath).result
        fig.add_trace(
            go.Heatmap(
                x=flux_offset + mist.values / flux_period,
                y=ac_coeff * mist.gains**2,
                z=mist_signal2real(mist.signals).T,
                colorscale="Greys",
                showscale=False,
            ),
            row=row,
            col=1,
        )

plot_cn_with_mist(
    fig,
    flxs=sim_flxs,
    photons=sim_photons,
    populations_over_flx=sim_populations,
    critical_levels={0: 0.5, 1: 1.5},
    mist_flxs=map_flxs,
    row=1,
    col=1,
)
if e_filepaths:
    plot_cn_with_mist(
        fig,
        flxs=sim_flxs,
        photons=sim_photons,
        populations_over_flx=sim_populations,
        critical_levels={0: 0.5, 1: 1.5},
        mist_flxs=map_flxs,
        row=2,
        col=1,
    )

add_secondary_xaxis(
    fig, map_flxs, (map_flxs - flux_offset) * flux_period, row=2, col=1
)

fig.update_layout(height=800)
fig.write_image(image_dir / "mist_over_flux_with_simulation.png")
fig.show()
```

```python

```
