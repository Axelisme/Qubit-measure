# Branch populations from a result entry

**Readers:** operator, lab-author. Calculate and export branch populations from an existing result entry and its saved fits.

This is an offline analysis example. It reads an existing entry, the fits exported by the Fluxdep and Dispersive GUIs, and one point. It does not connect to instruments or accept values into the point. Run it only on a caller-selected analysis copy of the data.

## Definitions and entry

Register component definitions once per kernel. Restart the kernel before repeating registration. Opening requires an entry with global parameters, points, records, and its Database directory; it does not migrate old metadata files.

```python
import json
from pathlib import Path

import numpy as np

from zcu_lab.components import register_all
from zcu_tools.notebook.analysis.mist.branch import plot_populations_over_photon
from zcu_tools.resources.entry import ResultEntry, component_registry
from zcu_tools.simulate.fluxonium.branch.full_quantum import (
    calc_branch_population,
    make_hilbertspace,
)

register_all(component_registry)
entry = ResultEntry.open(
    "Q1",
    result_root=Path("../../../analysis_copy/results/Q12_2D[5]"),
    database_root=Path("../../../analysis_copy/Database/Q12_2D[5]"),
)
```

## Saved fits and point values

Both fits are required. No guessed coupling or resonator frequency replaces a missing file. Energies, resonator frequency, and coupling are GHz.

```python
fluxdep = json.loads((entry.result_path / "analysis/predictors/Q1.json").read_text())
dispersive = json.loads((entry.result_path / "analysis/dispersive/Q1.json").read_text())
assert (fluxdep["version"], dispersive["version"]) == (2, 1), "unexpected file version; see migrations/README.md"
params = tuple(fluxdep["params"][name] for name in ("EJ", "EC", "EL"))

point_label = "1.800mA"
point = entry.parameters(point=point_label)
qubit = point.Q1
flux = qubit.flux.offset + point.general.ext.flux_value / qubit.flux.period[qubit.flux_dev]
```

The point must hold a calibrated flux offset, a flux device and its period. `general.ext.flux_value` is a value you stored in the point yourself, in the unit of that period; other instruments count as zero. Point reads use a cached snapshot, and nothing converts current or voltage. The label is only a directory name; it is not parsed as a current.

## Calculate and export one branch plot

`upto` is the number of photon states, an integer, not the last float coordinate. The resonator dimension must cover that range. These cutoffs are example analysis choices; check convergence before interpreting the result.

```python
branches = [0, 1]
n_photons = 40
photons = np.arange(n_photons, dtype=np.float64)

hilbertspace = make_hilbertspace(
    params=params,
    r_f=dispersive["params"]["bare_rf"],
    g=dispersive["params"]["g"],
    qub_dim=8,
    qub_cutoff=40,
    res_dim=50,
    flux=flux,
)
populations = calc_branch_population(hilbertspace, branches, upto=n_photons)
figure = plot_populations_over_photon(branches, photons, populations)
figure.show()
```

```python
output_dir = entry.result_path / "analysis/mist/Q1" / point_label
output_dir.mkdir(parents=True, exist_ok=True)
figure.write_html(output_dir / "branch_populations.html")
np.savez_compressed(
    output_dir / "branch_populations.npz",
    photons=photons,
    populations=np.stack([populations[branch] for branch in branches]),
)
```

These are explicit analysis exports, not a saved acquisition or accepted calibration. No acquired, saved, or accepted event is manufactured for this calculation. The former flux sweeps and Floquet/TLS exploration cells are retired; this notebook keeps one analysis route.
