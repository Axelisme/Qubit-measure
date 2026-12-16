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
    display_name: zcu-tools (3.9.25)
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
    version: 3.9.25
---

**Readers:** operator, lab-author. Select spectral lines, fit fluxonium parameters and export an entry-local predictor.

Start with a native or Labber spectrum file. Save raw spectra or add alignments
and picks first. Saving and opening a spectrums v3 file do not need an entry,
predictor, Filter run, or Search run. The [format reference](../../docs/storage-format-history/fluxdep-spectrums-v3.md)
describes what the notebook and GUI exchange.

For the optional predictor workflow, select a component of kind
`qubit/fluxonium` from entry global parameters by its exact name, not an alias.
Predictor output, global fields, and the analysis ledger are written in separate
steps. The notebook does not save Database output or read the old two-level `params.json`.

```python
%load_ext autoreload
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

%autoreload 2
import zcu_tools.notebook.analysis.fluxdep as zf
from zcu_tools.analysis.fluxdep.models import (
    DeviceSnapshotValue,
    NativePoints,
    SpectrumResult,
    TransitionDict,
)
from zcu_tools.analysis.fluxdep.native import (
    project_labber_spectrum,
    project_native_spectrum,
)
from zcu_tools.analysis.spectrum import drop_nan_traces, format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source
from zcu_tools.device import snapshot_numeric_values
from zcu_tools.experiment.native_persistence import device_snapshot_from_container
from zcu_tools.notebook.utils import savefig
from zcu_tools.resources.entry import ResultEntry, component_registry, snapshot
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    load_fluxdep_session,
    save_fluxdep_session,
)
from zcu_tools.resources.predictor_file import (
    PredictorFile,
    PredictorSource,
    load_predictor_file,
    save_predictor_file,
)
from zcu_tools.simulate import flux2value, value2flux
from zcu_tools.simulate.fluxonium import calculate_energy_vs_flux
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams

from zcu_lab.components import register_all
```

```python
# Run once for a new session. To reopen an existing v3 file, use the Open cell instead.
session = FluxdepSession(spectrums={})
flux_half = flux_int = flux_period = None
```

## Optional entry and predictor setup

Skip both cells for standalone spectrum work. Run the first cell before using the
entry-specific figure paths or predictor export. Run the second only to seed the
alignment from an existing predictor.

```python
project_root = Path("../..").resolve()
entry_name = "fluxonium-analysis"
component = "Q1"  # Set the exact component name from this entry, not an alias.
register_all(component_registry)
entry = ResultEntry.open(
    entry_name,
    result_root=project_root / "result",
    database_root=project_root / "Database",
)
component_model = snapshot(entry.parameters()).components[component]
if component_model.kind != "qubit/fluxonium":
    raise ValueError(f"Expected qubit/fluxonium, got {component_model.kind!r}")

result_dir = entry.result_path
fluxdep_dir = result_dir / "fluxdep"
fluxdep_dir.mkdir(exist_ok=True)
image_dir = f"{result_dir}/image/fluxdep_fit"
web_dir = f"{result_dir}/web/fluxdep_fit"
os.makedirs(image_dir, exist_ok=True)
os.makedirs(web_dir, exist_ok=True)
```

```python
loadpath = entry.predictors_path / f"{component}.json"
predictor_file = load_predictor_file(loadpath)
if not isinstance(predictor_file.params, FluxoniumParams):
    raise ValueError("Select a fluxonium predictor")
predictor = predictor_file.params.build_predictor()

# Interactive alignment uses effective device coordinates, including stored bias.
flux_half = predictor.flux_half - predictor.flux_bias
flux_period = predictor.flux_period
flux_int = flux_half + 0.5 * flux_period
```

## Load a spectrum

Set a source path and instrument name for each scan. For a native `data.h5`,
choose the complex variable and device-axis names in that file. For Labber, set
`transpose_labber=True` only if the file stores device and frequency axes in the
opposite order. Repeat this cell for other source paths to accumulate scans.

```python
source_path = Path("path/to/data.h5").expanduser().resolve()
source_key = str(source_path)
spec_type = "OneTone"  # or "TwoTone"
device = "coil"
variable = "signals"   # native variable name
axis = "flux_dev"      # native device axis name
transpose_labber = False

source = read_spectrum_source(source_key)
device_snapshot = None
if isinstance(source, Container):
    projected = project_native_spectrum(source, variable=variable, device_axis=axis)
    if "metadata" in source.docs and (captured := device_snapshot_from_container(source)) is not None:
        device_snapshot = {
            name: DeviceSnapshotValue(value=item.value, unit=item.unit)
            for name, item in snapshot_numeric_values(captured).items()
        }
else:
    projected = project_labber_spectrum(source, transpose=transpose_labber)

session.spectrums[source_key] = FluxdepSpectrum(
    spec_type=spec_type, device=device, unit=projected.unit,
    dev_values=projected.dev_values, freqs_ghz=projected.freqs_mhz / 1e3,
    signals=projected.signals, device_snapshot=device_snapshot,
)
list(session.spectrums)
```

## Optional alignment and picks

Prepare a separate grid for the pickers. The session keeps the loaded arrays in
their original order, including incomplete signal traces. Skip these cells if
you only want to save the raw scan. You can also pick points without alignment.

```python
formatted = format_rawdata(projected.dev_values, projected.freqs_mhz * 1e6, projected.signals)
dev_values, freqs, signals = drop_nan_traces(*formatted)
```

```python
%matplotlib widget
actLine = zf.InteractiveLines(signals, dev_values, freqs, flux_half, flux_int)
```

```python
flux_half, flux_int = actLine.get_positions()
flux_period = 2 * abs(flux_int - flux_half)
session.spectrums[source_key] = replace(
    session.spectrums[source_key],
    alignment=FluxdepAlignment(half=flux_half, integer=flux_int, period=flux_period),
)
```

The TwoTone picker starts with the same automatic points as the GUI, with the whole spectrum selected.
Click a point with the Erase brush to remove it. Lower x in either NFA field to relax that source's threshold.
Choose Select to restore points, or use Perform on All to apply the current brush to the whole spectrum.
Click Finish, then run the next cell to read the points. See the [picker guide](../../lib/zcu_tools/notebook/analysis/fluxdep/README.md#twotone-自動起點) for detector options.

```python
%matplotlib widget
if spec_type == "OneTone":
    actSel = zf.InteractiveOneTone(signals, dev_values, freqs, threshold=2.5)
else:
    actSel = zf.InteractiveFindPoints(signals, dev_values, freqs)
```

```python
ss_dev_values, ss_freqs = actSel.get_positions()
session.spectrums[source_key] = replace(
    session.spectrums[source_key],
    points=NativePoints(dev_values=ss_dev_values, freqs=ss_freqs),
)
```

## Save or open a session

Set the destination below. Save refuses an existing file. Pass `replace=True`
only when you intend to replace it. Open replaces `session` after the whole
file validates and does not open any of the original spectrum files.

```python
session_path = Path("spectrums.hdf5")
```

```python
save_fluxdep_session(str(session_path), session)
```

```python
session = load_fluxdep_session(str(session_path))
list(session.spectrums)
```

## Prepare aligned spectra for fitting

The following cells use the existing numerical `SpectrumResult` interface.
Only aligned scans with published picks enter this fit. Flux coordinates are
computed here from the stored lines and period. They are not saved as raw points.

```python
spectrums = dict[str, SpectrumResult]()
for source_key, scan in session.spectrums.items():
    if scan.alignment is None or scan.points is None:
        continue
    alignment = scan.alignment
    formatted = format_rawdata(scan.dev_values, scan.freqs_ghz * 1e9, scan.signals)
    dev_values, freqs, signals = drop_nan_traces(*formatted)
    spectrums[source_key] = SpectrumResult(
        type=scan.spec_type, device=scan.device, unit=scan.unit,
        offset=value2flux(0.0, alignment.half, alignment.period), period=alignment.period,
        spectrum=dict(
            dev_values=dev_values, freqs=freqs, signals=signals,
            fluxs=value2flux(dev_values, alignment.half, alignment.period),
        ),
        points={**scan.points, "fluxs": value2flux(scan.points["dev_values"], alignment.half, alignment.period)},
    )
    if scan.device_snapshot is not None:
        spectrums[source_key]["device_snapshot"] = scan.device_snapshot

if not spectrums:
    raise ValueError("Align and pick points on at least one scan before fitting.")
reference = session.spectrums[next(iter(spectrums))].alignment
assert reference is not None
flux_half, flux_int, flux_period = reference.half, reference.integer, reference.period

s_selected = None
flux_bound = zf.derive_bound(spectrums, lambda s: s["spectrum"]["fluxs"])
freq_bound = zf.derive_bound(spectrums, lambda s: s["spectrum"]["freqs"])

t_fluxs = np.linspace(flux_bound[0], flux_bound[1], 1000)
t_dev_values = flux2value(t_fluxs, flux_half, flux_period)
```

# Manual Remove Points

```python
%matplotlib widget
intSel = zf.InteractiveSelector(spectrums, selected=s_selected)
```

```python
s_fluxs, s_freqs, s_selected = intSel.get_positions()
```

# Fitting range

```python
# general
EJb = (2.0, 15.0)
ECb = (0.2, 2.0)
ELb = (0.1, 2.0)
# interger
# EJb = (3.0, 6.0)
# ECb = (0.8, 2.0)
# ELb = (0.08, 0.2)
# all
# EJb = (1.0, 20.0)
# ECb = (0.1, 4.0)
# ELb = (0.01, 3.0)
# custom
# EJb = (3.0, 8.0)
# ECb = (0.1, 1.0)
# ELb = (0.05, 1.0)
```

# Search in Database

```python
transitions = TransitionDict(
    {
        "transitions": [(0, 1), (0, 2), (1, 2), (1, 3)],
        # "red side": [(0, 1)],
        "mirror": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)],
        "r_f": 5.551,  # GHz
        "sample_f": 9.584640,  # GHz
        # "sample_f": 6.881280,
    }
)

transitions.update(
    {
        # "transitions": [(i, j) for i in (0, 1) for j in range(5) if i < j],
        # "red side": [(i, j) for i in (0, 1) for j in range(10) if i < j],
        # "blue side": [(i, j) for i in (0, 1, 2) for j in range(8) if i < j],
        # "mirror": [(i, j) for i in (0, 1) for j in range(5) if i < j],
        # "transitions2": [(i, j) for i in (0, 1, 2) for j in range(11) if i < j],
        # "mirror2": [(i, j) for i in (0, 1, 2) for j in range(8) if i < j],
    }
)
```

```python
%matplotlib inline
database_path = r"../../Database/simulation/fluxonium_1.h5"
best_params, fig = zf.search_in_database(
    s_fluxs, s_freqs, database_path, transitions, EJb, ECb, ELb
)
savefig(fig, f"{image_dir}/search_result.png")
```

```python
_, energies = calculate_energy_vs_flux(best_params, t_fluxs, cutoff=40, evals_count=15)
```

```python
plot_transitions = TransitionDict(
    {
        **transitions,
        # "transitions": [(0, 1), (0, 2), (1, 2), (1, 3)],
        # "red side": [(0, 1)],
        # "mirror": [(0, 2), (0, 3), (1, 3)],
        # "transitions": [(i, j) for i in (0, 1, 2) for j in range(i + 1, 15)],
        # "red side": [(i, j) for i in [0, 1, 2] for j in range(i + 1, 15)],
        # "mirror": [(i, j) for i in (0, 1) for j in range(i + 1, 15)],
        # "mirror red": [(i, j) for i in (0, 1) for j in range(i + 1, 15)],
        # "transitions2": [(0, 1), (0, 2), (1, 2), (0, 3)],
    }
)

r_f = plot_transitions.get("r_f", 0.0)
sample_f = plot_transitions.get("sample_f", 0.0)

fig = (
    zf.FreqFluxDependVisualizer()
    .plot_background(spectrums)
    .plot_simulation_lines(t_fluxs, energies, plot_transitions)
    .plot_points(s_fluxs, s_freqs, marker_color="blue", opacity=0.5)
    .plot_constant_freq(r_f, "r_f")
    .plot_constant_freq(0.5 * sample_f, "half sample_f")
    .plot_constant_freq(sample_f - r_f, "mirror r_f")
    .add_dev_values_ticks(t_fluxs, t_dev_values)
    .auto_derive_limits()
    .get_figure()
)
_ = fig.update_layout(
    title=f"EJ/EC/EL = ({best_params[0]:.2f}, {best_params[1]:.2f}, {best_params[2]:.2f})",
    title_x=0.501,
)
fig.update_layout(height=1000)
fig.show()
```

# Scipy Optimization

```python
# fit the spectrumData
sp_params = zf.fit_spectrum(s_fluxs, s_freqs, best_params, transitions, (EJb, ECb, ELb))

# print the results
print("Fitted params:", *sp_params)
```

```python
_, energies = calculate_energy_vs_flux(sp_params, t_fluxs, cutoff=40, evals_count=15)
```

```python
plot_transitions = TransitionDict(
    {
        **transitions,
        # "transitions": [(i, j) for i in (0, 1) for j in range(i + 1, 5)],
        # "red side": [(i, j) for i in (0, 1) for j in range(i + 1, 15)],
    }
)

r_f = plot_transitions.get("r_f", 0.0)
sample_f = plot_transitions.get("sample_f", 0.0)

fig = (
    zf.FreqFluxDependVisualizer()
    .plot_background(spectrums)
    .plot_simulation_lines(t_fluxs, energies, plot_transitions)
    .plot_points(s_fluxs, s_freqs, marker_color="blue", opacity=0.5)
    .plot_constant_freq(r_f, "r_f")
    .plot_constant_freq(0.5 * sample_f, "half sample_f")
    .plot_constant_freq(sample_f - r_f, "mirror r_f")
    .add_dev_values_ticks(t_fluxs, t_dev_values)
    .auto_derive_limits()
    .get_figure()
)
_ = fig.update_layout(
    title=f"EJ/EC/EL = ({best_params[0]:.2f}, {best_params[1]:.2f}, {best_params[2]:.2f})",
    title_x=0.501,
)
fig.update_layout(height=1000)
fig.show()
```

```python
fig.write_html(f"{web_dir}/spect_fit.html", include_plotlyjs="cdn")
fig.write_image(f"{image_dir}/spect_fit.png", format="png")
```

# Save predictor and global parameters

```python
savepath = entry.predictors_path / f"{component}.json"
savepath.parent.mkdir(parents=True, exist_ok=True)
save_predictor_file(
    savepath,
    PredictorFile(
        model="fluxonium",
        params=FluxoniumParams(
            EJ=sp_params[0], EC=sp_params[1], EL=sp_params[2],
            flux_half=flux_half, flux_period=flux_period, flux_bias=0.0,
        ),
        flux_unit=None,
        source=PredictorSource(run_id=None, created_at=None),
    ),
)
entry.parameters().refresh()
component_model = snapshot(entry.parameters()).components[component]
values = dict(
    EJ=sp_params[0], EC=sp_params[1], EL=sp_params[2],
    flux_half=flux_half, flux_int=flux_int, flux_period=flux_period,
)
with entry.parameters().edit() as draft:
    for field, value in values.items():
        if field in type(component_model).model_fields:
            draft.set(f"{component}.{field}", float(value))
analysis_id = entry.record_analysis(
    "fluxdep", run_ids=[],
    summary={"component": component, "predictor": str(savepath)},
    record={"plot_transitions": json.loads(json.dumps(plot_transitions))},
)
analysis_id
```

```python
savepath = fluxdep_dir / "selected_points.npz"

np.savez(savepath, fluxs=s_fluxs, freqs=s_freqs, selected=s_selected)
```

```python

```
