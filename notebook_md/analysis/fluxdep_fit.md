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

**Readers:** operator, lab-author. Select spectral lines, fit fluxonium parameters and export a predictor to a path you choose.

Start with a native or Labber spectrum file. Save raw spectra or add alignments
and picks first. Saving and opening a spectrums v3 file do not need an entry,
predictor, Filter run, or Search run. The [format reference](../../docs/storage-format-history/fluxdep-spectrums-v3.md)
describes what the notebook and GUI exchange.

Set the paths in the first cell. Leave `entry_path` and `component` both unset
for file-only export. To update global parameters as well, set both to an existing
entry directory and the exact fluxonium component name, not an alias. Figure and
session paths are independent of the entry.

```python
from pathlib import Path

predictor_path = None  # Required; e.g. "predictor.json". The parent must exist.
source_path = Path("path/to/data.h5")
database_path = Path("path/to/fluxonium-search.h5")
session_path = Path("spectrums.hdf5")
figure_dir = Path("fluxdep-figures")
selected_points_path = Path("selected_points.npz")
entry_path = None
component = None

if predictor_path is None:
    raise ValueError("Set predictor_path before running the notebook.")
if (entry_path is None) != (component is None):
    raise ValueError("Set both entry_path and component, or leave both unset.")
predictor_path = Path(predictor_path).expanduser()
```

```python
%load_ext autoreload
from dataclasses import replace

import numpy as np

%autoreload 2
import zcu_tools.notebook.analysis.fluxdep as zf
from zcu_tools.analysis.flux import device_value_at_flux, select_fixed_flux_values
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
from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit
from zcu_tools.notebook.utils import savefig
from zcu_tools.resources.fluxdep_session_file import (
    FluxdepAlignment,
    FluxdepSession,
    FluxdepSpectrum,
    load_fluxdep_session,
    save_fluxdep_session,
)
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.simulate import flux2value, value2flux
from zcu_tools.simulate.fluxonium import calculate_energy_vs_flux
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams
```

```python
# Run once for a new session. To reopen an existing v3 file, use the Open cell instead.
session = FluxdepSession(spectrums={})
```

## Load a spectrum

Set `source_path` above and the instrument name below for each scan. For a native
`data.h5`, choose the complex variable and device-axis names in that file. For
Labber, set `transpose_labber=True` only if the file stores the axes in the opposite
order. Set `flux_jump=True` on the first scan after a jump. Repeat the load and
picker cells for other sources to accumulate scans, in acquisition order.

```python
source_key = str(source_path.expanduser().resolve())
spec_type = "OneTone"  # or "TwoTone"
device = "coil"
variable = "data"  # Native one-tone and two-tone flux scans.
axis = "Flux device value"  # Dimension name, not the instrument name.
transpose_labber = False
flux_jump = False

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
    signals=projected.signals, device_snapshot=device_snapshot, flux_jump=flux_jump,
)
flux_half = flux_int = None
list(session.spectrums)
```

## Optional alignment and picks

Run the next cell only to seed the lines for the current scan from an existing v2
predictor. It reads the same `predictor_path` that Export will replace. Unrecorded
settings of other predictor devices contribute zero.

```python
predictor_file = load_predictor_file(predictor_path)
if not isinstance(predictor_file.params, FluxoniumParams):
    raise ValueError("Select a fluxonium predictor")
frame = predictor_file.flux.to_frame()
scan = session.spectrums[source_key]
recorded = scan.device_snapshot or {}


def read_fixed_value(name):
    scalar = recorded.get(name)
    return None if scalar is None else (scalar["value"], scalar["unit"])


fixed = select_fixed_flux_values(frame, scan.device, scan.unit, read_value=read_fixed_value)
if fixed.zero_devices:
    print(f"No recorded value; assuming zero for: {', '.join(fixed.zero_devices)}")
flux_half = device_value_at_flux(frame, fixed.fixed_values, device_name=scan.device, flux=0.5)
flux_int = device_value_at_flux(frame, fixed.fixed_values, device_name=scan.device, flux=1.0)
```

Prepare a separate grid for the pickers. The session keeps the loaded arrays in
their original order, including incomplete signal traces. Skip these cells if
you only want to save the raw scan. You can also pick points without alignment.

```python
formatted = format_rawdata(projected.dev_values, projected.freqs_mhz * 1e6, projected.signals)
dev_values, freqs, signals = drop_nan_traces(*formatted)
```

```python
%matplotlib widget
actLine = zf.InteractiveLines(
    signals, dev_values, freqs, flux_half, flux_int, onetone=spec_type == "OneTone"
)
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

Use `session_path` from the settings cell. Save refuses an existing file. Pass
`replace=True` only when you intend to replace it. Open replaces `session` after
the whole file validates and does not open any of the original spectrum files.

```python
save_fluxdep_session(str(session_path.expanduser()), session)
```

```python
session = load_fluxdep_session(str(session_path.expanduser()))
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

# Shared fit inputs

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
points = zf.spectrum_points(spectrums, s_selected)
```

```python
figure_dir = figure_dir.expanduser()
figure_dir.mkdir(parents=True, exist_ok=True)
```

# Search in Database

```python
%matplotlib inline
best_params, fig = zf.search_in_database(
    points, str(database_path.expanduser()), transitions, EJb, ECb, ELb
)
savefig(fig, str(figure_dir / "search_result.png"))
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

# Refine a starting estimate

Database search already refines its result. Keep `best_params` for export if you use that result. If you have your own nearby `(EJ, EC, EL)` in GHz and want to skip the search, use the [spectrum refinement helper](../../lib/zcu_tools/notebook/analysis/fluxdep/README.md#能譜搜尋與微調) with the same grouped points.

```python
initial_params = (3.6, 0.95, 0.57)  # Replace with your own nearby starting estimate.
sp_params = zf.fit_spectrum(points, initial_params, transitions, (EJb, ECb, ELb))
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
    title=f"EJ/EC/EL = ({sp_params[0]:.2f}, {sp_params[1]:.2f}, {sp_params[2]:.2f})",
    title_x=0.501,
)
fig.update_layout(height=1000)
fig.show()
```

```python
fig.write_html(figure_dir / "spect_fit.html", include_plotlyjs="cdn")
fig.write_image(figure_dir / "spect_fit.png", format="png")
```

# Export the fit

Use `best_params` from the database search, or pass `sp_params` if you accepted the fit from your own starting estimate.

The predictor frame uses all aligned scans, including scans without picked points.
Flux-jump marks on unaligned scans also split the export into segments. Optional
writeback updates global energies and periods, not the component offset. The
export does not write a ledger event. Global and predictor writes have no
cross-file rollback.

```python
target = planner = None
if entry_path is not None and component is not None:
    from zcu_lab.components import register_all
    from zcu_lab.fluxdep_export import plan_fluxdep_export
    from zcu_tools.gui.app.analysis_project.core import ExportTarget, open_analysis_entry
    from zcu_tools.resources.entry import component_registry

    register_all(component_registry)  # Run component registration once per kernel.
    target = ExportTarget(open_analysis_entry(Path(entry_path).expanduser()), component)
    planner = plan_fluxdep_export
```

```python
receipt = export_fluxdep_fit(
    predictor_path, best_params, session.spectrums, target=target, planner=planner,
)
print(f"Wrote {receipt.savepath} from {len(receipt.spectrums)} aligned scans")
print("Flux frame:", receipt.frame)
for name, (old, new) in receipt.period_changes.items():
    print(f"{receipt.component}.{name} period: {old} -> {new}")
for warning in receipt.warnings:
    print(f"Warning: {warning}")
```

```python
np.savez(selected_points_path.expanduser(), fluxs=s_fluxs, freqs=s_freqs, selected=s_selected)
```
