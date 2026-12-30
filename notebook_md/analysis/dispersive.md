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

**Readers:** operator, lab-author. Fit resonator responses from a v2 predictor and one-tone spectrum, then write a dispersive result to a path you choose.

Set the paths, scanned instrument name, and initial `bare_rf` in GHz below.
Leave `entry_path` and `component` both unset for file-only export. For global
writeback, set them to an entry directory and the exact fluxonium component
name, not an alias.

```python
from pathlib import Path

predictor_path = None  # Required; e.g. "predictor.json".
output_path = None  # Required; e.g. "dispersive.json". The parent must exist.
onetone_path = Path("path/to/onetone.hdf5")
figure_dir = Path("dispersive-figures")
entry_path = None
component = None

device = "coil"  # Instrument name in the predictor.
bare_rf = 5.0  # Initial bare resonator frequency in GHz.
variable = "data"  # Native one-tone flux scan.
axis = "Flux device value"  # Dimension name, not the instrument name.
transpose_labber = False  # Set for Labber files with swapped axes.

if predictor_path is None or output_path is None:
    raise ValueError("Set both predictor_path and output_path before running the notebook.")
if (entry_path is None) != (component is None):
    raise ValueError("Set both entry_path and component, or leave both unset.")
predictor_path = Path(predictor_path).expanduser()
output_path = Path(output_path).expanduser()
```

```python
%load_ext autoreload
import numpy as np
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.ndimage import gaussian_filter1d

%autoreload 2
import zcu_tools.notebook.analysis.dispersive as zd
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum, project_native_spectrum
from zcu_tools.analysis.spectrum import format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source
from zcu_tools.gui.app.dispersive.core import (
    export_dispersive_fit,
    onetone_source_snapshot,
    project_onetone_flux,
)
from zcu_tools.resources.dispersive_file import load_dispersive_file
from zcu_tools.resources.predictor_file import load_predictor_file
from zcu_tools.simulate.fluxonium.predict import FluxoniumParams
from zcu_tools.simulate.fluxonium import calculate_dispersive_vs_flux
from zcu_tools.notebook.analysis.plot import plot_dispersive_shift
from zcu_tools.analysis.fitting.resonance import (
    fit_edelay,
    remove_edelay,
    fit_circle_params,
    calc_phase,
)
```

```python
predictor_file = load_predictor_file(predictor_path)
if not isinstance(predictor_file.params, FluxoniumParams):
    raise ValueError("Select a fluxonium predictor")
params = predictor_file.params.build_predictor().params
frame = predictor_file.flux.to_frame()

prior_g = load_dispersive_file(output_path).params.g if output_path.exists() else None
g = prior_g if prior_g is not None else 0.05  # GHz
print(f"EJ, EC, EL = {params} GHz")
print(f"bare_rf = {bare_rf} GHz, g = {g} GHz")
```

# Plot with one-tone data

Use the predictor frame and the acquisition settings recorded with the spectrum.
Other predictor devices without a recorded value contribute zero. Labber files have
no snapshot. The scanned instrument must be present in the predictor.

```python
source = read_spectrum_source(str(onetone_path.expanduser()))
spectrum = (
    project_native_spectrum(source, variable=variable, device_axis=axis)
    if isinstance(source, Container)
    else project_labber_spectrum(source, transpose=transpose_labber)
)
sp_dev_values, sp_freqs, sp_signals = format_rawdata(
    spectrum.dev_values, spectrum.freqs_mhz * 1e6, spectrum.signals,
)
projection = project_onetone_flux(
    frame, device, spectrum.unit, sp_dev_values, onetone_source_snapshot(source),
)
sp_fluxs = projection.fluxs
if projection.zero_devices:
    print(f"No recorded value; assuming zero for: {', '.join(projection.zero_devices)}")
```

```python
edelays = Parallel(n_jobs=-1)(
    delayed(fit_edelay)(sp_freqs, sp_signal)
    for sp_signal in tqdm(sp_signals, desc="Fitting edelay")
)
edelays = np.asarray(edelays)
edelay = np.median(edelays).item()

rot_signals = remove_edelay(sp_freqs, sp_signals, edelay)
rot_signals = gaussian_filter1d(rot_signals, len(sp_freqs) // 30, axis=1)
rot_signals = np.asarray(rot_signals, dtype=np.complex128)

circle_param = np.median(
    [fit_circle_params(rot_signal.real, rot_signal.imag) for rot_signal in rot_signals],
    axis=0,
)

phases = calc_phase(rot_signals, circle_param[0], circle_param[1], axis=1)
```

```python
%matplotlib inline
norm_phases = phases
norm_phases = gaussian_filter1d(norm_phases, phases.shape[1] // 10, axis=1)
norm_phases = np.diff(norm_phases, axis=1, prepend=norm_phases[:, :1])
norm_phases = np.abs(norm_phases)
norm_phases /= np.max(norm_phases, axis=1, keepdims=True)

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 4))
ax1.set_title("Signal Magnitude")
ax1.imshow(
    np.abs(sp_signals).T,
    aspect="auto",
    extent=[sp_fluxs[0], sp_fluxs[-1], sp_freqs[0], sp_freqs[-1]],
    interpolation="none",
)
ax1.axvline(1.0, color="b", linestyle="--")
ax1.axvline(0.5, color="r", linestyle="--")
ax2.set_title("Fitted edelay")
ax2.plot(sp_fluxs, edelays)
ax2.axhline(edelay, color="k", linestyle="--")
ax2.axvline(1.0, color="b", linestyle="--")
ax2.axvline(0.5, color="r", linestyle="--")
ax2.set_xlim(sp_fluxs[0], sp_fluxs[-1])
ax2.grid()
ax3.set_title("Normalized Phases")
ax3.imshow(
    norm_phases.T,
    aspect="auto",
    extent=[sp_fluxs[0], sp_fluxs[-1], sp_freqs[0], sp_freqs[-1]],
    interpolation="none",
)
ax3.axvline(1.0, color="b", linestyle="--")
ax3.axvline(0.5, color="r", linestyle="--")
plt.show()
plt.close(fig)
```

```python
best_g = g
```

```python
%matplotlib widget
finish_fn = zd.search_proper_g(
    params, bare_rf, sp_fluxs, sp_freqs, norm_phases, g_bound=(0.0, 0.2), g_init=best_g
)
```

```python
best_g, bare_rf = finish_fn()
best_g, bare_rf
```

```python
best_g, best_rf = zd.auto_fit_dispersive(
    params,
    bare_rf,
    sp_fluxs,
    sp_freqs,
    norm_phases,
    g_bound=(0.01, 0.15),
    g_init=best_g,
    fit_bare_rf=True,
)
if best_rf is not None:
    bare_rf = best_rf
best_g, bare_rf
```

```python
t_fluxs = np.linspace(sp_fluxs.min(), sp_fluxs.max(), 501)
```

```python
plot_rfs = calculate_dispersive_vs_flux(params, t_fluxs, bare_rf, best_g, return_dim=3)
```

```python
fig = zd.plot_dispersive_with_onetone(
    bare_rf, best_g, t_fluxs, plot_rfs, sp_fluxs, sp_freqs, norm_phases
)
fig.show()
```

```python
figure_dir = figure_dir.expanduser()
figure_dir.mkdir(parents=True, exist_ok=True)
fig.write_html(figure_dir / "dispersive.html", include_plotlyjs="cdn")
fig.write_image(figure_dir / "dispersive.png", format="png", width=800, height=400)
```

```python
fig = plot_dispersive_shift(params, t_fluxs, bare_rf, best_g, upto=5)
fig.show()
```

```python
fig.write_html(figure_dir / "dispersive_pdr_dep.html", include_plotlyjs="cdn")
fig.write_image(figure_dir / "dispersive_pdr_dep.png", format="png", width=800, height=400)
```

# Export dispersive result

The Notebook uses the same exporter as the GUI. Export replaces an older dispersive
file at `output_path`, including any `plot_transitions` typed into it, and refuses to
overwrite any other file. With an entry target, it sets the component's global
`ext.g` and `ext.bare_rf` in GHz. Exporting again replaces those two values and
keeps the rest of `ext` unchanged. If the component has no `ext` field, neither
file is written. Other `ext` keys, such as `best_ro_freq` and `reset_f`, use MHz.
The GUI does not label units on `ext` fields.

The export does not write a ledger event. Global and output writes have no
cross-file rollback.

```python
target = None
if entry_path is not None and component is not None:
    from zcu_lab.components import register_all
    from zcu_tools.gui.app.analysis_project.core import ExportTarget, open_analysis_entry
    from zcu_tools.resources.entry import component_registry

    register_all(component_registry)  # Run component registration once per kernel.
    target = ExportTarget(open_analysis_entry(Path(entry_path).expanduser()), component)
```

```python
export_dispersive_fit(output_path, float(best_g), float(bare_rf), target=target)
print(f"Wrote {output_path}: g = {best_g} GHz, bare_rf = {bare_rf} GHz")
```
