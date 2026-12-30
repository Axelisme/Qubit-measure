**Readers:** lab-author, framework-dev, agent. Fit fluxonium spectra in a script, inspect the fit and optionally export a predictor.

# Quick start: fit a fluxonium spectrum in a script

Use one script. Initialize the collection once, repeat J1–J3 for each spectrum, then save a checkpoint and run the search. Supply the spectrum paths, device names, half- and integer-flux lines, picking thresholds and a [fluxonium database](../../notebook/analysis/fluxdep/README.md#資料庫產生scriptsgenerate_fluxonium_samplepy). You can [export a predictor](#export-the-accepted-fit) without updating component parameters.

```python
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.resources.fluxdep_session_file import FluxdepSession

session = FluxdepSession(spectrums={})
spectrums: dict[str, SpectrumResult] = {}
```

## J1: Read and project the spectrum

Set `path` to the measurement file. For native files, replace `variable` and `device_axis` with names from the file. [read_spectrum_source](../../datafile/README.md#labber) identifies native and Labber files by their headers. After [projection](README.md#spectrum-projection), reorder the axes and drop incomplete traces. A trace is a frequency sweep at one device value.

```python
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum, project_native_spectrum
from zcu_tools.analysis.spectrum import drop_nan_traces, format_rawdata
from zcu_tools.datafile import Container, read_spectrum_source

from pathlib import Path

name = str(Path(path).expanduser().resolve())
source = read_spectrum_source(name)
native = (
    project_native_spectrum(source, variable="data", device_axis="Flux device value")
    if isinstance(source, Container)
    else project_labber_spectrum(source)
)
formatted = format_rawdata(native.dev_values, native.freqs_mhz * 1e6, native.signals)
dev_values, freqs_ghz, signals = drop_nan_traces(*formatted)
```

A single NaN excludes the whole trace from picking. The surviving traces on either side become neighbors. [drop_nan_traces](../spectrum.py) raises `ValueError` for inconsistent shapes, fewer than two surviving traces or infinite values in retained traces. Keep the raw arrays for the checkpoint.

## J2: Align the half- and integer-flux lines

Supply confirmed, distinct `half` and `integer` positions in native device units. Use at least two traces and two frequency bins.

```python
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs, FluxPickState, analyze_flux_pick

inputs = FluxPickInputs(signals, dev_values, freqs_ghz)
line_state = FluxPickState(flux_half=half, flux_int=integer)
alignment = analyze_flux_pick(inputs, line_state)
```

## J3: Pick points and checkpoint the aligned spectrum

Run only the block for your spectrum type. OneTone takes a prominence `threshold`. Both branches return native device values paired with frequencies in GHz, not normalized flux.

### OneTone point picking

```python
from zcu_tools.analysis.fluxdep.onetone import OneToneInputs, analyze_onetone_pick, pick_onetone_state

one = OneToneInputs(inputs)
picked = analyze_onetone_pick(one, pick_onetone_state(one, threshold))
point_devs, point_freqs_ghz = picked.dev_values, picked.freqs
spectrum_type = "OneTone"
```

### TwoTone automatic point picking

Check the [IQ layout, frequency spacing and NFA limits](twotone/README.md#兩個來源與門檻) before running the detector. Inspect both unexpected picks and empty regions against the spectrum before saving.

```python
from zcu_tools.analysis.fluxdep.twotone import make_twotone_state, project_twotone_detection
from zcu_tools.analysis.fluxdep.twotone.detect import (
    TwoToneInputs,
    default_twotone_params,
    detect_twotone,
)

two = TwoToneInputs(inputs)
state = make_twotone_state(two, default_twotone_params(two))
detected = detect_twotone(two, state.params)
# To restrict the selection, set state.mask[:] to your reviewed boolean grid here.
view = project_twotone_detection(detected, state)
point_devs, point_freqs_ghz = view.result.dev_values, view.result.freqs
spectrum_type = "TwoTone"
```

The initial mask keeps all cells. To exclude regions, use a device-by-frequency mask on the J2 grid (True keeps a cell). After each edit, rerun the projection and take both arrays from `view.result` before writing the checkpoint. [Reusing a detection](twotone/README.md#遮罩與重算) avoids rerunning the detector.

### Write the checkpoint

Use the absolute source path as the key and set `device` to the instrument name. Keep the original arrays in the session. Build a separate [SpectrumResult](README.md#per-spectrum-calibration) for search and overlays.

Set `flux_jump` for each scan in acquisition order: True marks a jump from the preceding scan. Supply `device_snapshot` from that acquisition, never from live settings. Keep all numeric devices as a mapping from names to [DeviceSnapshotValue](models.py) records with value and unit. Use `None` for an unrecorded snapshot and `{}` for a recorded but empty one. These inputs determine the [predictor frame](flux_frame.md#推導-predictor-flux-frame) at export.

```python
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.resources.fluxdep_session_file import FluxdepAlignment, FluxdepSpectrum
from zcu_tools.simulate import value2flux

session.spectrums[name] = FluxdepSpectrum(
    spec_type=spectrum_type, device=device, unit=native.unit,
    flux_jump=flux_jump, device_snapshot=device_snapshot,
    dev_values=native.dev_values, freqs_ghz=native.freqs_mhz / 1e3, signals=native.signals,
    alignment=FluxdepAlignment(half=alignment.flux_half, integer=alignment.flux_int, period=alignment.flux_period),
    points=NativePoints(dev_values=point_devs, freqs=point_freqs_ghz),
)

period = alignment.flux_period
origin = alignment.flux_half
aligned: SpectrumResult = {
    "type": spectrum_type,
    "offset": value2flux(0.0, origin, period),
    "period": period,
    "device": device,
    "unit": native.unit,
    "spectrum": {
        "dev_values": dev_values,
        "fluxs": value2flux(dev_values, origin, period),
        "freqs": freqs_ghz,
        "signals": signals,
    },
    "points": {
        "dev_values": point_devs,
        "fluxs": value2flux(point_devs, origin, period),
        "freqs": point_freqs_ghz,
    },
}
spectrums[name] = aligned
```

Write the file once after adding all scans. You can omit alignment or points for unfinished scans. See [checkpoints](README.md#checkpoints) for overwrite and reload behavior.

```python
from zcu_tools.resources.fluxdep_session_file import load_fluxdep_session, save_fluxdep_session

save_fluxdep_session(checkpoint, session)  # checkpoint is a path string
reopened = load_fluxdep_session(checkpoint)
```

## J4: Search the database

Group J3 picks by spectrum with `spectrum_points` to retain each scan's trace spacing and frequency window. Set `database` to the database path and supply ranges in GHz. Start with unfiltered points. This example uses only the 0→1 transition.

```python
import numpy as np
from zcu_tools.analysis.fluxdep.search import ParamBounds, search_database, spectrum_points

transitions = {"transitions": [(0, 1)]}
bounds = ParamBounds(EJ=ej_range, EC=ec_range, EL=el_range)
result = search_database(spectrum_points(spectrums), database, transitions, bounds)
```

## J5: Inspect the fit

Cover every aligned spectrum with the overlay grid. The optional device axis below uses the last scan as its reference. The result preserves point order and unfolded coordinates in `result.fluxs` and `result.freqs`. Use the [fit overlay](../../plotting/fluxdep/README.md#fit-overlay) and [search diagnostics](../../plotting/fluxdep/README.md#search-diagnostics) to check explained points and coarse scores.

```python
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.models import fit_model_energies
from zcu_tools.plotting.fluxdep.fit import render_fit_figure

axes = [scan["spectrum"]["fluxs"] for scan in spectrums.values()]
t_fluxs = np.linspace(min(float(x.min()) for x in axes), max(float(x.max()) for x in axes), 301)
energies = fit_model_energies(result.params, t_fluxs, [transitions])
fig = Figure(figsize=(8, 5))
render_fit_figure(
    fig, spectrums, t_fluxs, energies, transitions, result.fluxs, result.freqs,
    r_f=transitions.get("r_f"), sample_f=transitions.get("sample_f"),
    device_axis=name, attribution=result,
)
fig.savefig("fit.png")
```

Compare the lines and `result.explained` with the original spectra. Unexplained points may belong to transitions you did not specify. Do not discard them on that basis alone.

## J6: Filter points and refit

Create a native grid for each spectrum with picks. Supply `reviewed_regions` as a mapping of spectrum names to boolean masks in device × frequency order. True keeps a cell. Omitted spectra keep all cells. [Point selection](cross_selection.py) uses the nearest native grid cell for each pick and preserves the input order of spectra and points.

```python
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    CrossSelectionSpectrum,
    analyze_cross_selection,
    make_cross_selection_state,
)

grids = tuple(
    CrossSelectionSpectrum(
        name=scan_name,
        dev_values=scan["spectrum"]["dev_values"],
        freqs=scan["spectrum"]["freqs"],
        offset=scan["offset"],
        period=scan["period"],
        points={
            "dev_values": scan["points"]["dev_values"],
            "freqs": scan["points"]["freqs"],
        },
    )
    for scan_name, scan in spectrums.items()
    if scan["points"]["freqs"].size
)
joint_fluxs = np.concatenate([axis for grid in grids for axis in (grid.grid_fluxs(), grid.point_fluxs())])
joint_freqs = np.concatenate([axis for grid in grids for axis in (grid.freqs, grid.points["freqs"])])
inputs = CrossSelectionInputs(
    grids,
    (),  # No plot backgrounds are needed to filter points.
    (float(joint_fluxs.min()), float(joint_fluxs.max())),
    (float(joint_freqs.min()), float(joint_freqs.max())),
)
selection = make_cross_selection_state(inputs, regions=reviewed_regions)
filtered = analyze_cross_selection(inputs, selection)
points = spectrum_points(spectrums, filtered.point_mask)
result = search_database(points, database, transitions, bounds)
```

After changing the selection, rerun the search with the filtered points as above, then repeat J5. An empty selection is valid but provides no data for a fit.

## Export the accepted fit

After accepting the fit, pass an output path, fitted parameters in GHz and all scans in session order. Keep unaligned scans: their flux jumps can separate aligned scans. Use the [session reopened after J3](#write-the-checkpoint) and the accepted search result:

```python fragment
from pathlib import Path

from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit

receipt = export_fluxdep_fit(Path("Q1.json"), result.params, reopened.spectrums)
```

To update a component too, supply a writeback target and lab planner as described in [export_fluxdep_fit](../../gui/app/fluxdep/README.md#export_fluxdep_fit). The [Fluxdep notebook](../../../../notebook_md/analysis/fluxdep_fit.md) shows both options.
