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
    project_native_spectrum(source, variable="signals", device_axis="flux_dev")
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

Use finite complex IQ in device-major order and evenly spaced frequencies in GHz. Inspect the picks on the spectrum: a fixed-frequency spur can pass. An empty result can mean the signal window is too narrow, no interior bins remain or the second source lacks a noise estimate.

NFA defaults to 1. It sets a nominal false-alarm budget under the noise model, not a guaranteed count of false picks. Increasing it relaxes the threshold. Where tests exist, do not exceed their count. See [detector parameters](twotone/detect.py) for window and slope units.

```python
from zcu_tools.analysis.fluxdep.twotone.detect import (
    TwoToneInputs,
    default_twotone_params,
    detect_twotone,
)

two = TwoToneInputs(inputs)
detected = detect_twotone(two, default_twotone_params(two))
point_devs, point_freqs_ghz = detected.points
spectrum_type = "TwoTone"
```

Use `detected.points` for the merged, deduplicated picks. Review the selected region after merging. To edit the mask without rerunning detection, see [selection and reuse](twotone/README.md#遮罩與重算). Continue with the same checkpoint block as for OneTone.

### Write the checkpoint

Use the absolute source path as the key and set `device` to the instrument name. Keep the original arrays in the session. Build a separate [SpectrumResult](README.md#per-spectrum-calibration) for search and overlays.

```python
from zcu_tools.analysis.fluxdep.models import NativePoints
from zcu_tools.resources.fluxdep_session_file import FluxdepAlignment, FluxdepSpectrum
from zcu_tools.simulate import value2flux

session.spectrums[name] = FluxdepSpectrum(
    spec_type=spectrum_type, device=device, unit=native.unit,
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

Build a flux grid for the overlay. The result preserves point order and unfolded coordinates in `result.fluxs` and `result.freqs`. Use the [fit overlay](../../plotting/fluxdep/README.md#fit-overlay) and [search diagnostics](../../plotting/fluxdep/README.md#search-diagnostics) to check explained points and coarse scores.

```python
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.models import fit_model_energies
from zcu_tools.plotting.fluxdep.fit import render_fit_figure

t_fluxs = np.linspace(float(aligned["spectrum"]["fluxs"].min()), float(aligned["spectrum"]["fluxs"].max()), 301)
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
