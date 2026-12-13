# `zcu_tools.analysis.fluxdep`

**Readers:** agent, framework-dev. Run a fluxonium fit from a spectrum file, inspect the fit, filter points, and export the accepted result without starting Qt.

## Quick start: fit a fluxonium spectrum in a script

This example fits one OneTone scan. Run the blocks in order in one script. Repeat J1–J3 for each scan you want to combine. Supply the paths, device identity, line positions, peak threshold, transition choices, and GHz search bounds for your data. The example writes a spectrum checkpoint and a PNG. The last step writes to an existing `ResultEntry`; run it only after reviewing the fit and selecting the target component.

Follow the linked functions to their docstrings for accepted inputs, error cases, and result fields.

### J1: Read and project the spectrum

[`read_spectrum_source`](../../datafile/README.md#labber) takes a file path as `str` and returns `Container | LabberData`. [Project it](#spectrum-projection) to a `NativeSpectrum` with a device-major complex array, device coordinates in the input unit, and frequencies in MHz. For a Container, use the actual variable and axis names rather than treating these examples as defaults.

```python
from zcu_tools.analysis.fluxdep.native import project_labber_spectrum, project_native_spectrum
from zcu_tools.datafile import Container, read_spectrum_source

source = read_spectrum_source(path)
native = (
    project_native_spectrum(source, variable="signals", device_axis="flux_dev")
    if isinstance(source, Container)
    else project_labber_spectrum(source)
)
```

### J2: Align the half- and integer-flux lines

[`analyze_flux_pick`](#alignment-and-point-pickers) takes `FluxPickInputs` and `FluxPickState` and returns `FluxPickAnalysis`. Supply confirmed `half` and `integer` positions as floats in native device units. The picker takes GHz, so convert the projected MHz coordinates via [`analysis.spectrum.format_rawdata`](../spectrum.py), whose input frequencies are in Hz.

```python
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs, FluxPickState, analyze_flux_pick
from zcu_tools.analysis.spectrum import format_rawdata

dev_values, freqs_ghz, signals = format_rawdata(
    native.dev_values, native.freqs_mhz * 1e6, native.signals
)
inputs = FluxPickInputs(signals, dev_values, freqs_ghz)
line_state = FluxPickState(flux_half=half, flux_int=integer)
alignment = analyze_flux_pick(inputs, line_state)
```

### J3: Pick points and checkpoint the aligned spectrum

Choose the OneTone block or the [TwoTone alternative](#twotone-automatic-starting-points), then write the same checkpoint.

[`analyze_onetone_pick`](#alignment-and-point-pickers) takes `OneToneInputs` and `OneTonePickState` and returns `OneTonePickResult`: paired one-dimensional float arrays in device units and GHz. Use `pick_onetone_state` to fill the state from a prominence threshold.

```python
from zcu_tools.analysis.fluxdep.onetone import OneToneInputs, analyze_onetone_pick, pick_onetone_state

one = OneToneInputs(inputs)
picked = analyze_onetone_pick(one, pick_onetone_state(one, threshold))
point_devs, point_freqs_ghz = picked.dev_values, picked.freqs
spectrum_type = "OneTone"
```

#### TwoTone automatic starting points

Pass the J2 `FluxPickInputs` to [`TwoToneInputs`](twotone_detect.py) to capture a read-only spectrum. Arrange complex IQ samples as `(device, frequency)` with native device coordinates and evenly spaced GHz bins. [`detect_twotone`](twotone_detect.py) returns the same default points as an all-selected Qt or Notebook picker. `result.points` contains the merged points sorted by native device value. `result.signal` contains the processed |z| and effective windows; `result.scan` contains S and the effective Gaussian width and slope cap. `result.source1` and `result.source2` report points, thresholds, prominences, noise levels and test counts by source. `result.source2_candidates` contains the source-2 points before spacing and source-1 exclusion; `result.source2.points` contains its survivors. The score grids use NaN where no score is available, including S at the frequency edges. If the interior Gaussian noise power is zero, S is zero everywhere.

Use [`default_twotone_params(inputs)`](twotone_detect.py) to get J3's starting settings without running detection. The numeric windows, slope cap and Gaussian σ preserve the default detection. The SG and median widths stay implicit if either numeric request rounds to fewer than three bins. [`frequency_step_mhz(inputs)`](twotone_detect.py) returns the bin spacing the detector uses to convert between frequency bins and MHz.

NFA sets a nominal false-alarm budget on a noise-only spectrum. Increasing NFA lowers the height threshold. Use a finite positive NFA, no greater than the source's test count when that count is positive.

```python
from dataclasses import replace

from zcu_tools.analysis.fluxdep.twotone_detect import TwoToneInputs, detect_twotone

two = TwoToneInputs(inputs)
result = detect_twotone(two)
source1_threshold = result.source1.threshold
source1_test_count = result.source1.tests

# To relax source 1, reuse the captured input and change its NFA.
# Keep the defaults instead if you want the GUI's initial points.
if source1_test_count >= 2.0:
    source1 = replace(result.params.source1, nfa=2.0)
    result = detect_twotone(two, replace(result.params, source1=source1))

point_devs, point_freqs_ghz = result.points
spectrum_type = "TwoTone"
```

Source 2 smooths the complex signal along frequency to accumulate weak lines. Set `source2.smoothing_sigma_mhz` to change the Gaussian standard deviation; `None` uses two bins. The scan divides the smoothed IQ by one spectrum-wide noise amplitude estimated from interior median power, clips the normalized cells, then sums them along local lines. The scan uses a fixed unit-noise model. Peak refinement uses the unclipped Gaussian magnitude in the same noise units. Source 1 contributes line footprints only at merge.

Use the same `TwoToneInputs` to inspect a stage without running the full detector. `twotone_signal` returns `TwoToneSignal` with the final whitened |z| in noise units. `twotone_source2_scan` returns `Source2Scan` without picking peaks. `detect_source1` and `detect_source2` return `SourceDetection`; the latter returns the same premerge points as `result.source2_candidates`. Neither source reads the other source's settings or points.

```python
from zcu_tools.analysis.fluxdep.twotone_detect import (
    detect_source1,
    detect_source2,
    twotone_signal,
    twotone_source2_scan,
)

params = result.params
z = twotone_signal(two, params).z_magnitude  # shared preprocessing only
s = twotone_source2_scan(two, params).score  # preprocessing and the coherent scan
p1 = detect_source1(two, params).points
p2 = detect_source2(two, params).points  # before merge
```

Reuse `TwoToneInputs` when changing settings. Each step keeps only its latest result. Changing the effective median window invalidates preprocessing and all dependent results; changing only SG reuses AR(2) whitening. Source 1's FWHM limit reuses its peak search. Changing the Gaussian width rebuilds the smoothed IQ, while changing clip or slope reuses the smoothed IQ and its noise scale. Source-2 peak settings reuse the scan. Merge settings reuse both sources; selection masks filter the merged result without invalidating any step. Rebuilding the inputs starts with an empty cache and yields the same values.

Preprocessing runs four steps in order:

1. Apply zero-phase AR(2) whitening along frequency to reduce noise correlation without adding phase delay. A trace with no positive finite long-lag power skips this step.
2. Smooth I and Q separately with a quadratic Savitzky–Golay filter to stabilize peak shape.
3. Subtract a truncated running median from each axis to remove slow baselines.
4. Whiten each trace in IQ using trimmed lagged differences to correct unequal axes and set the complex noise power to one. This step leaves a zero-width axis unscaled, so a purely real spectrum can still yield points.

Neither whitening step pools estimates across traces. There is no final IQ background offset to subtract. A constant trace yields no points.

Source 2 yields no points if the interior Gaussian noise power is zero or no S noise floor can be estimated. A median window below three bins after shrinking, or frequency edges that leave no interior, gives both sources zero tests and no points.

Explicit SG or median widths that round to fewer than three bins raise `ValueError` with both bin counts before shrinking. Gaussian σ must be finite and positive. When there is a searchable interior, the Gaussian kernel half-width, `floor(3 × σ in bins)`, must be smaller than the frequency point count so kernel allocation is bounded by spectrum size.

#### Write the checkpoint

Combine the calibration and points into one [`SpectrumResult`](#per-spectrum-calibration) per scan. Here `name` identifies the scan and `device` identifies the instrument; both are strings. [`dump_spectrums`](#checkpoints) takes a path as `str` and a `dict[str, SpectrumResult]` and returns `None`.

```python
from zcu_tools.analysis.fluxdep.io import dump_spectrums
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.simulate import value2flux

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
spectrums = {name: aligned}
dump_spectrums(checkpoint, spectrums)
```

### J4: Search the database

[`search_database`](#database-search) takes paired one-dimensional float arrays in reduced flux and GHz, the database path as `str`, a `TransitionDict`, and `ParamBounds` with three GHz intervals. It returns a `DatabaseSearchResult`. Supply your `transitions` and the `(minimum, maximum)` pairs `ej_range`, `ec_range`, and `el_range`. For example, `{"transitions": [(0, 1)]}` tests the fundamental transition only. If picks are empty, revisit J3 before searching.

```python
import numpy as np
from zcu_tools.analysis.fluxdep.search import ParamBounds, search_database

bounds = ParamBounds(EJ=ej_range, EC=ec_range, EL=el_range)
fluxs = np.concatenate([scan["points"]["fluxs"] for scan in spectrums.values()])
freqs = np.concatenate([scan["points"]["freqs"] for scan in spectrums.values()])
result = search_database(fluxs, freqs, database, transitions, bounds)
```

### J5: Inspect the fit

[`fit_model_energies`](#transition-and-model-inputs) takes the winning `tuple[float, float, float]` in GHz, a reduced-flux grid, and a sequence of transition sets. It returns a float array with one row of absolute GHz energies per grid sample. [`render_fit_figure`](../../plotting/fluxdep/README.md#fit-overlay) takes that grid and energy array, the aligned spectra, and the fit observations. It draws onto the supplied `Figure` and returns `None`. Use the original, unfolded observations in the same order as the search result. Search internally folds flux modulo one.

```python
from matplotlib.figure import Figure
from zcu_tools.analysis.fluxdep.models import fit_model_energies
from zcu_tools.plotting.fluxdep.fit import render_fit_figure

t_fluxs = np.linspace(float(aligned["spectrum"]["fluxs"].min()), float(aligned["spectrum"]["fluxs"].max()), 301)
energies = fit_model_energies(result.params, t_fluxs, [transitions])
fig = Figure(figsize=(8, 5))
render_fit_figure(
    fig, spectrums, t_fluxs, energies, transitions, fluxs, freqs,
    r_f=transitions.get("r_f"), sample_f=transitions.get("sample_f"),
    device_axis=name, attribution=result,
)
fig.savefig("fit.png")
```

Use the overlay and `result.quality` to review the evidence. If you also need the observed/predicted frequency comparison and candidate distance plots, pass `result` to [`make_search_diagnostic_figure`](../../plotting/fluxdep/README.md#search-diagnostics).

### J6: Filter points and refit

[`analyze_cross_selection`](#cross-spectrum-filtering) takes `CrossSelectionInputs` and `CrossSelectionState` and returns a `CrossSelectionResult` with the full cloud and a boolean keep mask. Supply finite `flux_bound` and `freq_bound` as increasing `tuple[float, float]` enclosing the cloud. With no interactive display, pass an empty background tuple. Supply `keep_mask` as your reviewed one-dimensional NumPy boolean mask in the same order as `fluxs` and `freqs`. Do not use the outlier flag as an automatic rejection rule.

```python
from zcu_tools.analysis.fluxdep.cross_selection import (
    CrossSelectionInputs,
    analyze_cross_selection,
    make_cross_selection_state,
)

cloud = CrossSelectionInputs(fluxs, freqs, (), flux_bound, freq_bound)
selection = make_cross_selection_state(cloud, selected=keep_mask)
filtered = analyze_cross_selection(cloud, selection)
fit_fluxs = filtered.fluxs[filtered.selected]
fit_freqs = filtered.freqs[filtered.selected]
```

If the mask changes the fit inputs, run J4 and J5 again with `fit_fluxs` and `fit_freqs`. Reuse J4's search call, not the two lines that rebuild the unfiltered cloud. Use the new search result and the same filtered observations for the overlay. An empty keep mask is valid for filtering but leaves nothing to fit.

### Export the accepted fit

[Open the project entry and select a fluxonium component](#script-export). In this example `project_root` is a `Path` and `entry_name` and `component` are strings. Register the lab's component types once per process. [`fluxonium_components`](../../gui/app/analysis_project/core.py) takes a `ParameterDocument` and returns the eligible names as `tuple[str, ...]`. Pass the scan that supplies the alignment, the accepted GHz parameter tuple, and the lab's [planner and flux context provider](../../../../zcu_lab/README.md#lab-組裝與註冊) to [`export_fluxdep_fit`](../../gui/app/fluxdep/core.py). It returns a `FitExportReceipt`.

```python
from zcu_lab.assembly import lab_definitions
from zcu_tools.gui.app.analysis_project.core import fluxonium_components
from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit, require_export_unit
from zcu_tools.resources.entry import ResultEntry, snapshot
from zcu_tools.resources.entry.registry import component_registry

lab = lab_definitions()
lab.register_components(component_registry)
entry = ResultEntry.open(
    entry_name, result_root=project_root / "result", database_root=project_root / "Database"
)
if component not in fluxonium_components(snapshot(entry.parameters())):
    raise ValueError(f"Choose a fluxonium component: {component!r}")

require_export_unit(
    entry, component, aligned,
    planner=lab.fluxdep_export_planner,
    flux_context_provider=lab.component_flux_context_provider,
)
receipt = export_fluxdep_fit(
    entry, component, result.params, name, aligned,
    planner=lab.fluxdep_export_planner,
    flux_context_provider=lab.component_flux_context_provider,
)
```

## Spectrum projection

[`analysis.fluxdep.native.project_native_spectrum`](native.py) takes a loaded `Container` and explicit `variable` and `device_axis` keywords. The variable must be a two-dimensional complex array. Its two real one-dimensional axes must match its shape; even complex axes with zero imaginary parts are rejected. The frequency unit must be Hz, kHz, MHz, or GHz. The function returns MHz and leaves the device unit unchanged. It does not read files or infer the variable, axis, or instrument. Invalid choices list all variables and their axes and units.

[`analysis.fluxdep.native.project_labber_spectrum`](native.py) takes `LabberData` and returns the same device-major `NativeSpectrum`, with MHz and device unit `"native"`. Labber's default order is frequency-major, with the device as its inner axis. Pass `transpose=True` for legacy files with the two axes exchanged. The signal grid must be two-dimensional and match both axis lengths in the selected order. Stacked logs are not a single spectrum. `analysis.spectrum` owns [`SpectrumData` and `format_rawdata`](../spectrum.py): the latter converts Hz to GHz and reverses descending axes together with their signal rows or columns.

## Alignment and point pickers

The same numerical rules serve scripts, Notebook, and Qt. Qt adapters translate events and draw in their own containers.

- [`line_state`](line_state.py) owns the Qt-free line positions, read-only inputs, folding of initial lines, moves and swaps, mirror loss, and auto-alignment candidates. `analyze_flux_pick` checks the final separation and returns a device-axis period equal to twice the absolute line spacing. It does not change inputs. This state does not track the active line gesture, preview, or Figure.
- [`line_picker.TwoLinePicker`](line_picker.py) is the Notebook Matplotlib picker. [`gui.app.measure.flux_pick_frontend`](../../gui/app/measure/flux_pick_frontend.py) borrows its local artists and timer and calls `show_state` to redraw committed state. `onetone=True` changes the main background to dip depth, not the projection used for alignment and mirror loss.
- [`onetone`](onetone.py) finds the frequency of maximum dispersion, smooths its slice, and detects peaks. `OneToneInputs` captures the spectrum and read-only preprocessing; `OneTonePickState` stores the threshold and complete index set. `analyze_onetone_pick` validates indices and allows an empty selection. It does not sort or calibrate the native device/GHz result; `gui.app.fluxdep.services.alignment.PointsService` does that for the app.
- [`twotone_detect`](twotone_detect.py) captures the read-only inputs and calculates the [TwoTone automatic starting points](#twotone-automatic-starting-points).
- [`twotone`](twotone.py) owns detached mask transitions and validates detector settings and tools. `make_twotone_state` starts with all cells selected and the brush in Erase mode. Detection and merging run on the full spectrum before the mask filters the points. A settings edit leaves the mask intact. `analyze_twotone_pick` returns a `TwoTonePickResult` with only native device values and GHz, sorted by device. `project_twotone_pick` exposes the full detection, the visible points, and counts of hidden points and erased cells. Use `project_twotone_detection(detection, state)` to project an already computed detection for the same settings and spectrum without rerunning it.
- [`processing`](processing.py) owns real projection and normalization, downsampling, and mirror difference. `onetone_background` computes dip depth as the largest smoothed magnitude minus each smoothed sample and supplies percentile color limits. Resonator dips draw dark under `gray_r`. The Qt spectrum preview, `TwoLinePicker`, and the [OneTone pick and spectrum renderers](../../plotting/fluxdep/README.md#picker-and-spectrum-renderers) use this function. Keeping it in analysis lets the picker use it without importing plotting.

## Per-spectrum calibration

[`models.SpectrumResult`](models.py) pairs a raw `SpectrumData` and a `PointsData` with the scan's affine map: reduced flux equals `offset + device_value / period`. The period is signed and nonzero; J2 returns a positive span for the dataset alignment. `device` and `unit` give the instrument identity and axis unit. Optional `device_snapshot` entries hold fixed acquisition scalars and units, not additional terms to add to that map. `models.spectrum_device_value_at_flux(spectrum, flux=0.5)` uses this map to find the half-flux device value in the stored axis unit. It rejects a zero period or nonfinite coordinates, period or result.

## Checkpoints

[`io.dump_spectrums` and `io.load_spectrums`](io.py) only write and read version 2 of the HDF5 spectrum collection. They preserve raw and point arrays. Each named group carries offset, signed period, device, and unit as attributes, with an optional `type` attribute and optional scalar/unit device snapshot. For an older file, run the explicit migration `python -m migrations.upgrade_spectrums`; see the [v2 format and restore rules](../../../../docs/storage-format-history/fluxdep-spectrums-v2.md). This collection is not the canonical [Experiment Data File](../../datafile/README.md).

## Database search

[`search.search_database`](search.py) reads a precomputed fluxonium HDF5 database and uses exact search with lower-bound pruning. Its `DatabaseSearchResult` carries the best scaled EJ/EC/EL in GHz, score, per-entry distances and scales, inputs, and predicted frequencies. A pruned entry retains its distance lower bound and a NaN scale.

The result includes `transition_indices`, absolute GHz `residuals`, and an `outlier_mask`. `quality` reports mean residual, outlier count and threshold, plus each compiled transition's count, mean and maximum. Ties go to the first compiled transition. Unused transitions stay in order with mean and maximum set to `None`. An outlier has a residual strictly greater than three times the mean; all-zero residuals give no outliers.

Pass `SearchExecution(cancel_requested=...)` to supply a worker-safe predicate. A true result at a checkpoint raises `SearchCancelled` without a partial result. An in-flight HDF5 or Numba call can delay the checkpoint; there is no fixed delay guarantee. Separately, a `KeyboardInterrupt` during exact scanning can return the best candidate so far with a warning.

[`gui.app.fluxdep.database.read_fluxdep_database_info`](../../gui/app/fluxdep/database.py) owns metadata reads. It returns parameter ranges and energy table dimensions without loading energy values. `gui.app.fluxdep.services.fit` uses it for input validation. The direct HDF5 operations in `analysis.fluxdep.search` and `analysis.fluxdep.io` remain boundary debt, not part of the generic datafile contract. See [ADR-0080〈獨立性〉](../../../../docs/adr/0080-datafile-generic-container.md#獨立性) and [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位).

## Transition and model inputs

[`models`](models.py) owns `TransitionDict`, `energy2linearform(energies, transitions)`, and `energy2transition(energies, transitions)`. Both functions take an energy array shaped `(N_flux, M_levels)` and transition definitions. The first returns linear scale coefficients `(B, C)`. The second returns transition frequencies in GHz and their labels. Both and `search_models.compile_transitions` share `validate_transition_frequencies`: nonempty sideband categories require `r_f`, and nonempty mirror categories require `sample_f`, even when `r_f` is set. Empty categories require neither.

[`search_models`](search_models.py) compiles transitions; [`search_njit`](search_njit.py) runs the numerical search. `transition_requires_levels` checks category syntax and tells you if you need the DB level count. Nonempty pairs and dynamic categories, even empty ones, need it. Empty base categories and an empty mapping do not. `validate_transition_levels` follows the compiler's category order. It rejects unknown categories, dynamic orders outside `2..M-1`, and level indices outside `0..M-1`.

`count_max_evals` computes the simulation's required level count from nonempty pair maxima plus one and dynamic orders plus one. Empty categories don't increase it. `models.fit_model_energies` uses that count with a minimum of 15 levels for both script and GUI overlays. The physical solver belongs to `simulate.fluxonium`. Notebook [`fit_spectrum`](../../notebook/analysis/fluxdep/README.md) owns least-squares fitting and also uses `count_max_evals`.

## Cross-spectrum filtering

[`cross_selection`](cross_selection.py) captures a reduced-flux/GHz cloud and read-only backgrounds. Brush operations work on the full mask before deterministic downsampling on normalized joint bounds. Cloud indices preserve distinct points at identical coordinates. `project_cross_selection` can show an Undo inverse from a previous snapshot without changing committed state.

[`selection`](selection.py) and [`stroke`](stroke.py) share normalized brush geometry for grid masks and joint clouds. `stroke` owns the complete sampling budget and the `BrushTool` and `BrushStroke` types used by TwoTone and cross-spectrum filtering. The OneTone detector, brush radius, and cross-spectrum distance ranges come from domain constants. The TwoTone detector derives the NFA upper bound from each source's positive test count.

## Script export

[ADR-0072〈分析 app 的 entry/component owner〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner) assigns the headless app rules to two `core` modules. `gui.app.analysis_project.core.fluxonium_components` identifies the fluxonium kind family. `gui.app.fluxdep.core.require_export_unit` checks the planner's written device unit without converting units or writing files. `gui.app.fluxdep.core.export_fluxdep_fit` writes the predictor when possible, the declared global fields, then the ledger event. Its receipt reports separate predictor and calibration outcomes. Check the [export docstrings](../../gui/app/fluxdep/core.py) for skip conditions, validation, and partial writes on failure. The exporter does not check GUI freshness or accept a fit for you.

## Frontend boundaries

Search returns numerical evidence for one run, not an accept/reject decision. `gui.app.fluxdep.services.fit` preserves the recorded quality and original search cloud. The [Fluxdep app](../../gui/app/fluxdep/README.md) owns stage freshness, drafts, and downstream invalidation. In Measure, `gui.app.measure.flux_pick_frontend.FluxPickFrontend` uses the same rules for preview and the second click that places the line. Button release does not commit in that frontend. The Measure app service owns committed state and the operation.

The kernel does not handle GUI or ipywidgets lifetimes, build diagnostic or export figures, or write Notebook `params.json`. Notebook and Qt use re-exports or thin adapters. See [`plotting.fluxdep`](../../plotting/fluxdep/README.md) for native diagnostic figures and [Notebook fluxdep](../../notebook/analysis/fluxdep/README.md) for Notebook-specific workflows. [ADR-0075〈L3 跨實驗整合分析〉](../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析) describes why scripts call the library directly.

## 決策

### TwoTone 偵測器只靠 numba 磁碟快取，不暖機

**規則。** TwoTone 偵測器的 numba 核心都用 `cache=True`。安裝或升級後，各核心在段函式首次用到時才編譯。完整偵測的歷史量測約需 15–20 秒編譯，之後從磁碟快取載入約需 0.2 秒。fluxdep GUI、Notebook 與腳本都不在啟動時先跑一次偵測器。

**例子。** 升級後第一次打開 GUI 的 J3，狀態列顯示 Calculating 約 15 秒才出點。之後再打開 J3，只等偵測本身，約 1 秒內。

**邊界。** 範圍是本模組的 TwoTone 偵測器，以及呼叫它的 GUI J3 與 Notebook picker。這是長期規則。冷編譯變得無法接受時，先縮短編譯本身，例如減少 numba 函式、不在 numba 裡做線性代數；要改成暖機，先重新請使用者裁定。

**否決的選項。**
- fluxdep GUI 啟動時在背景對小合成譜跑一次偵測器：每次啟動都多花 CPU，只省下安裝後第一次的等待；Notebook 與腳本仍要等。
- 平行迴圈改由 Python 執行緒池分配，以縮短冷編譯：預估只降到約 11–13 秒，要改執行緒模型，暖跑的時間餘裕也變小。

**依據。** 使用者 2026-12-12 裁定。原始討論未入庫。
