# `zcu_tools.analysis.fluxdep`

**Readers:** agent, framework-dev. Run a fluxonium fit from a spectrum file, inspect the fit, filter points, and export the accepted result without starting Qt.

## Quick start: fit a fluxonium spectrum in a script

Run the blocks in order in one script. Initialize the collection once, then repeat J1–J3 for each scan you want to combine. Move the save call after that loop so it writes all accumulated scans together. Supply the paths, device identity, line positions, peak threshold, transition choices, and GHz search bounds for your data. You can stop after saving the spectra and picks. After reviewing the fit, export it to a predictor path. An existing `ResultEntry` and component are only needed if you also want to update global parameters.

```python
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.resources.fluxdep_session_file import FluxdepSession

session = FluxdepSession(spectrums={})
spectrums: dict[str, SpectrumResult] = {}
```

Follow the linked functions to their docstrings for accepted inputs, error cases, and result fields.

### J1: Read and project the spectrum

[`read_spectrum_source`](../../datafile/README.md#labber) takes a file path as `str` and returns `Container | LabberData`. [Project it](#spectrum-projection) to a `NativeSpectrum` with a device-major complex array, device coordinates in the input unit, and frequencies in MHz. For a Container, use the actual variable and axis names rather than treating these examples as defaults.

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

[`analysis.spectrum.format_rawdata`](../spectrum.py) orders both axes and converts Hz to GHz. [`drop_nan_traces`](../spectrum.py) removes every device trace containing a NaN, wherever it appears. It raises `ValueError` if the signal shape does not match both axes, fewer than two traces remain, or any retained value is infinite. After removing a middle trace, the detector treats the two surviving traces on either side as neighbors.

### J2: Align the half- and integer-flux lines

[`analyze_flux_pick`](#alignment-and-point-pickers) takes `FluxPickInputs` and `FluxPickState` and returns `FluxPickAnalysis`. The picker inputs need at least two device traces and two frequency coordinates. Supply confirmed `half` and `integer` positions as floats in native device units.

```python
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs, FluxPickState, analyze_flux_pick

inputs = FluxPickInputs(signals, dev_values, freqs_ghz)
line_state = FluxPickState(flux_half=half, flux_int=integer)
alignment = analyze_flux_pick(inputs, line_state)
```

### J3: Pick points and checkpoint the aligned spectrum

Choose the OneTone block or the [TwoTone 自動採點](#twotone-自動採點), then write the same checkpoint.

[`analyze_onetone_pick`](#alignment-and-point-pickers) takes `OneToneInputs` and `OneTonePickState` and returns `OneTonePickResult`: paired one-dimensional float arrays in device units and GHz. Use `pick_onetone_state` to fill the state from a prominence threshold.

```python
from zcu_tools.analysis.fluxdep.onetone import OneToneInputs, analyze_onetone_pick, pick_onetone_state

one = OneToneInputs(inputs)
picked = analyze_onetone_pick(one, pick_onetone_state(one, threshold))
point_devs, point_freqs_ghz = picked.dev_values, picked.freqs
spectrum_type = "OneTone"
```

#### TwoTone 自動採點

把 J2 的 `FluxPickInputs` 交給 [`TwoToneInputs`](twotone_detect.py)。輸入是 `(device, frequency)` 的有限複數 IQ，裝置座標用原始單位，頻率用等距 GHz 格點。`TwoToneInputs` 保留獨立的唯讀資料，讓同一張譜可以反覆調參。每條 trace 是固定裝置座標下的一次頻率掃描。

兩個來源先共用同一份複數訊號 z。偵測器逐 trace 做零相位 AR(2) 白化，減少沿頻率的雜訊相關，不引入相位延遲。再對 I 和 Q 各做二次 Savitzky–Golay（SG）平滑，穩住峰形，並各減去截斷滑動中位數，扣除慢變背景。最後用截尾的長 lag 差值估計每條 trace 的 IQ 雜訊橢圓，轉到共同的雜訊單位。這四步不遮罩線，也不跨 trace 平滑估計值。IQ 白化後不另扣背景點 E。

- **來源 1** 找單條 trace 上突出的峰。它直接在 |z| 上按峰高、突出度和半突出度寬度篩選。預設寬度上限是 20 MHz。
- **來源 2** 找單條 trace 上不夠強、沿相鄰 trace 卻能同調相加的線。它先對 z 沿頻率做 Gaussian 平滑，再除以整張譜內區的實測雜訊幅度，最後限幅（預設 3 個雜訊單位，保留相位）。它不逐 trace 正規化，也不讀來源 1 的參數或點。掃描沿不同斜率的局部窗格累加複數訊號，取最佳分數 S。來源 2 在 S 上找峰，檢查峰高、突出度、半突出度寬度和最佳窗格的最小平均振幅，再用未限幅的正規化 Gaussian 幅值修正峰的位置。

兩個來源各用自己的檢定數把 NFA 換成峰高門檻。預設 NFA 為 1，是純雜訊譜上的**名目**誤報預算，不是保證的假點數。提高 NFA 會降低門檻。NFA 必須有限且大於零；檢定數大於零時，NFA 不能超過它。

合併會先排除落在來源 1 峰延伸範圍內的來源 2 候選。每個來源 1 峰都提供延伸範圍，預設遮罩同一條 trace 及前後各 2 條 trace 上的相同頻率範圍。頻率邊緣、過寬或之後因 Min spacing 淘汰的峰也提供遮罩。

剩下的點在同一條 trace 上做一趟去重。先按 |z| 從高到低處理來源 1，再按 S 從高到低處理來源 2。每個點要離所有已保留的點至少 Min spacing（預設 10 MHz）才留下。只有已保留的點能因間距擋掉其他候選。

[`detect_twotone`](twotone_detect.py) 的 `result.source1_candidates` 和 `result.source2_candidates` 保留合併前各來源的點。`result.source1.points` 和 `result.source2.points` 只含通過合併的點。兩個來源各自附上門檻、突出度、雜訊水準與檢定數。`result.points` 包含兩個來源保留的點，按原始裝置座標排序，可以直接交給下方的 checkpoint 步驟。

要重現 J3 全選時的初始點，使用 [`default_twotone_params(two)`](twotone_detect.py) 取得預設參數，再跑完整偵測。這個函式不找點。SG 預設 5 個 bin；中位數視窗取 50 MHz 和頻帶寬的 5% 中較大者。函式以 MHz 填入兩個視窗與 Gaussian σ，以 MHz/trace 填入斜率上限。任一訊號視窗換算不到 3 個 bin 時，兩個視窗都保留隱式預設。`source2.smoothing_sigma_mhz` 用 MHz，`None` 表示 σ 為 2 個頻率 bin。`frequency_step_mhz(two)` 可用來換算。

只想看其中一段時，呼叫對應的函式。下例先取 |z|、S 和兩個來源的點，最後才合併。若只需要其中一項，保留對應的呼叫即可。

```python
from dataclasses import replace

from zcu_tools.analysis.fluxdep.twotone_detect import (
    TwoToneInputs,
    default_twotone_params,
    detect_source1,
    detect_source2,
    detect_twotone,
    twotone_signal,
    twotone_source2_scan,
)

two = TwoToneInputs(inputs)
params = default_twotone_params(two)

z = twotone_signal(two, params).z_magnitude
s = twotone_source2_scan(two, params).score
first = detect_source1(two, params)
second = detect_source2(two, params).points
result = detect_twotone(two, params)

# Optional: relax source 1 while reusing the source-2 results.
if first.tests >= 2.0:
    relaxed = replace(params, source1=replace(params.source1, nfa=2.0))
    result = detect_twotone(two, relaxed)

point_devs, point_freqs_ghz = result.points
spectrum_type = "TwoTone"
```

重用同一個 `TwoToneInputs`，每段與子段只保留最近一組結果。改有效中位數視窗會重算白化及其下游；只改有效 SG 視窗仍可沿用 AR(2)。來源 1 只改寬度上限就沿用找峰結果。來源 2 改 Gaussian 寬度時重做平滑，改 clip 或斜率時沿用平滑結果與全譜雜訊幅度，改挑峰門檻時連 S 都可沿用。只改合併參數就沿用兩個來源。選區在合併後才篩點，不改偵測。重新建立輸入會從空快取開始，給定相同資料與參數仍得到同樣的結果。GUI 何時補算各段，見 [J3 的 TwoTone 採點工具](../../gui/app/fluxdep/ui/README.md#twotone-採點工具)。

常值 trace 不出點。某一 IQ 軸的雜訊寬度為零時，偵測器不縮放該軸，因此純實數譜仍可能出點。縮窗後任一訊號視窗不足 3 個 bin，|z| 全為 NaN。中位數視窗不足 3 個 bin 或兩側排除的頻率格已佔滿全譜時，兩個來源都沒有點，檢定數為 0，S 全為 NaN。否則 S 的頻率邊緣是 NaN；若內區的 Gaussian 雜訊功率為零，S 改為全零。Gaussian 雜訊功率為零或無法估計 S 的雜訊底時，來源 2 不出點。

明示的 SG 或中位數視窗若在縮窗前換算不到 3 個 bin，會拋出 `ValueError` 並列出兩個視窗的 bin 數。Gaussian σ 必須有限且大於零。有可搜尋內區時，Gaussian kernel 的半寬（σ 換算成 bin 後乘 3 再向下取整）必須小於總頻率格數。

#### Write the checkpoint

Add each scan under its full source path. `device` is the instrument name, not the file name. Keep the loaded arrays in the v3 session. Separately, build the [`SpectrumResult`](#per-spectrum-calibration) used by J4–J6.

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

After adding all scans, write once. Open the file later without the original input files. Omit `alignment` or `points` when saving a step you have not done.

```python
from zcu_tools.resources.fluxdep_session_file import load_fluxdep_session, save_fluxdep_session

save_fluxdep_session(checkpoint, session)  # checkpoint is a path string
reopened = load_fluxdep_session(checkpoint)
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

Create a `CrossSelectionSpectrum` for each aligned scan with points. Pass the raw device and GHz axes, the current affine calibration, and the native point coordinates. Supply `reviewed_regions` as a mapping from scan name to a two-dimensional boolean mask with shape `(len(dev_values), len(freqs))`. True keeps a cell. Omitted scans start all selected. Supply `min_distance` as a finite nonnegative distance in the normalized joint coordinates. Do not use the outlier flag as an automatic rejection rule.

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
selection = make_cross_selection_state(inputs, regions=reviewed_regions, min_distance=min_distance)
filtered = analyze_cross_selection(inputs, selection)
fit_fluxs = filtered.fluxs[filtered.point_mask]
fit_freqs = filtered.freqs[filtered.point_mask]
```

If the region or distance changes the fit inputs, run J4 and J5 again with `fit_fluxs` and `fit_freqs` in place of the unfiltered cloud. Use the new search result and the same filtered observations for the overlay. An empty selection is valid but leaves nothing to fit.

### Export the accepted fit

Pass the accepted GHz parameters, all spectra in the current collection order, and the output path to [`export_fluxdep_fit`](../../gui/app/fluxdep/core.py). Use the `FluxdepSpectrum` values kept in the v3 session, including unaligned spectra: their flux-jump marks can separate aligned scans. The [Notebook](../../../../notebook_md/analysis/fluxdep_fit.md) calls the same exporter. Neither file-only export nor optional global writeback appends to the ledger.

```python fragment
from pathlib import Path

from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit

receipt = export_fluxdep_fit(Path("Q1.json"), result.params, session.spectrums)
```

## Spectrum projection

[`analysis.fluxdep.native.project_native_spectrum`](native.py) takes a loaded `Container` and explicit `variable` and `device_axis` keywords. The variable must be a two-dimensional complex array. Its two real one-dimensional axes must be nonempty and match its shape; even complex axes with zero imaginary parts are rejected. The frequency unit must be Hz, kHz, MHz, or GHz. The function returns MHz and leaves the device unit unchanged. It does not read files or infer the variable, axis, or instrument. Invalid choices list all variables and their axes and units.

[`analysis.fluxdep.native.project_labber_spectrum`](native.py) takes `LabberData` and returns the same device-major `NativeSpectrum`, with MHz and device unit `"native"`. Labber's default order is frequency-major, with the device as its inner axis. Pass `transpose=True` for legacy files with the two axes exchanged. The signal grid must be two-dimensional and match both axis lengths in the selected order. Stacked logs are not a single spectrum. `analysis.spectrum` owns [`SpectrumData` and `format_rawdata`](../spectrum.py): the latter converts Hz to GHz and reverses descending axes together with their signal rows or columns.

## Alignment and point pickers

The same numerical rules serve scripts, Notebook, and Qt. Qt adapters translate events and draw in their own containers.

- [`line_state`](line_state.py) owns the Qt-free line positions, read-only inputs, folding of initial lines, moves and swaps, mirror loss, and auto-alignment candidates. `require_distinct_lines` rejects nonfinite or coincident positions. `analyze_flux_pick` uses that rule and returns a device-axis period equal to twice the absolute line spacing, without changing inputs. The 1% minimum spacing applies only to pointer drags, not to the result. This state does not track the active line gesture, preview, or Figure.
- [`line_picker.TwoLinePicker`](line_picker.py) is the Notebook Matplotlib picker. [`gui.app.measure.flux_pick_frontend`](../../gui/app/measure/flux_pick_frontend.py) borrows its local artists and timer and calls `show_state` to redraw committed state. `onetone=True` changes the main background to dip depth, not the projection used for alignment and mirror loss.
- [`onetone`](onetone.py) finds the frequency of maximum dispersion, smooths its slice, and detects peaks. `OneToneInputs` captures the spectrum and read-only preprocessing; `OneTonePickState` stores the threshold and complete index set. `analyze_onetone_pick` validates indices and allows an empty selection. It returns native device/GHz points without sorting or calibrating them. The app's `gui.app.fluxdep.services.alignment.PointsService` sorts the native points before publishing them. Filter and Search project those points through the current alignment.
- [`twotone_detect`](twotone_detect.py) captures the read-only inputs and calculates the [TwoTone 自動採點](#twotone-自動採點).
- [`twotone`](twotone.py) owns detached mask transitions and validates detector settings and tools. `make_twotone_state` starts with all cells selected and the brush in Erase mode. Detection and merging run on the full spectrum before the mask filters the points. A settings edit leaves the mask intact. `analyze_twotone_pick` returns a `TwoTonePickResult` with only native device values and GHz, sorted by device. `project_twotone_pick` exposes the full detection, the visible points, and counts of hidden points and erased cells. Use `project_twotone_detection(detection, state)` to project an already computed detection for the same settings and spectrum without rerunning it.
- [`processing`](processing.py) owns real projection and normalization, downsampling, and mirror difference. `onetone_background` computes dip depth as the largest smoothed magnitude minus each smoothed sample and supplies percentile color limits. Resonator dips draw dark under `gray_r`. The Qt spectrum preview, `TwoLinePicker`, and the [OneTone pick and spectrum renderers](../../plotting/fluxdep/README.md#picker-and-spectrum-renderers) use this function. Keeping it in analysis lets the picker use it without importing plotting.

## Per-spectrum calibration

[`models.SpectrumResult`](models.py) pairs a raw `SpectrumData` and a `PointsData` with the scan's affine map: reduced flux equals `offset + device_value / period`. The period is signed and nonzero; J2 returns a positive span for the dataset alignment. `device` and `unit` give the instrument identity and axis unit. Optional `device_snapshot` entries hold fixed acquisition scalars and units, not additional terms to add to that map. `models.spectrum_device_value_at_flux(spectrum, flux=0.5)` uses this map to find the half-flux device value in the stored axis unit. It rejects a zero period or nonfinite coordinates, period or result.

## 從多張譜推導 flux frame

[`derive_flux_frame`](flux_frame.py) 接受已對齊的譜，依傳入的順序處理，不讀取檔案或 fit。
呼叫端用每張譜的 half、period、掃描儀器、原生單位與 acquisition snapshot 建立 `FrameScan`。
先按所有已載入譜的 flux jump 標記切段，再把段號交給已對齊的譜。

```python
from zcu_tools.analysis.fluxdep.flux_frame import FrameScan, derive_flux_frame

derived = derive_flux_frame([
    FrameScan("A", "coil", "mA", 1.0, 10.0, {"local": {"value": 0.2, "unit": "V"}}, 0),
    FrameScan("B", "local", "V", 0.1, 1.0, {"coil": {"value": 0.0, "unit": "mA"}}, 0),
])
```

`DerivedFluxFrame.frame` 給出最後一張進入方程的譜所定的 offset（0 到 0.5 Φ0）與帶號 period。
上例得到 0.4 Φ0、coil −10 mA/Φ0、local +1 V/Φ0。
`derived.relative_direction("coil", "local")` 回傳 −1；同方向回傳 1。
只要所有自洽解都給出相同的相對方向，即使兩台各自的方向不唯一，仍能定出這一對的方向。
成對方向不唯一或整組靠猜時，回傳 `None`。

`derived.warnings` 記錄猜測的方向或 snapshot 缺漏。多儀器時，`snapshot=None` 的譜只提供
period 與軸單位。若每張都沒有 snapshot，取最後一張的 half 並猜相對方向為正。
有 snapshot 但缺某台參與的固定儀器時，取 0 並指名譜與儀器。被掃儀器只取掃描軸的 half 與單位。
未記錄單位與任何單位相容；有記錄的單位不符時報錯，不換算。

## Checkpoints

[`resources.fluxdep_session_file`](../../resources/fluxdep_session_file.py) reads and writes [spectrums v3](../../../../docs/storage-format-history/fluxdep-spectrums-v3.md). Build a `FluxdepSession` from arrays with or without analysis results. Open does not synthesize missing steps or open source files. Save refuses an existing path unless you pass `replace=True`. This analysis file is separate from the canonical [Experiment Data File](../../datafile/README.md).

## Database search

[`search.search_database`](search.py) reads a precomputed fluxonium HDF5 database and uses exact search with lower-bound pruning. Its `DatabaseSearchResult` carries the best scaled EJ/EC/EL in GHz, score, per-entry distances and scales, inputs, and predicted frequencies. A pruned entry retains its distance lower bound and a NaN scale.

The result includes `transition_indices`, absolute GHz `residuals`, and an `outlier_mask`. `quality` reports mean residual, outlier count and threshold, plus each compiled transition's count, mean and maximum. Ties go to the first compiled transition. Unused transitions stay in order with mean and maximum set to `None`. An outlier has a residual strictly greater than three times the mean; all-zero residuals give no outliers.

Pass `SearchExecution(cancel_requested=...)` to supply a worker-safe predicate. A true result at a checkpoint raises `SearchCancelled` without a partial result. An in-flight HDF5 or Numba call can delay the checkpoint; there is no fixed delay guarantee. Separately, a `KeyboardInterrupt` during exact scanning can return the best candidate so far with a warning.

[`gui.app.fluxdep.database.read_fluxdep_database_info`](../../gui/app/fluxdep/database.py) owns metadata reads. It returns parameter ranges and energy table dimensions without loading energy values. `gui.app.fluxdep.services.fit` uses it for input validation. The direct HDF5 operations for the numerical search database in `analysis.fluxdep.search` remain boundary debt, not part of the generic datafile contract. See [ADR-0080〈獨立性〉](../../../../docs/adr/0080-datafile-generic-container.md#獨立性) and [ADR-0072〈模組定位〉](../../../../docs/adr/0072-module-boundaries.md#模組定位).

## Transition and model inputs

[`models`](models.py) owns `TransitionDict`, `energy2linearform(energies, transitions)`, and `energy2transition(energies, transitions)`. Both functions take an energy array shaped `(N_flux, M_levels)` and transition definitions. The first returns linear scale coefficients `(B, C)`. The second returns transition frequencies in GHz and their labels. Both and `search_models.compile_transitions` share `validate_transition_frequencies`: nonempty sideband categories require `r_f`, and nonempty mirror categories require `sample_f`, even when `r_f` is set. Empty categories require neither.

[`search_models`](search_models.py) compiles transitions; [`search_njit`](search_njit.py) runs the numerical search. `transition_requires_levels` checks category syntax and tells you if you need the DB level count. Nonempty pairs and dynamic categories, even empty ones, need it. Empty base categories and an empty mapping do not. `validate_transition_levels` follows the compiler's category order. It rejects unknown categories, dynamic orders outside `2..M-1`, and level indices outside `0..M-1`.

`count_max_evals` computes the simulation's required level count from nonempty pair maxima plus one and dynamic orders plus one. Empty categories don't increase it. `models.fit_model_energies` uses that count with a minimum of 15 levels for both script and GUI overlays. The physical solver belongs to `simulate.fluxonium`. Notebook [`fit_spectrum`](../../notebook/analysis/fluxdep/README.md) owns least-squares fitting and also uses `count_max_evals`.

## Cross-spectrum filtering

[`cross_selection`](cross_selection.py) keeps a region on each raw device × GHz grid. A stroke edits cells whose centers fall within its radius after mapping the grid through the current alignment and normalizing by joint bounds. `select_points` looks up each point's nearest native cell on each axis, then downsamples the eligible points together in normalized flux/GHz. Thinning uses spectrum names so reordering the collection does not change which points are kept. The returned masks follow the input order. Changing points or alignment does not change the region. `project_cross_selection` compares the same current point cloud under two selections for Show changes, including Undo. Equal coordinates do not merge point identities.

[`stroke`](stroke.py) 判斷格點或點雲到筆畫線段的最近距離。先以各軸的跨度正規化，再把距離不超過筆刷半徑的點納入。單點筆畫是圓；半徑為零時，只影響筆畫上的點。OneTone 門檻、筆刷半徑與跨譜 Min distance 都接受有限非負值。TwoTone 偵測器仍依各來源的檢定格數決定 NFA 上限。

## Script export

[`gui.app.fluxdep.core.export_fluxdep_fit`](../../gui/app/fluxdep/core.py) writes the predictor to the requested path. It projects aligned scans to [`FrameScan`](flux_frame.py) and passes them to `derive_flux_frame`. That function derives the offset and signed periods without file I/O, honors flux jumps, checks used units, and reports direction and snapshot warnings. Pass an `ExportTarget` and lab planner to also update the selected global component. The receipt includes the frame, the spectra used, component period changes and all warnings. The exporter does not check GUI freshness or choose a fit. See [ADR-0072](../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner) for the app boundary.

## Component period writeback

[`plan_period_writeback(existing, derived)`](flux_frame.py) takes stored signed periods by device and a `DerivedFluxFrame`. It keeps existing directions and uses the first shared device with a resolved relative direction to sign each new period. If there are prior periods but no such anchor, it writes positive and warns. With no prior periods, it keeps the signs selected for the predictor, even when some directions are ambiguous. The data may rule out all-positive signs. Export still presents the derivation warnings. Only an entirely guessed frame (no consistent solution or no snapshots for multiple devices) defaults to all positive periods and adds a writeback warning. The function neither reads files nor compares units or changes the offset. The lab planner maps the calculated periods to its component schema paths. See [ADR-0082](../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開) for the defaults and conflict policy.

## Frontend boundaries

Search returns numerical evidence for one run, not an accept/reject decision. `gui.app.fluxdep.services.fit` preserves the recorded quality and original search cloud. The [Fluxdep app](../../gui/app/fluxdep/README.md) owns picker sessions, publication and downstream invalidation. In Measure, `gui.app.measure.flux_pick_frontend.FluxPickFrontend` uses the same rules for preview and the second click that places the line. Button release does not commit in that frontend. The Measure app service owns committed state and the operation.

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

### TwoTone 把跨 trace 的相關視為訊號

**規則。** TwoTone 偵測器假設不同 trace 的雜訊互相獨立。跨 trace 的相關一律算訊號，即使那不是要找的線。來源 2 因此把相干窗格的 κ 固定為 1，不抽背景格校準 κ，也不從雜訊估計中排除線。S 的雜訊底另行估計，不用來校準 κ。

**例子。** R32 的固定頻率 spur 跨越多條 trace，可以在 S 上得高分。要不要把它留作擬合點，由選區決定，不靠調大 κ 壓掉它。

**邊界。** 這是 TwoTone 偵測器的長期規則，不延伸到其他量測。若要把跨 trace 的相關當成雜訊，先重新請使用者裁定。

**否決的選項。**

- 不排除線但照常校準 κ，會把相干訊號併入雜訊。R32 在比較實驗中的相鄰 trace 相關約為 0.024，累加 33 條時窗格功率約膨脹到 1.8 倍。
- 借來源 1 的峰來抽無線背景，會讓來源 2 的 κ 隨來源 1 的參數變動。舊流程將峰足跡左右各擴 6 個 bin，未遮格不足 25% 又改回從全譜抽樣。

**依據。** 使用者 2026-12-13 裁定。見[逐 trace 白化與分段快取](../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#來源-2-累加前需要哪一種尺度)。

### TwoTone 先白化再共用訊號

**規則。** 為了讓兩個來源共用雜訊尺度，偵測器逐 trace 做零相位 AR(2)，再做 SG 平滑、減截斷滑動中位數，最後逐 trace 做 IQ 白化。它不遮罩線、不跨 trace 平滑估計值，也不扣背景點 E。來源 2 要累加弱線，所以先做 Gaussian 平滑，再除以整張譜的實測雜訊幅度，最後 clip。它不逐 trace 正規化。

**例子。** 調來源 1 的 NFA 不會改變 S 或來源 2 的候選點。調來源 2 的 Gaussian σ 會改變 S，但不會改變共用的 |z| 或來源 1 的點。

**邊界。** 這是 TwoTone 偵測器的長期規則。若實測顯示白化或雜訊尺度失效，先分開核對弱線命中和假點，再請使用者裁定是否改流程。

**否決的選項。** 以下數字來自以 `191467b67` 為基線的離線原型比較。各組輸入與對照見[討論紀錄](../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#否決的選項與理由)。

- AR(1) 留下 lag 2–5 的相關 0.05–0.12，拿掉逐 trace 正規化後，R22 的明暗帶指標約為舊流程的兩倍。
- 只在沿頻率白化時遮罩線，合成譜的命中差距不到 1.5 個百分點，最高相關組的弱線反而多漏 1.3 ± 0.2 個百分點。
- 沿頻率白化與 IQ 白化都改用眾數估計，讓合成密線組在寬線區內命中的較強注入點從 760 降到 695 個（共 999 個）。
- 用相鄰 5 條 trace 平滑估計值，在單列雜訊加倍的合成譜上讓該列出現 20–62 個假點；不平滑時為 0。
- 在白化後保留 E，只多扣不到 0.3 個雜訊單位，移除後看不出損失。
- 拿掉來源 2 的 clip，點數增加 5–26%，比較實驗中 R32 的明暗帶指標從 0.113 升到 0.313。

**依據。** 使用者 2026-12-13 裁定。見[逐 trace 白化與分段快取](../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md)。
