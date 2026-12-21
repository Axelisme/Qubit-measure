**讀者：** lab-author、framework-dev、agent。用腳本把 fluxonium 頻譜對齊、拾點、擬合並檢查，再選擇是否匯出。

# `zcu_tools.analysis.fluxdep`

## Quick start: fit a fluxonium spectrum in a script

把範例放在同一支腳本。先建一次集合，對每張譜跑 J1–J3，再存 checkpoint 和搜尋。需要頻譜檔、裝置名稱、兩條對齊線、拾點門檻，以及已生成的 [fluxonium 資料庫](../../notebook/analysis/fluxdep/README.md#資料庫產生scriptsgenerate_fluxonium_samplepy)。檢查 fit 後可[匯出 predictor](#export-the-accepted-fit)，不必寫回正式參數。

```python
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.resources.fluxdep_session_file import FluxdepSession

session = FluxdepSession(spectrums={})
spectrums: dict[str, SpectrumResult] = {}
```

### J1: Read and project the spectrum

把 `path` 設為量測檔路徑。Native 檔請按檔內實際名稱填 `variable` 與 `device_axis`。[Datafile 的 `read_spectrum_source` 格式判別](../../datafile/README.md#labber) 依檔頭開 Native 或 Labber 檔；[投影](#spectrum-projection)之後再排列軸與移除缺測 trace。這裡每個 trace 是同一裝置值的一次掃頻。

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

任何一個頻點為 NaN 時整條 trace 不參加選點；刪掉中間一列後，兩側存活的列會當成相鄰。[`drop_nan_traces`](../spectrum.py) 在形狀不符、剩下少於兩條 trace 或保留值含無窮時拋出 `ValueError`。原始資料仍可隨工作檔保存。

### J2: Align the half- and integer-flux lines

`half`、`integer` 用原裝置單位，輸入至少兩條 trace 和兩個頻點。傳確認過的線位，不能重合。

```python
from zcu_tools.analysis.fluxdep.line_state import FluxPickInputs, FluxPickState, analyze_flux_pick

inputs = FluxPickInputs(signals, dev_values, freqs_ghz)
line_state = FluxPickState(flux_half=half, flux_int=integer)
alignment = analyze_flux_pick(inputs, line_state)
```

### J3: Pick points and checkpoint the aligned spectrum

OneTone 傳 prominence `threshold`；TwoTone 用下方另一段。兩者都回傳成對的原生裝置值與 GHz，不把裝置值當 normalized flux。

```python
from zcu_tools.analysis.fluxdep.onetone import OneToneInputs, analyze_onetone_pick, pick_onetone_state

one = OneToneInputs(inputs)
picked = analyze_onetone_pick(one, pick_onetone_state(one, threshold))
point_devs, point_freqs_ghz = picked.dev_values, picked.freqs
spectrum_type = "OneTone"
```

#### TwoTone 自動採點

輸入須是有限複數 IQ、device-major，頻率用等距 GHz。[偵測器](twotone_detect.py) 的來源 1 在單條 trace 的 |z| 找峰；來源 2 用不同斜率的局部窗沿相鄰 trace 累加複數訊號，取最佳分數 S 找弱線。兩者共用[逐 trace 白化訊號](#twotone-先白化再共用訊號)。固定頻率的 spur 也可能通過，因為[跨 trace 的相關視為訊號](#twotone-把跨-trace-的相關視為訊號)，須看譜和選區。

各來源獨立以檢定數計算峰高門檻。NFA 預設 1，是純雜訊下的名目誤報預算，並不保證有幾個假點；調大會放寬門檻，有檢定格時不能超過檢定數。視窗及斜率的參數單位見 [`TwoToneDetectorParams`](twotone_detect.py)。訊號視窗太窄、沒有可搜尋內區或來源 2 缺可估雜訊時，沒有點不代表沒有譜線。要區分原始候選與去重後的點，讀 [`TwoToneDetection`](twotone_detect.py) 的 candidate 和 points 欄位。

```python
from zcu_tools.analysis.fluxdep.twotone_detect import (
    TwoToneInputs,
    default_twotone_params,
    detect_twotone,
)

two = TwoToneInputs(inputs)
detected = detect_twotone(two, default_twotone_params(two))
point_devs, point_freqs_ghz = detected.points
spectrum_type = "TwoTone"
```

重用同一個 `TwoToneInputs` 就能在調參時沿用未變的階段。只看前處理或只看來源 2 的圖時，分別用 [`twotone_signal`、`twotone_source2_scan`](twotone_detect.py)。來源 1 的峰可遮蔽同區域的來源 2 候選，即使最終因寬度或間距被淘汰。去重先保留來源 1，手動選區在兩個來源合併後才生效。

#### Write the checkpoint

用來源完整路徑當 key，`device` 填實際儀器名。工作檔保留原陣列；另建用於搜尋與疊圖的 [`SpectrumResult`](#per-spectrum-calibration)。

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

加完所有掃描後才寫檔。還沒做的步驟可以不填 alignment 或 points；[工作檔契約](#checkpoints)說明覆寫和重開規則。

```python
from zcu_tools.resources.fluxdep_session_file import load_fluxdep_session, save_fluxdep_session

save_fluxdep_session(checkpoint, session)  # checkpoint is a path string
reopened = load_fluxdep_session(checkpoint)
```

### J4: Search the database

用 `spectrum_points` 將 J3 的點按譜分組，保留每張譜的 trace 間距與頻率窗。使用已建的 `database` 路徑和 GHz bounds。最小例子只填 0→1；可先用未篩點的譜跑一遍。

```python
import numpy as np
from zcu_tools.analysis.fluxdep.search import ParamBounds, search_database, spectrum_points

transitions = {"transitions": [(0, 1)]}
bounds = ParamBounds(EJ=ej_range, EC=ec_range, EL=el_range)
result = search_database(spectrum_points(spectrums), database, transitions, bounds)
```

### J5: Inspect the fit

準備要畫的 flux 網格。`result.fluxs` 和 `result.freqs` 保留原順序和未折疊座標，可直接畫[疊圖](../../plotting/fluxdep/README.md#fit-overlay)。[搜尋診斷圖](../../plotting/fluxdep/README.md#search-diagnostics)顯示解釋的點和粗搜分數。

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

用疊線、`result.explained` 和原頻譜一起核對。沒被解釋的點可能屬於未填的躍遷，不一定要擦掉。

### J6: Filter points and refit

對有點的譜建立 native grid。填 `reviewed_regions`，每個布林 mask 以 device × GHz 軸排列，True 保留，省略的譜全選。[`select_points`](cross_selection.py) 以每個點最近的原生格點查遮罩，保留遮罩內的所有點，回傳的遮罩依輸入譜和點的順序排列。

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

選區改變時，用新遮罩重跑 J4，再用新結果重畫 J5。空選區合法，但沒有資料可供擬合。

### Export the accepted fit

人工接受後，將輸出路徑、GHz 的擬合參數及按目前工作檔順序排列的完整 `FluxdepSpectrum` 集合交匯出器。未對齊的譜也保留，因為其 flux jump 標記可能切開兩張已對齊的譜。這裡使用 [J3 重開的工作檔](#write-the-checkpoint)與已接受的搜尋結果：

```python fragment
from pathlib import Path

from zcu_tools.gui.app.fluxdep.core import export_fluxdep_fit

receipt = export_fluxdep_fit(Path("Q1.json"), result.params, reopened.spectrums)
```

要另更新元件，依 [`export_fluxdep_fit` 的契約](../../gui/app/fluxdep/README.md#export_fluxdep_fit)傳入寫回目標及 lab planner。[Fluxdep Notebook](../../../../notebook_md/analysis/fluxdep_fit.md)示範兩種用法。

## Spectrum projection

| 檔案讀出型別 | 入口 |
| --- | --- |
| Native `Container` | [`project_native_spectrum`](native.py) 要求明填 complex 2D variable 與裝置軸。兩軸須是非空實數 1D 陣列，形狀匹配；頻率只收 Hz、kHz、MHz 或 GHz。 |
| `LabberData` | [`project_labber_spectrum`](native.py) 預設原譜是頻率在外、裝置在內；僅舊檔交換兩軸時用 `transpose=True`，不接受 stacked logs 當成單張譜。 |

兩者都回傳 device-major `NativeSpectrum`，頻率 MHz；Native 保留裝置單位，Labber 用 `native`。它們不讀檔、不猜軸。[`analysis.spectrum`](../spectrum.py) 定義共用 `SpectrumData`；其 `format_rawdata` 將 Hz 轉 GHz，遞減軸會連訊號同時反轉。

## Alignment and point pickers

| 工作 | 入口與界線 |
| --- | --- |
| 對齊 half／integer | [`line_state.analyze_flux_pick`](line_state.py) 給兩線距離兩倍的正週期，拒絕非有限或重合線；拖曳的最小距離不限制結果。Notebook 用 [`TwoLinePicker`](line_picker.py) 管手勢和圖。 |
| 多張圖共用一個對稱點 | [`line_state.find_common_mirror_position`](line_state.py) 對每個位置分別算各圖的鏡射差再等權平均。缺任一側的資料、最小值不明顯或落在搜尋邊緣時回傳 None。單張圖用 `find_best_mirror_position`，比較方式見[Auto Align 一律用複數 IQ](#auto-align-一律用複數-iq)；沒有有效比較時回傳原位置。 |
| OneTone 拾點 | [`onetone`](onetone.py) 沿最大 dispersion 的取樣頻率找點；接受空選區，不代做 flux 校準。`processing.onetone_background` 只改底圖 dip depth，不改 mirror loss。 |
| TwoTone 選區 | [`twotone`](twotone.py) 初始保留全譜；改 detector settings 不重設遮罩。`BrushStroke` 以兩軸原生半徑編輯遮罩，大小與模式由前端保管。`project_twotone_detection` 可用同一譜和設定下已算好的 detection 重新篩選，不必再偵測。 |
| 跨譜篩選 | [`cross_selection`](cross_selection.py) 遮罩跟著原始 grid，不因校準或點更新而移動。筆刷用校準後的 flux/GHz 半徑，筆刷和填滿操作只改傳入名稱的譜。相同座標不合併點的身分。 |

## Per-spectrum calibration

[`SpectrumResult`](models.py) 用 `offset + device_value / period` 投影該譜的點，period 帶符號且非零。J2 的正週期只是該譜的 alignment 結果。Device snapshot 的其他純量不是這個映射的加項。`spectrum_device_value_at_flux` 用該映射求目標 flux 對應的原生值。不要把這個逐譜校準與[多 device Component flux frame](../README.md#多-device-flux-座標)混用。

## 推導 predictor flux frame

[`derive_flux_frame`](flux_frame.py) 按傳入順序處理已對齊譜，並推導整批共同的 signed periods 與 predictor offset。呼叫端依全部譜的 flux jump 標記分段，再用各張已對齊譜的 half、period、儀器、原生單位與 acquisition snapshot 建立 `FrameScan`。函式不讀 fit 或檔案。

```python
from zcu_tools.analysis.fluxdep.flux_frame import FrameScan, derive_flux_frame

derived = derive_flux_frame([
    FrameScan("A", "coil", "mA", 1.0, 10.0, {"local": {"value": 0.2, "unit": "V"}}, 0),
    FrameScan("B", "local", "V", 0.1, 1.0, {"coil": {"value": 0.0, "unit": "mA"}}, 0),
])
assert derived.relative_direction("coil", "local") == -1
```

同段的兩張譜約束出 0.4 Φ₀、coil −10 mA/Φ₀ 及 local +1 V/Φ₀。即使單台方向不唯一，一對儀器在所有自洽解裡相對方向相同，仍可定出該對的相對方向。結果的 warnings 區分缺快照、方向不確定與無自洽解。最後一張參與方程的譜決定 offset，約化到 0–0.5 Φ₀。方程容差、約化時何時翻號，以及整份快照缺失和個別值缺失如何分別處理，見 [`derive_flux_frame` 的 docstring](flux_frame.py)。

## 規劃 component period

[`plan_period_writeback`](flux_frame.py) 把結果換算到 component 已有的方向，回傳需要更新的 period 及警告，不碰 I/O。方向裁定與例外見 [ADR-0082〈量測 writeback 與獨立分析匯出〉](../../../../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)；參照順序、無效輸入和回傳單位見 docstring。

## Checkpoints

[`resources.fluxdep_session_file`](../../resources/fluxdep_session_file.py) 讀寫 [spectrums v3 工作檔](../../../../docs/storage-format-history/fluxdep-spectrums-v3.md)。重開不會讀原始譜或補做缺少的分析。Save 除非傳 `replace=True` 否則拒絕覆寫；工作檔不是量測正本。

## Database search

[`search_database`](search.py) 先為每筆可行的資料庫參數掃共同尺度，再用全部的點重算領先候選。粗搜已用全部的點時不重算。用 [Cauchy 微調](#refine-a-starting-estimate) 更新分數最高的三組相異候選。分數是模型解釋的 flux 長度扣掉碰巧量後的總和；沒解釋的點不倒扣。所有填入的躍遷用相同規則。

回傳微調後的參數、分數、解釋的點數和每條躍遷的點數。第二名至少有一個參數與第一名相差 5%；沒有就回傳 `None`。`entry_params` 與 `entry_scores` 保留每筆粗搜的最佳尺度參數與分數。不可行的資料庫列是 NaN。

沒有點、bounds 內沒有候選、或沒有模型能解釋資料時，搜尋報錯，不回傳 fit。可傳 `SearchExecution(cancel_requested=...)`，在掃描批次之間及微調重算能譜前檢查。取消拋 `SearchCancelled`；`KeyboardInterrupt` 直接傳出。兩者都不回傳部分結果。

[資料庫 metadata](../../gui/app/fluxdep/database.py) 不需讀能量陣列。數值搜尋直接使用 HDF5 的既有邊界債務見 [ADR-0080〈獨立性〉](../../../../docs/adr/0080-datafile-generic-container.md#獨立性)。

## Refine a starting estimate

[`spectrum_points`](search.py) 把各張譜的選點分開保留。傳入 `SpectrumResult` mapping 和串接後的選點遮罩，或省略遮罩以使用全部拾點。頻率窗取自原始掃描，點權重用相鄰 trace 的絕對 flux 間距中位數。這樣，同樣長度的曲線不會只因掃得密就多得分。

[`refine_params`](search.py) 從指定的 `(EJ, EC, EL)` 出發，在 bounds 內微調。每個點歸給 50 MHz 內最近、走向相容的線。每條線的加權得分先扣掉在掃描頻率窗內碰巧命中的基準和不確定度。只有淨分大於零的線算解釋了點，沒有歸屬的點不倒扣。

每輪以 Cauchy loss 微調前重新歸點，只用被解釋的點。若該輪用完 least squares 評估次數，沿用當時的參數繼續。少於 10 點時停止微調。回傳最後的參數和重新計算的淨分總和（Φ/Φ0）。取消或 `KeyboardInterrupt` 不回傳部分結果。[Notebook 微調入口](../../notebook/analysis/fluxdep/README.md#能譜搜尋與微調)只取參數。

## Transition and model inputs

[`TransitionDict`、`energy2linearform` 與 `energy2transition`](models.py) 共用躍遷定義。Levels 由 0 起算，pairs 是 (i, j)。能譜陣列按 (flux, level) 排列，能量和頻率均為 GHz。非空 sideband 要有讀出頻率 `r_f`，非空 mirror 要有取樣頻率 `sample_f`；mirror sideband 要兩者。動態多光子 key 的 n 從 2 到可用能階數減一，未知類別或超出 level 範圍由 [`search_models`](search_models.py) 拒絕。躍遷頻率形式為 `|a B + C|`，`a` 是 `(EJ, EC, EL)` 的共同尺度，能階差 `B` 隨它同倍縮放；固定頻率項 `C` 不縮放。因此搜尋可變更尺度而不用重新對角化。要畫疊線，`fit_model_energies` 先求所需能階的能量，再由 renderer 使用同一躍遷定義。

## 前端與檔案邊界

[Fluxdep GUI](../../gui/app/fluxdep/README.md) 管理 picker、確認與下游結果失效時機。[Notebook fluxdep](../../notebook/analysis/fluxdep/README.md) 提供獨立的互動入口與 least-squares 微調。[ADR-0072〈分析 app 的輸出與寫回〉](../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回) 劃分 core 匯出、前端與數值模組；[ADR-0075〈L3 跨實驗整合分析〉](../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析) 說明腳本為何直接呼叫分析庫。數值結果不代表操作者已接受 fit。

## 決策

### Auto Align 一律用複數 IQ

**規則。** 單張圖的 Auto Align 與 mirror loss 直接比較對稱點兩側的複數 IQ，取差的絕對值平均，不扣背景、不平滑、不正規化。Magnitude only 只換上方的圖。所有使用這個 picker 的 One-tone、Two-tone 與 Mux 入口、Fluxdep GUI 和 Notebook 都照這條，否則同一個開關在不同實驗會有不同意義。背景隨 bias 漂移時，結果可能偏向掃描邊緣。多張圖共用一個對稱點的 `find_common_mirror_position` 不在此限。

**依據。** 使用者 2026-12-21 裁定，長期有效。

### TwoTone 偵測不迭代

**規則。** 偵測器各步用固定趟數的計算，例如累加、卷積、閉式解或一次動態規劃。不反覆重算直到收斂。離線誤報校準不受此限。偵測可能用於對速度有要求的 liveplot。

**依據。** 使用者 2026-12-07 裁定。見 [TwoTone 線訊號討論中否決迭代的理由](../../../../docs/discussions/2026-12-08-twotone-line-signal-complex.md#否決的選項與理由)。

### TwoTone 線訊號保持複數

見使用者 2026-12-08 裁定的 [TwoTone 線訊號保持複數，不投影到單一方向](../../../../docs/discussions/2026-12-08-twotone-line-signal-complex.md#結論)。

### TwoTone 抓可見曲線，不決定擬合用點

**規則。** 取點的目標是抓出譜上每條肉眼可見的曲線，包括弱線和因 flux jump 而錯位的線段。偵測器不因為某段錯位就排除它。哪些點要用於擬合，由 J6 的選點與後續 fit 決定。

**依據。** 使用者 2026-12-07 裁定。

### TwoTone 線寬與帶通視窗用 MHz

**規則。** 最大半高全寬和帶通上下限在偵測器介面及 J3 設定上用 MHz；內部依頻率步進換成取樣點。線寬通常與驅動強度有關，介面用 MHz 比較直觀。

**依據。** 使用者 2026-12-08 裁定線寬單位、2026-12-09 裁定帶通介面單位。當時的單位取捨見 [TwoTone 第二個來源討論〈預設值〉（歷史紀錄）](../../../../docs/discussions/2026-12-09-twotone-source2-pipeline.md#預設值)。

### TwoTone 按訊號處理、來源 1、來源 2 分組

**規則。** 偵測器介面和 J3 設定都把共用訊號處理、來源 1 的 `find_peaks` 找點、來源 2 的設定分開。合併和顯示另有各自的設定，不混入這三組。

**依據。** 使用者 2026-12-08 裁定三組。當時的三組見 [TwoTone 第二個來源討論〈預設值〉（歷史紀錄）](../../../../docs/discussions/2026-12-09-twotone-source2-pipeline.md#預設值)。

### TwoTone 最大半高全寬可調

**規則。** 最大半高全寬是使用者可調的分析參數。局部大功率細掃的寬線可以超出預設上限；調高上限後，寬線仍能通過線寬條件，不必為這類譜放寬預設值。

**依據。** 使用者 2026-12-08 裁定。

### TwoTone 不輸出頻率邊緣的點

**規則。** 兩個來源在頻率兩端各一個 Savitzky–Golay（SG）視窗的點數內不輸出點。排除寬度跟著視窗變，不另設參數。來源 2 的相干掃描不納入這些格子。這避免邊緣效應製造假點，也會捨棄落在這個範圍內的真線。

**依據。** 使用者 2026-12-09 裁定不取點，2026-12-11 裁定來源 2 的掃描也排除這些格子。

### TwoTone 偵測不改 J2 共用的訊號函式

**規則。** TwoTone 偵測走自己的訊號處理路徑，不為 J3 改 `cast2real_and_norm`。J2 的對齊工具也用這個函式。

**依據。** 使用者 2026-12-07 裁定。

### TwoTone 寬峰重複取點與 flux 點過密分開處理

**規則。** 偵測器的多次採樣指同一條 trace 上同一個寬峰被取成多點。沿 flux 方向的點過密由 [Search 依 trace 間距加權](#refine-a-starting-estimate)處理，不算偵測器的寬峰重複取點。

**依據。** 使用者 2026-12-07 裁定區分兩種情形，2026-12-17 裁定移除 Filter 的 Min distance。

### TwoTone 偵測器只靠 numba 磁碟快取，不暖機

**規則。** 偵測器的 numba 核心用 `cache=True`，沒有磁碟快取時才在首次用到該核心時編譯。Fluxdep GUI、Notebook 與腳本不在啟動時跑偵測。背景暖機每次啟動都花 CPU，只省下首次等待，且 GUI 暖機對 Notebook 和腳本沒有幫助。改 Python 執行緒池會重做執行緒安排且縮小暖跑餘裕。若冷編譯太慢，先縮短編譯；要改成暖機須重新裁定。

**依據。** 使用者 2026-12-12 裁定。

### TwoTone 把跨 trace 的相關視為訊號

**規則。** 偵測器假設不同 trace 的雜訊互相獨立。跨 trace 的相關算訊號，即使不是要找的線。來源 2 固定相干窗格的 κ 為 1，不抽背景格來校準它；S 的雜訊底獨立估計。校準 κ 會把相干訊號併入雜訊，用來源 1 遮線又會讓 κ 隨來源 1 的選項改變。要把跨 trace 相關改算雜訊須重新裁定，這項規則不延伸到其他量測。

**依據。** 使用者 2026-12-13 裁定。見[逐 trace 白化與分段快取〈來源 2 累加前需要哪一種尺度〉](../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#來源-2-累加前需要哪一種尺度)。

### TwoTone 先白化再共用訊號

**規則。** 為共用雜訊尺度，先逐 trace 做零相位 AR(2)，再做 SG 平滑、減截斷滑動中位數、逐 trace IQ 白化。不遮罩線、不跨 trace 平滑估計值、不扣背景點 E。來源 2 先以 Gaussian 沿頻率平滑，再除以整張譜的實測雜訊幅度，最後限幅，不逐 trace 正規化。這讓來源 1 門檻不影響來源 2，改來源 2 平滑也不改來源 1。若實測顯示白化或雜訊尺度失效，先分別核對弱線命中與假點，再裁定是否改流程。

**依據。** 使用者 2026-12-13 裁定。[逐 trace 白化與分段快取〈否決的選項與理由〉](../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#否決的選項與理由)記載比較：低階白化殘留相關、跨 trace 平滑在高雜訊列製造假點、不限幅加重譜上明暗帶。

### 搜尋不假設譜裡有哪些躍遷

**規則。** [`search_database`](search.py) 只是頻譜搜尋。使用者填的每條線從粗搜到微調都用相同規則。不先用固定幾條線找候選，也不要求使用者把線分成「確定有」和「可能有」，因為兩種做法都要先知道譜的內容。GUI 與 Notebook 共用這項規則。

**依據。** 使用者 2026-12-17 裁定。

### 搜尋按解釋的 flux 長度計分，扣掉碰巧量

**規則。** 離線 50 MHz 內且走向相容的點才得分，越近越高，每個點只歸給一條線。得分乘上所屬譜的 trace 間距；按點數計分會讓掃得密的窄譜壓過寬譜。每條線先扣掉碰巧會蓋到的量與波動，不到零就當作沒填。不另設每條線的最低點數，以免丟掉點少但正確的線。粗搜用總點數的 12.5%，至少 1000 點。計分步驟見 [Refine a starting estimate](#refine-a-starting-estimate)。

**邊界。** 以下數值由實驗選定，不是使用者裁定：判定局部走向用的前後 4 條 trace 與 4 MHz、走向容許差 2 GHz/Φ₀ 加觀測斜率的 15%、尺度格距 0.4%。改動它們時，用已有可信 fit 的真實譜重新驗收，比較 EJ、EC、EL 是否都在該 fit 的 5% 內。

**依據。** 使用者 2026-12-17 裁定。

### 搜尋不分辨 two-photon 的倍數解

**規則。** 填了 two-photon 躍遷時，EJ、EC、EL 同乘兩倍可以畫出相同的線，分數分不開。這是已知限制，搜尋不處理。Search 頁預設不填 two-photon 躍遷。

**依據。** 使用者 2026-12-17 裁定。
