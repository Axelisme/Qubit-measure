# fluxdep 模塊重點文檔

**讀者：** lab-author。通量頻譜的擬合、資料處理與互動標註工具。

`FreqFluxDependVisualizer.plot_sample_points(..., device_name=...)` 接受 record JSONL reader 的 DataFrame，先投影指定裝置的 `devices` 設定，再以 `freq_mhz` 換算 GHz，再由共用 resolver 解析 flux。它不讀檔，也不對舊量測欄位名加 alias。

本模塊提供 Fluxonium 通量依賴光譜（flux-dependent spectrum）的擬合、資料處理、
與互動式標註工具。搭配 [`notebook_md/analysis/fluxdep_fit.md`](../../../../../notebook_md/analysis/fluxdep_fit.md) 使用。

## 模塊結構

```
fluxdep/
├── __init__.py        # 對外 API 匯出
├── fitting.py         # 共用搜尋 + 診斷圖的 Notebook wrapper；least-squares 微調
├── processing.py      # re-export zcu_tools.analysis.fluxdep processing kernel
├── onetone.py         # InteractiveOneTone：onetone 峰值挑點 notebook adapter
├── utils.py           # 繪圖工具（plotly 可視化）
└── interactive/       # matplotlib + ipywidgets 互動式工具
    ├── find_line.py    # InteractiveLines：TwoLinePicker 的 ipywidgets thin adapter
    ├── find_point.py   # InteractiveFindPoints：TwoTone 自動起點與筆刷
    ├── point_select.py # InteractiveSelector：多光譜點選擇/過濾
    └── two_line_picker.py # re-export shared TwoLinePicker kernel
```

共用的 Flux-Dependence Analysis 選點/filtering/line selection/one-tone peak detection
規則位於 `zcu_tools.analysis.fluxdep`（[fluxdep kernel README](../../../analysis/fluxdep/README.md)）。
共用的能譜到躍遷轉換由 [analysis fluxdep models](../../../analysis/fluxdep/README.md) 擁有。
[資料庫搜尋 kernel](../../../analysis/fluxdep/README.md) 與 [診斷圖 builder](../../../plotting/fluxdep/README.md) 供 GUI 和 Notebook 共用。Notebook 這層保留組合入口、fit_spectrum、visualizer 與 ipywidgets shell；
被抽出的互動與 processing API 透過既有 adapter 呼叫 kernel。
measure app 的 `FluxPickState`/plugin 共用數值計算，但 notebook 不建立 measure 的 service session；
`InteractiveLines` 保留既有即時拖曳行為。

## 共用躍遷模型（`analysis.fluxdep.models`）

### `TransitionDict`

`TransitionDict` 由 [`analysis.fluxdep.models`](../../../analysis/fluxdep/README.md) 擁有，`analysis.fluxdep.search_models` 的 transition compilation 使用同一型別。它描述要擬合的躍遷類型，允許 key：

- `transitions`：`E_ji` 直接躍遷
- `blue side` / `red side`：`E_ji ± r_f` 色散旁帶（需 `r_f`）
- `mirror`：`sample_f - E_ji`（需 `sample_f`）
- `mirror blue` / `mirror red`：`sample_f ± r_f ∓ E_ji`
- `transitions{n}` / `mirror{n}`：n-光子躍遷 `E_ji / n`
- 特殊浮點 key：`r_f`（readout 頻率）、`sample_f`（sampling / drive 頻率）

每個躍遷 key 對應到 `list[tuple[int,int]]`，表示 `(i → j)` 能級。

### `energy2linearform(energies, transitions) -> (B, C)`

把能量陣列 `(N_flux, M_levels)` 轉為線性形式 `(B, C)`，
使得躍遷頻率 = `|a * B + C|`，其中 `a` 是整體縮放因子。
**這是資料庫搜索的關鍵技巧**：能量對 `(EJ, EC, EL)` 並非線性，
但在縮放 `a*(EJ, EC, EL)` 下能量線性縮放 `a*E`，所以可快速搜索最佳 `a`。

### `energy2transition(energies, transitions) -> (freqs, names)`

直接計算躍遷頻率與人類可讀標籤，用於繪圖疊加。

`energy2linearform` 與 `energy2transition` 位於 [`analysis.fluxdep.models`](../../../analysis/fluxdep/README.md)。
共用 search kernel 匯入前者，Plotly visualizer 匯入後者，不在此保留轉接。

## 擬合流程（`fitting.py`）

兩階段擬合：

### 1. `search_in_database(fluxs, freqs, datapath, transitions, EJb, ECb, ELb)`

呼叫共用 [`analysis.fluxdep.search_database`](../../../analysis/fluxdep/README.md) 後，以共用 [診斷圖 builder](../../../plotting/fluxdep/README.md) 建立原生 Agg Figure 並以 IPython `display(Image(...))` 顯示 PNG 診斷圖（不依賴 inline formatter 或 widget backend），不依賴 pyplot manager；原 `(params, fig)` 回傳與 `plot=False` 行為維持不變。數值搜尋由 kernel 在預先生成的 Fluxonium 資料庫中執行：

- **資料庫結構**（由 `scripts/generate_fluxonium_sample.py` 產生）：
  - `fluxs`：(N_flux,) 通量點
  - `params`：(N_sample, 3) 的 `(EJ, EC, EL)` 取樣點（Fibonacci lattice 在球面上均勻分布，
    並按 `EJb/ECb/ELb` 立方體做射線相交篩選 → 代表「方向」而非「位置」）
  - `energies`：(N_sample, N_flux, M_levels) 預計算能譜
  - `Ebounds`：(3, 2) 對應 `EJb, ECb, ELb`
- 對每個樣本 `param` 計算線性形式 `(B, C)`，然後在允許的 `a_min, a_max` 區間
  內找最佳縮放 `a`，使 `F(a)=mean_i min_j |freq_i - |a*B_ij + C_ij||` 最小。
- **精確解 + LB-prune**：用 `candidate_breakpoint_search` 精確解（遍歷候選斷點 `a=(±A_i-C_ij)/B_ij`），但**不**掃全部 entry —— 先 `_lower_bound_kernel`（parallel）算每 entry 的 **exact lower bound** `LB = mean_i min_{a∈range} min_j |...|`（`entry_lower_bound`：鬆綁「共用 a」→ 每點各取最佳 a，必 ≤ min_a F(a)，O(N·K²)），按 LB 升冪用 `search_one_entry` full-search、維護 incumbent，`LB > incumbent` 即停（被略過 entry 數學上不可能更好）。**結果與掃全部 entry 的 full exact bit-identical**（真匹配 LB≈0 排最前、incumbent 速降），典型只 full-search 0.1–14% entry。
- 回傳 `(EJ, EC, EL)` 與診斷圖（預測 vs 目標頻率 + 3 個參數的 distance 散點圖；prune 下未搜 entry 的散點用 LB 當距離下界）。
- `n_jobs` 設 LB pass 的 numba 執行緒（`-1`=全核心）。

**效能（profiling，10091-entry DB、300-pt cloud）**：
- **`load_database()` + `_load_database_cached` LRU**（keyed on path+mtime+size）：GUI 對同 DB 重複跑 search，省 cold-read ~0.13s/call。
- **只插值 referenced levels**：`used_levels = unique(tr_pairs)`、remap pairs 到 reduced index 後才 `_apply_interp`（15→~3 level，intermediate 363→73MB，插值 35→8ms，更好並行）。搜尋核心每次都重建 best entry 的 full-level energies 並算出診斷用預測頻率；只有 `plot=True` 時才建圖並顯示。
- **exact LB-prune（演算法層）**：見上，4–15x 且精確。等價測試 `test_prune_is_identical_to_full_exact_scan`（noisy cloud 0 mismatch）+ `test_entry_lower_bound_is_a_valid_floor`。
- `candidate_breakpoint_search` / `eval_dist_bounded` 是精確搜尋核心；近似 fuzzy screen 不屬於 public API。

### 2. `fit_spectrum(fluxs, freqs, init_params, transitions, param_b, maxfun)`

以 `search_in_database` 結果為初值，`scipy.optimize.least_squares`（`soft_l1` loss）
微調。residuals 每次重算 scqubits 能譜，故遠比資料庫搜索慢——資料庫搜索負責定區域，
這裡負責精修。

## 資料處理（`processing.py`）

`processing.py` 是 `zcu_tools.analysis.fluxdep.processing` 的 re-export，保留 notebook 既有 import
路徑；共用 domain 規則不在 notebook adapter 內維護。

- `cast2real_and_norm(signals, use_phase=True, sigma=1, smooth_method="wavelet")`：
  預設減去每列平均（去除 flux-independent background），沿頻率軸做 wavelet smoothing 後取 `|signal|` 並按列 std 歸一化；`smooth_method="gaussian"` 提供 Gaussian smoothing 對照。`use_phase=False` 退回純 magnitude 模式。
- `downsample_points(xs, ys, threshold)`：2D 空間去密集點（同一 x 下的點保留為一組）。
- `diff_mirror(xs, data, center)`：以 `center` 為中心的 1D 鏡像差，用於 `InteractiveLines` 的對稱性評分。

## 互動式工具

全部使用 `matplotlib` + `ipywidgets`，呼叫後會在 notebook 顯示 GUI，
呼叫 `.get_positions()` / `.get_cur_selected()` 拿結果（會自動 finish）。
`InteractiveLines` 的兩條線若重合，`get_positions()` 拒絕結果並保留編輯畫面。
近但不重合的位置可以完成，最小距離只用於拖線。

| 類別 | 用途 | 輸入 | 輸出 |
|---|---|---|---|
| `InteractiveOneTone` | onetone 資料找共振 dip vs flux | `signals, dev_values, freqs, threshold` | `(dev_values, freqs)` 於最大梯度頻率切面 |
| `InteractiveLines` | 拖曳紅（half flux）/藍（integer flux）線做 mA→Φ 定標；ipywidgets adapter 只處理 UI lifecycle，line folding、mirror-loss、auto-align、swap、magnitude-only 的數值規則由 `analysis.fluxdep.line_state` 擁有；`TwoLinePicker` 保留 notebook 的 artist/gesture 行為 | `signals, dev_values, freqs, flux_half?, flux_int?` | `(flux_half, flux_int)` |
| `InteractiveFindPoints` | 從和 GUI 相同的 TwoTone 自動起點開始，整張譜全選 | `signals, dev_values, freqs, params, brush_width` | 依 device 排序的 `(dev_values, freqs)`，頻率為 GHz |
| `InteractiveSelector` | 跨多個 `SpectrumResult` 用筆刷挑選／過濾點。至少傳一張譜；沒有點時仍畫譜的範圍、顯示 0 點並回傳空陣列。 | `spectrums: dict[str, SpectrumResult], selected?, brush_width` | `(fluxs, freqs, mask)` 3-tuple |

Threshold、Brush Width 與 Min distance 用數字格輸入有限非負值，不受滑桿刻度限制。

### TwoTone 自動起點

先執行 `%matplotlib widget`。輸入複數 IQ 譜，列是原生 device 值，欄是等距的 GHz。省略 `params` 即用 GUI 的偵測器預設。
要改 NFA 以外的設定，將 [`TwoToneDetectorParams`](../../../analysis/fluxdep/twotone_detect.py) 傳給建構子。用 `source2.smoothing_sigma_mhz` 設定來源 2 沿頻率累積弱線的 Gaussian 標準差，單位是 MHz。留 `None` 使用兩個頻率 bin。

```python fragment
picker = zf.InteractiveFindPoints(signals, dev_values, freqs)
point_devs, point_freqs_ghz = picker.get_positions()
```

底圖是 \|z\|，透過與 GUI 共用的 [TwoTonePickPlot](../../../plotting/fluxdep/README.md) 呈現。來源 1 的點是橘色，來源 2 是藍色。
兩個 NFA 欄位輸入 x，NFA = 10⁻ˣ。降低 x 會提高預期誤報數並放寬取點門檻。來源沒有檢定格子時，該來源的 NFA 欄位停用。
筆刷預設 Erase。點一下清除附近的點，改成 Select 可刷回。Perform on All 把目前的筆刷操作套用到整張譜。
按 Finish 結束編輯，再用 `get_positions()` 讀出點。改 NFA 不會重設選區。

## 可視化工具（`utils.py`）

`plotly` 建構 figure 的 builder-pattern 類別（每個方法回傳 `self`）：

Sample points 的 caller fallback 使用 `analysis.flux.FluxFrame`，且必須恰有一台儀器，單位與該列 `dev_unit` 相同。

- `FluxDependVisualizer`：基底類別，負責加次要 x 軸（`flux` ↔ `dev_value` 雙軸顯示）。
- `FreqFluxDependVisualizer`：追加
  - `plot_background(spectrums)`：2D 熱圖底圖（多個 spectrum 疊加）
  - `plot_simulation_lines(fluxs, energies, transitions)`：疊加擬合出的躍遷線
  - `plot_points(fluxs, freqs, **kw)` / `plot_sample_points(record_table, *, device_name=..., fallback_frame=None)`：散點；sample points 必須是 v2 RecordTable（`validate_record_table_v2`），flux 由 shared resolver 以 `explicit → row-frame → fallback-frame` precedence 取得，legacy coordinate（如 `calibrated mA`）與 unresolved rows 在繪圖前明確失敗
  - `plot_constant_freq(freq, name)`：水平參考線（例如 readout 頻率）
  - `auto_derive_limits()`：依所有已加入的資料自動決定 x/y 範圍

輔助：`derive_bound(spectrums, convert_fn)` 取 min/max；`add_secondary_xaxis` 加次要 x 軸。

Figure builder 內部把 `self.fig` 視為 concrete `go.Figure`。建構時若 caller 未傳入 figure，就立即建立並儲存具體 figure；Matplotlib path 建圖後用 runtime assert 確認是 `Figure`。不要用 `cast()` 取代這個 invariant。

## 資料庫產生：`scripts/generate_fluxonium_sample.py`

- 輸出 `Database/simulation/fluxonium_all.h5`（或 `_dryrun.h5`）。
- 參數範圍由 `EJb, ECb, ELb` 的立方體定義；樣本以 Fibonacci lattice
  均勻分布於單位球正卦限，再經 `ray_intersects_box` 篩出穿過目標立方體的射線。
- 實際能譜由 `zcu_tools.simulate.fluxonium.calculate_energy_vs_flux` 計算
  （`cutoff=40, evals_count=15, fluxs = linspace(0, 0.5, 120)`），最後靠
  `Φ → 1−Φ` 對稱性把 120 點延伸為 240 點。
- `--dry-run` CLI 旗標會用隨機能量做 schema 測試（不要拿去擬合）。
- 預設 `num_sample=10000`。`search_in_database` 要能讀取此 HDF5 結構（見上節）。

## 常見擴充點

- 新增躍遷類型：同時更新 `energy2linearform` 與 `energy2transition`，
  並確保 `count_max_evals` 能正確從新 key 推出需要的能級數。
- 自訂擬合度量：搜尋的 njit 核心位於 `analysis/fluxdep/search_njit.py`；修改前先檢查 exact lower-bound pruning 的正確性。
