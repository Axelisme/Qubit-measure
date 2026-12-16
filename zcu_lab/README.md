**讀者：** lab-author、agent。查找 lab 定義的 owner、組合根的輸入與實驗的離線驗收方式。

# zcu_lab

`zcu_lab` 宣告實驗室的元件、實驗和量測流程；與宿主的依賴方向見 [ADR-0072〈分層〉](../docs/adr/0072-module-boundaries.md#分層)。第一次擴充時，先做[擴充教學](tutorial/README.md)，再用 [Lab policy](POLICY.md) 核對改動。

| 要改什麼 | 從哪裡開始 |
| --- | --- |
| 元件、接線、library slot | [Components](components/README.md) 說明元件模型與 wiring。新建 module 的初值見[範本](#新建-module-的範本)。 |
| 實驗、量測表單、Notebook 附件 | [v2 實驗](v2/README.md) 按工作列出作者指南和實驗入口。 |
| MCP recipe | [Recipes](recipes/README.md) 說明宣告、輸入、操作與報告。 |
| 持續執行、逐點保存的 workflow | [Workflows](workflows/README.md) 列出註冊入口、作者接縫與匯出方式。 |
| 建 entry 或安裝 startup 資源 | [Startup 教學](tutorial/02-startup-and-entry.md#先分清-startup-與-entry) 分開建 entry、綁 alias 和選 startup。[FTF 模擬](simulation_envs/FTF/README.md#建立-entry-與啟動)說明 GUI startup；[Six-fluxonium kickstart](kickstart/six_fluxonium/README.md) 只建 entry，[Six-fluxonium 模擬](simulation_envs/six_fluxonium/README.md) 安裝模擬環境。 |

## Lab 組裝與註冊

[`zcu_lab.assembly.lab_definitions()`](assembly.py) 交付 frozen `LabDefinitions`。取得它不會註冊模型、開 entry、啟動程序或操作硬體。發布後不要修改 `templates` 的內容；frozen dataclass 不會遞迴凍結範本。

新增元件請改 [`zcu_lab.components.register_all`](components/__init__.py)；新增實驗請在 [`zcu_lab.definitions.register_all`](definitions.py) 明列 adapter 或 factory。前者接 `ComponentRegistry`，後者接 Measure `Registry`，不重複註冊元件。初次組裝見 [Measure 的組合根](../lib/zcu_tools/gui/app/measure/README.md#composition-root)。[Catalog loader](../lib/zcu_tools/gui/app/measure/catalog_loader.py) 重載 adapter 時借用範本，不重做元件註冊。查某個 registry key 的宣告位置時，使用 [Registry key 路徑工具](../tools/README.md#registry-key-paths)：`register_all` 的 `record_source` 在登錄成功後交出 key 和直接宣告的模組，Registry 不持有這項來源。

[Workflow attachment](workflows/registry.py)、[recipe 宣告](recipes/__init__.py)和 [Library 範本](templates.py)都在 lab 組成，不在組合根逐欄拼裝。其他注入欄位依 [`LabDefinitions` docstring](assembly.py) 選，包括 catalog reload、logging、Fluxdep 的掃描名稱對照及 Dispersive 的 Skip 過濾。各入口只依賴自己的 Protocol，見 [ADR-0072〈Lab 定義與組合根〉](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)；預設 Measure startup 及 session 恢復屬 [ADR-0064](../docs/adr/0064-process-startup.md)。

### Fluxdep 的寫回與元件 flux

Standalone Fluxdep 由 `fluxdep_export_planner` 和 `component_flux_context_provider` 注入 lab 政策。接縫型別 [`ExportPlanner` 與 `ComponentFluxProvider`](../lib/zcu_tools/gui/app/fluxdep/core.py) 不依賴 Qt 或 GUI state。前者收已對齊的 `SpectrumResult`，不是 `AlignmentPublication`；後者只收 `ComponentSchema`。

- [`plan_fluxdep_export`](fluxdep_export.py) 為 Fluxonium 的預設裝置提議 period 更新。查 docstring 了解方向、缺 `flux_dev` 的跳過結果及拒絕條件。
- [`component_flux_context`](component_flux.py) 從 qubit 定義取 flux frame 與預設裝置，不查 driver。未校準的 offset、單位標記與不支援的 kind 見該函式。

Standalone 匯出不等於 Measure 的 point 校準，見 [ADR-0082〈量測 fluxdep writeback 與 app Export params 分開〉](../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)。分析 app 的目標選擇見 [ADR-0072〈分析 app 的 entry/component owner〉](../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。[ADR-0067〈獨立 predictor〉](../docs/adr/0067-gui-application.md#獨立-predictor)說明何時用 Predictor 檔或明填參數，不從 lab component 推出 Predictor 輸入。

<a id="component-欄位單位"></a>

### 元件欄位單位

[`zcu_lab.components.base`](components/base.py) 的欄位型別把單位寫在 `json_schema_extra`：`Frequency` 用 MHz、`Duration` 用 us、`Energy` 用 GHz、`PumpPower` 用 dBm。`Flux` 不標固定單位，沒有標記不等於無因次。[JPA 的 `flux_unit`](components/jpa.py) 另指定其 bias 單位。Qubit 的 `flux.offset` 與 signed `flux.period` 依 [ADR-0082 的 component flux frame](../docs/adr/0082-component-flux-frame.md) 解讀。舊參數文件請走[參數升級](../docs/parameter-upgrades.md)，不要在 component model 雙讀。

Writeback 只用 [`document_unit`](../lib/zcu_tools/resources/entry/views.py) 的回傳值標記靜態單位，不換算。`ext` 與 flux 欄位不顯示單位；`RunContext` 不消費這些標記。元件驗證與登錄分工見 [ADR-0090](../docs/adr/0090-working-document-validation.md)。

### 新建 module 的範本

[`zcu_lab.templates.TEMPLATES`](templates.py) 只設定新建時的初值，不修改已保存的 module。按要建的 module 選範本：

- `readout` 將 ADC window 置於 1.0 µs pulse 內，前後各留 0.015 µs。ADC window 為 0.97 µs，trigger offset 以 resonator 飛行時間加前緣留量。`readout_dpm` 共用 trigger 規則，pulse 比 `best_ro_length` 長 0.03 µs。差值的用途見[讀出範本的窗口取捨](../docs/discussions/2026-11-21-readout-template-window-margin.md#為什麼共用一處)。
- `flux_reset` 建立 `reset/pulse`，存進 qubit 的 reset 分組後可由 `$qubit.module.reset` 引用。它用 `$qubit.wiring.lo_flux_ch`、`$qubit.ext.flux_reset_gain` 和 `$qubit.ext.flux_reset_length`；缺來源的欄位保持 Invalid。`post_delay` 沿用 0 µs，也就是回程後不等待，不表示已穩定；等待時間依實測的 flux 尾巴決定。[Local-phase 掃描](v2/fastflux/distortion/phase/guide.md#next-step)說明怎麼觀察尾巴回到基線，不提供通用等待值。
- `cz_gate` 建立 `gate/cz`。先綁 `qubit1`、`qubit2`，範本用這兩個位置對應的元件名及 `wiring.ch`。補齊兩支 pulse 的 `freq`、`gain`、`nqz`、`waveform.length`，共用頻率與時長。`correction` 為 null 表示 local Z 未校準。保存 gate 與 slot 的操作見 [Two-qubit guide](v2/two_qubit/guide.md#save-the-coupler-gate-and-remeasure-local-z)。

## 實驗定義的離線驗收

依[實驗定義驗收規則](../tests/README.md#實驗定義)選 probe 的階段，圖的改動也適用。改到 Form、adapter 或預設值時用 [Entry 快照](../tools/README.md#entry-快照)比對表單。只改寫回初選或理由時，按[分析與寫回作者契約](v2/measure-authoring.md#readout-分析與-writeback)核對 proposal 的 `selected` 和 `note`。離線 probe 不驗證實機校準。若同時改到框架 UI，另按 [ComponentDriver 驗收](../tests/README.md#ui-驗證)操作。

### 準備 Python 檔

在主 checkout 的 task scratch 準備 `probe.py`，移除 lane 後仍可查驗證收據。從 [Experiment probe 的階段入口](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)選 Run、Analysis 或 Save，不必為了測 Save 先取數。Run 使用 [caller-owned simulation environment](../lib/zcu_tools/simulators/README.md#environment-ownership)，用完由 caller 清理。

- **T2Echo 保存。** 建立帶 `true_activate_detune` 的 [`T2EchoResult`](v2/twotone/time_domain/t2echo/core.py)，用 `save_stage` 驗收 `roundtrip_equal` 和 `cfg_issue`。Result 用 MHz；`docs/run_values` 用 Hz。另核對未知 detune 的 `None` 不會被名目 cfg 補上，以及已有的 `iq_moments` 隨 record 往返。
- **T2Echo 分析失敗的殘圖。** 用 caller 建立的 `Plots(NonPresentingHost())` 呼叫同檔的 `T2EchoExp.analyze`。若 fit 在 trace 畫好後拋錯，記下原例外和 traceback。從同一個 `plots["fit"]` 核對量測點、可估的 shot SEM 棒與沒有模型線。這只驗 core 的殘圖，`analysis_stage` 拋錯時不回傳 PNG，也不代表 GUI 已發布圖。
- **逐張看圖。** 把各 probe 回傳的 `pngs` 寫進 scratch。Run probe 的 Live PNG 只有末格；要看量測中如何更新，按[圖形讀者包](v2/figure-style.md#組讀者包)另取中間幀。PNG 看不出的 artist 屬性從 caller 的 `Plots` 檢查，最後依 [Plots 生命週期](../lib/zcu_tools/plotting/README.md#完成與保留)釋放。

### 檢查與執行

在 lane 根目錄執行。令 `scratch` 指向該 task 的 scratch 絕對路徑，並先將 `probe.py` 放入其中。三項檢查都成功才開始判讀輸出；日誌與圖一起留在 scratch。

```bash
repo="$(git rev-parse --show-toplevel)"
export PYTHONPATH="$repo:$repo/lib${PYTHONPATH:+:$PYTHONPATH}"
uv run --directory "$repo" --no-sync -- pyright -p "$repo/pyproject.toml" "$scratch/probe.py" \
  > "$scratch/pyright.log" 2>&1 &&
uv run --directory "$repo" --no-sync -- ruff check "$scratch/probe.py" \
  > "$scratch/ruff.log" 2>&1 &&
env -u QT_QPA_PLATFORMTHEME QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  uv run --directory "$repo" --no-sync -- python "$scratch/probe.py" \
  > "$scratch/probe.log" 2>&1
status=$?
printf '%s\n' "$status" > "$scratch/exit-status.txt"
```
