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

[Workflow attachment](workflows/registry.py)和 [Library 範本](templates.py)都在 lab 組成，不在組合根逐欄拼裝。[Recipe](recipes/README.md) 不註冊，由 `recipe_run` 按路徑執行。其他注入欄位依 [`LabDefinitions` docstring](assembly.py) 選，包括 catalog reload、logging、Fluxdep 的掃描名稱對照及 Dispersive 的 Skip 過濾。各入口只依賴自己的 Protocol，見 [ADR-0072〈Lab 定義與組合根〉](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)；預設 Measure startup 及 session 恢復屬 [ADR-0064](../docs/adr/0064-process-startup.md)。

`LabDefinitions.recorded_flux_device` 注入 Fluxdep 與 Dispersive 的 Load。它只讀 native run 的 `docs.cfg.values.flux_dev`；沒有可用字串時回 `None`，不辨識舊匯入的 `values.dev` 標籤，也不讀元件。

### Fluxdep 的寫回與元件 flux

Lab 的 `fluxdep_export_planner` 注入 Fluxdep 的選填寫回接縫，不參與 predictor 推導。[`plan_fluxdep_export`](fluxdep_export.py) 把 detached fluxonium 元件的 periods 與推導的 `DerivedFluxFrame` 交給 [analysis 方向規則](../lib/zcu_tools/analysis/fluxdep/flux_frame.md#規劃-component-period)，把結果映成 `flux.period.<device>`。它不寫檔、不讀 `flux_dev`，也不提出 offset 更新。框架只在選了寫回目標時呼叫它。Standalone 匯出與 Measure 的 point 校準之別見 [ADR-0082〈量測 writeback 與獨立分析匯出〉](../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)。

<a id="component-欄位單位"></a>

### 元件欄位單位

[`zcu_lab.components.base`](components/base.py) 的欄位型別把單位寫在 `json_schema_extra`：`Frequency` 用 MHz、`Duration` 用 us、`Energy` 用 GHz、`PumpPower` 用 dBm。`Flux` 不標固定單位，沒有標記不等於無因次。[JPA 的 `flux_unit`](components/jpa.py) 另指定其 bias 單位。Qubit 的 `flux.offset` 與 signed `flux.period` 依 [ADR-0082 的 component flux frame](../docs/adr/0082-component-flux-frame.md) 解讀。舊參數文件請走[參數升級](../docs/parameter-upgrades.md)，不要在 component model 雙讀。

Writeback 只用 [`document_unit`](../lib/zcu_tools/resources/entry/views.py) 的回傳值標記靜態單位，不換算。`ext` 與 flux 欄位不顯示單位；`RunContext` 不消費這些標記。Dispersive 寫入的 `ext.g` 及 `ext.bare_rf` 用 GHz；`ext.best_ro_freq`、`ext.reset_f` 等讀出頻率用 MHz。元件驗證與登錄分工見 [ADR-0090](../docs/adr/0090-working-document-validation.md)。

### 新建 module 的範本

[`zcu_lab.templates.TEMPLATES`](templates.py) 只設定新建時的初值，不修改已保存的 module。按要建的 module 選範本：

- `readout` 將 ADC window 置於 1.0 µs pulse 內，前後各留 0.015 µs。ADC window 為 0.97 µs，trigger offset 以 resonator 飛行時間加前緣留量。`readout_dpm` 共用 trigger 規則，pulse 比 `best_ro_length` 長 0.03 µs。差值的用途見[讀出範本的窗口取捨](../docs/discussions/2026-11-21-readout-template-window-margin.md#為什麼共用一處)。
- `flux_reset` 建立 `reset/pulse`，存進 library 並設給 `$qubit.module.reset` 後可引用。它用 `$qubit.wiring.lo_flux_ch`、`$qubit.ext.flux_reset_gain` 和 `$qubit.ext.flux_reset_length`；缺來源的欄位保持 Invalid。`post_delay` 沿用 0 µs，也就是回程後不等待，不表示已穩定；等待時間依實測的 flux 尾巴決定。[Local-phase 掃描](v2/fastflux/distortion/phase/guide.md#next-step)說明怎麼觀察尾巴回到基線，不提供通用等待值。
- `mux_herald` 建立 `reset/mux_herald`，readout 引用 `$mux.module.readout`，預設保留 mux 的 0、1 兩個讀出位置都是 g 的 shots。Qubit 對在別的位置時改 `keep`。建立與選用見 [Two-qubit guide](v2/two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)。
- `two_pulse_reset` 的兩個音同時播放，要用兩條不同的線，所以兩個 `ch` 都留空必填。可填通道編號或自己加的 [wiring key](components/README.md#wiring)。STIRAP 的 Pump 與 Stokes 也這樣留空。使用者 2026-12-23 裁定。
- `cz_gate` 建立 `gate/cz`。先綁 `qubit1`、`qubit2`，範本用這兩個位置對應的元件名及 `wiring.ch`。補齊兩支 pulse 的 `freq`、`gain`、`nqz`、`waveform.length`，共用頻率與時長。`correction` 為 null 表示 local Z 未校準。保存 gate 與 slot 的操作見 [Two-qubit guide](v2/two_qubit/guide.md#save-the-coupler-gate-and-remeasure-local-z)。

## 實驗定義的離線驗收

依 [Tests〈實驗定義〉](../tests/gui-validation.md#實驗定義)選驗收階段，查何時要比對表單快照、核對 Analyze 接線或另驗框架 UI。離線 probe 不驗證實機校準。

### 準備 Python 檔

在主 checkout 的 task scratch 準備 `probe.py`，移除 lane 後仍可查驗證收據。從 [Experiment probe 的階段入口](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)選 Run、Analysis 或 Save，不必為了測 Save 先取數。Run 使用 [caller-owned simulation environment](../lib/zcu_tools/simulators/README.md#environment-ownership)，用完由 caller 清理。

- **T2Echo 保存。** 用 [`T2EchoExp.RUN_SPEC`](v2/twotone/time_domain/t2echo/core.py) 和帶 `true_activate_detune` 的 `T2EchoResult` 執行 `save_stage`，核對 `roundtrip_equal` 和 `cfg_issue`。Result 用 MHz。Native 的 `Actual detune` 是以 Hz 保存的零維陣列；未知時不寫陣列，也不從 cfg 補值。明確的零仍存檔。用 `stats=` 傳入 `LifetimeStats` 核對 `stats.readout.mean` 與二階總和。只有平均的來源改用 `average=`，不補矩。
- **T2Echo 分析失敗的殘圖。** 用 caller 建立的 `Plots(NonPresentingHost())` 呼叫同檔的 `T2EchoExp.analyze`。若 fit 在 trace 畫好後拋錯，記下原例外和 traceback。從同一個 `plots["fit"]` 核對量測點、可估的 shot SEM 棒與沒有模型線。這只驗 core 的殘圖，`analysis_stage` 拋錯時不回傳 PNG，也不代表 GUI 已發布圖。
- **逐張看圖。** 把各 probe 回傳的 `pngs` 寫進 scratch。Run probe 的 Live PNG 只有末格；要看量測中如何更新，按[圖形讀者包](v2/figure-style.md#組讀者包)另取中間幀。PNG 看不出的 artist 屬性從 caller 的 `Plots` 檢查，最後依 [Plots 生命週期](../lib/zcu_tools/plotting/README.md#完成與保留)釋放。

### 檢查與執行

在 lane 根目錄執行。令 `scratch` 指向該 task 的 scratch 絕對路徑，並先將 `probe.py` 放入其中。三項檢查都成功才開始判讀輸出；日誌與圖一起留在 scratch。

Pyright 預設略過隱藏目錄。Lane 就是主 checkout 時，`.agent_state/` 裡的 probe 會被略過，仍回報 0 errors。下面在 scratch 寫的設定繼承專案規則，只把檢查範圍換成 `probe.py`。確認 `pyright.log` 的 `Total files checked` 是 1，不是 0。

```bash
repo="$(git rev-parse --show-toplevel)"
export PYTHONPATH="$repo:$repo/lib${PYTHONPATH:+:$PYTHONPATH}"
printf '{"extends": "%s/pyproject.toml", "include": ["probe.py"], "exclude": []}\n' "$repo" \
  > "$scratch/pyrightconfig.json" &&
uv run --directory "$repo" --no-sync -- pyright --stats -p "$scratch/pyrightconfig.json" \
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
