# zcu_lab

**讀者：** lab-author、agent。查找實驗室定義的入口、框架接線和離線驗收方式。

要新增元件、startup、實驗或 recipe，先照[擴充教學](tutorial/README.md)做一遍，再用 [POLICY](POLICY.md) 核對改動。要查某項定義交給哪個程序，從[組裝欄位](#lab-組裝與註冊)找對應的 owner。

## 實驗室與框架的分工

`zcu_lab` 宣告實驗室用的元件、實驗和流程。`zcu_tools` 提供實驗及前端 framework，不反向 import `zcu_lab`。GUI Window、App、RPC、MCP、表單協調、layout 和 input 保存都由 `zcu_tools` 的宿主負責。三個 GUI 與 Measure MCP 各自注入同一種 lab 描述。程序入口見 [apps](../apps/README.md) 與 [mcp_servers](../mcp_servers/README.md)；`scripts/app/` 只委派 GUI 組合根。

| 要修改的定義 | Owner |
| --- | --- |
| 元件、實驗清單、持久範本 | [`components/`](components/README.md)、[`zcu_lab.definitions`](definitions.py)、[`zcu_lab.templates`](templates.py) |
| 實驗 core 與前端附件 | [`zcu_lab.v2`](v2/README.md)。Core 和可選的 GUI、Notebook 附件在同一實驗目錄，core 不依賴 GUI。 |
| Measure MCP 流程 | [`zcu_lab.recipes`](recipes/README.md)。該頁說明宣告、Inputs、Report、tab、來源與 overrides、Analyze、取消和 Save。逐元素操作見 [mux recipe guide](recipes/mux-guide.md)。 |
| 逐點 workflow | `zcu_lab.workflows.coherence_fluxdep`、`mist_fluxdep`、`overnight` 各自維護流程、表單和科學工具。`zcu_lab.workflows.common` 只放共用實驗步驟。 |
| 使用者 startup | [`kickstart/`](kickstart/FTF/README.md) 建 entry；[`simulation_envs/`](simulation_envs/FTF/README.md) 放 GUI／Notebook 共用模擬參數和 startup，不提供離線建庫入口。 |

選 startup 前，先決定是否要安裝資源。[Six-fluxonium kickstart](kickstart/six_fluxonium/README.md) 只建含六顆 fluxonium 的 entry，不連硬體也不載入模擬。[Six-fluxonium 模擬](simulation_envs/six_fluxonium/README.md) 使用六顆無耦合的 fluxonium、六條局部 DC 線、共用 coil 與 mux 讀出。每顆 qubit 的局部線和 coil 各有 current offset、period，兩路 reduced flux 相加。這個環境不含串擾或 fast-flux pulse。

`zcu_tools.gui.app.measure.default_startup` 擁有預設 session 還原；`zcu_lab` 只放自訂腳本。選擇或串接腳本的步驟見 [startup 教學](tutorial/02-startup-and-entry.md#先分清-startup-與-entry)，保存規則見 [ADR-0064](../docs/adr/0064-process-startup.md#保存與關閉)。

## Lab 組裝與註冊

[`zcu_lab.assembly.lab_definitions()`](assembly.py) 是組合根取得 lab 宣告的唯一入口。它回傳 frozen `LabDefinitions`，不註冊元件、不開 entry、不啟動 runtime，也不操作硬體。要增加一類 lab 定義，在這個入口描述要交付的欄位，不在各組合根逐項拼裝。各入口只依賴自己用到的 Protocol，見 [ADR-0072〈Lab 定義與組合根〉](../docs/adr/0072-module-boundaries.md#lab-定義與組合根)。

| 欄位 | 來源與接收方 |
| --- | --- |
| `register_components` | `zcu_lab.components.register_all` 向接收的 `ComponentRegistry` 註冊 model 和角色。 |
| `register_experiments` | `zcu_lab.definitions.register_all` 填入 Measure 的 `Registry`，不再註冊元件。 |
| `templates` | `zcu_lab.templates.TEMPLATES` 的唯讀 mapping。Library 新建 module 或 waveform 時讀 `registry.templates`。 |
| `workflow_attachments` | `zcu_lab.workflows.registry.build_registry()` 回傳有序 attachment tuple。 |
| `recipes` | `zcu_lab.recipes.RECIPES`，由 Measure MCP 列出並執行。 |
| `catalog_reload_policy` | `zcu_tools.gui.app.measure.lab.CatalogReloadPolicy` 指定 source packages、reload 與 preserved 模組和 catalog module。Source 路徑從 `zcu_lab.__file__` 與 `zcu_tools.__file__` 推得。 |
| `logging_namespaces` | GUI launcher 使用的額外 logger namespace tuple。 |
| `fluxdep_export_planner` | [`zcu_lab.fluxdep_export.plan_fluxdep_export`](fluxdep_export.py) 提出元件寫回。 |
| `component_flux_context_provider` | [`zcu_lab.component_flux.component_flux_context`](component_flux.py) 投影元件 flux frame 與預設裝置。 |
| `fluxdep_experiment_types` | `zcu_lab.assembly` 的掃 flux 實驗名到 OneTone／TwoTone 對照。Fluxdep 用鍵篩選 Skip，用值預選 Type。 |
| `dispersive_experiments` | `zcu_lab.assembly` 的 one-tone 掃 flux 實驗名。Dispersive 用它篩選 Skip。 |

Measure 先註冊 components，接著以 `lab.templates` 建 `Registry` 並呼叫 `lab.register_experiments(registry)`。Reload 只重建 adapter catalog，保留範本和既有元件註冊，不再 bootstrap components。發布後不要修改範本內容，frozen dataclass 不會遞迴凍結範本。

查 adapter 的宣告來源時，[registry key 路徑工具](../tools/README.md#registry-key-paths) 在同一次 `register_experiments` 傳入 `record_source`。每次 `Registry.register` 成功後，registrar 把 key 和直接宣告 Adapter 或 factory 的模組物件交給 callback。Registry 不保存來源，工具也不從 Run 推定來源。新增登錄列見 [Measure adapter authoring](v2/measure-authoring.md#目錄佈局)。

[Two-qubit 實驗](v2/README.md#two-qubit-實驗清單)和 [heralded 家族](v2/heralded/README.md) 在 New Tab 各有一個選單。每個入口有自己的 registry key 與 guide。開啟舊 Native 檔時，先依家族 README 的 tag 對照選新入口。`zcu_lab.definitions` 登錄 AC Stark spectroscopy 的 `twotone/ac_stark` 與 Ramsey 的 `twotone/ac_stark_ramsey`。Ramsey 操作見 [AC Stark Ramsey guide](v2/twotone/ac_stark_ramsey/guide.md#sequence-and-key-settings)。

### Fluxdep 的寫回與元件 flux

撰寫 lab fluxdep callback 時，從 [`zcu_tools.gui.app.fluxdep.core`](../lib/zcu_tools/gui/app/fluxdep/core.py) import `ExportPlanner` 和 `ComponentFluxProvider`。兩個型別不需要 Qt 或 GUI state。`ExportPlanner` 接收 `(component: ComponentSchema, spectrum: SpectrumResult)`，回傳 `ComponentExportPlan`。第二個參數是已對齊的 [`zcu_tools.analysis.fluxdep.models.SpectrumResult`](../lib/zcu_tools/analysis/fluxdep/models.py)，不是 GUI 的 `AlignmentPublication`。呼叫者不用提供 `inherited_from`。

`plan_fluxdep_export` 取 `abs(spectrum["period"])` 當作 `flux.period.<flux_dev>` 的寫回幅度，沿用該裝置已存的 period 方向，沒有已存方向才用正值。它不改 offset 或其他裝置的 period，也不寫檔。`ComponentFluxProvider` 接收 `ComponentSchema`，回傳 [`ComponentFluxContext`](../lib/zcu_tools/analysis/flux.py)。`zcu_lab.component_flux.component_flux_context` 投影 qubit 的 flux frame 與預設裝置，不查 driver。

Fluxdep 匯出對元件與 predictor 分別處理，見 [ADR-0072〈分析 app 的 entry/component owner〉](../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。使用 predictor 時，輸入選自 entry 的 `predictors/*.json` 或手填參數，不直接把 lab component 轉成輸入。

## Component 與實驗作者入口

元件 model 自己宣告 wiring、module slots、角色、`ext` 和 extra 政策。共用欄位在 [`components/base.py`](components/base.py)，qubit 的共用欄位與 wiring 在 [`components/qubit.py`](components/qubit.py)。Fluxonium、transmon、resonator、JPA 和 mux 各有子模組。[`zcu_lab.components`](components/__init__.py) 匯出元件與 registrar；GUI behavior 和 Measure MCP 顯式 bootstrap，Notebook 也可直接呼叫 `components.register_all(component_registry)`。Import 不執行註冊，重複 bootstrap 按接收 registry 的規則報錯。

`zcu_tools.resources.entry` 提供容器、kind 查表、角色解析和來源記錄。普通字串引用等到 resolve 時才解析。Component YAML 使用 `schema_version: 3`，請用[長期升級入口](../docs/parameter-upgrades.md)轉換舊文件，runtime 不會自動升級。

<a id="component-欄位單位"></a>

### 元件欄位單位

元件型別別名把靜態單位寫在既有 Field 的 `json_schema_extra`。`Frequency` 用 MHz，`Duration` 用 us，`Energy` 用 GHz，`PumpPower` 用 dBm。Qubit 的 `flux.offset` 用 Φ0，`flux.period.<device>` 用各裝置原生單位／Φ0 並保留方向。Global flux 原值仍可存於 `general.ext.flux_value`。Qubit 不再保存 `flux_unit`，JPA 的 `J1.flux_unit` 維持原契約。`Flux` 不標固定單位；沒有標記不等於無因次。

[`zcu_tools.resources.entry.document_unit`](../lib/zcu_tools/resources/entry/views.py) 依文件和欄位路徑查靜態單位。GUI Writeback 列用查詢結果加標籤，不做換算。Ext 與 flux 類欄位不顯示單位，`RunContext` 不使用這些標記。

### Mux group 的讀出歸屬

[`zcu_lab.components.mux.MuxGroupSchema`](components/mux.py) 在同一個 `ComponentRegistry` 註冊為 `group/mux`。`resonators` 必填，保存 1 至 8 個有序名稱，不去重。選填的 `qubits` 必須等長且不能重複。Group 的 `flux_dev` 只記 global coil 的 device 名稱；每顆 qubit 的 `flux: {offset, period: {<device>: ...}}` 才保存零輸出時的 flux 和各裝置的 signed periods，group 不另存校準。

提供 `qubits` 時，mux 表單在 Open／Reset 用固定 `DocumentSetCapture` 檢查兩邊的元件存在且 kind 正確，再逐項核對 `qubits[i].resonator` 等於 `resonators[i]`。錯誤指名欄位、index 和實際值。沒填 `qubits` 的 mux onetone 仍可手填 readout，缺來源時沿用原政策。

Scalar alias `mux=MG12` 讓 mux adapter 從固定 capture 的 `$mux.module.readout` 取得 Readout 初值。完整 `tones[i]` 綁定 `resonators[i]`。`participants` 用 `list[int]` 選原始索引和量測順序，不改綁定或已保存的 `resonators`。重排後 module owner 仍是 group，不是第一個 resonator。Framework 不解讀 group schema。詳見 [ADR-0072〈Mux group 是實驗室的 component 定義〉](../docs/adr/0072-module-boundaries.md#mux-group-是實驗室的-component-定義)。

### 表單從哪裡取得輸入

Alias 選擇表單要讀的元件。Global 和 point 的表是獨立的。Startup 的 `ctx.context.apply_aliases(aliases)` 預設寫 global；要寫 `initial`，先建立並選取它，再傳 `point="initial"`。[Startup 教學〈綁定 alias〉](tutorial/02-startup-and-entry.md#綁定-alias) 列出 import 路徑與寫入規則，也示範如何在 [Inspect 編輯當前表](tutorial/02-startup-and-entry.md#在表單確認新的初值)。

Measure 在 Open／Reset 呼叫 adapter 的 `make_form(ctx)`，以固定來源決定表單形狀和初值。實驗的 `form.py` 定義表單；`gui.py` 宣告 Adapter、Analysis、Interactive、PostAnalysis 值，不繼承 adapter class。Form 輸出 adapter 的輸入型別。`adapter.run` 轉成實驗 cfg 並回傳 `RunRecord`。Module 與掃描欄位平鋪在頂層，只有 pulse 的 Advanced 保留既有分組和摺疊。Load 不轉換舊 2.0 cfg，也不反填當前 Form。它保留資料和 metadata，令 `record.cfg` 為 `None` 並附理由。

`onetone/flux_dep` 與 `twotone/flux_dep` 的 core 用具名 `flux_dev: str`。JPA 用具名 `jpa_flux_dev`、`jpa_rf_dev`。Form 在 Open／Reset 從 `$qubit.flux_dev`、`$mux.flux_dev` 或 `$jpa.flux_dev`、`$jpa.rf_source` 取得可覆寫的 direct 裝置名稱，不從 cache 推測。缺來源時留空，必填欄位保持 Invalid，選填欄位保留 `None`，不套靜態名稱。既有 input 不跟隨 alias 或元件參數更新。Core 透過 `RunContext.devices` 取得 driver，不認得 alias。Analyze、Writeback 和 Save 使用 Run 時固定的來源，不重讀目前表。見 [ADR-0073](../docs/adr/0073-measure-form-derivation.md)。

### 新建 module 的範本

[`zcu_lab.templates.TEMPLATES`](templates.py) 提供新建用的初值，不修改已保存的 module。

- `readout` 建立 1.0 µs 的 pulse 和 0.97 µs 的 ADC window。Trigger offset 是 resonator 飛行時間加 0.015 µs，讓抵達 ADC 的 pulse 在開窗前和關窗後各多 0.015 µs。`readout_dpm` 沿用 trigger 規則，pulse 長度為 `best_ro_length` 加 0.03 µs。
- `flux_reset` 建立 `reset/pulse`。存到 qubit 的 reset library 分組後，可以讓 `$qubit.module.reset` 指向它。它在 `$qubit.wiring.lo_flux_ch` 播放 0 MHz 的 const 方波，gain 取 `$qubit.ext.flux_reset_gain`，長度取 `$qubit.ext.flux_reset_length`（us）。缺來源的欄位保持 Invalid。`pulse_cfg.post_delay` 沿用 `PulseSpec` 的 0.0 µs 預設值，代表回程後不等待。實機請用 flux 尾巴量測（如 `fastflux/distortion`）決定等待時間，不能用 0 判定已穩定。
- `cz_gate` 建立 `gate/cz`，例如存成 `coupler.gates.cz`。先 bind `qubit1` 和 `qubit2` aliases，範本以這兩個名字保存 qubit 順序，以各自的 `wiring.ch` 設定 cosine pulse 的 generator。兩支 pulse 的 `freq`、`gain`、`nqz` 和 `waveform.length` 都要填入。兩線填相同的 freq 和 length。Correction 為 null 表示尚未校準 local Z。

### 分析與 recipe 的作者契約

擬合分析在 summary 附 `fit_quality`，建議使用 [`zcu_tools.analysis.fitting.compute_fit_quality`](../lib/zcu_tools/analysis/fitting/quality.py)。由實驗作者選各 fit 的資料、參數和 covariance。GE 可以分別回報 joint、ground、excited。Framework 不檢查或特別解讀 fit quality，也不因此改 optimizer 或 writeback 政策。

Recipe 作者依 [POLICY 的 await 與序列規則](POLICY.md#2-在-recipe-寫出操作流程)安排 lab async。個別實驗的測試從可觀察契約查核，見[程式碼品質](../docs/code-quality.md#測試驗證可觀察契約)。

## 實驗繪圖

用 `plots.subplots(num=...)` 建圖並以 `fig.show()` 顯示。顯示後，透過 `@plots.on_plot_thread` 更新。`zcu_lab.v2.support.live` 的 `live_line(ax)`、`live_errorbar(ax)`、`live_heatmap(ax)` 和 `live_scatter(ax)` 只管理本地 artists，`set(...)` 回傳 changed artists。用法見 [v2 authoring〈圖的建立、顯示與更新〉](v2/experiment-authoring.md#圖的建立顯示與更新)。

## 實驗定義的離線驗收

依[實驗定義驗收規則](../tests/README.md#實驗定義)選離線 probe，live plot 和分析圖的畫面改動也適用。如果改到 Form、adapter 或預設值，再跑 [Entry 快照](../tools/README.md#entry-快照)比較表單。如果只改寫回初選或理由，按[作者指南〈Readout 分析與 writeback〉](v2/measure-authoring.md#readout-分析與-writeback)核對公開 proposal 的 `selected` 和 `note`。框架 UI 的 `ComponentDriver` 仍依[框架 UI 驗證](../tests/README.md#ui-驗證)。

### 準備 Python 檔

先在 task scratch 寫 `probe.py`。按[驗收規則](../tests/README.md#實驗定義)選階段和輸入，Cfg、Result、options 與 `RunMetadata` 使用各自 owner 的型別。Stage API、生成器、PNG 格式和清理責任見 [experiment probe](../lib/zcu_tools/experiment/README.md#offline-experiment-probe)。Run 要用的 caller-owned YAML、`white_noise` 和清理步驟見 [simulation environment](../lib/zcu_tools/simulators/README.md#environment-ownership)。

下列片段各自獨立。只選要驗收的那一段，並先準備具名輸入：

```python
from zcu_tools.experiment.probe import analysis_stage, run_stage, save_stage

# Use an explicitly wired, caller-owned environment for acquisition.
acquired = run_stage(experiment, cfg, environment)

# Save can start with a directly constructed RunRecord.
saved = save_stage(record, experiment.AXES_SPEC, output_dir)

# Analysis can use a record with a directly constructed Result, without run or save.
analyzed = analysis_stage(experiment, record, options)
```

要核對 T2Echo 保存，先在 [`T2EchoResult`](v2/twotone/time_domain/t2echo/core.py) 看 `true_activate_detune`。Result 用 MHz，Native 的 `docs/run_values` 用 Hz。把原 record 交給 `save_stage`，記下 `cfg_issue` 並確認 `roundtrip_equal is True`。無法估計實際 detune 時保留 `None`；重存與 Load 不從 cfg 的名目值補上。有 `iq_moments` 時一併往返比較，不清除欄位。

要保存 Run 或分析的圖，將對應階段回傳的 `pngs` 寫到檔案。以分析為例：

```python
output_dir.mkdir(parents=True, exist_ok=True)
for name, png in analyzed.pngs.items():
    (output_dir / name).write_bytes(png)
```

`run_stage` 的 Live PNG 只有末格。[組讀者包](v2/figure-style.md#組讀者包)時，另取 run 進行中的 Live 幀。PNG 看不出的 artist 屬性，請用 caller 建立的 `Plots(NonPresentingHost())` 查驗。Run 經 `RunContext.plots` 使用它，analyze 直接收 `plots=`。從同一個 `Plots` 讀取具名圖的原生 artist。Caller 負責[結束繪圖與釋放呈現](../lib/zcu_tools/plotting/README.md#完成與保留)，不用為個別實驗新增 durable test。

要查 T2Echo 在 fit 拋錯後留下的圖，把新建的 `Plots(NonPresentingHost())` 傳給 [`T2EchoExp.analyze`](v2/twotone/time_domain/t2echo/core.py) 的 `plots=`。在 core 搜尋 `_iq_direction` 和 `Build the measured trace before fitting`。如果 trace 已畫出才發生 fit 錯誤，記錄原例外及 traceback，從同一個 `plots["fit"]` 核對量測點、可估的 shot SEM 棒和沒有模型線。這只檢查 core 的殘圖。`analysis_stage` 拋錯時不回傳 PNG，也不代表 GUI 已發布圖或摘要。

### 檢查與執行

以下命令以目前 worktree 為 `repo`、Git common dir 的上層為 `main_repo`。Scratch 留在主 checkout，移除 lane 後仍可讀。先以既有 task ID 取代 `<task-id>`，備妥 `$scratch/probe.py`。Managed lane 的 pytest 和 affected checks 仍用當次任務指定的 runner，遵守授權和時間上限。

```bash
repo="$(git rev-parse --show-toplevel)"
git_common_dir="$(git rev-parse --path-format=absolute --git-common-dir)"
main_repo="$(dirname "$git_common_dir")"
scratch="$main_repo/.agent_state/plans/<task-id>/scratch/experiment-probe"
mkdir -p "$scratch"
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

按[實驗定義驗收規則](../tests/README.md#實驗定義)記錄腳本、命令、回傳結果和逐張看圖的完成條件。離線 probe 不驗證實機校準或物理模型。
