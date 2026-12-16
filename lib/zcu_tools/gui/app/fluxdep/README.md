**讀者：** framework-dev、operator、agent。載入磁通掃描譜、搜尋模型，或從腳本匯出相同的擬合結果。

# Flux-dependence analysis

## Quick start

在 repo 根執行 `python -m apps.fluxdep`。用 **Add spectrum…** 載入 HDF5，再依[分析步驟](#譜集合與分析步驟)對齊、採點、篩選和搜尋。分析本身不需要 Project；匯出前用 **Project…** [選既有 entry 和元件](../analysis_project/README.md#fluxonium-元件與分析目標)，或使用[共用 CLI 選項](../analysis_project/README.md#cli-options)。

腳本用 [Fluxdep 分析工具](../../../analysis/fluxdep/README.md)與共用匯出器；控制介面範圍見 [ADR-0075〈L3 跨實驗整合分析〉](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。例如已有 `ResultEntry`、已對齊的譜和 GHz 擬合值時：

```python
from zcu_tools.analysis.fluxdep.models import SpectrumResult
from zcu_tools.gui.app.fluxdep.core import (
    ComponentFluxProvider,
    ExportPlanner,
    FitExportReceipt,
    export_fluxdep_fit,
)
from zcu_tools.resources.entry import ResultEntry


def write_fit(
    entry: ResultEntry,
    component: str,
    params: tuple[float, float, float],
    spectrum_name: str,
    aligned: SpectrumResult,
    *,
    planner: ExportPlanner,
    provider: ComponentFluxProvider,
) -> FitExportReceipt:
    return export_fluxdep_fit(
        entry, component, params, spectrum_name, aligned,
        planner=planner, flux_context_provider=provider,
    )
```

## 譜集合與分析步驟

| 階段 | 操作和產物 |
| --- | --- |
| J1 Load | 在 Spectra 載入並預覽 OneTone 或 TwoTone。 |
| J2 Align | 提交 half／integer 線，或跟隨另一張譜。畫面操作見 [Fluxdep UI〈視窗與分析頁〉](ui/README.md#視窗與分析頁)。 |
| J3 Sample | OneTone 用門檻找峰；TwoTone [分開算預覽與完整發布](ui/README.md#j3-分開計算當前預覽與發布結果)。採點不必先對齊。 |
| J6 Filter | 有點的譜都已對齊才可進入。開頁為有點但缺遮罩的譜發布全選，以[跨譜選區工具](ui/README.md#filter-選區工具)剔點。有點的譜都發布遮罩才解鎖搜尋。 |
| J4 Search | 用[預先產生的資料庫](../../../notebook/analysis/fluxdep/README.md#資料庫產生scriptsgenerate_fluxonium_samplepy)、bounds 和 transitions 搜 EJ／EC／EL，不執行 Notebook 的 SciPy `fit_spectrum`。 |
| J5 Show | 在 Show 看模型疊圖，配合 Search 的診斷圖。工具驗證通過不表示物理校準正確。 |

從原始檔加入譜時，以來源絕對 realpath 識別；同一路徑（含 symlink）重複載入會拒絕，先 Remove 才能重載。Open 工作檔則保留檔內 `source`。UI 顯示名只取「上層目錄/檔名」，完整路徑在 tooltip。切頁、切譜和顯示設定不發布資料，也不讓 fit 過期。

**Alignment source:** 只列其他已對齊且獨立的譜，不篩儀器、單位或線距，直接沿用來源兩線的數字。來源更新時跟隨譜同步；若來源改為跟隨另一張譜，現有 follower 也改指該譜，不建立鏈。移除來源或選 None 保留當前線位置。獨立改線會停止跟隨；改選不同來源即使位置相同仍發布關係，重選目前來源不發布。

**Flux jump before this spectrum** 記此譜與載入順序前一張之間的跳變。勾選立即生效，不改對齊、選區、fit 或 Undo；首張停用。移除首張後，新首張保留原旗標但不套用。這是工作檔中的相鄰 scan 註記；目前 Search、Show 和 Export params 不拿旗標改數值。

## TwoTone 採點

[TwoTone 採點工具](ui/README.md#twotone-採點工具)說明各頁背景、門檻、筆刷和快捷鍵；[腳本 J3](../../../analysis/fluxdep/README.md#twotone-自動採點)說明如何直接執行偵測。App 取用已發布的原生點，不把當前畫面當作採點結果。計算中與失敗的操作邊界見 [J3 預覽與發布](ui/README.md#j3-分開計算當前預覽與發布結果)。

## 領域邊界：不碰 experiment.v2

**Add spectrum…** 用 [共用譜預覽與原始軸選擇](../analysis_project/README.md#選擇原始光譜)。Fluxdep 的 [`LoadSpectrumDialog`](ui/load_dialog.py) 加 Type 與 Alignment source。Native 依 lab 實驗名稱對照預選 Type，其他沿用上次按 OK 的 Type；同一對照也供 Skip 接受新舊 one-tone、two-tone 的掃 flux 名。Preview 與載入都用 [`drop_nan_traces`](../../../analysis/fluxdep/README.md#j1-read-and-project-the-spectrum) 留完整 traces；Labber 的軸切換會依新角色重算。無法載入時顯示原因並停用 OK。

Device 可輸入任何去空白後的非空名稱。選單按載入順序列去重後的儀器名稱，初值取最後一譜，空集合用 `unnamed_device`。不查 Project 的 component。Alignment source 有選擇就預覽該譜兩條線，載入後立即跟隨；None 則先載入未對齊的譜。載入成功總是打開 Align 檢查兩條線，已對齊者不重發，也不因此採點。

Native 由 [`LoadService`](services/load.py) 從同一個 `Container` 讀譜與裝置 snapshot，不需完整 `RunMetadata`，不 import `experiment.v2`。[ADR-0082〈量測 fluxdep writeback 與 app Export params 分開〉](../../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)定義保存哪些裝置觀察。缺 snapshot 留 `None`；有 snapshot 但無數值項時留空 mapping。Labber 的掃描單位記 `native`。

## 分析工作檔

**Save…** 保存已發布的分析，不需開 Project。首次不預填檔名；之後預選最近成功 Open 或 Save 的檔。覆寫先確認，寫入失敗保原檔及分析狀態。J4 表單可先存最近有效設定，不需 Search；變更設定不取消已有 fit。

**Open…** 驗證 [spectrums v3](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md) 後才替換整份分析，不重讀原始譜。舊格式先[離線升級](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md#離線升級)。還原分開保存未採點與已採但零點；未對齊譜的原生點可正常保存。跟隨譜保留檔內線、帶號 period 和來源，等來源再次提交才同步。

有未存變更時，Open 或關窗先問 **Save**、**Don't save** 或 **Cancel**。保存失敗、Cancel 或關掉確認窗，不執行原動作。成功 Open／Save 才更新檔案路徑並清除 dirty 狀態。切頁、顯示和筆刷設定不算變更；初次開頁若發布原本缺少的結果則算。

Open 回 Spectra 預覽，不自動打開編輯器。重開已有結果的 editor 使用已發布的採點和 Filter 選區，不因重開重算或重發已保存的結果；TwoTone 仍可補算當前頁的預覽。Undo、縮放和筆刷回到初值。Align／Sample 省略 IQ 不完整的 trace，完整 trace 不足兩條就停用。原生軸投影後有重複格點會阻擋編輯；已對齊的 Filter 另要求有限且可區分的 flux 座標。這些限制不是工作檔讀壞；舊點仍可出現在預覽，未編輯的已存點及選區不因重存丟失。 [`SessionService`](services/session.py) 負責在 State 和工作檔間轉換；檔案 owner 見 [ADR-0072〈分析 app 的 entry/component owner〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。

## 搜尋、版本與繪圖

Transitions 預設 Direct；資料庫和篩選結果齊備即可搜尋，不必填 `sample_f` 或 `r_f`。Mirror 需要 `sample_f`，Red／Blue sideband 需要 `r_f`。工作檔保存資料庫路徑、界限原精度與 transition 設定；編輯其他欄位不改界限。即使資料庫不在本機也可 Open 查看 fit，按 Search 才查檔。 [`read_fluxdep_database_info`](database.py) 讀 search HDF5 的 ranges、參數表與 energies 維度，不讀 energy values 或建立 search cache，依 [ADR-0080〈獨立性〉](../../../../../docs/adr/0080-datafile-generic-container.md#獨立性)與通用容器分開。

[`FluxDepState`](state.py) 分開存對齊、原生採點和 region mask。改對齊不搬原生採點；Align 或 Sample 不改 region mask。Filter／Search 以目前對齊投影 flux。影響當次搜尋依賴的對齊、點或遮罩變更後，該次 fit 顯示過期原因；Show 仍取當次搜尋的點與背景。只改可保存的搜尋設定不清 fit，通過 Search 的輸入檢查才替換搜尋輸入並清舊 fit。 [`FluxDepSearchOwner`](search.py) 保證單一搜尋及終局的版本核對；hide 或 detach 不取消。

Open 只還原 fit 參數及品質摘要，不還原過期標籤或逐點診斷。Search 顯示已存摘要；Show 將已存模型疊到目前的譜與點，不聲稱那些點是原搜尋的歸屬或殘差。重新 Search 才產生當次診斷。 [`services.viz.render_fit_result`](services/viz.py) 接合模型與圖；格式見 [Fluxdep plotting](../../../plotting/fluxdep/README.md)。診斷圖失敗只報警告，fit 仍可查看和匯出。

## Entry and export

選定 [分析目標](../analysis_project/README.md#fluxonium-元件與分析目標) 後，有 fit 且至少一張譜已對齊即可 **Export params…**；不要求 fit 未過期，也不要求有效的 Filter 格點、完成遮罩或仍可 Search。搜尋中不可匯出；J3 的等待限制見[預覽與發布](ui/README.md#j3-分開計算當前預覽與發布結果)。不使用 Database Save。 [`FitService.export_params_receipt`](#fitserviceexport_params_receipt) 選目前集合中第一張已對齊的譜（可為零點）交共用匯出器，不一定是當次 Search 的譜。匯出前核對它的 alignment 是否代表這批資料；GUI 沒有獨立的匯出來源選單。腳本可傳明示的對齊譜。

[ADR-0082〈量測 fluxdep writeback 與 app Export params 分開〉](../../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)定義 component period 與 dataset predictor 的分工。Lab 的 [`plan_fluxdep_export`](../../../../../zcu_lab/fluxdep_export.py) 有 `flux_dev` 時只提議其 period，沿舊方向、首次用正方向。操作員須核對它是被掃儀器，不從 snapshot 推定。沒設時略過該項，不擋能量、ledger 或 predictor；略過 predictor 也不擋單位相符的 period。兩者的收據分開。

## Architecture and owners

[`FluxDepGuiBehavior`](app.py) 按 [Analysis project 的目標接縫](../analysis_project/README.md#fluxonium-元件與分析目標)裝配工具。 `FluxDepGuiLab` 也提供 planner、flux context provider 與實驗名對照。 [ADR-0064](../../../../../docs/adr/0064-process-startup.md) 與 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)定義組合根和非 Qt 接縫。

[`Controller`](controller.py) 持 State、同步 services 與 app bus；完成 owner-thread 更新才發 [`event_bus.py`](event_bus.py) 宣告的 typed facts，由 `BaseEventBus` 依 payload 型別投遞。Worker 只交付結果，預覽交付不寫 State。 [ADR-0088〈OwnerScheduler port〉](../../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)說明 owner 序列化。

[`FluxDepInteractiveOwner`](interactive.py) 持各譜的 Align、OneTone、TwoTone context，Filter 則跨譜共用。Align／Sample 缺發布結果時，首次開頁才發布初值；Filter 重開也可補新譜的遮罩。Align、Filter 或 TwoTone 不因值相同而重發；外部改線同步跟隨的 Align session 並清 Undo。採點提交一起保存原生點及 picker state。Filter 讀當下的點、對齊與格點，不快取點雲；外部變更若與 Session 分歧，下次提交用 Session。移除光譜也移除 context、顯示及遮罩；跨譜 Filter 的 Undo 若包含該譜就清掉，避免新譜同名時復活舊遮罩。畫面由 `page_status` 讀取發布進度和失敗理由。Qt 掛接與拆除見 [Fluxdep UI](ui/README.md#命令結果與拆除)。

## 關窗

先處理[未存變更](#分析工作檔)。若 J3 正待發布，Save 不可用，可取消去等或選 Don't save。確認後停用編輯與預覽排程，停止接收新背景工作，要求搜尋取消。等待採點、預覽與搜尋交付共 5 秒；都結束就關窗。逾時保留視窗和圖，讓使用者再等一個 5 秒或強制關閉。強制關閉不交付尚未交付的結果，釋放畫面、owner 與 log；若仍有工作，用 Qt event loop 的退出碼結束，不等 worker 繼續。理由及和 Measure 的差異見 [ADR-0066〈Fluxdep 關窗〉](../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)。

## 中性模組的依賴

`fluxdep-core-no-gui` 禁止 [`zcu_tools.gui.app.fluxdep.core`](core.py) 依賴 Qt、GUI 機制及本 app 的其他模組；可用 [analysis project core](../analysis_project/README.md#中性模組的依賴)驗證目標。MCP、UI State 與硬體不是腳本匯出的依賴。見 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的-entrycomponent-owner)。

## Reference

腳本和 GUI 從 `zcu_tools.gui.app.fluxdep.core` 匯入共用的分析匯出接縫。

### `ComponentFluxProvider`

[`ComponentFluxProvider`](core.py) 由 lab 將 detached component schema 解成儀器和 flux frame，不讀 live device。

### `component_flux_context`

[`component_flux_context`](core.py) 取 global 元件交 provider，不自己篩 kind。缺元件、provider 或 provider 拒絕的錯誤見 docstring；`frame=None` 不以零代替未校準 offset。

### `ExportPlanner`

[`ExportPlanner`](core.py) 收 detached schema 與已對齊譜，只規劃 component 欄位，不寫檔或猜儀器。

### `ComponentExportPlan`

[`ComponentExportPlan`](core.py) 裝 component-relative dotted paths 的 numeric fields 與 flux receipt，不含共用匯出器負責的 EJ／EC／EL。

### `FluxWritebackReceipt`

[`FluxWritebackReceipt`](core.py) 用 written／skipped，不用 partial。Written 帶儀器；skipped 帶原因與下一步。

### `FitExportReceipt`

[`FitExportReceipt`](core.py) 回元件名、GHz 的 `(EJ, EC, EL)`、對齊來源識別、ledger ID、可選 predictor 路徑及分開的 component／predictor writeback 結果。

### `require_export_unit`

[`require_export_unit`](core.py) 預檢 planner 的寫入收據所指校準儀器，不解析 `plan.fields`。Planner 跳過則不取 provider；否則以收據的 device 查單位，不改用被掃儀器或 default device。缺 key 視為 `native`，須精確相符、不換算。對齊與載入不執行該預檢。

### `export_fluxdep_fit`

[`export_fluxdep_fit`](core.py) 驗元件、planner、provider、使用的 scalar 及單位，通過才依序寫 predictor（若適用）、global 已宣告的能量和校準欄位、analysis ledger。即使 planner 略過 period 仍需要 provider。沒有跨檔 rollback 或自動重試；後續錯誤保留已完成的寫入，不回成功收據。

Predictor 在 `predictors/<component>.json`。第一台是掃描儀器，採 `abs(aligned["period"])` 和掃描軸單位，不用 component period 的方向。其他儀器沿 component 的 signed periods 和單位。採點 checkpoint 的單儀器 offset 已含採集時其餘儀器的貢獻。Predictor 的零輸出 offset 則是 `0.5 - half / fitted_period - Σ(other_value / other_period)`。被掃儀器只用 half，不再扣其 snapshot 值。其他儀器缺席時貢獻為零；使用到的 scalar 無效或單位不符，匯出拒絕。

缺 frame、來源儀器不在 frame、或多儀器且缺整份 snapshot 時，略過 predictor，不驗未用 scalar，也不刪或覆寫舊檔。此時 `savepath=None`；已存在的同名檔不是本次產物。格式與欄位見 [Predictor v2〈格式與座標〉](../../../../../docs/storage-format-history/predictor-v2.md#格式與座標)；物理邊界見 [ADR-0082](../../../../../docs/adr/0082-component-flux-frame.md#量測-fluxdep-writeback-與-app-export-params-分開)。

### `FitService.export_params_receipt`

[`FitService.export_params_receipt`](services/fit.py) 在 owner thread 檢查 fit、目標、planner 及對齊譜，缺資料用 `FailedPreconditionError` 拒絕。其餘交 [`export_fluxdep_fit`](#export_fluxdep_fit)。

### `spectrum_result_from_entry`

[`spectrum_result_from_entry`](state.py) 由 half 與 signed period 建 affine mapping，從原生點重算 flux。不複製其它陣列，保留空 snapshot，缺則省略。
