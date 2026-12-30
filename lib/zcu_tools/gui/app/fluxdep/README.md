**讀者：** framework-dev、operator、agent。載入磁通掃描譜、搜尋模型，或從腳本匯出相同的擬合結果。

# Flux-dependence analysis

## Quick start

在 repo 根執行 `python -m apps.fluxdep`。用 **Add spectrum…** 載入 HDF5，再依[分析步驟](#譜集合與分析步驟)對齊、採點、篩選和搜尋。在 Fit → Search 填 **Predictor:**，按 [**Export**](#export) 寫出 predictor，不需開 entry。

腳本或 Notebook 使用[同一個匯出器](#export_fluxdep_fit)。從 [Fluxdep 分析腳本](../../../analysis/fluxdep/guide.md#export-the-accepted-fit)看如何把已存的 fit 與譜集合交給它。控制介面範圍見 [ADR-0075〈L3 跨實驗整合分析〉](../../../../../docs/adr/0075-agent-interface-layers.md#l3-跨實驗整合分析)。

## 譜集合與分析步驟

| 階段 | 操作和產物 |
| --- | --- |
| J1 Load | 在 Spectra 載入並預覽 OneTone 或 TwoTone。 |
| J2 Align | 提交 half／integer 線，或跟隨另一張譜。畫面操作見 [Fluxdep UI〈視窗與分析頁〉](ui/README.md#視窗與分析頁)。 |
| J3 Sample | OneTone 用門檻找峰；TwoTone 見 [UI 採點工具](ui/README.md#twotone-採點工具)。採點不必先對齊。 |
| J6 Filter | 有點的譜都已對齊才可進入。開頁為有點但缺遮罩的譜發布全選，以[跨譜選區工具](ui/README.md#filter-選區工具)剔點，遮罩內的點全數保留。有點的譜都發布遮罩才解鎖搜尋。 |
| J4 Search | 用[預先產生的資料庫](../../../notebook/analysis/fluxdep/README.md#資料庫產生scriptsgenerate_fluxonium_samplepy)、bounds 和 transitions 搜 EJ／EC／EL 並自動微調。第一次可用全選的點搜尋。 |
| J5 Show | 在 Show 看模型疊圖，配合 Search 的診斷圖。工具驗證通過不表示物理校準正確。 |

從原始檔加入譜時，以來源絕對 realpath 識別；同一路徑（含 symlink）重複載入會拒絕，先在 **Edit…** 裡 Remove 才能重載。Open 工作檔則保留檔內 `source`。UI 顯示名只取「上層目錄/檔名」，完整路徑在 tooltip。切頁、切譜和顯示設定不發布資料，也不讓 fit 過期。

**Alignment source:** 只列其他已對齊且獨立的譜，不篩儀器、單位或線距，直接沿用來源兩線的數字。來源更新時跟隨譜同步；若來源改為跟隨另一張譜，現有 follower 也改指該譜，不建立鏈。移除來源或選 None 保留當前線位置。獨立改線會停止跟隨；改選不同來源即使位置相同仍發布關係，重選目前來源不發布。

[**Edit…**](ui/README.md#視窗與分析頁) 集中調整譜的順序、Device、Type、flux jump 與移除。五種操作都立即生效，算未存變更。重排、改 Device 或改 flux jump 不讓 fit 過期；改 Type 或移除譜會讓 fit 過期。改 Type 清掉點及採點狀態，保留已發布的對齊、跟隨關係與 Filter 選區。

**Flux jump before this spectrum** 記此譜與目前順序前一張之間的跳變。勾選不改對齊、選區或 Undo；首張停用。重排或移除譜後，新首張保留原旗標但不套用。Export 依旗標分段推導 frame；Search 與 Show 不用旗標改數值。

## TwoTone 採點

[TwoTone 採點工具](ui/README.md#twotone-採點工具)引導讀者查各頁背景、門檻、筆刷和快捷鍵；[腳本 J3](../../../analysis/fluxdep/guide.md#twotone-automatic-point-picking)說明如何直接執行偵測。App 取用已發布的原生點，不把當前畫面當作採點結果。計算中與失敗的操作邊界見 [J3 預覽與發布](ui/twotone.md#j3-分開計算當前預覽與發布結果)。

## 領域邊界：不碰 experiment.v2

**Add spectrum…** 用 [共用譜預覽與原始軸選擇](../analysis_project/README.md#選擇原始光譜)。Fluxdep 的 [`LoadSpectrumDialog`](ui/load_dialog.py) 加 Type 與 Alignment source。Native 依 lab 實驗名稱對照預選 Type，其他沿用上次按 OK 的 Type；同一對照也供 Skip 接受新舊 one-tone、two-tone 的掃 flux 名。Preview 與載入都用 [`drop_nan_traces`](../../../analysis/fluxdep/guide.md#j1-read-and-project-the-spectrum) 留完整 traces；Labber 的軸切換會依新角色重算。無法載入時顯示原因並停用 OK。

Device 的[共用開集合選單](../analysis_project/README.md#devicechoices)以目前譜順序提供已使用的儀器名，預選的備用值取最後一譜，空集合用 `unnamed_device`。Alignment source 有選擇就預覽該譜兩條線，載入後立即跟隨；None 則先載入未對齊的譜。載入成功總是打開 Align 檢查兩條線，已對齊者不重發，也不因此採點。

Native 由 [`LoadService`](services/load.py) 從同一個 `Container` 讀譜與裝置 snapshot，不需完整 `RunMetadata`，不 import `experiment.v2`。保留[同次快照中的有限數值](../../../../../docs/adr/0072-module-boundaries.md#裝置快照與分析投影)。缺 snapshot 留 `None`；有 snapshot 但無數值項時留空 mapping。Labber 的掃描單位記 `native`。

## 分析工作檔

**Save…** 保存已發布的分析。首次用目前第一張譜的來源建議檔名（例如 `coil_fluxdep.hdf5`），依[共用命名規則](../analysis_project/README.md#選填的寫回目標)處理 `data.h5` 或空集合。之後預選最近成功 Open 或 Save 的檔。覆寫先確認，寫入失敗保原檔及分析狀態。J4 表單可先存最近有效設定，不需 Search；變更設定不取消已有 fit。

**Open…** 驗證 [Spectrums v3 工作檔](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md#管轄與識別)後才替換整份分析。舊 v3 檔可直接開啟；現行 Filter 只套用已存遮罩。v2 或未標版的舊格式先[離線升級](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md#離線升級)；點的狀態與對齊來源見[每張譜的欄位](../../../../../docs/storage-format-history/fluxdep-spectrums-v3.md#每張譜)。跟隨譜等來源再次提交才同步。

有未存變更時，Open 或關窗先問 **Save**、**Don't save** 或 **Cancel**。保存失敗、Cancel 或關掉確認窗，不執行原動作。成功 Open／Save 才更新檔案路徑並清除 dirty 狀態。切頁、顯示和筆刷設定不算變更；初次開頁若發布原本缺少的結果則算。

Open 回 Spectra 預覽，不自動打開編輯器。重開已有結果的 editor 使用已發布的採點和 Filter 選區，不因重開重算或重發已保存的結果；TwoTone 仍可補算當前頁的預覽。Undo／Redo 歷史、縮放和筆刷回到初值。Align／Sample 省略 IQ 不完整的 trace，完整 trace 不足兩條就停用。原生軸投影後有重複格點會阻擋編輯；已對齊的 Filter 另要求有限且可區分的 flux 座標。這些限制不是工作檔讀壞；舊點仍可出現在預覽，未編輯的已存點及選區不因重存丟失。 [`SessionService`](services/session.py) 負責在 State 和工作檔間轉換；檔案 owner 見 [ADR-0072〈分析 app 的輸出與寫回〉](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回)。

## 搜尋、版本與繪圖

Transitions 預設 Direct；資料庫和篩選結果齊備即可搜尋，不必填 `sample_f` 或 `r_f`。Mirror 需要 `sample_f`，Red／Blue sideband 需要 `r_f`。工作檔保存資料庫路徑、界限原精度與 transition 設定；編輯其他欄位不改界限。即使資料庫不在本機也可 Open 查看 fit，按 Search 才查檔。 [`read_fluxdep_database_info`](database.py) 讀 search HDF5 的 ranges、參數表與 energies 維度，不讀 energy values 或建立 search cache，依 [ADR-0080〈獨立性〉](../../../../../docs/adr/0080-datafile-generic-container.md#獨立性)與通用容器分開。

[`FluxDepState`](state.py) 分開存對齊、原生採點和 region mask。改對齊不搬原生採點；Align 或 Sample 不改 region mask。Filter／Search 以目前對齊投影 flux。影響當次搜尋依賴的對齊、點或遮罩變更後，該次 fit 顯示過期原因；Show 仍取當次搜尋的點與背景。只改可保存的搜尋設定不清 fit，通過 Search 的輸入檢查才替換搜尋輸入並清舊 fit。 [`FluxDepSearchOwner`](search.py) 保證單一搜尋及終局的版本核對；hide 或 detach 不取消。

Search 用最多四個執行緒，顯示進度並接受 Cancel。沒有點、沒有可行參數或沒有線能解釋這些點時，狀態列說明原因，不產生 fit。成功後，Show 用模型線的顏色畫被解釋的點，用灰色空心圈畫未被解釋的點。

Open 還原 fit 參數與檔內的解釋點數，不還原第二名、過期標籤或逐點診斷。Show 將已存模型疊到目前的譜與點；這些點用單一顏色。重開後的摘要見 [Show 結果](ui/README.md#show-結果)；重新 Search 才產生逐點歸屬。 [`services.viz.render_fit_result`](services/viz.py) 接合模型與圖；格式見 [Fluxdep plotting](../../../plotting/fluxdep/README.md)。診斷圖失敗只報警告，fit 仍可查看和匯出。

## Export

**Predictor:** 指定輸出檔。欄位空白時用 [Browse…](../analysis_project/README.md#選填的寫回目標)，依目前第一張譜建議檔名（例如 `coil_predictor.json`）。要更新 global，再用[共用 Entry／Qubit 欄位](../analysis_project/README.md#選填的寫回目標)選元件。這些欄位不寫進工作檔，也不因 Open 而清除。Dispersive 可直接開啟輸出的路徑；要在 Measure 的 [Predictor 選單](../../session/README.md#獨立-predictor)選取，將檔案寫到該 entry 的 `analysis/predictors/`。

有輸出路徑、目前的 fit 與至少一張已對齊的譜才可匯出。搜尋輸入鎖住或 fit 過期不擋匯出，不要求有效的 Filter 格點或發布遮罩。搜尋中不可匯出。採點尚未發布時另見 [J3 等待限制](ui/twotone.md#j3-分開計算當前預覽與發布結果)。能量取 fit；frame 取目前 J2 的對齊、採集快照及 flux jump，不取 J6 的點或遮罩。按目前的譜順序分段；未對齊的譜仍可標記分段。

成功訊息列 offset、各儀器的 signed period 與單位、對齊譜數及推導警告。有寫回時，另列元件、period 舊值與新值及 planner 警告。如果 global 已提交但 predictor 寫檔失敗，訊息會說明已更新的元件；排除錯誤後可再匯出。寫回不以資料集的 offset 更新元件，見 [ADR-0082〈量測 writeback 與獨立分析匯出〉](../../../../../docs/adr/0082-component-flux-frame.md#量測-writeback-與獨立分析匯出)。

## Architecture and owners

[`FluxDepGuiBehavior`](app.py) 組裝 Controller 與 MainWindow。啟動輸入見 [GUI 組合根](../../../../../apps/README.md#從-cli-組裝-app)與 [lab 注入接縫](../../../../../zcu_lab/README.md#lab-組裝與註冊)。 [ADR-0064](../../../../../docs/adr/0064-process-startup.md) 與 [ADR-0072](../../../../../docs/adr/0072-module-boundaries.md#分析-app-的輸出與寫回)定義組合根和非 Qt 接縫。

[`Controller`](controller.py) 持 State、同步 services 與 app bus；完成 owner-thread 更新才發 [`event_bus.py`](event_bus.py) 宣告的 typed facts，由 `BaseEventBus` 依 payload 型別投遞。Worker 只交付結果，預覽交付不寫 State。 [ADR-0088〈OwnerScheduler port〉](../../../../../docs/adr/0088-gui-state-owner-and-versions.md#ownerscheduler-port)說明 owner 序列化。

[`FluxDepInteractiveOwner`](interactive.py) 持各譜的 Align、OneTone、TwoTone context，Filter 則跨譜共用。Align／Sample 缺發布結果時，首次開頁才發布初值；Filter 重開也可補新譜的遮罩。Align、Filter 或 TwoTone 不因值相同而重發；外部改線同步跟隨的 Align session 並清除 Undo／Redo 歷史。採點提交一起保存原生點及 picker state。改 Type 捨棄該譜的 Align 和 Sample session（含編輯歷史）及 TwoTone 偵測快取，不讓舊 Type 的 Auto Align 結果改線。Filter 讀當下的點、對齊與格點，不快取點雲；外部變更若與 Session 分歧，下次提交用 Session。移除光譜也移除 context、顯示及遮罩；跨譜 Filter 若有該譜的遮罩，就清掉 Undo／Redo 歷史，避免新譜同名時復活舊遮罩。畫面由 `page_status` 讀取發布進度和失敗理由。Qt 掛接與拆除見 [Fluxdep UI](ui/README.md#命令結果與拆除)。

## 關窗

先處理[未存變更](#分析工作檔)。若 J3 正待發布，Save 不可用，可取消去等或選 Don't save。確認後停用編輯與預覽排程，停止接收新背景工作，要求搜尋取消。等待採點、預覽與搜尋交付共 5 秒；都結束就關窗。逾時保留視窗和圖，讓使用者再等一個 5 秒或強制關閉。強制關閉不交付尚未交付的結果，釋放畫面、owner 與 log；若仍有工作，用 Qt event loop 的退出碼結束，不等 worker 繼續。理由及和 Measure 的差異見 [ADR-0066〈Fluxdep 關窗〉](../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)。

## 中性模組的依賴

[ADR-0072〈可執行投影〉](../../../../../docs/adr/0072-module-boundaries.md#可執行投影)規定 `fluxdep-core-no-gui` 的匯入限制。Core 使用 [analysis 的 frame 推導](../../../analysis/fluxdep/flux_frame.md#推導-predictor-flux-frame)與 [resources 的 predictor codec](../../../resources/README.md#entry-分析格式檔)，不依賴 MCP、GUI state 或硬體。

## Reference

### `export_fluxdep_fit`

[`export_fluxdep_fit`](core.py) 寫 [v2 predictor](../../../../../docs/storage-format-history/predictor-v2.md)，回 [`FitExportReceipt`](#fitexportreceipt)。傳入輸出路徑、GHz 的 `(EJ, EC, EL)` 與按預期分段順序排列的完整 `Mapping[str, FluxdepSpectrum]`。要寫回同時傳 `ExportTarget` 和 [`ExportPlanner`](#exportplanner)。驗證、提交順序與失敗契約見 docstring。此函式不檢查 fit 新舊，也不替 caller 接受結果。

### `FitExportReceipt`

[`FitExportReceipt`](core.py) 只在成功寫出 predictor 時回傳。各欄位的型別及無寫回時的值見 docstring。

### `ExportPlanner`

[`ExportPlanner` 與 `ComponentExportPlan`](core.py) 接 detached component 與 `DerivedFluxFrame`，只規劃帶符號的 period 欄位及警告，不寫檔。Lab 的實作見 [Fluxdep 寫回接縫](../../../../../zcu_lab/README.md#fluxdep-的寫回與元件-flux)。

### `Controller.export_params`

[`Controller.export_params`](controller.py) 在 owner thread 檢查 fit、對齊與背景計算狀態，再把目前的工作交共用匯出器。缺 fit、對齊或背景工作未完成時以 `FailedPreconditionError` 拒絕。

### `spectrum_result_from_entry`

[`spectrum_result_from_entry`](state.py) 供結果疊圖使用。它由 half 與 signed period 建 affine mapping，從原生點重算 flux。不複製其它陣列，保留空 snapshot，缺則省略。
