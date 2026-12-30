**讀者：** framework-dev。查找量測產物存哪些檔、何時拒絕保存，以及如何回報逐檔結果。

# Measure artifacts

一個 artifact 是一個名字，加上要一起寫的檔。[`SaveManager`](manager.py) 記住一個 Run 或開啟的檔案可以存哪些 artifact，負責換掉、存檔和回報狀態。它不認得 Run、實驗或存檔位置。[`SaveControlFacet`](control.py) 放行 Save、呼叫它，再寫 ledger。Adapter 依 [`ArtifactHandover`](handover.py) 交出內容，碰不到路徑和寫檔。

[ADR-0063〈Run 輸出位置與 writer 權責〉](../../../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)說明位置何時決定、為何重存會覆寫；[ADR-0092〈七項政策〉的 G4](../../../../../../docs/adr/0092-experiment-figure-presentation.md#七項政策)說明保存選定產物整組圖，與擷取目前圖的分界。

## 輸出規劃

按 Run 時，[`GuardService.capture_run_inputs`](../services/guard.py) 向 adapter 取檔名前段；不合法就以 `unsavable_name` 拒絕，不開始取數。自訂命名從 [`Adapter.save_stem`](../adapter/value.py) 進入，預設見 [`default_save_stem`](../../../../resources/entry/README.md#default_save_stem)。量完後 Run pane 帶著算好的 [`SaveLayout`](../../../../resources/entry/README.md#savelayout)，之後的階段都用它。

[`pane_commit`](../services/pane_commit.py) 發布一個階段時，決定該階段存哪些檔：

| 階段 | 名字 | 檔案 |
| --- | --- | --- |
| Run | `data` | `data.h5`，再加 Labber |
| Analyze | `analysis` | 每張具名圖的 PNG，再加分析 JSON |
| Post | `post_analysis` | 每張具名圖的 PNG，再加分析 JSON |

換掉一個階段時，也拿掉它和下游階段原有的 artifact。名字或路徑和其他 artifact 重複時拋 `ValueError`，該階段不發布。開啟的檔案沒有 `data`，因為框架不改那個檔；`data` 這個名字仍保留。預告直接列出這些檔的路徑，不讀磁碟或建目錄。

## Save 的放行

[`SaveControlFacet.save_artifacts`](control.py) 在寫檔和改狀態前依序檢查：tab 存在（`unknown_tab`）、有 Run result（`no_run_result`）、沒有 reload 或 shutdown、tab idle、選到的名字存在且至少有一個、metadata 完整。開啟的檔案不能改註解。與 tab gate 和 lease 的分界見 [ADR-0066〈問題與決策〉](../../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)。

## 保存狀態

Recipe 如何固定要保存的 Run，見[保存 Run](../../../../mcp/measure/recipe-authoring.md#保存-run)。

**規則。** Save All 和不指名的 RPC 重寫全部 artifact，已存的也重寫。要改 Save All 存什麼，改 [`SaveManager.select`](manager.py)。

**依據。** 使用者 2026-12-30 裁定。先前跳過已存的項目，是因為每重存一次就多一份 Labber。改成覆寫後沒有這個問題，也不必再判斷哪些要跳過。

只指名部分 artifact 時，其餘的狀態不變。寫失敗的檔顯示原因，磁碟上仍是前一版，其他檔照寫。改註解後，已存的 `data` 顯示 UNSAVED CHANGES，直到下次 Save。檔案寫完但 ledger 追加失敗時，例外往外傳，寫成功的 artifact 也顯示 UNSAVED CHANGES；再按一次 Save 就會重寫並補記。

[`ArtifactSaveCenter`](save_center.py) 只顯示狀態和轉交 Save All。分頁 idle、可寫且有東西可存時就能按，不要求目前開著 entry。保存與寫回的依賴分界見 [Measure〈Owners〉](../README.md#owners)。
