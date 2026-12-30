**讀者：** framework-dev。查找量測產物的輸出預覽、保存放行及逐檔交付狀態。

# Measure artifacts

Adapter 實作 [`ArtifactHandover`](handover.py) 所定義的內容交接；`SaveService` 接收產物，不解讀實驗結果。[ADR-0063〈Run 輸出位置與 writer 權責〉](../../../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)定義各 writer 的權責；[ADR-0092〈七項政策〉的 G4](../../../../../../docs/adr/0092-experiment-figure-presentation.md#七項政策)說明保存選定產物整組圖，與擷取目前圖的分界。

## 輸出規劃

[`SaveService.plan_layout`](save.py) 依 Result／Database roots、歷史 metadata 和 adapter 的 stem 固定一組 `OutputPlan`。它保留 [`bind_run_outputs`](../../../../resources/entry/README.md#bind_run_outputs) 的 binding 和據此建成的 layout；Save 用 layout 寫檔、用 binding 準備 ledger，不在寫到一半時重綁。自訂命名從 [`Adapter.save_stem`](../adapter/value.py) 進入，預設見 [`default_save_stem`](../../../../resources/entry/README.md#default_save_stem)。

預覽只用 layout，不新增目錄或更改保存狀態。先用 [`has_native_metadata`](../../../../experiment/metadata.py) 檢查必要 key 是否存在，不驗每個值。接著 planner 只驗命名相關欄位。必要 key 缺漏或歷史命名欄位壞掉時，保留產物宣告但不顯示預覽。`OutputPlanningError` 的 pane 處理見 [Run、Load 與 pane 提交](../services/README.md#runload-與-pane-提交)。Layout 建好後，[`ArtifactTracker.replace_section`](tracker.py) 才逐成員展開預覽。這時的路徑衝突或越界不是 `OutputPlanningError`，也不略過單檔；整次 pane 交換在發布前失敗。

Save 在命令送出時重新規劃。它在任何輸出前驗證完整 native metadata 並保留全部 key；寫 native 資料另核對 experiment tag，analysis-only 不核對。規劃失敗拋原例外，不回 `SaveReport`。Save 逐個輸出展開和檢查路徑，不先驗整批。若輸出已寫、最後追加 ledger 失敗，例外會往外傳，不發布新報告或回滾已寫檔案。沒有可重查這一次逐檔結果的收據；現存同路徑檔案不一定是這次輸出。

## Save 的放行

[`SaveService`](save.py) 先查 tab 存在（`unknown_tab`）和 Run result（`no_run_result`），再查 reload／shutdown、tab idle、native schema 必填 key（`storage_unavailable`），最後驗整份 metadata。Run 當時的 storage 不是前提。與 tab gate 和 lease 的分界見 [ADR-0066〈問題與決策〉](../../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)。

## 保存狀態

Recipe 如何固定要保存的 Run，見[保存 Run](../../../../mcp/measure/recipe-authoring.md#保存-run)。

**規則。** Save All 與 RPC 的 `artifacts="all"` 只寫狀態不是 SAVED 的產物。這次呼叫若換了 comment，也重寫量測資料，因為註解存在資料檔裡。全部已 SAVED 時不寫檔、不追加 ledger，也不發事件，只回 Run ID 與空的 outputs。單列 Save、`save_data` 與明列的 refs 照樣重寫，Labber 因此多一份新檔。

**依據。** 使用者 2026-12-22 裁定 Save All 不重存已存的項目。原本的 `all` 含 SAVED，每按一次 Labber 就多一份 `_1.hdf5`。

關分頁、關窗和 `raw_data.saved` 看 [`TabSnapshot.has_unsaved_data`](../services/ports.py)。Load 的資料已在原檔，不算未保存，關閉時不提示。它在 Data 分頁仍是 NOT SAVED，因為目前的 roots 下還沒有副本，操作者可用 Save 存一份。

[`ArtifactTracker.apply_report`](tracker.py) 以最新報告取代所選產物的輸出狀態。報告給實際路徑和逐檔成敗，失敗項不保留上次成功的連結，不等於刪除舊檔；未選的產物不受影響。預覽的 reserved outputs 不表示已保存。

[`ArtifactSaveCenter`](save_center.py) 只顯示 tracker 的狀態和轉交保存意圖。全部已 SAVED 時停用 Save All 和各列 Save。顯示未保存產物時，按鈕仍要求 idle、可寫與 active context；後者是 Qt 的額外門檻，並非 `SaveService` 的來源條件。保存與寫回的依賴分界見 [Measure〈Owners〉](../README.md#owners)。
