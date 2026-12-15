# Measure artifacts

**讀者：** framework-dev、agent。查找量測輸出預覽、保存與狀態投影的 owner。

## 輸出規劃

`SaveService.plan_layout(tab, record, saved_at)` 為預覽與 Save 計畫同一組輸出位置。
它使用注入的 Result／Database roots、歷史 metadata 的 entry／point，以及 adapter 的 stem。無 entry 或 point 時的路徑規則見 [entry〈bind_run_outputs〉](../../../../resources/entry/README.md#bind_run_outputs)。
`OutputPlan.binding` 是 `bind_run_outputs` 的結果，`OutputPlan.layout` 由該 binding 產生。
預覽只用 layout，不讀 `run.storage`、不建立目錄，也不改變保存狀態。
Save 使用 layout 寫檔，並以 binding 準備 ledger，不重新綁定目的地。

Composition root 將 planner 注入 Run、Load、Analyze 與 PostAnalyze。
規劃成功便顯示預覽，不要求仍有原 storage 或 live entry／point。Metadata 缺 native schema 必填 key 時保留產物宣告，但沒有預覽。
`pane_commit` 遇到歷史命名欄位的 `MetadataFieldError` 時只略過預覽，讓 Load 保留檔內原始內容。若 planner 拋出其他例外，`pane_commit` 在交換前把它包成 `OutputPlanningError`。Load 重拋原例外，不替換舊結果；Run、Analyze 與 PostAnalyze 則提交結果，但不預排輸出。這個分支不處理後續依 layout 展開個別產物路徑時的錯誤。各 operation 如何交付終局，見 [services〈Run、Load 與 pane 提交〉](../services/README.md#runload-與-pane-提交)與 [〈Run 證據〉](../services/README.md#run-證據)。
Save 重新規劃。若規劃仍失敗，原例外往外傳，不回 `SaveReport`。它在任何輸出前完整驗證 native metadata 並保留全部 key；Native 資料保存另核對 experiment tag，analysis-only 保存不核對。

`ArtifactTracker` 保存 declarations 與最新 report 的輸出狀態。
預覽是 reserved outputs，不表示已保存。
Save report 發布實際路徑與每個輸出的成功或失敗，部分失敗不回滾已寫檔案。
`ArtifactSaveCenter` 只投影這些狀態與送出保存意圖，不決定路徑或編排 writer。
保存與寫回保持獨立，由 `measure-artifacts-no-writeback` 與
`measure-writeback-no-artifacts` import contracts 檢查。

## Save 的放行

[`SaveService`](save.py) 找不到 Run result 時回 `no_run_result` 與 `No run result available to save.`；結果缺 native schema 必填 key 時回 `storage_unavailable`，不因缺 Run 當時的 storage 而拒絕。

保存權責見 [ADR-0063](../../../../../../docs/adr/0063-persistence-ownership.md#run-輸出位置與-writer-權責)，與 tab guard、operation 的分界見 [ADR-0066](../../../../../../docs/adr/0066-operation-lifecycle.md#問題與決策)。
