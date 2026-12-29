**讀者：** operator、framework-dev、agent。換回舊版程式後 GUI 沒有還原分頁時，查原因和處理方式。

# GUI 記住 workflow 分頁的草稿

GUI 關閉時寫的 `measure-session.json` 多了 `workflows` 陣列。每筆是一個 workflow 分頁的名稱，以及 Plan 與 Tunables 兩份草稿的 JSON 原文：

```text
{"version": 1, ..., "tabs": [...], "workflows": [{"name": "overnight", "plan": "{...}", "tunables": "{...}"}]}
```

沒有開 workflow 分頁時也會寫空陣列。檔案的 `version` 仍是 1，其他欄位不變。Run 紀錄和圖不在這個檔裡，Library、point 參數和 Run 存檔都沒有改。

## 換版本時

- **新版讀舊檔：** 照常還原，沒有 workflow 分頁。
- **舊版讀新檔：** 舊版不認得 `workflows`，整份讀不了，SoC、devices、entry 和分頁都不還原。狀態列寫 `1 failed`，log 寫 `Startup could not read session cache`。舊版關閉時會用當下狀態覆寫這個檔。要暫時換回舊版並保留分頁，先備份 `measure-session.json`。
