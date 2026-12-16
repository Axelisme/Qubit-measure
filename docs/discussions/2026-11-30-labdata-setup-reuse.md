---
date: 2026-11-30
status: active
superseded_by: null
related:
  - docs/discussions/2026-11-27-native-rclone-labdata.md
  - docs/data-sync.md
basis:
  repo: 6491cda413d625ea03962179dbc442ca993a2ee1
  external: rclone Web GUI 1.1.11
---

# LabData setup 預設沿用兩端根

## 結論

使用者 2026-11-30 同意 `setup` 先顯示已儲存的兩端根，直接按 Enter 就沿用，不開瀏覽器。首次設定或改根仍走官方 Web GUI。當時只改設定流程，不改設定格式，傳輸沿用 [rclone 原生命令的分工](2026-11-27-native-rclone-labdata.md)。[資料同步指南〈沿用或更改已儲存根〉](../data-sync.md#reuse-or-change-saved-roots)說明操作。

## 為什麼只改預設流程

原 `setup` 重跑時不像傳輸命令會讀已保存的根，還要重選雲端目錄、回終端確認。Web GUI 的 Explorer 回上層時可能顯示快取而不重新列舉，終端仍顯示下層。離線原型把目前目錄和本機根放同一頁，可返回上層直接保存；使用者確認效果，但不願增加前端維護和 UI／UX 設計成本。

因此不做客製選根頁。改根時仍在官方 Explorer Refresh，回終端核對，見[資料同步指南〈First setup〉](../data-sync.md#first-setup)；直接輸入已知遠端路徑的旗標等重複需求出現再議。原型只用示範資料，未入庫；目錄快取可查 [rclone Web GUI 1.1.11](https://github.com/rclone/rclone-web/blob/1.1.11/src/lib/query.ts)。
