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

使用者同意讓 `setup` 先顯示已儲存的兩端根，按 Enter 沿用，不啟動瀏覽器。首次設定或改根時仍用官方 Web GUI。傳輸指令與設定格式不變。操作方式見[資料同步指南](../data-sync.md)。

## 問題

傳輸命令已讀取設定，重跑 `setup` 卻不會顯示或沿用既存根。操作者必須重選雲端路徑，再回終端機確認。Explorer 有時從快取顯示上一層，沒有發出新的目錄列表請求，終端機因此可能仍顯示子目錄。

## 選項與取捨

沿用時不啟動 GUI，讓操作者只在初次設定或有意改根時重選路徑。也做了離線選根原型，在同一頁顯示目前目錄與本機根，能在回上層後直接保存。

## 淘汰的做法

使用者確認原型達到效果，但指出「會增加維護難度，以及UIUX設計要花時間」，不採客製選根頁。沿用 [rclone 原生命令的決策](2026-11-27-native-rclone-labdata.md)，不改傳輸責任，也不增加需要維護的前端。

## 留下的問題

改根時仍需在官方 Explorer 按 Refresh，再回終端機核對。直接輸入已知遠端路徑的旗標留待有重複需求時再決定。

## 依據

- 本 repo 的 `setup` 與 [rclone Web GUI 1.1.11 的目錄快取](https://github.com/rclone/rclone-web/blob/1.1.11/src/lib/query.ts)。
- 離線選根原型只用示範資料，未入庫。
