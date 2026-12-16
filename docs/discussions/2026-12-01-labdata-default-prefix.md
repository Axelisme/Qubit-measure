---
date: 2026-12-01
status: superseded
superseded_by: docs/discussions/2026-12-01-labdata-checkout-prefix.md
related:
  - docs/discussions/2026-11-27-native-rclone-labdata.md
  - docs/discussions/2026-11-30-labdata-setup-reuse.md
  - lib/zcu_tools/utils/data_sync/README.md
basis:
  repo: a9c1218b1b52deaa2ed94ec860fe418ce6dcb146
  external: null
---

# LabData 的預設傳輸 prefix 由 setup 保存

## 結論

使用者 2026-12-01 裁定由 `setup` 把預設傳輸 prefix 寫進 checkout 的 `.data-sync/prefix`，Git 忽略新設定並移除舊 `.result-transfer/` 忽略規則；後者原來是逐 entry 傳輸 `result` 的 checkout 設定目錄。整根改用 `--all`，沒有預設也不自動選整根。當時設定獨立於資料連結的建立；這部分被[同日共用設定流程](2026-12-01-labdata-checkout-prefix.md)接替，傳輸仍讀設定而不推導連結。

## 為什麼不沿用整根或連結

使用者平時只要傳 checkout 的資料，而 `sync` 的範圍也決定目的端哪些檔可能被刪。舊 `status` 雖能從資料連結推 prefix，連結漂移或失效卻不應改傳輸範圍。另存一行值不必轉換兩端根；既有 checkout 要用 `setup` 選一次，不從現有連結自動填入。只改 prefix 時仍可[沿用兩端根、不開瀏覽器](2026-11-30-labdata-setup-reuse.md)。當時 rclone 繼續管選定範圍的傳輸、刪除和歷史，腳本只改範圍選擇。

## 依據

當時的 CLI 可查 basis commit。現行責任見[同步模組的預設傳輸範圍](../../lib/zcu_tools/utils/data_sync/README.md#預設傳輸範圍的決策)，省略範圍或覆寫預設的用法見[資料同步指南〈Choose a scope〉](../data-sync.md#choose-a-scope)。
