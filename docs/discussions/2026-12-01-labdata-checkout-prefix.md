---
date: 2026-12-01
status: active
superseded_by: null
related:
  - docs/discussions/2026-12-01-labdata-default-prefix.md
  - docs/data-sync.md
  - lib/zcu_tools/utils/data_sync/README.md
basis:
  repo: 6620f60c370965be14744482bf9c4072fe5d6d12
  external: null
---

# Checkout 的資料連結與傳輸共用 prefix

## 結論

使用者 2026-12-01 裁定，`setup` 選 prefix 和 `link <prefix>` 共用同一流程：先檢查、建立或確認兩個資料連結，再保存 `.data-sync/prefix`。預檢遇到衝突路徑不覆寫、不改設定。建立途中失敗則不保存新 prefix，但前面已建好的目錄或連結不回滾。預設傳輸與 `status` 都只讀設定，整根仍須 `--all`。現行[連結 checkout 的操作](../data-sync.md#link-a-checkout-or-open-another-source)說明如何處理衝突。

## 為什麼只選一次

[前案](2026-12-01-labdata-default-prefix.md)已讓傳輸自己讀設定，但 `status` 同時報保存值和連結推導值，`setup` 和 `link` 也各改一邊。改欄名只能解釋兩個值，不能讓設定一致。使用者要求不要以檢查連結取得 prefix，並同意由兩個命令共用寫入流程。

建立連結仍要檢查檔案以免覆寫。讀取時則不隨連結漂移：手動搬連結不改 prefix，`status` 不再診斷失效連結。要換位置，先處理衝突再執行 `link <prefix>`。現行 owner 見[同步模組的預設傳輸範圍](../../lib/zcu_tools/utils/data_sync/README.md#預設傳輸範圍的決策)，當時 CLI 見 basis commit。
