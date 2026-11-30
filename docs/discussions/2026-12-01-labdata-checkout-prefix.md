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

`setup` 設定 prefix 和 `link <prefix>` 走同一個流程。先建立或確認兩個資料連結，再保存 prefix。若已有衝突的連結或路徑，不改設定、不覆寫資料。`status` 和預設傳輸只讀 `.data-sync/prefix`。見 [Data sync 的預設範圍決策](../../lib/zcu_tools/utils/data_sync/README.md#預設傳輸範圍的決策)。

## 問題

[前一版](2026-12-01-labdata-default-prefix.md)已讓傳輸不依賴連結，但 `status` 同時列出保存值和從連結推導的值。`setup` 和 `link` 也各改一邊，正常操作仍可能留下不一致。使用者要求「统一都使用 data sync 和 prefix 下的值啊。不要透过检查连接啊」。

## 選項與取捨

保留獨立設定檔作為傳輸的唯一來源，但讓 `setup` 和 `link` 寫入前先確立資料連結。這樣日常設定只選一次 prefix。建立連結仍要檢查檔案，避免覆寫資料。使用者確認這個分法：「嗯， 同意。行为应该要简单一致」。

## 淘汰的做法

不改名保留第二個狀態欄位，也不從連結推回 prefix。改欄位名只能讓使用者看懂兩個值的來源，不能解決兩個命令分別改一邊的問題。

## 留下的問題

手動搬移連結不會改變保存的 prefix；`status` 也不再診斷失效連結。要改位置，先處理會衝突的檔案或連結，再執行 `link <prefix>`。整根傳輸仍須明確指定 `--all`。

## 依據

- 本 repo 的 LabData CLI 與前一版預設範圍決策。
