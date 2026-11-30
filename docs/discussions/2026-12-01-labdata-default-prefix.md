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

使用者確認「我觉得可以用点 data sync， 然后 prefix 这样存」，並要求 Git 忽略該設定、移除舊工具的 `.result-transfer/` 忽略規則。採用 [Data sync 的預設範圍決策](../../lib/zcu_tools/utils/data_sync/README.md#預設傳輸範圍的決策)。兩端整根改用 `--all` 明確選擇。

## 問題

當時省略 prefix 會操作兩端整根，使用者平常只想傳輸這個 checkout 的資料。對 `sync` 來說，範圍也決定 rclone 可以刪除哪些目的端檔案。原有的 `status` 可從 checkout 的資料連結推導 prefix，卻沒有另存預設傳輸範圍。

## 選項與取捨

`setup` 可以把操作者輸入的 prefix 存在 checkout。這需要先設定一次，但修改或弄壞資料連結都不會改變傳輸範圍。另存一行 prefix，也不用轉換已保存的兩端根設定。

遵循[原生命令的先例](2026-11-27-native-rclone-labdata.md)，仍由 rclone 處理選定範圍內的傳輸、刪除及歷史。只改腳本選擇範圍的方式。也保留 [setup 沿用兩端根的先例](2026-11-30-labdata-setup-reuse.md)，因此只改 prefix 時不用開啟瀏覽器。

## 淘汰的做法

不以資料連結推導預設。使用者擔心連結漂移或失效會改變傳輸行為。也不在沒有預設時退回整根，因為「未設定」不應擴大傳輸或刪除範圍。

## 留下的問題

原本省略 prefix 來操作整根的命令需加上 `--all`。既有 checkout 不從連結自動取得預設，操作者必須用 `setup` 選擇。

## 依據

- 本 repo 的原生 LabData CLI、checkout 連結狀態及上述兩篇先例。

## 後記

同日裁決讓 `setup` 和 `link` 共用 prefix 設定流程，`status` 不再檢查連結。見 [checkout 的資料連結與傳輸共用 prefix](2026-12-01-labdata-checkout-prefix.md)。
