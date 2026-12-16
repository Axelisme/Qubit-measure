---
date: 2026-11-25
status: superseded
superseded_by: 2026-11-27-native-rclone-labdata.md
related:
  - docs/discussions/2026-11-25-multi-machine-data-sync.md
  - docs/data-sync.md
  - lib/zcu_tools/utils/data_sync/README.md
basis:
  repo: 517981a0b5064425fac2aae072ba198790a2c253
  external: rclone v1.75.2
---

# 以逐檔基準交接 Labdata

## 結論

當時兩台電腦選同一 prefix 和雲端根，把 checkout 的 `result/`、`Database/` 連到實體 LabData。當時 `push`、`pull` 和雙向的 `sync` 都操作同一對路徑，單向仍讓人選覆寫方向。雙向先列出整份計畫：無基準按修改時間挑較新，同時間須有內容證據；有基準則比兩端各自的變更。未解衝突或單邊刪除，該 prefix 不開始傳輸。2026-11-27 改用 [rclone 原生命令](2026-11-27-native-rclone-labdata.md)，退役的是本文的 Python 判斷和基準。

## 為什麼記兩端各自的狀態

[前案](2026-11-25-multi-machine-data-sync.md)的推拉路徑不對稱，彙整機要和另一台輪流寫同一資料集時，只看現有時間分不出哪邊改過；時鐘偏差或手動保留時間，都可能讓未改的一端覆寫改過的版本。證實內容一致後，才留兩端各自的時間和大小在 LabData，不另加雲端控制檔。如此不必時鐘一致，但無法偵測保留原時間和大小的改寫。

使用者 2026-11-25 指出雙邊已刪除的暫存檔或移動過的位置不該一直留下紀錄。採用的做法是在兩端都不存在且同步成功後清除，讓同名重建視為新檔。不傳播單邊刪除，不做雙向強制或混合檔案內容，因為不能替人決定要留哪份，YAML、HDF5 和 ledger 也無共用的安全合併方式。

## 何時可以搬，何時才能更新基準

確定方向後交 rclone 按清單平行複製，不逐檔啟動程序，也不打包破壞可瀏覽的同構布局。固定版 rclone 的 NUL 分隔清單不按 glob 或行解析。確定方向的檔不因事前缺 MD5 而不傳，使用者不希望維護用不到的防禦設計；但傳完缺核對證據就不能算完成，只更新已驗證基準。已複製的檔不回滾，工具列出未通過的項目請人處理。方案假設兩台輪流寫，不鎖本機、雲端或 GUI，雜湊能力由端點提供。

2026-11-26 落地前發現不分大小寫的目的端可能把兩個路徑寫到同一位置。使用者選在計畫階段攔截衝突、列原名，不自動改名、不等傳後才驗；按目的端回報判斷，不誤擋可區分大小寫的一端。

## 依據

CLI 仍注入程式 checkout，工具不解讀量測格式、不改 GUI 資料根，也不改 [ADR-0072〈分層〉](../adr/0072-module-boundaries.md#分層)的依賴方向。原工作紀錄未入庫。舊版程式契約可用 `git show 7a58bcea3:lib/zcu_tools/utils/data_sync/README.md` 查閱，勿用於現行操作。
