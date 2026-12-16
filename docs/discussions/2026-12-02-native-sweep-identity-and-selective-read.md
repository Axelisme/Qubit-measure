---
date: 2026-12-02
status: active
superseded_by: null
related:
  - 2026-12-02-zigzag-gain-offline-cutover.md
basis:
  repo: 57d66c2d252f475035a83d96cf7c2572ca9fb6d5
  external: null
---

# 掃描身分與容器選讀

## 結論

使用者先要求評估維護成本與名稱是否符合實際行為，2026-12-02 核准：離線工具先讀所需量測變數，核對 IQ 和座標，再處理 cfg；壞 cfg 不抹去資料辨識。Zigzag Scan 和 T1 Tone Sweep 的 gain、freq 共四種變體，在 [v2 實驗索引](../../zcu_lab/v2/README.md)各有 tag 和具名 cfg，只要求自己用的掃描欄位。Native 掃頻座標存 Hz，操作面和 Result 用 MHz。既有 Labber 匯入遇兩個舊共用 tag，只保全檔案與證據，不替它們選變體。

## 為什麼只看容器結構不夠

原候選 `inspect` 只驗軸與 dtype，壞 JSON 又讓完整 `load` 交不出 IQ 和座標。另做一份 HDF5 decoder 會使單位、維度或連結的判讀分兩套。改用 [ADR-0080 的單一變數選讀](../adr/0080-datafile-generic-container.md#選讀單一變數)，與完整 Load 共用解碼。選讀成功不表示整個檔案有效；另存仍須通過現行 Load，並保留原 `/vars/signal`、只追加 `/vars/data`，避免其他 HDF5 group 的舊連結失效。

只改 tag 仍可能收到同名雙軸 cfg；舊驗證只查 dict，甚至讓只有另一條軸的屬性物件通過。改由各家族分別宣告 gain、freq cfg，取數與分析的計算由兩組家族各自共用。Run 依變體取所需設定，圖用該變體自己的軸，不從歷史 cfg 猜軸。Cfg 改名升 major、不留舊名，通則見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

舊 Labber 原樣寫成 Native 會寫出當時 Load 無法開啟的檔；逐筆猜變體則超過證據。故沿用[兩個舊 tag 及其證據保全規則](../../migrations/storage_migration/README.md#native-歷史證據)，新 mapping revision 不復用舊 Native 分配。

## 當時不處理的資料

舊掃頻、長度、T1 共用 tag 不另存；T1 有 AC-Stark 係數時的轉換和舊軸標留待後續。這次只修正顯示原掃描座標的名稱和單位。[Zigzag 離線另存](2026-12-02-zigzag-gain-offline-cutover.md)仍按家族、版面、cfg 的順序且不覆寫。審查以合成的錯誤 JSON、屬性物件和 HDF5 連結重現問題，原工作檔未入庫。
