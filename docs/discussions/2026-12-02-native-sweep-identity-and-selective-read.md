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

[ADR-0080 的選讀介面](../adr/0080-datafile-generic-container.md#選讀單一變數)讓離線工具先核對 IQ 和座標。壞 cfg 不能消除這項結果。四個現行掃描變體各有自己的 tag 和具名 cfg，只要求自己使用的掃描欄位。Native 掃頻座標存 Hz，操作面和 Result 用 MHz。既有 Labber 匯入對兩個舊共用 tag 身分只保全原始檔，不替它們選擇變體。

使用者先問名字是否符合行為，以及方案是否容易維護。評估後裁定：「好， 那就照这样子」。

## 問題

候選的 `inspect` 只確認了軸和 dtype。若 `docs/cfg` 不是 JSON，完整 `load` 無法交付 IQ 和座標。轉換時刪除 `/vars/signal` 也會讓其他 HDF5 group 的舊連結失效。另一方面，具名 tag 仍能搭配同名雙軸 cfg。只提供另一軸的屬性物件可以通過原本只查 dict 的驗證。

## 比較過的選項

- 新增單一變數選讀，與完整 `load` 共用解碼。離線工具有足夠資料核對歷史 IQ；完整 Load 仍是另存的必要條件。另存保留 `/vars/signal`，只追加現行變數。
- 為兩個家族分別宣告 gain、freq cfg，共用兩組取得資料與分析的計算。Run 依變體取所需設定，圖用變體自己的掃描軸，不用歷史 cfg 猜軸。新版 cfg 依 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#cfg-欄位改名與-schema-版本) 升 major，不留舊名。
- 讓 Labber 匯入把舊共用 tag 原樣寫成 Native，或逐筆猜測變體。不採用。前者寫出現行 Load 無法開啟的檔，後者超過現有資料能證實的範圍。[既有保全方式](../../migrations/storage_migration/README.md#native-歷史證據)保留來源與 evidence。新的 mapping revision 拒絕復用舊 Native 分配。
- 在離線工具寫第二個 HDF5 decoder。不採用。這會讓工具與容器在維度、單位或連結的邊界上得出不同結果。

## 留下的問題

舊掃頻、長度與 T1 共用 tag 不在另存範圍。T1 有 AC-Stark 係數時的轉換與舊軸標留給後續處理。本批只修正顯示原始掃描座標時的名稱和單位。

## 依據

遵循 [ADR-0090](../adr/0090-working-document-validation.md#資料容器的讀取契約) 的按需讀取，以及 [ADR-0072](../adr/0072-module-boundaries.md#使用者空間的依賴原則) 的離線依賴方向。沿用[舊 Zigzag gain 離線另存](2026-12-02-zigzag-gain-offline-cutover.md)的三層辨識和不覆寫規則。本次審查使用合成的錯誤 JSON、屬性物件和 HDF5 連結重現問題，原始工作檔未入庫。
