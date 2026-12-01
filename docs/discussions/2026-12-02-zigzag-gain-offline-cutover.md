---
date: 2026-12-02
status: active
superseded_by: null
related:
  - 2026-11-14-lab-dependency-boundary.md
  - 2026-11-22-two-qubit-native-axis-cutover.md
basis:
  repo: c36073b64ab79a2a7d49e588cc498f3d6caa8c3d
  external: null
---

# 舊 Zigzag gain 離線另存

## 結論

先辨識實驗家族，再驗資料版面，最後用 cfg 辨識掃描子型及判斷能否還原。舊 cfg 無法還原，不抹去已辨識的實驗和資料。只在有唯一 gain 證據而且結果能由現行 Load 開啟時另存。規則由 [migrations README](../../migrations/README.md#舊-zigzag-gain--native) 保存。

使用者說：「我认为迁移的重点， 第一个是实验的识别。再来是数据的识别， 最后才是 confi 这类 metadata 的识别。后者的问题不应该影响前者的读取，你可以参考这个设计理念」。

## 問題

舊 `twotone/ge/zigzag_sweep` tag 不區分 gain、freq 和 length。歷史保存程式寫入 `signals.T`，並將掃描軸統稱 `Sweep value`。因此即使辨識出一份合法的兩軸量測，也不能僅從這個軸名斷定它掃 gain。另一方面，先要求 cfg 還原成功，會將可讀的 IQ 和座標一併拒絕。

盤點中的 Zigzag gain Container 檔案全以 `data.h5` 為檔名，不能按檔名平鋪輸出。另存按檔內 `run_id` 分目錄，同批身分重複或目的衝突時先停止。

## 比較過的選項

- 按已保存的 tag 和兩軸版面辨識。只有共用 tag 無法區分子型時，才查看歷史 cfg 的 `sweep` 欄位。版面已辨識但 cfg 不能解碼時，預覽仍列出實驗和版面，不聲稱已驗過實際座標。
- 只換 tag，或用檔名、座標範圍推測子型。不採用。舊存檔軸序和現行 gain 相反，cfg 的 length 或 freq 證據不能當成 gain。
- 對所有來源先跑完整 Load，或用現行預設補 cfg。不採用。前者會讓壞文件掩蓋可辨識的量測，後者會把新設定冒充原始設定。可保留的舊 envelope 照存，讓現行 Load 報告 cfg 不可用。
- 在現行 GUI 或 Notebook 註冊舊 tag alias 或 fallback。不採用。共用 tag 本身無法選 adapter，離線工具也應可整個移除，不讓正常讀檔承擔歷史版面。

## 留下的問題

此工具不轉 freq、length、其他同 tag 版面或 T1 tone sweep，也不修復歷史 cfg。保留原檔及歷史 ledger。另存命令、pending 和退休方式見 [operator 指南](../../migrations/zigzag-gain.md)。

## 依據與先例

- 遵循 [ADR-0063](../adr/0063-persistence-ownership.md#失敗路徑與遷移邊界)。離線程式讀明示來源，不改正常 Load，也不寫回來源。區別舊 storage migration 的 manifest：這次只在獨立路徑另存，不接續或重建歷史 ledger。
- 遵循 [ADR-0069](../adr/0069-experiment-core-and-frontends.md#cfg-欄位改名與-schema-版本)。有效 Result 不以歷史 cfg 能執行為前提，且不補 alias 或預設。區別[只有模擬檔的 two-qubit 換版](2026-11-22-two-qubit-native-axis-cutover.md)：Zigzag gain 有實機歷史檔，所以用離線另存而非只用原版本讀取。
- 遵循 [ADR-0072](../adr/0072-module-boundaries.md#使用者空間的依賴原則) 的 migrations 例外。工具用實際 gain 宣告驗證目的格式，不複製一套現行實驗定義。
- 採用 [ADR-0080](../adr/0080-datafile-generic-container.md#版本與相容規則) 的容器先例。只接 Container 3.x，沿既有容器介面保留未知內容；變更的是實驗 tag 和量測版面，不是容器 major。
- Git `e349e3688` 的歷史 writer 記錄三個掃描選項與轉置。實檔盤點和預檢的原始工作檔未入庫。預檢確認可從歷史 Container 保留複數 IQ、gain 座標和 cfg 文件；只需換軸並將已驗證可整數化的次數轉為 int64。現行目的 tag 和格式見 [gain 宣告](../../zcu_lab/v2/twotone/zigzag_scan/gain.py)。
