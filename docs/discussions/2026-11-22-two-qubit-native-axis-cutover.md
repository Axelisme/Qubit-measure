---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-10-14-artifact-persistence.md
  - 2026-11-20-experiment-naming-and-display.md
  - 2026-11-22-two-qubit-identity-and-neutral-positions.md
basis:
  repo:
    before_task: 47fbcf5e8024372cf2655faf28e4325877b0c389
---

# Two-qubit 新 native 軸名與舊格式

## 結論

使用者 2026-11-22 裁定 two-qubit 新檔改用中性位置軸名。舊檔原樣保留，不相容 layout 由既有 Load 拒絕，用舊版開啟。這個取捨只適用已確認只有模擬器測試資料的家族；[ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)說明不確定資料來源時的處置。

## 為什麼只升 cfg major 不夠

Native restore 先驗結果 layout，才解讀 cfg。即使 shape 相同，`terminal_f1` 和 `terminal_qubit1` 也不是同一個軸。裁定前，合成 joint_readout 的原 spec 可完整 roundtrip 36 個計數；只換新宣告，舊檔就在結果軸驗證被拒絕。這不同於 Local Z 的 cfg-only 改名：layout 相容時，仍可回傳 Result、metadata 和 `cfg=None`。

- 保留 F1/F2 舊軸、只改 cfg、表單和圖，舊檔能讀，但新 HDF5 仍是舊名。另加一組持久 key 與顯示 label 也不能消掉既有 layout 差異，本案不需要通用格式機制。
- 支援兩套 layout 要由實驗聲明歷史 layout，讓共用 restore 按完整軸和變數辨識，還要處理錯序或混合宣告。不能把 cfg major 當結果格式版本；通用容器也不負責實驗歷史。
- 使用者說「我沒有舊資料，可以直接換到新格式」，並說 chain、herald 和 two_qubit 沒跑過實機，只有模擬器測試資料。因此採改動最小的嚴格切換，不為舊檔加 reader 或離線轉換。這次未批准改 chain 或 heralding 格式，未取消 cfg 版號或原檔保留規則。

## 範圍與依據

Two-qubit 當時只改位置軸名，不改 tag、變數、原始 Result 欄位、軸序、座標、單位、shape 或 dtype。舊宣告可查 basis commit；原始調查及合成檔未入庫。操作員如何以對應版本開舊檔，見 [two-qubit guide 的通用 Load 操作](../../zcu_lab/v2/two_qubit/guide.md#open-defaults-and-manual-apply)。
