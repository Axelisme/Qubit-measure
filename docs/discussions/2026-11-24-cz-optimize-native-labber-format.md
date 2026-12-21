---
date: 2026-11-24
status: active
superseded_by: null
related:
  - 2026-11-23-cz-optimize-labber-selection.md
  - 2026-11-24-cz-optimize-search-space.md
basis:
  repo: afe83cadce8c19ee1674131cfef2bf4c2db82181
  external: null
---

# CZ 最佳化的具名 Native 與 Labber 欄位

## 結論

Designer 於 2026-11-23 依授權決定具名保存參數，同日由 Designer 修正自己的代裁：另存顯示資料，不加回播介面，也不放寬共用 cfg 驗證。落地方案以具名 Native 變數保存候選參數，每欄有自己的單位，旋轉角用 rad；Labber 選同一組參數和 `peak`，不匯出計數、起點包絡或無軸欄位。Native 是可重開的正本。[評估 0 播原 pulse 的選擇](2026-11-24-cz-optimize-search-space.md#結論)保留原 pulse cfg，另存顯示包絡、表示和起點時長（s），畫圖不必重新讀資產。[Run 固定值的後續裁定](2026-11-24-run-values-native-document.md)另決定這類時長的保存位置。2026-12-21，使用者裁定[移除 CZ optimize 的普通與 heralded 入口](../storage-format-history/2026-12-21-two-qubit-experiment-removal.md)，本篇不再對應現行程式。

## 為什麼不留參數矩陣

[前案](2026-11-23-cz-optimize-labber-selection.md)以一個 `params` Variable 存無因次節點、共同倍率和兩個旋轉角，卻只能給一種單位。用 `VariableZSpec.index` 依 evaluation 投影成具名欄位，Load 再重組，就不用保存第二份矩陣。兩份表示的內容可能不一致，reader 還得決定以哪一份為準。擴共用 schema 給每欄單位又會改其他實驗讀寫。

內建 DRAG、非對稱 arb、ramp 及 DDS 平台不同高的 flat-top 都可能不能用初始樣條重現。用擬合樣條播起點會改校準脈衝，拒絕無法重現的起點會排除原可用的 flat-top。曾考慮存編譯後樣本來播，最後讓原 cfg 負責播放，只另存畫包絡與頻譜的資料，不為顯示新增回播介面。

## cfg 與舊檔

若讓 Load 一律不讀資產，就要改 RB 和 chevron 共用的 cfg 驗證，因此不採。資產搬移或被同名檔替換時，若 cfg 無法還原，仍保留 Result 和 metadata、回 `cfg_issue`。Analyze 可產圖，但不畫來自 cfg 的避頻帶，也不提寫回；CZ guide〈Read the figures〉（當時的 `zcu_lab/v2/two_qubit/cz_optimize/guide.md`，已刪除）說明缺 cfg 仍可讀哪些圖。現行通則見 [ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

使用者 2026-11-24 指出相容分支會增加維護負擔，要在照讀與拒絕間選容易維護的方式。CZ 當時只有模擬測試資料，因此沿用 [two-qubit 格式切換](2026-11-22-two-qubit-native-axis-cutover.md)，不加舊欄位 reader，保留原檔以原版開啟，不外推到有實機資料的家族。當時的欄位見 basis commit 的 `cz_optimize/_result.py`；同一個檔案（已刪除）後來改採[後來的 Fourier 表示](2026-11-25-cz-optimize-fourier-basis.md)。原調查與裁決工作檔未入庫。
