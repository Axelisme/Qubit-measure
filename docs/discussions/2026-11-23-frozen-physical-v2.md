---
date: 2026-11-23
status: superseded
superseded_by:
  - 2026-12-06-secular-coherence-transfer.md
  - ../storage-format-history/2026-12-03-simulator-debug-physical-v3.md
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-16-frozen-simulator-inputs.md
  - 2026-11-23-evolution-full-collapse-operators.md
basis:
  repo_commit: 91421a8d176b796718a4b37245b2bb61cb6cd383
---

# 凍結數值升到 physical v2（已取代）

## 結論

Designer 2026-11-22 代裁，使用者同日覆核接受：凍結場景與 debug capture 升到 physical v2，場景索引和根內佈局仍用 version 1，無 jump 的物理身份與 reference key 不變。12-02 的格式裁定以 physical v3 接替 v2，為共同浴另存有序躍遷線。[共同浴遷移討論](2026-12-06-secular-coherence-transfer.md#凍結場景與留下的問題)記後續重建；[capture 格式變更](../storage-format-history/2026-12-03-simulator-debug-physical-v3.md)說明如何查 v2 舊檔。

## 為什麼升版和另設目錄

把完整 L 放進 v1 時，舊 reader 可能通過 hash 卻忽略 L。若讓所有無 jump 模型都寫空列表，物理未變卻會改 canonical record、pins 和參考 key。把空值寫入再從 hash 剝掉，則會讓記錄內容和驗證看到的內容不同。

v2 當時只在有 jump 時以 `collapse_operators` 保存有序複數矩陣，單位是 `ns⁻½`。缺欄位表示零個 jump；顯式空列表和非法矩陣都拒絕。若沿用舊目錄，無 jump 的同名檔仍會撞到 v1 payload，所以場景另用 `scenes/v1-physical-v2`，capture 另用 `simulator-debug/v2`。未更改的索引不跟著升版；顯式絕對 scene 路徑原樣傳遞。新版拒絕 v1，也不搬、不覆寫舊資料。當時沒有做多版本 inspector，用對應的舊 checkout 查即可。

## 重建與參考解的限度

搬運 gzip 不能證明重建；當時須待另行授權才在新根重建並核舊 pin。參考 producer 只在 miss 時請已選定的 solver 求解。原 secular solver 不支援完整 L，在這種 miss 必須拒絕，不能發布漏掉矩陣的解。

[完整 jump 討論](2026-11-23-evolution-full-collapse-operators.md) 記為什麼固定 H 要保留 L；[共用快取討論](2026-11-16-frozen-scene-storage.md) 記 codec 與位置的分工。獨立參考解由 tests 提供；現行格式見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。重建 v3 須依[格式歷程](../storage-format-history/2026-12-19-simulator-physical-v4.md)選舊 checkout。v4 的重建命令見 [工具專題〈Freeze numeric scenes〉](../../tools/simulation-benchmark.md#freeze-numeric-scenes)。原調查未入庫。
