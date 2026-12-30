---
date: 2026-11-14
status: active
superseded_by: null
related:
  - ../../tools/README.md
  - ../../tools/family_pareto.py
  - ../../tools/family_pareto_reference.py
  - ../../tools/family_pareto_summary.py
  - 2026-11-16-family-pareto-cache-only.md
basis:
  repo_commit: b95321f78c61640dc1060f11475507341c804744
  external_sources: none
---

# Family 量表的單場景重量與摘要

## 結論

2026-11-14，使用者採用一條命令重量單場景、跨 worktree 共用本機參考解、每場景只入庫一次量測摘要。完整輸入、原始樣本、矩陣與 journal 留在本機；新舊摘要只描述差異，不判跨時段誰快。11-16 的[整批 cache-only 遷移](2026-11-16-family-pareto-cache-only.md)取代了量測命令內同時建構、凍結及逐筆載入的做法，沒有取代摘要、比對和 annotation 的決定。2026-12-30 起摘要不再入庫，見[後記](#後記2026-12-30)；共用本機參考解的決定仍有效。

## 原本為何將凍結和量測放同一命令

分開執行時，不同的 native thread 設定改變了部分模型值的最後浮點位元，造成輸入或快取指紋不同。當時 `--scenario <Input.name>` 在建構前選 builder，再在同一命令凍結和量測；準備與量測都經重計算執行器。沒有改參考解 key 或容差，也沒有改演化算法與 production guard。記錄沿用三種歷史模式、慢 family 協定和 target／伴隨路徑核對。量測預設 cache-only；缺參考即停，取得求解成本核准後才能補，不把 miss 當授權。當時 `tools.family_pareto_reference` 維護參考解 key、求解與 miss。[參考解 loader](../../tools/family_pareto_reference.py)可查現行 cache-only 載入與 miss。

## 為什麼只入庫摘要

全資料入庫能省換機重解，但會把完整數值資料及樣本放進版本庫。完整矩陣含原始樣本與模型資料，不適合每次 review 都讀。為了讓參考解和完整量表不隨短期工作暫存清掉，當時由 Git common dir 定位共用 benchmark 目錄，工具建立缺少的目錄。清空或換機仍須先重解。也沒有轉存舊矩陣或加相容讀取，避免把舊容差、舊程式的結果當成新版實測。

摘要以一次 run 為單位，不從多張表挑各 family 拼接。它保存 pinned、default、fixed 同組的狀態、最終 density 誤差、各歷史模式的時間、樣本數與未量原因。Fixed 指固定白名單的對照組；白名單與伴隨歸屬避免把整組耗時當 target 的單獨成本。不保存支配結論，後續才用同表誤差和時間重算。當時把五種結果及 `2e-3` 判斷集中在 `FamilyResult`，先判伴隨被擋，再讀公開拒絕分類。命令等結果型別初始化後才載入摘要 owner，不用搬移判定，也不用讓報表和摘要各算一次狀態。摘要程式（`basis` commit 當時的 `tools/family_pareto_summary.py`，現已刪除）是 schema、建置、JSON／Markdown 輸出和比對入口。

摘要由工具記 UTC 起始時間、HEAD、tree、dirty 狀態和輸入指紋。Exclusive 是命令旗標宣告，不驗證獨佔鎖；工具不看 CPU 數或執行器收據推定。非排他、dirty 或只跑部分 family，也能留摘要供 review 辨識。指紋不同就標不可比較；部分量測只比交集，另報缺少的 family。報表列秒數差，不裁定跨時段快慢，因負載會變。比對失敗不阻止保存本次摘要。

## 交付與接替

這次交付的是工具和格式，不是新版正式量表。正式數值仍須另批在指定 clean commit 做一次排他、cache-only、全 family 量測，此文不提供執行額度。原始工作紀錄未入庫。

11-16，量測 consumer 不再接受 prepare 或 freeze。後續也固定逐筆 record 身分，移除 builder 注入與舊 archive；預設來源、report 身分和存放起初仍待定，之後由[遷移討論〈過渡接縫與接替〉](2026-11-16-family-pareto-cache-only.md#過渡接縫與接替)記下接替做法。引擎對工具的公開演化和診斷接縫見 [ADR-0078〈黑盒邊界是 `simulate.evolution`〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)。

## 後記（2026-12-30）

量表、摘要和比對工具已刪除，入庫的摘要也一併刪除，因為沒有程式讀它們。使用者 2026-12-30 裁定沒用到就刪，只在其中的數字先搬走。現在用一個命令[比較算法和版本](../../tools/simulation-benchmark.md#比較算法和版本)，結果只留在本機，要長期引用的數字寫進[場景說明](../../tools/data/family_pareto/README.md#基線場景的算法比較)。
