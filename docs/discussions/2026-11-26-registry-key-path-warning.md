---
date: 2026-11-26
status: active
superseded_by:
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件
  - ../../zcu_lab/v2/measure-authoring.md#目錄佈局
  - ../../tools/README.md#registry-key-paths
basis:
  repo_commit: 56c041e074613073081697900799a54764680c13
  external_sources: none
---

# 實驗選單 key 路徑警告

## 結論

2026-11-26，使用者確認 registry key 跟著定義目錄是維護慣例，不是登錄條件。Lab 已成功登錄，命名或登錄來源有問題只警告；Lab 載入、factory 或 Registry 拒絕登錄仍屬失敗。既有 key、目錄、GUI／MCP 入口與 Native tag 不回改。

## 為什麼保留診斷但不擋 gate

舊 checker 已從同次成功登錄取得直接宣告模組，卻把來源異常和路徑差異都當作失敗。只放寬路徑不符，仍會讓只供查核的來源回呼擋住已能登錄的 Lab。把所有失敗降為警告，則會放過真正的載入或登錄錯誤，例如重複 registry key。改成手動 lint，或只改成 exit 0 而 gate 不顯示診斷，平常又會看不到問題。

當時選擇讓比較 gate 保留 checker 的警告並繼續檢查，不增加旗標。來源缺漏、重複、多出或無效時，跳過整表比對：來源不全就不能判定同目錄有哪些入口、是否需要變體段。查[工具何時警告、略過核對或失敗](../../tools/README.md#registry-key-paths)。現況模式當時只報絕對診斷筆數。

## 依據與界線

本次延續[原先的選單命名與變體](2026-11-24-registry-key-paths.md)，以及 [ADR-0093〈保留獨立 heralded 實驗的條件〉](../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)的家族位置。[ADR-0072〈Lab 定義與組合根〉](../adr/0072-module-boundaries.md#lab-定義與組合根)保留直接來源與真 catalog caller，不用 Run、guide 或 Native tag 猜目錄。當時沒有 runtime 呼叫者要用登錄來源；若有，再裁定缺來源是否是 runtime 錯誤。

使用者對把不符慣例當成錯誤的方案說：「警告可以，這是慣例而不是規則，是為了方便維護而不是提供阻礙。」討論以 `56c041e074613073081697900799a54764680c13` 為基準，原始工作檔未入庫。
