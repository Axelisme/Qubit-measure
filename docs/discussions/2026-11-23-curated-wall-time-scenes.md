---
date: 2026-11-23
status: active
superseded_by: null
related:
  - 2026-11-22-wall-time-fixture-flux-routing.md
  - 2026-11-21-wall-time-coverage.md
  - 2026-11-21-simulator-core-time.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo_commit: 3e12ee9dc3da4e7486502d5e63ad6551e44074c6
  standard_preset_commit: b1308a924ff9b650abb9837c55aaac52b8b41298
  initial_workload_selection_commit: 4a2dea87690bfcb2764886b2e5feb0b2113510c9
  external_sources: none
---

# 牆鐘工具量手選場景

## 結論

使用者 2026-11-22 選擇讓牆鐘工具自備 FTF 設定和乾淨的離線 point。11-23，使用者把量測對象定為維護者手選的場景，並選擇呼叫現行實驗定義，不另外維護演化序列。如此一來，lab 改樣板或新增實驗不會改變量表輸入；若修改了已選場景的 Form，下次仍會跑新版。GUI 和 MCP 的標準樣板、示範 point 及 Form 初值沒有改動。

## 場景固定，實驗不凍結

舊表按當時註冊的 adapter 決定分母。沿用 lab 樣板也會讓例行的雜訊或工作點調整改變計時輸入。使用者希望場景分母不再綁著實驗清單變動，改由維護者選入特定工作量及其參數。方案用標準設定和 point 一次建立 fixture，沒有沿用[舊 fixture 的十列快磁通及共用 coil 缺口](2026-11-22-wall-time-fixture-flux-routing.md#缺的是校準路由不只是空-channel)、舊 classifier 或 Run ledger，也沒有做自動同步。

每列有穩定 ID、精確 adapter key 和選入理由。選入理由供審閱，不是場景身分。同一 adapter 可以量多種工作量。當時工具只經 `zcu_lab.assembly` 取元件與實驗宣告，開現行 Form、套用限於該場景的覆寫，再走原 Controller Run。取用 lab 宣告的邊界見 [ADR-0072〈使用者空間的依賴原則〉](../adr/0072-module-boundaries.md#使用者空間的依賴原則)。複製核心演化序列雖能固定輸入，卻不能量現行實驗，還要維護第二份序列。固定 optimizer benchmark 仍另以自己的序列比較 `Engine.evolve`；查完整 Run 量表與 kernel／family 計時的區別，見 [ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)。

使用者同日也撤掉[前案的全庫 guide 稽核](2026-11-21-wall-time-coverage.md)。Guide 稽核能查文件覆蓋，不能驗證所選場景能否派送。工具只核對已選場景引用的 adapter，沒有改 `guide_path` 或 GUI guide。引用失效就寫明哪列未量和原因，不補 Run 時間，也不沿用該列舊數字。維護者須更新或刪除該場景。

## 首批場景與派送驗收

首批選了 52 個已有選入理由的工作量，另加 10 個原先缺快磁通或共用 coil 的派送驗收場景。從交付版公開入口驗的是 Form Ready 與帶 admission token 的 RunStarted，不要求慢列跑完。這沒有替代另行快磁通驗收，也沒有改正式全表的執行時點。有序 Local Z 配對、GE Post classifier 仍是各自場景的前置條件。缺前置不代表模擬器不支援。

當時[核心耗時的 180 秒判定](2026-11-21-simulator-core-time.md)只涵蓋所選場景。掃描與逐次評估的判定單位同日另[改為每點](2026-11-23-simulator-speed-per-point.md)。重建舊批次用原 commit；新批次須在相同 commit 與輸入雜湊下才能續跑。新舊 fixture 的 projection floor 不同，不能把跨 fixture 的時間差直接算作優化收益。

## 依據

[現行 manifest](../../tools/data/experiment_wall_time/case-inputs.json)可查場景 ID、輸入和選入理由，不是首批 62 列的快照；[牆鐘工具的使用說明](../../tools/simulation-run.md#實驗-run-牆鐘)可查 fixture、部分場景前置、派送驗收及續跑與未量原因。早期場景調查、選集工作檔及原始對話未入庫。缺路由的舊批次和新 fixture 的派送收據不能互代；本文沒有記交付版逐列派送收據，也不據此宣稱十列驗完。
