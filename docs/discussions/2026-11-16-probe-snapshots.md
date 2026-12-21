---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../../tools/README.md
  - ../../lib/zcu_tools/simulators/README.md#environment-ownership
basis:
  repo: 2a537164567bb157550bfc82c043a5545e85c9ee
  external: none
---

# 實驗 probe 的 snapshot 保存與比較

## 結論

2026-11-14，使用者選擇只做 snapshot 的保存與比較。呼叫端在兩個 worktree 各用自己的 interpreter 執行同一支 probe，再把兩份 snapshot 交給工具比較。工具不選實驗、不執行 probe，stage 結果也不負責寫 snapshot。現行輸入、比較與結束碼見 [Probe snapshots](../../tools/snapshots.md#probe-snapshots)。

## 怎麼劃分責任

各支離線 probe 反覆寫陣列和 PNG 的保存、比較程式。PNG 的 metadata 不同不等於畫面不同；只比像素或陣列，又會漏掉 cfg、seed 或來源資料的變化。獨立 writer 和 compare 讓呼叫端保有輸入、執行順序與輸出位置的決定權。只給範例會留下重複程式；讓工具啟動兩個 worktree 則得維護環境隔離、case 載入和程序管理。

依當時的模組邊界，run 與 analysis 回傳 PNG bytes，不寫磁碟；替 stage 結果加 write 方法會把檔案格式塞進 experiment。Writer 因此不依賴 stage 簽名。現行 stage 的回傳及不寫 snapshot 契約見 [Offline experiment probe](../../lib/zcu_tools/experiment/README.md#offline-experiment-probe)。

11 月 15 日，使用者追認工具位置、比較語意和獨立的清理 helper。清理留給 simulation owner，用獨立 context manager 釋放 backend 和 devices，不改 frozen dataclass 的 context-manager protocol，也不批次改舊 script。當時的說明在 frontmatter 所列版本的 experiment README〈Explicit simulation environments〉。現行是否需要呼叫 `env.close()` 及何時釋放，見 [ADR-0097〈獨立模擬的組裝與清理〉](../adr/0097-simulation-environment.md#獨立模擬的組裝與清理)。

11 月 16 日，coordinator 依介面細節授權確認完整結束碼、必填的 keyword-only inputs 與只寫新 label。當時未納入自動跨 worktree 執行、描述自動執行案例的 case 檔契約，或並排圖。測試 adapter 等有兩個 task 實際需要才再提。

## 比較能回答什麼

輸入指紋只涵蓋呼叫端給的值，不保證物理模型與環境設定都列齊。Compare 可以報差異或明示落在容差內，不能判定物理正確性，也不能代替逐張看圖。當時的評估工作檔與原型未入庫。
