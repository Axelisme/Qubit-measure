---
date: 2026-11-23
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-18-sampled-multitone-rwa-admission.md
  - 2026-11-19-shared-multitone-pricing.md
  - ../simulator-attempts/2026-11-23-same-carrier-merge.md
  - ../simulator-attempts/2026-11-24-same-carrier-shaped-sambe.md
basis:
  repo_commit: 3e86bba6d8c9e3e9cacf25599c7bb82566a82050
---

# 同頻多線在 Evolution 的表示

## 結論

2026-11-23，使用者決定讓 Evolution planner 記下同載波群與原 slots 的對照，同形時合成一個虛擬 tone，異形時保留多 tone 路由。異形快速路徑只做原型，不合入。公開 `DriveTrack`、capture 輸入與 FTF 介面沒有更改。[Evolution 選路圖](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)列實作的合併條件與選路；[同形嘗試紀錄](../simulator-attempts/2026-11-23-same-carrier-merge.md)有 RB 與 CZ 的前後對照。

## 為什麼保留 slot 軸

當時每條 active drive 佔一個 slot，planner 依 slot 數選單 tone 或多 tone。同頻 CZ 的兩條線即使共用包絡，也會支付多 tone 的準備與演化成本，RB 與 CZ optimize 原型都見到這個問題。各線的相位和算符可能不同，直接把 gain 當純量相加會改變 Hamiltonian。也不能光憑同頻合併包絡不同形的線。

採用的方案保留 slot 軸，另記載波群，否則第一階段就得改各 kernel 的輸入。同一取樣軸上的包絡樣本互為複數常數倍時，將 gain 和相位合入一對虛擬 I/Q 算符，交給既有 family。不保留群組對照的虛擬 port 捷徑也能做同形合併，卻省不了算符合成和快取鍵，已知呼叫端會產生異形線，日後加入異形 family 還得重做表示。反過來，若一次把所有 family 改成直接讀同載波多通道，第一批就要改各 kernel 的輸入、準備、guard 與 telemetry，還要處理異形包絡的交叉項，會延後同形路徑的收益。當時沒有異形加速的量測支持這個範圍。維持現狀雖不改選路或 prepare identity，卻會留下已觀察到的同形多 tone 成本。

## 落地後的界線

2026-11-24 審查限定 `sample_ns` 逐項相同才合併。即使插值後成比例也不合併，免於另選取樣軸。依合併 recipe 製備的值和跨 evolve 的選路紀錄按 recipe 區分；準備完整模型、apply 才選 port 的 `dop853` 和 `flux_dop853` 仍按 model identity 重用。現行鍵的分工見 [WorkPlan 準備與快取](../../lib/zcu_tools/simulate/evolution/README.md#workplan-and-cache-ownership)及[跨 evolve 的選路歷史](../../lib/zcu_tools/simulate/evolution/README.md#accuracy-failures-and-lifecycle)。

[異形 Sambe 原型](../simulator-attempts/2026-11-24-same-carrier-shaped-sambe.md)未通過受測輸入的誤差檢查。若往後慢場景主要花在異形列，再用實測路由和 prepare 次數判斷哪種快速 family 適合。

這次沿用 [ADR-0078 的數值歸屬](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)與 [preparation 壽命](../adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)，以及 [ADR-0086 的支援範圍](../adr/0086-simulator-charter.md#支援格與模擬器邊界)與 [ADR-0096 的效率對照](../adr/0096-simulation-validation.md#先求效率正確性事後補)，不為異形群另開求解路徑，仍交既有多 tone 選路。先前的 [sampled multitone 放行](2026-11-18-sampled-multitone-rwa-admission.md)與[成形多 tone 比價](2026-11-19-shared-multitone-pricing.md)都沒有摺掉 slot。原始調查與原型工作檔未入庫。
