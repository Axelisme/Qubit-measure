---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0083-program-macros-and-timelines.md
  - 2026-11-21-projective-span-reuse.md
  - 2026-11-21-required-raw-stop-publication.md
basis:
  investigation_commit: e602f0dc6d11997744bd41b11580012baf37d20e
  measured_before_commit: e602f0dc6d11997744bd41b11580012baf37d20e
  measured_after_commit: a4cd9f1bde21bbd786997be8898173849fdba824
  external_sources: none
---

# ADC raw plan 由誰持有

## 結論

2026-11-22，使用者選擇方案時把 owner 放在 acquire 內當作重點。Designer 決定由 FTF 與 standalone single-fluxonium 各自把 ADC owner 接入自己的 acquire session，使用者同日覆核接受。這只放寬起初「只改 ADC」的位置限制。相同 seed 的逐位輸出、Stop 和 raw 發佈條件不變。[ADR-0094〈Integrated raw〉](../adr/0094-simulation-readout.md#integrated-raw)記各環境的分工、建構時機以及 A→B→A 如何退役。

## 為什麼 plan 不隨 raw source

Auto 的 `IQ(order=3)` 需要逐 shot 資料，不能用 compact 的一階 sums 重建。當時每輪的 prepared inputs 相同，仍重算確定性 ADC plan。丟棄上一輪 raw source 不應讓新一輪失去命中，保留舊 source 也不應延長活的 plan。靠 source 引用交接可以只改 ADC，卻不能控制這個壽命。

FTF 跨 acquire 的 preparation LRU 在入列時記大小，上限 4 MiB；standalone single 的 preparation 也能跨 acquire。將 plan 掛上去會延長壽命。提前建會令本來不取 raw 的輪也跑 solver，延後建則不反映在入列大小。即使更新 LRU 的帳本，仍會讓 plan 活到 acquire 結束之後。通用 workspace 可在不同 prepared batch 的 ADC 輸入相等時重用，但要遷移 six 與直接 caller，另驗精確鍵與保留量。這些成本沒有跨 batch 收益證據支持。每輪重算不增加保留記憶體，卻不減少重工。

## 接線與退役

ADC 按 prepared batch 物件身分重用，環境換 batch 或結束 acquire 時退役。只保留一批的事件 plan，空間隨該批內容而不是軟體輪數增加。兩環境不共用 acquire 流程；數值與鍵仍由 ADC 擁有，符合 [ADR-0072〈模擬器是封閉的子模塊，模型由使用方聲明〉](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)的依賴方向。這沿用 [cavity span 的 ADC 數值與 FTF 壽命分工](2026-11-21-projective-span-reuse.md)，沒有沿用其跨 history 數值鍵或 byte cap。

診斷關閉也須執行既有 `on_end`。晚到的 getter 不持 acquire admission lock，由 ADC 同步 memo 查找、發佈和退役，建構不持鎖；退役後不得回填。舊 raw source 可用保留的 immutable inputs 冷重算，不借活的 acquire。[Required raw 的發佈裁決](2026-11-21-required-raw-stop-publication.md)說明為何失敗不得覆寫上一完成輪。[ADR-0083〈Compiled snapshot 與 simulation 入口〉](../adr/0083-program-macros-and-timelines.md#compiled-snapshot-與-simulation-入口)界定 SoC 與 Program 何時提交當輪。

## 留下的問題

`e602f0dc6` → `a4cd9f1bd`，同 fixture、非排他、1 worker，各為完整 Run。 `chain_power` 的 core 從 350.160 s 到 165.755 s，raw materialize 從 343.737 s 到 159.082 s；改後整個 Run 仍為 183.199 s。Auto 的 core 從 257.464 s 到 106.475 s。當時依[整次核心耗時計量](2026-11-21-simulator-core-time.md)判 180 秒，不以完整 Run 的牆鐘判。兩組時間不外推到 3-worker GUI。

當時沒量 shaped envelope 的保留量，沒有通用 byte cap。若要跨 batch 重用，仍欠記憶體與鍵等價證據。原調查、覆核與逐列收據未入庫。
