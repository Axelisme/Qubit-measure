---
date: 2026-11-15
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
basis:
  repo_commit: 69473c9fd37f1810b1fee9d1f083c4e07448dbf2
---

# 單段雙 tone benchmark 的量測邊界

## 結論

當時由 `tools/family_pareto_scenarios.py` 的 `dop853_segment_input` 建單段場景，兩個 tone 同起同止、各有取樣包絡，不另做 acquire workload。端到端回歸當時仍用舊 acquire 工具 `tools/benchmark_simulator.py`，11-16 在 `6a6838506` 依[測試與量測分層裁定](2026-11-15-simulator-test-measurement-layering.md)退休。本文記的是量測邊界，並未驗收速度或數值。

## 為什麼不從 acquire 取數

Acquire 一起做前端、編譯、演化和 ADC sampling；部分重疊的脈衝還會加入單 tone 和 idle 段。即使總時間可重現，也不能拿來回答一段 sampled 雙 tone 的成本。因此不用 STIRAP acquire 代替。原 `single_model_input` 走公開 program 編譯掃描並加末端 readout；既有量表與參考解需要原來的輸入，因此不改它。

專用 factory 只組公開 timeline、drive track 和 envelope，到目標段結尾即停，不附 readout 或 idle companion。做重複演化時把同一段接 N 次；掃 worker 則用獨立 points。重複段落不增加掃描 point 數，但每個 point 的 N 段都算演化列。場景自帶設定、不讀 lab YAML，脈衝計時不量化到硬體刻度。量測在演化邊界只用 package root 匯出的 Engine 與資料型別，不改 dispatch、guard 或環境的預設 worker 數。

## 模型、參考解和時間由誰提供

Factory 先驗 retained levels，再請 `SingleFluxoniumSource.model_facts` 重建模型與 Gibbs 初態，不切片既有固定維度矩陣，也不讓 caller 拼物理矩陣。當時的參考解與 key 交給 `family_pareto_reference`；凍結輸入與正式 cache-only 讀取共享公開 key 契約，不在 caller 複製算式或修補求解輸出。

同維 oracle 只核演化誤差，不證明截斷收斂。完整 density 誤差和時間要用同一座標；wall/process 計當時的完整 `Engine.evolve`，含 routing 和 worker 管理。現行入口不同，見下列工具說明。Family prepare／apply 則只計呼叫 thread 的 CPU；逐 logical row 的攤提不能當成一次 apply 成本。當時實際速度及跨維度截斷誤差仍待量；[後續 DOP853 耗時與選路](2026-11-17-dop853-speed-route-summary.md)報各自的同維測點，不是截斷收斂驗收。

[工具專題〈Dedicated DOP853 segments〉](../../tools/simulation-benchmark.md#dedicated-dop853-segments) 有 factory、reference 和計時用法；[ADR-0072〈使用者空間的依賴原則〉](../adr/0072-module-boundaries.md#使用者空間的依賴原則)記工具與 lab 的依賴分界，[ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)記單段量法，[ADR-0078〈黑盒邊界是 simulate.evolution〉](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)記公開入口。
