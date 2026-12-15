---
date: 2026-11-20
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md#共享核心-core-與-cfg_model
  - 2026-11-20-arb-asset-writeback.md
  - ../../lib/zcu_tools/program/v2/modules/README.md
basis:
  repo: a987118b6
  external: none
---

# CZ 優化候選用記憶體 arb 播放

## 結論

2026-11-19，使用者同意用記憶體中的樣本試播 CZ 優化候選。候選不寫入永久資產庫。最佳樣本仍在使用者接受寫回時才發布為 NPZ，使用者選沿用 arb，因為 arbitrary 本來就可保存這類特殊波形，不必為 spline 新增持久格式。

## 為什麼不先寫暫存檔

當時 native arb 每次建 envelope 都從路徑讀 NPZ。每個 run 自備暫存目錄也能避免寫進永久庫，但每輪都要寫再讀，run 結束還要清理，而且沒有提供使用者要的記憶體宣告方式。另一案是讓 program 直接收 core 的 `WaveformSamples`，也可供閉環優化重用。[ADR-0072 的共享核心分工](../adr/0072-module-boundaries.md#共享核心-core-與-cfg_model)說明為何樣本與雜湊留在 core，program 負責試播；持久 Spec 不新增 style。

`InMemoryArbWaveformCfg` 和檔案 arb 採同一套取樣規則；同一 generator、同樣樣本宣告的 envelope 逐位元相同。當時以 generator channel 和樣本雜湊決定能否重用 envelope，gain、phase 或 frequency 不同不必多宣告一份。[Program 的記憶體 arb 入口](../../lib/zcu_tools/program/v2/modules/README.md#in-memory-arbitrary-waveforms)說明輸入及不可序列化的限制；[arb 資產寫回討論](2026-11-20-arb-asset-writeback.md)說明何時發布資產及如何引用。

## 全零 Q

2026-11-20，agent 依使用者授權代裁：雜湊把全零 Q 和未提供 Q 視為相同。兩者都不傳 Q envelope，不必在同一個 channel 各占一份，也不應得到兩個發布 key。使用者同日覆核並維持這項做法。

## 重播限制與依據

當時的 CZ 優化設計只保存每輪的 spline 參數，不保存各輪 I/Q 樣本。其他實驗要直接引用最佳樣本，仍須發布資產。設計比較與原始工作檔未入庫，本文不記重建輸入或逐位元比較的測試設定。

要查試播而非重播，可看 [program 的波形類型](../../lib/zcu_tools/program/v2/modules/waveform.py)、[envelope registry](../../lib/zcu_tools/program/v2/modules/registry.py)及 [core 的樣本雜湊](../../lib/zcu_tools/core/waveform_format/__init__.py)。
