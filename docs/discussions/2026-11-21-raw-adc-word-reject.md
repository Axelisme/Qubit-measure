---
date: 2026-11-21
status: active
superseded_by: null
related:
  - 2026-11-21-ftf-legal-readout-timing.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0084-simulation-integer-time-base.md
basis:
  main_base: a42f7945ded58dcac09aff3cb61beb0c9ab086e0
  integration_commit: 8f36e1fc104b58698712c766f02323189356e4f4
  external_sources: none
---

# raw ADC 頻率字改成編譯時拒絕

## 結論

2026-11-21，使用者改決定：若 window 起點生效的是沒有具名來源的 raw ADC 頻率字，模擬 frontend 就在編譯時拒絕，報 ADC 與 trigger 時間並請作者改用具名 config。移除了 `DDSCongruence`、ADC 取模、Six 的同餘距離和同餘平手拒絕。具名 config 繼續使用作者指定的物理頻率。見 [ADR-0078〈模擬器不替使用者擋實驗參數〉](../adr/0078-evolution-module-boundary.md)與 [ADR-0084〈取捨與範圍〉的 ADC 頻率來源](../adr/0084-simulation-integer-time-base.md)。

## 為什麼改判

同一 raw word 可以代表不同 DDS image。[原方案如何選 DDS image](2026-11-21-ftf-legal-readout-timing.md#為什麼不能全部折頻)讓 ADC 選最靠近共用參考的 image，Six 用同餘距離選 cavity。使用者原先擔心非等距的 one-tone sweep 要先算好並存下頻率表，執行 table sweep 時可能丟掉來源，因而保留這些分支。[回歸測試](../../tests/program/v2/simulation/test_frequency_sweep_iq.py)比對四個非等距 table sweep 點與同頻的 linear 讀出，顯示可保有正確的物理載波，且各點 IQ 在 `1e-9` 容差內相同。當時只找到合成案例用無來源路徑，沒找到真實實驗。

維持同餘類會讓編譯、解調與 cavity 選路都要理解一個額外語意。實機雖然接受 raw 字，模擬拒絕是因為缺少決定物理 image 的資訊，不是因為參數看來不合理。若窗起點已有具名來源，窗內 DDS word 和 phase 相同的 raw 更新仍可通過；若後一個 trigger 是由該 raw 字提供生效設定，就會拒絕後一窗。[Program 編譯文件](../../lib/zcu_tools/program/v2/simulation/README.md#compiled-request-builder)說明如何挑窗首生效設定與查 `ValueError`。

## 驗收範圍

在前後 `a42f7945d` → `8f36e1fc1` 的 [MG12 的具名讀出輸入](../../tools/data/experiment_wall_time/fixture/result/ftf-demo/points/initial/library.yaml) 比對實際 MuxOnetone，固定 density 隔離演化。成對讀出的 integrated IQ、ADC2 與 ADC3 各 115 個 decimated 樣本皆逐值相等，最大絕對差為 0。原始收據未入庫。
