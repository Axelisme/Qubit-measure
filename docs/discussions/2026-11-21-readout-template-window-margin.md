---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0073-measure-form-derivation.md
  - ../adr/0074-flat-readout-module.md
  - ../../zcu_lab/templates.py
  - ../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback
  - ../../zcu_lab/v2/onetone/README.md
basis:
  repo_commit: 3d73c92afee38e41c783b10777a7ca248344617c
  external_sources: none
---

# 讀出範本在 ADC 窗口前後各留 0.015 µs

## 結論

2026-11-21，使用者同意把常用的開窗前後各 0.015 µs 當作新讀出範本的初值，pulse 比 ADC window 長 0.03 µs。新建 `readout` 保留 1.0 µs 的 pulse、將 window 改為 0.97 µs。DPM 寫回和普通 one-tone 表單的 ADC window 初值也採同一個長度差，不把此數字定成 framework 規則。

## 為什麼共用一處

舊範本在開窗前後各留 0.05 µs，總共比使用者需要的多 0.07 µs。DPM 寫回用的總長度差另定為 0.1 µs，普通 one-tone 表單又另用 0.01 µs。只改範本可以縮短預設餘量，卻仍要逐處同步。此次把差值交給 Lab 範本，其他兩處引用它。先前的[讀出鏈時序討論](2026-11-21-chain-readout-spacing.md)已要求脈衝不要剛好貼齊窗口；這次只定範本值，沒有改讀出鏈每點的長度或間隔。

兩端各留 0.015 µs 時，trigger offset 是飛行時間加 0.015 µs。`readout_dpm` 也用這個 offset，並讓 pulse 比最佳化後的 window 長 0.03 µs。寫回是另一個步驟，保留本次 Run 的 trigger offset，只更改擬合的欄位與 pulse 長度。普通 one-tone 表單採 0.03 µs 推出 ADC window 初值，其 ring-up trigger 規則不變。這採用 [ADR-0073 的簡單初值](../adr/0073-measure-form-derivation.md#自動推導點到為止)，不改 [ADR-0074](../adr/0074-flat-readout-module.md) 中 trigger 與 ADC window 分欄的設計。[Program readout 設定](../../lib/zcu_tools/program/v2/modules/README.md#readout-configuration)說明 trigger 與 ADC window 的時間如何起算。

## 範圍

初值不會重設已保存的 module，也不保證有既有 ring-up 延遲的 module 仍在 ADC 窗口兩端對稱。改 trigger 或 window 後，操作者還要核對 pulse 是否蓋住整個窗口。

使用者的原始討論未入庫。[量測作者指南](../../zcu_lab/v2/measure-authoring.md#readout-分析與-writeback)列 DPM proposal 保留與改寫的欄位；[One-tone 共用表單初值](../../zcu_lab/v2/onetone/README.md#共用表單初值)說明 trigger、ADC window 和 waveform 的來源。
