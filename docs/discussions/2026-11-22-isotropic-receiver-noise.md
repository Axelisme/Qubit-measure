---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0094-simulation-readout.md
  - ../../zcu_lab/simulation_envs/FTF/field-guide.md
basis:
  main_base: 4b834a7c46f2050a57adeb02981c27cb4f1bbf83
  original_template: 4f812bfb57b54758959be5c0b5c1e4478783178f
  ge_measurement_commit: null
  external_sources: none
---

# 模擬器接收雜訊只保留等向設定

## 結論

2026-11-22，使用者決定模型 YAML 的每個 receiver 只填一個白雜訊 PSD，使 I 與 Q 獨立、變異數相同。既有樣板只保留原來相等的對角值；舊矩陣在載入時報出欄位路徑，不自動轉換。[ADR-0094](../adr/0094-simulation-readout.md#固定訊號契約與重現) 的〈固定訊號契約與重現〉記現行模型界線，[FTF 欄位指南的 ADC 段](../../zcu_lab/simulation_envs/FTF/field-guide.md#adc)列出純量 PSD 的取樣公式；[工作副本指南](../../zcu_lab/simulation_envs/FTF/README.md#工作副本與調參)說明現行遷移與重新校準。

## 從 GE 擬合查到舊設定

使用者發現垂直 g–e 連心線的擬合寬度較大，與原先等向高斯雜訊的假設不符。當時 FTF 低 SNR 樣板的 I/Q PSD 是對角 84000、非對角 16800。相關係數 0.2 沿自 2026-10-17 的樣板，沒有硬體校準依據。

| Qubit | GE 擬合觀察 σ⊥/σ∥ | 舊 PSD 投影預測 σ⊥/σ∥ |
| --- | ---: | ---: |
| Q1 | 1.148 | 1.139 |
| Q2 | 1.214 | 1.225 |

左欄是兩個 GE 擬合的觀察。原始量測資料與執行 commit 未入庫，不能當作可重現校準。右欄是把舊 PSD 投影到 g–e 連心線及其垂線的計算，不是量測。

## 為什麼不留矩陣

將非對角值改成零也能修樣板，但 schema 仍接受方差不等或 I/Q 相關。使用者說明一直假設等向，不需要保留各向異性的開關。GE 的單一 σ 與 chain 的等向假設都沒改；後者記在 basis commit 的 `zcu_lab/v2/chain/amp_rabi/guide.md`，現已刪除。舊樣板的 PSD 可依 frontmatter 的版本從 git 查核。這次也不讓分析端改擬合 2×2 共變異矩陣。

舊樣板的 SNR 不能當新樣板校準。使用者另裁定分析端所有態共用一個 σ，不屬本次樣板修正。上表比值及裁定所據的原始討論與分析紀錄未入庫。
