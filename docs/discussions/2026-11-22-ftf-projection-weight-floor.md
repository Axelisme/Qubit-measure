---
date: 2026-11-22
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../../zcu_lab/simulation_envs/FTF/README.md#工作副本與調參
  - ../../lib/zcu_tools/simulators/ftf/environment/README.md
  - 2026-11-22-ftf-projective-markov.md
  - 2026-11-22-simulator-speed-first-verification.md
basis:
  repo_commit: 73ee9197d69bf1090cf2928e22a31ba463fc807b
  history_measurement_commit: 6f32b2f348715a2584699f55925be7461145d823
  markov_measurement_commit: cc6b252c02a0ee7f6e255bff6d57020dff988323
  external_sources: none
---

# FTF 樣板的 projective floor

## 結論

2026-11-21，使用者裁定只在當時的 `zcu_lab/simulation_envs/FTF/default.yaml` 和 `zcu_lab/simulation_envs/FTF/low-snr.yaml` 把 `numerics.projection_weight_floor` 從 `1e-9` 改為 `1e-5`。欄位仍必填，schema 沒有預設值，既有 `ftf.yaml` 不隨樣板更新。[FTF 工作副本與調參](../../zcu_lab/simulation_envs/FTF/README.md#工作副本與調參)說明新副本如何取得樣板。

使用者當時同意不再為舊 history 模型補更細參考，把原表單首點列為「精度未驗證」的單次例外，其餘驗收不放寬。改用 Markov 後，同模型 floor 驗收已跑完該點，例外不再適用。這不是對舊模型追認精度，也不是對獨立參考驗證新模型。

## 考慮過的選項與比較

舊 FTF 每條投影 history 都可能增加後段演化列。提高 floor 能少算低機率列，但可能改變 density 和逐讀出 population。驗收須看短 heralded 與多次投影的 chain，短例不能代表原表單。

在 `6f32b2f34`，`chain/amp_rabi` 原表單首點、seed 123，有 Stark 能階反轉警告。以同一輸入比較 `1e-5` 和 `1e-6`，最終完整 density 的最大元素差為 `1.786e-3`。`1e-7` 與 `1e-9` 在各自 1,800 秒內只做完 13／15 與 6／15 次非末端投影，都沒有最終 density。前兩個解接近不表示已對完整參考達標；逾時也不是測得誤差超標。

當時沒有完整參考證明多保留列的 `1e-6` 更合適。維持 `1e-9` 或只改個人的 `ftf.yaml` 又不能改善新工作副本的預設。用累積剪除權重 W 另設預算會改選列規則，須另驗數值與 caller，沒有採用。提案原以為改 schema 預設就能改實驗，查出實際必填後才收窄為兩份樣板。

## Markov 接替後驗的是什麼

[Markov 方案的模型變更](2026-11-22-ftf-projective-markov.md)對低機率來源態用 identity 列而非丟機率。以 `cc6b252c0` 的同模型、同 seed 成對比較 `1e-5` 和不剪枝的 `0`，六列涵蓋 chain amp_rabi 原表單首點、heralded CP、chain power、chain length、舊 phase 設定與一個 heralded RB seed。兩個 phase 輸入相同，共用一次配對。全 density 最大差為 `6.921e-6`，逐讀出 population 最大差為 `6.964e-6`，各列都低於 [ADR-0096〈歷史控制與精度驗收〉](../adr/0096-simulation-validation.md#歷史控制與精度驗收)的 `1e-2`。Floor 0 連零權重列也不跳過，適合對照，不適合當節省演化的樣板值。

[牆鐘工具現行的固定 YAML](../../tools/data/experiment_wall_time/ftf-settings.yaml)和 [family 比較現行的固定設定](../../tools/family_pareto_settings.py)沒有跟著更新，是否改讀標準樣板另議。從 checkpoint 恢復也沒有加入，另案處理。欄位契約見 [FTF environment 的欄位契約與同模型對照摘要](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)。原始工作檔未入庫。
