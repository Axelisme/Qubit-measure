---
date: 2026-11-16
status: active
superseded_by: null
related:
  - docs/adr/0078-evolution-module-boundary.md
  - lib/zcu_tools/simulate/evolution/README.md
  - docs/discussions/2026-10-18-two-tone-floquet.md
  - docs/discussions/2026-10-18-planner-evidence-and-overhead.md
  - docs/discussions/2026-11-16-floquet-refusal-cost.md
basis:
  repo_commit: f33f7b51ff5d52326eb6db3c45f6cc4e44694f96
  external_sources: none
---

# Floquet 的保留與價格重校

## 結論

使用者 2026-11-14 選擇再研究一輪：若沒有任何放行且比 `dop853` 快的輸入，就帶數據回來問是否刪除；找到了才提保留。入庫輸入的 11 點批次找到 1.65–1.81 倍的勝出區間，使用者 11-15 追認保留與重校價格。當時只校準 Floquet／DOP853，沒有改 guard、放行門檻或候選順序；預設仍先 offer `multitone_rwa`，它還沒有可比的秒價格，精度 guard 也待修。這次局部校準不證明完整預設集合已選到最快路徑，三者排序留待兩項補齊。

## 研究用設定不是報表證據

第一輪在單一 fluxonium 查到模態病態來自細緻平衡 population 區塊，穩態 population 跨 12–16 個數量級。分群正交化把 condition number 降到約 1，卻丟掉 bound 未算的非對角項，不能作修復。這組診斷沒有使用使用者的 FTF 工作設定。第二輪試長 duration、掃描和 `D^{1/2}` 對稱化；單一 fluxonium 的對稱化也沒有救回放行。判定不能只看條件數，還須把換基殘差與權重轉換納入 bound。

使用者 11-14 同意研究可讀使用者的 FTF 工作設定，但不准用於正式 report；兩輪只讀過該設定，衍生數字不入庫。提案第一次只靠該設定找到批次勝出，審閱退回後才補入庫模型對照。使用者同日還糾正，價格、guard 與預判要看 qubit 感受到的耦合，即當前 flux 的矩陣元素乘 gain，再考慮失諧與時間，不能只按儀器 gain。模型量相近不代表耗時相同。

## 入庫批次為什麼支持保留

保留對照取當時提交的 FTF 設定與[早期 Floquet 研究的 S9 控制](2026-10-18-two-tone-floquet.md#問題)。該篇列兩種 201 點 S9；本篇沒保存這次配對的設定路徑或逐列輸入，不能拿任一個 201 點場景當這次的 11 點。每輸入交錯量固定 family、價格選路與預設路徑，各三次取 wall 中位數。一個 worker、非獨占，重複值約在 ±2% 內。

| 輸入 | 與 DOP853 的 wall 對照 |
| --- | --- |
| 11 點 detuning ±8 MHz、512 ns | 固定 Floquet 7.24 s 對 13.09 s，快 1.81 倍 |
| 11 點 duration 32–512 ns | 價格分流 4.15 s 對 6.86 s，快 1.65 倍 |
| 11 點 duration 520–1000 ns | 價格分流 11.36 s 對 18.92 s，快 1.67 倍 |
| 單點 512 ns | Floquet 3.17 s 對 1.20 s，反而慢 |

在 32–512 ns 的批次，混合選路比整批固定 family 有利。同一組單點到 1 µs 被 bound 拒絕；提案以約 0.9 µs 內的多列批次描述攤提範圍，不把它當成通用 cutoff。原本把固定 family 時一列拒絕誤讀成「預設也不能逐列放行」；後來核對，預設本來就保留放行列、讓其他候選接手拒收列。沒有退路的 pinned 集合才會整次失敗。這次補的是文件和公開 Engine 驗證，不是新 admission。

## 如何重校，不改放行

先查 13 點單一 fluxonium 的 DOP853。Designer 否決把實測能階冪次直接放進價格式，因為其頻寬項已隨能階增加，會重算維度效果。Direct-estimate 重測用基底 `3.47e-5`、`scale^0.324`，估價／實測 `0.926–1.095`，對應 `85a991b12` 落地，和後面 FTF 控制格不同。

重校改用 tools 的 固定的 FTF_MODEL，不讀使用者 YAML。[現行設定檔](../../tools/family_pareto_settings.py)供定位模型 owner，不是 16 階量測快照。當時用 16 retained levels、十組控制，涵蓋單點、detuning、duration、Stark 強度與載波、distinct-port balanced controls。每組獨占計算，交錯配對三次，每次新 Engine 與 ModelSource，只計完整 evolve，不計建模。

| 價格項 | 舊係數 | 重校係數 |
| --- | ---: | ---: |
| Floquet frame，16 levels、每 512 phase samples | 1.4 s | 4.18 s |
| Floquet probe-bin，16 levels | 1.05 s | 0.274 s |
| Floquet 每列，16 levels | 0.070 s | 0.008 s |
| DOP853 基底 | 3.47e-5 | 5.67e-5 |

這批校準對應 `2a5371645` 落地。Frame 和 bin 係數用八組放行控制的 process CPU 做 log-residual least squares；每列係數固定，apply 實測約 2–11 ms。DOP853 以十組 actual／old-estimate 幾何平均調整基底。這把部分 bin 工作歸回 frame，沒加入拒絕風險。該固定模型的 11 點 detuning wall 中位數為 Floquet 3.33 s、DOP853 9.50 s，改由價格選前者。完整 benchmark 五個 workload、三種 history mode、wall／CPU 共 30 項，最大增幅 +4.58%，不超過 10%。估價仍非逐格吻合：Floquet 估價／實測 0.50–1.56，duration 批次偏低，低 carrier 單點偏高。這批不是保留對照的重跑。

## 當時沒有採用的捷徑

- 不立即刪除或只留不先試的備援。入庫批次已有放行且在批次計時中勝出的範圍，刪除的停損條件沒有成立。
- 不把 `0.95 * budget` 的乘數從 0.95 提到 1.0 或約 1.9。當時 omission 95%、frame／convergence 2.5%、數值餘量 2.5%；放寬前須有同型態多段序列的最終精度證據。
- 不做 bath-only 早停。六個指定拒絕例只有兩個觸發，按階段計時各估省約 25%，不是早停實測。估需 60–100 行，且無法救 committed 長時長的 probe 主導拒絕。階梯式拒絕風險也未落地；single-fluxonium default 的八能階空白帶未補量，拒絕風險仍沒有足夠資料校準。
- 不從 lab 預設建立持久 S9。使用者 11-15 確認不加；固定工具和測試不能靠作者可能改動的設定。
- 跨 evolve 的拒絕記憶沒有重算證據。後續只採[單次 evolve 的 frame 重用和既有拒絕條件提前](2026-11-16-floquet-refusal-cost.md)。

## 依據

本文沒有新增量測，repo 依據為 `f33f7b51f`。原工作檔未入庫，本文沒有記各組的精確量測 checkout；上列兩個定價實作 commit 不是量測收據。本次沿用[早期 Floquet 的 direct／Floquet 成本比較](2026-10-18-two-tone-floquet.md#共用-certificate再比較-direct-與-floquet)，只改價不改 guard。[ADR-0096〈Family 去留：合格只比耗時〉](../adr/0096-simulation-validation.md#family-去留合格只比耗時) 記多段證據的門檻；[planner 的全體退化檢查](2026-10-18-planner-evidence-and-overhead.md) 說明為何 stage 擬合不代替完整 benchmark。[Two-tone 定價實作](../../lib/zcu_tools/simulate/evolution/_two_tone_dispatch.py)的註解有估價單位與校準控制範圍，不是原始逐次收據。
