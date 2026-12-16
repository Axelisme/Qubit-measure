---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0073-measure-form-derivation.md
  - 2026-11-21-form-board-limits.md
basis:
  repo_commit: e2761947161b031245b1bf29c085a8436d2828a8
  main_base: 6e44c21321f8099993e20346fce2ff49daac5123
  external_sources: none
---

# Gain 的表單只驗純量，掃描超界留給 Run

## 結論

使用者 2026-11-21 裁定只重用既有 `Gain` 檢查純量。當時 `PulseCfg.gain` 和 `PulseReadoutCfg.gain` 用閉區間 [-1, 1]，表單標出超界欄位。一般掃描維持 `SweepCfg`、不檢查表單端點，超界點在 acquisition 前由 Run 拒絕。Mux 保留依參與者的既有檢查。掃描投影和五種特例在落地前撤回，不留相容分支或舊檢查。[ADR-0073〈表單只做現成機制做得到的簡單檢查〉](../adr/0073-measure-form-derivation.md#表單只做現成機制做得到的簡單檢查)記現行分界。

## 從預設值問題到手動輸入檢查

起因是 [`reset_check` 的初值瑕疵](2026-11-21-form-board-limits.md#哪些預設值該改)，但修公式和拒絕手填值是兩題。使用者原以為 Pydantic annotation 就能限範圍。純量可以直接重用，但 `SweepCfg` 不知道欄位是 gain；Range、Center 和 Step 的有效端點可能都要算。當時有 34 個欄位要接到掃描限制，且要顧 [Range／Center 和 Expts／Step 四種輸入模式](../../lib/zcu_tools/gui/form_adapter/README.md#sweep-表示)。逐實驗驗證雖不需共用投影，卻會分散相同界限，core validator 也不會自然在對應表單列標錯，因此不採用。

使用者的判準是：不改量測行為的檢查，能靠自然、簡單的機制就做，太複雜的留在 Run。2026-11-11 已質疑獨為 gain 加 sweep 型別，要多種 sweep 有同類需求才值得共用。早期代裁漏查這個先例，原對話未入庫。當時沒有第二種 sweep 提出同類需求。維護者只有使用者一人，使用者最後以維護成本為由，選只在兩個純量欄位加既有 annotation。Run 的 `MyProgramV2.add_pulse` 檢查保留，仍保護 QICK 呼叫和非表單呼叫者。

## 為什麼撤回掃描投影

設計者一度代裁增加 bounds metadata、`GainSweepCfg` 和 form adapter 的端點投影，集中界限並在掃描表單標錯。五種特例都不改正常量測行為，也沒有由使用者逐項裁定或覆核：

1. Center／Step 沒有可標示的 Start／Stop 列，要依有效端點及可改的值，在 Center、Span 或 Step 中選一列。
2. 合法的 Stop 1 會因浮點投影 −0.7 + 0.1 × 17 得到 1.0000000000000002，嚴格比較會誤拒，要加相對容差和端點夾值。
3. 夾值可能讓 Step 不符合原生一致性，要重算交付的步長。
4. 預覽也必須吃夾值後的投影，以免畫面與交付值不同。
5. 夾值可能讓多點掃描兩端重合，四種模式都要從整欄拒絕重複掃同一點。

## Run 與 Mux 的邊界

Host 迴圈為某點建 pulse module、把 gain 覆寫套進該 module 的 cfg 時，以純量檢查並拋 `ValidationError`，較早的合法點可能已完成。FPGA 的 `QickParam` 在編譯時由 `add_pulse` 拒絕，見 [Program 的型別與 cfg 契約](../../lib/zcu_tools/program/v2/README.md#型別與-cfg-契約)。設計者代裁接受兩者診斷不同，免得新增分流。使用者 2026-11-21 確認行為，並更正這不是每點建整份實驗 cfg。統一診斷需另定，不能把先前完成的點算成回滾。CZ 的 `scale × gain` 也留在 Run。

[`MuxAmpRabiCfg.validate_scan`](../../zcu_lab/v2/mux/amp_rabi/core.py) 依 `participants` 驗掃描 gain，不用無條件 `Gain` 擋未參與 tone 的草稿；這不豁免其他欄位檢查。參與 tone 超界仍在 Run 前擋，當時顯示 Config invalid 計數與提示，不在 Start／Stop 列標紅。不新增依跨欄位條件的 inline 錯誤機制。這是設計者代裁、使用者 2026-11-21 隨批追認，和 host 報錯位置不是同一項。
