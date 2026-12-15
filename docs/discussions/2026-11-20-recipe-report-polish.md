---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-20-logical-cfg-paths-and-overrides.md
  - 2026-11-19-recipe-ask-helpers.md
basis:
  repo:
    main: d062b7bd8
---

# Recipe 報告與執行進度

## 結論

2026-11-20，使用者要求逐一檢查實際用過的 recipe 介面，並選擇讓報告轉出分析 owner 的 fit quality、讓三個 STIRAP recipe 附本次網格峰值，並在 Run 取數時讓 execution 查詢直接顯示進度與 ETA。這三項減少了追查結果、重算峰值和找 operation handle 的步驟。

## 報告採用的數字

11-09 的 amplitude Rabi 報了 π gain 和誤差，但 `fit_quality` 是 null。11-19 的 mux Ramsey 也沒有轉出逐 tone 品質量。Caller 得另查分析回覆，才能分辨分析沒提供品質量，還是報告沒轉出。使用者選所有 recipe 都轉出 owner 已提供的主擬合診斷，mux 沿用 `mux_onetone` 的逐 tone 位置。不重算，也不據此改寫回。只補實際用過的七個仍留下無法解讀的 null；移除欄位則讓 caller 繼續查分析回覆。

2026-11-20，使用者另定 GE 的 joint、ground、excited 三份結果。Joint 擬合供共用參數和 length ratio，ground、excited 各精化 histogram。Joint 放 `fit_quality`，其他診斷原樣入 `ground_fit_quality`、`excited_fit_quality`；mux 逐 tone 放。只報 joint 看不見個別擬合的問題；改報具名 mapping 並讓 `fit_quality` 留 null，反而保留原本的歧義。

11-09 一輪 25 × 25 STIRAP detuning 掃描只回 confusion 診斷。Agent 另由圖與資料算出最大 corrected f population 約 1.0185，在 Pump +1.00 MHz、Stokes −0.50 MHz。調查沒有記量測 commit。使用者選報這次網格最高的有限值和座標，不裁切，也不稱 fidelity。只引導讀圖或存檔，仍需每次自己找峰值。

## 執行進度

等掃描時 agent 原從 `active_path` 的 `acquire#538` 猜還需多久。使用者選在 `status(execution)`、`wait(execution)` 投影 Run 的既有 `wait(op)` 進度和 ETA，讓 caller 直接決定是否停止取數。只補一段先查 status 找 op、再 wait(op) 的說明仍多一步。此取捨沿用 [ADR-0075〈長操作看 agent 中途能否影響結果〉](../adr/0075-agent-interface-layers.md#長操作看-agent-中途能否影響結果)。

## 同次補的說明

以下由 agent 代裁，未記使用者覆核，不改行為。當時補記 [participants 的選取規則](../../zcu_lab/recipes/mux-guide.md#choose-inputs)與 `wait.timeout` 的用法。Mux amplitude Rabi 的說明也補了如何[按 Rabi 的步驟查欄位再改值](../../zcu_lab/recipes/mux-guide.md#mux_amp_rabi)；後來的工具替換見[cfg 工具替換的後記](2026-11-20-logical-cfg-paths-and-overrides.md#後記)。

調查取自 10-21、11-09、11-19 的 session，原始工作檔未入庫。查現行[擬合報告欄位](../../zcu_lab/recipes/README.md#宣告與註冊)與 [〈讀出調參〉末段的 STIRAP 缺校正和並列峰處理](../../zcu_lab/recipes/README.md#讀出調參)。[GE 寫回題的順序](2026-11-19-recipe-ask-helpers.md)另有裁定，與本次轉出哪三份診斷無關。查 execution 進度、`wait` 使用的快照和 timeout 見 [MCP execution 回覆](../../lib/zcu_tools/mcp/measure/README.md#runtime-與回覆)。
