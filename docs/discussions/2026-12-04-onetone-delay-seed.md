---
date: 2026-12-04
status: active
superseded_by: null
related:
  - ../../zcu_lab/v2/onetone/README.md
  - ../../zcu_lab/v2/onetone/freq/guide.md
  - ../../zcu_lab/v2/gui-contracts.md
basis:
  repo_commit: 283249a010eb18cf3b7f8a48ed7b7b47ecd4f1d9
  external_sources: none
---

# 在 Analyze 表單預填電延遲

## 結論

`onetone/freq` 建立 Analyze options 時，從所選 Run／Load 的固定參數來源預填同 generator／ADC 的電延遲。
One pole 和 Two poles 都用表單值作 seed。留空或清空都走上限 100 µs 的自動搜尋。

## 問題

舊表單留空時，Analyze 仍可能讀到保存的校準。操作員看不到這個 seed，也無法靠清空要求自動搜尋。
預填後，表單會把相同的數值交給 Analyze，不另傳遞它是預填還是手動輸入。

## 選項與取捨

保留 `edelay_source` 可以在 Analyze 時重查校準，拿它跟表單值比對。
但相同數值仍不能證明是預填，也會把來源查詢帶回擬合入口。另一個做法是擴充框架，讓表單在數值之外保存來源。

2026-12-04，使用者對摘要欄位裁決：「我用不到，既然妨礙你實作，那就刪了」。
因此只移除 `onetone/freq` 的 `edelay_source`，保留擬合的 delay 和 One pole 的寫回判斷。Two poles 仍不提議寫回。
`mux/onetone` 的各 tone 初值和摘要不變。

## 依據

[One-tone 說明](../../zcu_lab/v2/onetone/freq/guide.md#electrical-delay-seed) 記錄欄位用途。
[GUI lifecycle](../../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks) 在 Run／Load 後建立 options，再把編輯後的值交給 Analyze。
