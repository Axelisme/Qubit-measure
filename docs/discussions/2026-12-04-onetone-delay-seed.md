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

2026-12-04，使用者裁定 `onetone/freq` 在建立 Analyze 表單時，才從所選 Run／Load 的固定參數來源，預填同 generator／ADC 已保存且有限的電延遲。當時 One pole、Two poles 都用表單中的數值作擬合起點；留空或手動清空，就做上限 100 µs 的自動搜尋。

## 為什麼改在表單查值

舊表單留空時，按 Analyze 仍可能讀到保存的校準。操作員既看不到起點，也不能靠清空要求自動搜尋。新做法在預填時找相符且有限的校準值，沒有就留空，不從目前 point 或本次未寫回的分析補值。這項裁定約束的是查值時機與來源：用已選資料的固定參數來源，不在按 Analyze 時重新查校準。固定來源本身由 Load／Run 提供，不由 `onetone/freq` 決定怎麼建立。本文沒有記 100 µs 上限的選值理由。

## 為什麼刪除來源欄位

預填和手填可能產生相同數值。在 Analyze 時再查一次校準並比對，會把來源查詢帶回擬合入口，仍不能證明種子從哪裡來；讓表單另傳來源則要擴充框架。使用者同日裁定從 `onetone/freq` 摘要刪除 `edelay_source`，因為自己用不到這個欄位，保留又會妨礙實作。Analyze 不再為了摘要判定來源。擬合得到的 delay 和 One pole 的寫回判斷都保留；Two poles 仍不提議寫回。[Mux 的逐 tone 初值與摘要](../../zcu_lab/v2/gui-contracts.md#mux-onetone)沒有改；和單 tone 不同，Mux 的欄位留空時既有 FIT 仍逐 tone 查固定來源。

## 依據

[Electrical delay seed 的操作說明](../../zcu_lab/v2/onetone/freq/guide.md#electrical-delay-seed)說明哪些通道算相符、清空時怎麼搜尋；[GUI lifecycle](../../zcu_lab/v2/gui-contracts.md#共用-lifecycle-hooks)說明 Run／Load 後在哪一刻建立 options、編輯後何時交給 Analyze。原始問答未入庫。
