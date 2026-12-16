---
date: 2026-11-24
status: active
superseded_by:
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0073-measure-form-derivation.md
  - ../../zcu_lab/v2/measure-authoring.md
  - ../../tools/README.md
basis:
  repo_commit: 88e835085
  external_sources: none
---

# 實驗選單 key 跟隨定義目錄

## 結論

2026-11-24，使用者選擇讓 New Tab 的實驗 key 對齊相對 `zcu_lab/v2/` 的定義路徑，同目錄多入口才加一段變體名。改名時不加相容 key，用舊名保存的 tab 不能按原名開啟；MCP recipe 只改內部 adapter key，工具名與存檔的 Native tag 不變。兩天後，目錄對齊改作慣例，見後記。

## 選單怎麼跟目錄對齊

New Tab 把 key 按斜線分組。時域實驗早已在 `twotone/time_domain/` 下，但選單還與其他 two-tone 實驗擠在一起。使用者要讓選單和目錄一致，便於維護者找到定義。一律搬目錄去配舊 key，會保留擁擠的選單，又得搬測試；豁免分組目錄，也會保留命名例外。

當時採完整的時域路徑。兩個名稱都可接受時，保留操作員已用的名稱，搬目錄去對齊，例如 `twotone/flux_dep`。目錄已說得更清楚時才改 key；使用者也確認把 `twotone/reset/check` 改成 `twotone/reset/rabi_check`。

AC Stark spectroscopy 與 Ramsey 原在同目錄，但各有自己的 core 和前端接線，不像 ZigZag 兩入口共用 core。Designer 依 [ADR-0072 的實驗與接線分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)與 [ADR-0073 的表單分工](../adr/0073-measure-form-derivation.md)代裁保留 spectroscopy，只把 Ramsey 搬到同名平級葉，不改兩者的 key、cfg schema 或 Native tag。留在同目錄又保留平級 key，Ramsey 就需要命名例外；各加一段變體或另開分組會改公開入口，整個目錄改名則使 spectroscopy 失配。11-24 的使用者答覆未指定拆法；使用者於 11-26 追認這項代裁。

## 怎麼檢查

Designer 選擇沿用 [Measure MCP 文字預算的真實組裝檢查](../../tools/README.md#measure-mcp-text-budget)：比較 gate 透過 lab assembly 驗整個登錄，不開 GUI 或量測。只做手動檢查容易漏跑；預設 pytest 載入真 catalog 則違反使用者 2026-10-12 的限制：「如果我刪除zcu_lab測試會報錯，那測試就是寫錯了。」pytest 因此只用合成輸入驗規則。

## 後記：來源隨成功登錄交付

2026-11-25，designer 檢視 `58d052f38`，代裁改用同一次成功登錄交付的 Adapter 常量或 factory 宣告模組。原候選拿 Run callable 的模組當來源；當時恰與 adapter 同目錄，卻不能證明宣告的位置；guide 和 Native tag 也各有原用途。另列來源表會讓作者搬目錄時維護兩份資訊。來源只交給查核工具，不放進 Framework Registry。這項代裁當時待覆核。

## 後記：改為命名慣例

2026-11-26，[使用者覆核後的方案](2026-11-26-registry-key-path-warning.md)保留同一次成功登錄的來源，不再把路徑不符當錯誤；來源有問題也只警告並跳過整表比對。不回改已採用的 key、家族或 Native tag。[ADR-0072 的組裝與直接來源](../adr/0072-module-boundaries.md#lab-定義與組合根)和[工具的整表核對](../../tools/README.md#registry-key-paths)記現行契約。

## 依據

命名與 AC Stark 的討論都在 2026-11-24，AC Stark 以 `88e835085` 靜態比較。原始工作檔未入庫。
