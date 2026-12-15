---
date: 2026-12-03
status: active
superseded_by: null
related:
  - docs/adr/0065-cfg-editing.md
  - docs/adr/0067-gui-application.md
  - docs/adr/0073-measure-form-derivation.md
  - docs/discussions/2026-10-13-form-options-layering.md
basis:
  - main@8e48e5690（討論時核對的 resource、Form 和 Measure Run）
  - integration@f907c2c80（首版實作及落地審查的基準）
---

# Measure 表單診斷與操作拒絕分開

## 結論

[ADR-0079〈表單錯誤的呈現〉](../adr/0079-form-field-transitions.md#表單錯誤的呈現) 記錄生效的規則。本篇留下選項與裁決脈絡。

- **已接受草稿。** TabFormResource 先求值 Form。Form 通過才轉 native cfg。Qt 讀這份診斷，再用 preview 顯示仍能求值的欄位。Preview 有值不表示 Run 可以送出。
- **Qt 本地文字。** 欄位仍顯示無效文字時，該文字是待修的輸入。能確認兩個理由對應到同一個欄位時，畫面只顯示本地理由。路徑同名不代表是同一欄位。例：native 的 `sweep.start` 衝突留在摘要，不能被眼前 Start 的 `-` 蓋掉。
- **已還原的操作拒絕。** 選單跳回原模式、草稿也沒變時，底部訊息列當下解釋未套用的原因。不增加 Run 阻擋，也不要求確認。若草稿原本就有錯，原有阻擋仍在。

## 問題與裁決

2026-11-16，使用者看到同樣的原因在欄位與上層重複出現：「我說的重複是UIUX的layout問題，比如說這張圖，應該只有兩個問題，但4個提示」。當時選擇可定位的原因放欄位下方，其餘使用既有摘要。可追溯到 Git `8ea32f872`。現行規則見 ADR-0079〈表單錯誤的呈現〉。

2026-12-03，使用者先說：「我認為顯示錯誤到最下方的訊息列，或是彈出錯誤視窗，但不阻擋run」。討論收窄到選單已清楚跳回的情況。比較在選單旁顯示原因，與選單跳回、理由只放底部訊息列後，使用者答：「目前是後者就足夠了」。當時的 ADR-0065 保留了這句原話。使用者也說：「我不是要最小的改動，我是要結果是最簡單的機制」。選機制時因此看有幾處會合併、決定阻擋及清除原因，而不是看 diff 行數。

## 考慮過的做法

| 做法 | 沒採用的原因 |
| --- | --- |
| 只補 Run tooltip 的 lowering 理由 | 能修掉「找紅字」但沒有紅字的單一漏報。仍要讓 FormEditor、Run 和 wire 各自組診斷。 |
| 一律把拒絕當欄位錯誤 | 選單已跳回有效值，仍會被算成待修，Run 也會被錯誤擋住。 |
| 每次選單拒絕都彈窗確認，或在選單旁留下原因 | 使用者只需要當下訊息，回來時看得出目前模式即可。拒絕不必再加一次確認或留提示歷史。 |
| Qt 依 native 路徑名稱猜欄位 | Sweep 改模式後，native 的 `expts` 不一定有對應的 `n`。兩個 `sweep.start` 也可能各有原因。只有生成器能證明的欄位對應才 inline。 |

沿用 [表單選項分層](2026-10-13-form-options-layering.md)：生成器知道資料形狀，widget 知道哪個欄位目前可見。未轉換的 JSON 清單仍由原欄編輯。例如 `participants.0` 可以在整個 Participants 欄位下方指出索引。經派生的 Sweep 不做同樣推定。折疊或切到其他元素時，理由移到摘要，不複印。

## 界線

Run 提交時仍交 owner 檢查當下的 cfg、連線、控制權與互斥。執行期才成立的條件留在原 owner。已開始的 Run 若失敗，不回填目前表單。Measure editor 在折疊取消 idle commit 時沿用原文字 parser 檢查語法，但不提交。其他宿主不採用 Measure 的診斷或提交政策。MCP 仍讀已接受草稿，wire 格式不包含 Qt 文字或折疊狀態。

Writeback 另有一項單位顯示修正。Current 顯示 `0.125 µs` 時，Proposed 的單位已標在輸入框旁，輸入 `0.125` 即可儲存。顯示修正不改變輸入格式、數值或 Apply，見 [Writeback](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply)。

## 追溯

- [Tab admission](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)：resource 結論、Run 區計數與提交前檢查。
- [FormEditor](../../lib/zcu_tools/gui/widgets/form/README.md)：本地文字、inline／摘要、還原通知與 detach。
- [ADR-0067〈GUI callback lifetime〉](../adr/0067-gui-application.md#gui-callback-lifetime)：可重入的 owner command 返回後，舊 scope 若關閉便不再碰畫面。
- [MCP Tab cfg 協定](../../lib/zcu_tools/mcp/measure/README.md#tab-cfg-協定)：已接受草稿的 path／message 契約。
