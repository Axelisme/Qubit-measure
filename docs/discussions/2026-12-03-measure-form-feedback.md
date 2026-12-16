---
date: 2026-12-03
status: active
superseded_by: null
related:
  - docs/adr/0079-form-field-transitions.md
  - docs/adr/0067-gui-application.md
  - docs/discussions/2026-10-13-form-options-layering.md
basis:
  - main@8e48e5690（討論時核對的 resource、Form 和 Measure Run）
  - integration@f907c2c80（首版實作及落地審查的基準）
---

# Measure 表單分開顯示草稿錯誤與操作拒絕

## 結論

使用者 2026-12-03 確認：選單清楚跳回原模式且草稿沒變時，狀態列當下說明拒絕原因，不留欄位標錯、不彈窗確認，也不新增 Run 阻擋。草稿原本有錯仍照擋。[ADR-0079〈表單錯誤的呈現〉](../adr/0079-form-field-transitions.md#表單錯誤的呈現)記現行分界。

## 一個理由只顯示一次

使用者 11-16 曾指出畫面有兩個問題卻出現四處提示。當時決定能定位的原因放欄位下，其他留摘要（Git `8ea32f872`）。只補 Run tooltip 的 lowering 理由能修正「提示去找紅字、欄位卻沒紅字」，仍讓 FormEditor、Run 和 wire 各自組裝。把操作拒絕一律記成欄位錯誤，會誤擋已還原的有效輸入；彈窗或留欄旁記錄又增加確認或清除機制。使用者接受狀態列，要求比哪種機制最少地方要合併理由、決定阻擋和清除錯誤，不比改動行數。

當時 TabFormResource 先求值已接受的 Form，通過才轉 native cfg。Qt 用診斷顯示錯誤，能求值的欄仍可 preview；有預覽不表示能 Run。若欄位還留著無效文字，它是要修的輸入。只有兩個理由確實指向同一欄時，本地解析理由才覆蓋。例如 Start 正顯示無效的 `-`，若 native `sweep.start` 另有轉換錯誤，後者不是同一欄的解析錯，應留在摘要。「起點和 rounds 衝突」是 `05baa41a3` 的驗收用造例，不是 sweep 的通用規則。同路徑不代表同欄，切換模式後 native `expts` 也未必對應 `n`。不讓 Qt 猜，由 [Form adapter 的 `to_cfg` 契約](../../lib/zcu_tools/gui/form_adapter/README.md#guiform_adapter--從輸入型別生成-form)決定 native 路徑能否定位，widget 只判斷欄位是否可見。未轉換的 JSON 清單可在整個 Participants 欄下指 `participants.0`。若逐元素欄位因折疊或切到其他元素變得不可見，理由移到摘要，不再複印。

## 不改哪些邊界

- Run 提交仍由 owner 檢查當下的 cfg、連線、控制權和互斥。只有執行期才成立的條件留給原 owner，執行期錯誤不回填表單。[Measure 的 tab admission](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)有放行與 Run 區計數規則。
- Measure editor 在折疊取消 idle commit 時只沿用文字 parser 檢查語法，不提交。Owner command 回來時，舊 scope 若已關閉就不再碰畫面，見 [ADR-0067〈GUI callback lifetime〉](../adr/0067-gui-application.md#gui-callback-lifetime)。其他宿主不採用這套診斷／提交政策；MCP 只讀已接受草稿，wire 不帶 Qt 文字或折疊狀態。現行 [FormEditor](../../lib/zcu_tools/gui/widgets/form/README.md)與 [Measure RPC〈Form commands〉](../../lib/zcu_tools/gui/app/measure/remote/README.md#form-commands)分別說明畫面與不含本地文字的診斷回覆。
- 同批修了 Parameter Writeback 的純量顯示：Current 寫 0.125 µs，Proposed 的輸入框旁已有單位，輸入 0.125 即可。只改呈現，不改輸入格式、數值或 [Apply 的提交範圍](../../lib/zcu_tools/gui/app/measure/writeback/README.md#apply)。
