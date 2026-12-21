---
status: accepted
---

# 0065 — Measure 表單的固定來源與 Run 交接

## 結論

`gui.app.measure.services.tab_form.TabFormResource` 持有 Measure tab 的 Form state 和固定來源。Qt、remote 與 Run 讀同一份可在沒有 Qt view 時編輯的資源，不各自維護一份 cfg。[共用欄位轉換](0079-form-field-transitions.md#值寫入與選項切換)及[保存還原](0079-form-field-transitions.md#保存與還原)由 ADR-0079 規定。本篇只定 Measure 怎麼換來源和交接給 Run；Inspect 的提交見 [ADR-0089](0089-inspect-document-commit.md#library-與-inspect)。

## Measure tab 的 input 與使用

Run admission 要求目前 Form result 為 Valid。Accept 在既有 capture 下驗目前草稿。若結果是 Invalid，不另做一次求值來放行，即使用同一份 capture 也不例外；也不回退到上次的有效值。呼叫端不傳 cfg reference 或 expected revision。接受後，執行值及 provenance 與草稿隔離，後續編輯、Reset 或全域變更不能改寫該次 Run。Capture 的來源版本只記 provenance，不是額外的 admission 門檻。Run 期間禁止同一 tab 編輯、Refresh、Reset、以 Load 換結果或關閉；其他 tab 仍可編輯。

Form 的 cached device info 不是 acquisition snapshot。[ADR-0066〈問題與決策〉](0066-operation-lifecycle.md#問題與決策)說明先放行、取 lease，再讀硬體的分界；[ADR-0063](0063-persistence-ownership.md#設定快照與-acquired-事實)說明 Run 歷史的來源與保存。Load 只安裝結果與其分析來源，無須目前 Form 有效，也不換 Form 的 capture。Load 與表單輸入的分界見 [ADR-0063〈歷史 Load 與 cfg 版本〉](0063-persistence-ownership.md#歷史-load-與-cfg-版本)。

**依據。** 使用者 2026-12-15 裁定以目前 Form 的有效性放行 Run，避免畫面顯示 Invalid 時仍用另一份值執行。生命週期、通知限制和撤銷見 [TabFormResource](../../lib/zcu_tools/gui/app/measure/services/tab_form.py)；歷史 Load 的診斷和目前可執行性見 [Measure README〈Sources and workflow〉](../../lib/zcu_tools/gui/app/measure/README.md#sources-and-workflow)及[〈Tab admission〉](../../lib/zcu_tools/gui/app/measure/README.md#tab-admission)。

## 固定來源與 Form library key

Open、Refresh、Reset 各固定一次宿主已裝入的來源，包括工作文件組和裝置觀察 cache。Open 只用已記住的值，不讀 driver。Refresh 和 Defaults（Reset）在固定來源前同步讀取已連線儀器，即使沒有作用中文件組，或歷史分頁尚未建立 Form。讀取放行、失敗與快取更新由 [Session 的 Device 讀回契約](../../lib/zcu_tools/gui/session/README.md#device-的註冊讀值與關閉)負責。讀不到或硬體被占用時拒絕更新，不改用記住的舊值，也不採用「用舊值並標示」的做法，因為使用者仍可能不自覺地沿用舊值。表單不拿 [Session 的即時 lookup](0037-measure-gui-value-lookup-resolve-once.md#結論) 當來源。Live context、alias 或 library 變動本身不提示更新，也不刷新既有 tab。須明確執行 Refresh 或 Reset 才換來源，不因其他 tab 更換來源而重建不可用的 Form。Form 的 library key 和 authored expressions 都沿這份來源解析；Read、Edit、Preview、Result 和 Accept 不捕捉來源。Expression 原文留在草稿，執行或持久 Spec 只取求值後的普通值。[Session README〈固定 capture〉](../../lib/zcu_tools/gui/session/README.md#固定-capture)說明如何讀參數及 library；[Form adapter 的 logical 操作](../../lib/zcu_tools/gui/form_adapter/README.md#logical-操作)說明 key 和 inline 路徑。

Refresh 更換來源並重新驗證，保留原稿、明確選項和先前已算好的 direct 值。Direct 值已是輸入，保留後仍須通過新宣告的驗證；仍需解析的 expression 或 library key 若找不到來源，不拿先前求出的值代替。準備來源或建立 Form 失敗時，保留舊草稿和來源。Reset 則更換來源並重建形狀與初值。成功換掉 Form state 後，舊 editor 不再能向這份 Form 寫入。兩個入口可用單次具名 alias 覆寫指定列，保留其他列的 authored links，不改全域表，也不把覆寫另存到草稿。Run 不接受換 alias 的要求；Recipe 在開啟或重用 tab 時先 Reset，再編輯和 Run。各入口接受哪些覆寫參數見 [MCP README〈Tab cfg 協定〉](../../lib/zcu_tools/mcp/measure/operations.md#tab-cfg-協定)。無作用中文件組且沒有覆寫時可用 context-free defaults。有覆寫仍須有文件組，見 [Session README〈固定 capture〉](../../lib/zcu_tools/gui/session/README.md#固定-capture)的空 context 分界。Recipe 公開輸入由作者宣告，不從 Form 生成，見 [MCP README〈Recipe 與 execution〉](../../lib/zcu_tools/mcp/measure/execution.md#recipe-與-execution)。

**依據。** 使用者 2026-10-19 裁定重取來源與丟棄輸入是兩件事，Reset 可以同時做兩件事。使用者 2026-12-15、2026-12-17 裁定 Refresh 和 Defaults 先讀儀器。[文件組討論](../discussions/2026-11-17-global-point-parameter-types-and-document-set.md)說明參數、library 和 alias 為何一起捕捉；Library 變更不提示的早期決定見[表單分工討論](../discussions/2026-10-13-form-options-layering.md#留下的問題)。

## 局部取代範圍

[ADR-0079〈決策狀態與問題〉](0079-form-field-transitions.md#決策狀態與問題)接管普通切換、命令作用範圍和草稿還原。[舊設計摘錄](retired/cfg-editing-replacement-scope.md#局部取代範圍)只供追溯。
