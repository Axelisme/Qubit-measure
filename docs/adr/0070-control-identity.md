---
status: accepted
---

# 0070 — Measure 控制權與本機唯讀

## 問題與選擇

人與 agent 直接操作同一份 Measure 狀態。若用每條連線看過的資源版本放行，caller 得在寫入前讀齊相依資源，使用者仍不知道誰在控制。Measure 只讓當前 holder 發出業務命令。主視窗顯示控制權，讓使用者明確收回或解鎖；不讓任一欄位的誤點或滾輪事件接管。

## Owner 與身份

**規則。** `Controller.control_identity` 持有 Qt-free 的 `ControlIdentity`。Qt frontend 與 RPC 讀同一份投影；控制權轉移與命令在 application owner loop 序列化，排隊不等於獲准。Qt adapter 提供 modal 狀態，ControlIdentity 不反向依賴 Qt。MCP 不維護第二份 holder 規則。

Dispatcher 只認 socket 身份，不信任業務參數自稱的身份。信任環境下同名 owner 共用控制權，既可重連也可能互相覆蓋。這不替代認證、method exposure、輸入驗證或硬體授權；event origin 只供歸因。

**依據。** 使用者 2026-10-12 採用單一控制權與主視窗投影。連線 label 的細節由 agent 選擇；使用者 2026-11-18 看過並定性為建議，不作拘束後續設計的裁定。

## 連線與轉移

**規則。** 連線先有讀取權，初始化後固定 label／mode，換身份須重連。Owner 初始化可接手未鎖定且沒有 modal 的 Local；同一身份再次初始化不是重新取得。Readonly 不接管，同名也不能寫。Qt adapter 可觀察的 Local modal 保護尚未完成的選擇與提交，不讓接管插入中途。

已鎖定 Local 或已有 Remote holder 時，owner 可初始化但不自動接管；若未鎖定 Local 正在處理 modal，則拒絕會自動接管的初始化，不固定該 socket 的身份。Remote holder 離線仍保留控制身份，讓同名 owner 接回，或由另一 owner 明確 acquire。Online 記的是同名 socket 是否仍在，不是它是否能寫；同名 readonly 也能讓該 holder 保持在線，但不能接管。Release 回未鎖定 Local，不預留下一任，沒有 agent 直接交棒命令。使用者按主視窗指示燈從 Remote 收回後是鎖定 Local；已在 Local 時按燈切換鎖定。RPC 參數、回覆與拒絕見 [Measure RPC 控制協定](../../lib/zcu_tools/gui/app/measure/remote/README.md#authority-and-dispatch)。

**依據。** 使用者 2026-10-12 採用 modal 期間拒絕接管的方案，不為各元件維護 authority callback 或解除時序。

## RPC 與 GUI 寫入

**規則。** RPC 預設要 holder，明標 readonly 才允許 observer。管理方法依自己的放行規則；讀寫混合的方法即使只讀也要 holder。通過控制權仍須通過 domain、busy、capability 與輸入檢查。控制身份保持在 application，不把 policy 推進共用 dialog；[C2 `session-no-app` 與 C17 `interactive-below-apps`](../../.importlinter) 禁止 `gui.session` 與 `gui.interactive` 反向依賴 app。

主視窗是唯一的 Qt 控制狀態訂閱者，把唯讀同步給新開與已開的 tab／view；共用 dialog 只提供唯讀 setter，不讀控制權或 run 狀態。Remote 時可開非 modal 觀察窗，純檢視仍可做；交回 Local 時恢復寫入但不放寬原有忙碌或有效性限制。Confirmation、chooser 與寫回編輯保留 modal 保護。各視窗實際禁用的動作由[宿主的視窗投影](../../lib/zcu_tools/gui/app/measure/ui/README.md)決定，不能從[可遠端開窗或取圖](0068-remote-transport.md#measure-具名視窗)推論本機編輯權。

Local 操作者仍能按量測或裝置的 Stop：先鎖定為 Local，再請求停止。Measure 內的 workflow Stop 也走這條入口。Stop 是唯一自動收回的動作，讓人不必先操作控制權指示燈就能請求停止；不代表硬體已停止。本機使用者關主窗時，只要 holder 是 Remote 就先確認，即使該 holder 已離線。接受後走原本 shutdown，不隱含接管。`app.shutdown` 不走此本機確認，也不能以 holder 身分略過活躍操作的檢查。另見 [RPC 關閉收據](../../lib/zcu_tools/gui/app/measure/remote/README.md#shutdown-receipt)與 [Measure UI 的關閉流程](../../lib/zcu_tools/gui/app/measure/ui/README.md#關閉量測視窗)與 [ADR-0066 的 drain 契約](0066-operation-lifecycle.md#shutdown-與-device-資源)。

**依據。** 使用者 2026-10-12 裁定預設需持權、只標唯讀，2026-10-15 裁定 dialog 只提供 setter，2026-10-18 覆核由 Measure 主窗同步唯讀。嵌入 Measure 的 workflow Stop 沿用 reclaim 由 advisor 2026-10-22 代裁，仍待使用者覆核。

### 看與改

**規則。** 控制權只管改，不管看。切換分頁、切換分頁內的 Run 或 Analysis 等頁面、在實驗與 workflow 之間切換，以及縮放，都是看。不論誰持有控制權，本機操作者和 agent 隨時都能看。看到哪裡只存在畫面，State 不記。開關分頁、排序、改草稿、Run 與寫回是改，只有 holder 能做，結果記在 State。

State 若另記一份目前分頁，持權規則會擋住它的更新，它就和畫面脫節。Agent 要切到 State 以為已在顯示的分頁時，會收到成功的回覆，畫面卻沒有切換。所以遠端的切換分頁直接命令視窗，查詢目前分頁也直接問視窗。

開啟具名視窗與取圖不在此列，仍要 holder，見 [ADR-0068〈Measure 具名視窗〉](0068-remote-transport.md#measure-具名視窗)。

**依據。** 使用者 2026-12-30 裁定。

### Measure Predictor

**規則。** Predictor 在 Remote 可開啟與檢視，由 Measure 主窗同步設唯讀。本機唯讀限制編輯或寫出模型與圖表，不限制檢視。哪些圖表按鈕仍可用，見 [Measure Qt views 的 Predictor 行為](../../lib/zcu_tools/gui/app/measure/ui/README.md)。

**依據。** 使用者 2026-12-03 將 Predictor 的 Remote 開窗與本機唯讀納入具名視窗方案，2026-12-04 另確認停用本機圖表另存。見[具名視窗與 Predictor 的比較](../discussions/2026-12-03-measure-named-dialogs.md)。

## Cfg 與 operation

**規則。** 持有控制權不等於取得 Run 或 lease。Cfg 命令作用於目前草稿，Run 只接受當下有效的 Form result，不為 Invalid 草稿另作一次解析後放行。捕捉來源及接受後的隔離見 [ADR-0065〈Measure tab 的 input 與使用〉](0065-cfg-editing.md#measure-tab-的-input-與使用)；來源版本只說明 provenance，不是 cfg 或 Run 的放行憑證，見 [ADR-0088〈資源版本表〉](0088-gui-state-owner-and-versions.md#資源版本表)。Workflow tunables 的 revision 是 workflow owner 的另一項契約，見 [ADR-0062](0062-experiment-workflow.md#表單-input-與-engine-普通值)。

已接受的 operation 不綁 holder。換手或斷線不取消，也不撤銷完成提交；新 holder 可請求取消，observer 可等結果。放行、取消、終局與清理由 [ADR-0066](0066-operation-lifecycle.md#取消與互動)定義，回覆失敗不等於未執行的傳輸規則見 [ADR-0068](0068-remote-transport.md#method-與一致性)。

**依據。** 控制權只排除另一個控制身份的同時寫入，不保證 holder 讀到最新資料，也不替代各 owner 的有效性與生命週期檢查。Run 的 Valid 門檻依 ADR-0065。
