---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0008-cfg-editor-session.md
  - ../adr/0063-persistence-ownership.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0075-agent-interface-layers.md
  - ../../zcu_lab/v2/onetone/range_find/guide.md
basis:
  repo: 391aa362fcd9e8b9c5c4280ddadef9981df0a55b
  external: none
---

# range_find 的 writeback：沒有就建立，有就覆寫

## 結論

使用者 2026-11-16 裁定，`onetone/range_find` 對每個已命名的谷提出 `<name>.freq`。Apply 當下的作用中文件有該元件就覆寫頻率；沒有就用同一次 parameter edit 建立 resonator，再填頻率。Adapter 只多給選填的 `create_kind`，其餘欄位用已註冊 model 的預設值。現行的 [Parameter upsert 規則](../adr/0008-cfg-editor-session.md#parameter-upsert)說明 kind 由 lab 決定，executor 不寫死 resonator。

## 為什麼用既有參數列

原案只為 Run 或 Load 捕捉中已有的元件出列。全都缺名時 Writeback 區塊消失，即時分析看不到缺名診斷，存檔後才可在 Results Browser 的 Analysis 頁看。新裝置首次量測時，操作員得在 Component tree 新增 resonator，再去 Inspect 抄頻率。原 Add 對話框只收必填欄位，不能填 `freq`；建好後還要重 Run，因為分析用的是凍結的捕捉。

Designer 先提議新增一種預設不勾的「新增元件」列，寫回捕捉來源。審查指出 Load 沒有持久的來源 target，且 [Apply 只寫作用中文件](../adr/0008-cfg-editor-session.md#writeback-proposal-與提交)，於是改提議寫 Apply 當下的文件，已有同名就整批拒絕。使用者不要額外列、預設不勾和同名拒絕等防禦設計：「為什麼建議不簡單的做法？沒有就建立，有就複寫」。既有參數 draft 可逐筆設值、整批提交，也能新增已註冊元件，因此只需讓參數列帶 kind，不增入口。Designer 估計改 3–5 個模組、40–80 行產品碼，未量測。

- 在 Writeback 逐一顯示缺名的原因與新增步驟，或只在分析圖標出缺名與頻率，仍要人工建元件和抄值。若由 Writeback 顯示診斷，還得加 adapter 到 draft 的原因傳遞。
- 預填 Add 對話框的名稱、kind 和 `freq`，按下確認就立即寫作用中文件。這不經 Apply、沒有寫回收據，也不供 MCP 使用。
- Mux 對不上既有 resonator 時省略並顯示原因，不猜名稱。這裡用的是使用者輸入的字面目標，不解析別名，建立元件是這次明確要求的行為。

## 已接受的取捨與後續

拼錯名稱可能建出多餘元件；Apply 前可依列上顯示的路徑取消勾選。其他實驗要 upsert 須由各自的 adapter 給 kind；當時 `onetone/freq` 與 mux 的 `create_kind` 仍是 `None`。

當時 `commit_parameter_updates` 收 `PointView | SetupView`。使用者要求它保持中立，不為了支援兩種 View 而擴大 `add_component_to_draft` 的參數型別，遂由 `EditView.add_component` 新增。兩種 View 要不要合併另議，見[下一次的共用型別裁定](2026-11-17-global-point-parameter-types-and-document-set.md)。

## 依據

使用者提出並核准 upsert；實作落地於 main `beafea3bb`。當時的選項報告及審查未入庫。
