---
date: 2026-10-13
status: active
superseded_by: null
related:
  - docs/adr/retired/pydantic-form-tool.md
  - docs/adr/0073-measure-form-derivation.md
  - docs/discussions/2026-10-13-measure-form-redesign.md
basis:
  - main@007a30ccc（撰寫時）
  - measure-form integration@3dba3f5dd（討論時讀的表單核心、生成器與 editor 程式碼）
---

# 表單選項由生成器提供，前端照清單操作

## 結論

使用者選擇讓 Form 直接列出選項，不讓 widget 或 MCP 從 union 結構猜。帶實驗語意的選項由生成器提供，共用 Form core 只處理選項和指令。當時一般切換一律用目標分支初值；要複製 library 內容才明確執行 Convert to inline。現行生成器與前端分工見 [ADR-0079 的生成器、Core 與 Editor 分工](../adr/0079-form-field-transitions.md#模組分工與可執行依賴規則)。當時「切換一律不繼承」已被取代，見 [ADR-0079〈共用 inline 政策〉](../adr/0079-form-field-transitions.md#共用-inline-政策)。

## 一個下拉選單需要什麼

使用者要把 library 引用、每種 inline kind 及可用的 None 放在同一下拉。當時 widget 要拼讀 `x-form-key-or-inline`、`x-form-library-keys`、`x-form-discriminator-values` 和 null 分支才能建選單，再補規則會把實驗語意分到兩邊。使用者要求依未來維護成本比較，不把已寫好的切換機制當作保留理由。

型別已決定能否留空、可用 kind 及子欄位；開 tab 時捕捉的 library 提供符合 kind 的 key；目標 kind 有範本就用範本，否則用型別預設。只有目前選了什麼來自表單狀態。當時選擇由 input schema 直接列出顯示文字、要寫入的值及物件子表單，不另畫 kind 欄位。Literal、Enum、`choices(env)` 與 tagged union 都用同一套，讓 Form 能用在不處理 library 的 widget 或 app。只有 key-or-inline（包括波形）用清單，會在 Form core 凍結後長期留下兩種讀法。讓 widget 繼續拼只需約半天，但 agent 也會看不到整理好的選項。

## 兩種引用形狀增加了哪些成本

依 2026-10-06 之後的 commit 標題，約 12 個修正補 Pydantic union 的 schema 標記，供 widget 和 MCP 從 schema 重建結構；約 5 個修正處理還原未標 tag 分支時的猜測。當時 key-or-inline 有未標 tag 的 `str | Model` 和有 tag 的 `ModuleRef | ModuleInline` 兩種。使用者同意在 Form core 凍結前一起做兩件事：給前端選項與子表單，不給它猜 union；由生成器把無 tag 的輸入（例如 pulse 的 waveform）轉成一種有 tag 的 ref／inline，`to_cfg` 再還原持久 Spec。當時沒採用讓舊 tab 草稿完全不靠推測來還原的第三案：第二步已去掉猜分支，剩下的還原規則不複雜。這和 `to_cfg` 如何還原持久 Spec 是兩回事。退役 ADR 記的實作後來改成由 `description.options` 提供選項，子欄位按選中路徑另查。

## 哪些切換需要讀舊內容

只要形狀、選項和初值在開表單時能由型別、範本與 capture 決定，換分支就不必加 factory hook。當時保留 ref／inline、可留空與多 kind inline。保留多 kind 只多一份由生成器列出的選項；刪掉反要在 Open 固定一種 kind，MCP 的 `use_inline` 遇到異種 entry 會衝突，Inspect 也不能換 kind。掃描的 `ExplicitList` 則刪除，只留 `LinRange`；使用者當時沒有需要 List 的實驗或 workflow。

Recipe 有一種不同需求：先複製 library module，再改幾欄。使用者提議在 ref 的右鍵選單明確轉 inline，並質疑 widget 是否需要認識 ref。採用的是通用選項指令：生成器只在 key 選項上提供 `to_inline`，widget 列出目前選項的指令交 `FormState.run_command`，recipe 的 `use_inline` 當時也改用同一指令。Core 和 widget 都不必理解 library。其他做法未採用：

- 下拉改選 Inline 時自動複製：普通切換就要看舊值，且 core 得知道 library。
- 選項附完整 library 內容：widget 可以直接寫，不必加指令，但 MCP 每次讀表單都得搬所有內容。Ref 的 input 只有 key，要顯示唯讀內容也得另帶資料。使用者說若實作困難，顯示選單名稱就夠。
- 保留 ref 再加覆寫：library 更新可以繼續傳入，但要新增輸入形狀，牽動 core、生成器、widget 和 recipe，待有需求再議。

## 留下的問題

使用者選擇只在開 tab 與 Reset 捕捉 library，當時不做「開著時 library 已變更」提示。當時只有 `to_inline`；將來可由生成器加其他指令，不用改 widget 或 core。

## 依據

成本來自 basis 版本的 `gui/form` 修正和生成器、editor 程式碼。當時的契約見[退役 Pydantic Form 設計](../adr/retired/pydantic-form-tool.md)；表單為何從型別生成，見[Measure 表單重設計](2026-10-13-measure-form-redesign.md)。
