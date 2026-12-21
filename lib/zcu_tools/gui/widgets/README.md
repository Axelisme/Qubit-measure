**讀者：** framework-dev。選用跨 app 的 Qt 控件，查輸入、提交和呈現由誰負責。

# Shared GUI widgets

Widget 接受宿主給的值與 callback，不持有 domain state。編輯 Form 草稿用 [FormEditor](form/README.md)。換 row 或關閉 editor 前，讀[錯誤與拆除](form/README.md#錯誤與拆除)。[`file_dialog.nearest_existing`](file_dialog.py) 為 chooser 找最深的既有目錄（既有檔案取其父目錄），不解讀 project。

[`RejectionLineEdit`](input_feedback.py) 用從 palette 計算的紅框和 tooltip 顯示拒絕，不改原文或判定輸入。宿主選擇保留原文、清提示或回填。[`FluxPickFields`](flux_pick_fields.py) 分開拖線預覽、已提交位置和未提交文字；按 Enter 只送改過的數值。線位檢查見 [共用互動 plugin](../interactive/README.md)。

## Spectrum Load

[`LoadDataDialog`](load_dialog.py) 提供 Source、資訊列、預覽和 Spectrum 區。子類提供額外欄位和可送出條件，譜的儀器欄由處理換檔預選的 [NativeSpectrumDialog](../app/analysis_project/README.md#nativespectrumdialog) 提供。

**File…** 選單檔。**Folder…** 或檔案欄貼入資料夾路徑可逐檔瀏覽 `.h5`、`.hdf5`：按名稱排序後深度優先，不進符號連結目錄，位置計數含略過檔。預設開啟 **Skip other experiments**，僅用 metadata 比對呼叫端提供的名稱，不讀跳過檔的陣列。找不到下一檔或上一檔時保留位置並提示。

要維持連續瀏覽，宿主在關窗後保存 `load_location()`。下次傳回該 `LoadLocation`，恢復資料夾位置和 chooser 起始目錄，不預覽。首次從程序的工作目錄開始。

## Module metadata block

[`ModuleMetadataBlock`](module_metadata.py) 收已驗證的 mapping 和宿主 commit callback。宿主拆除時呼叫 `close()`。可接受的 key／value 見 [`cfg_model`](../../cfg_model/README.md#cfg_model--共享配置核心)；資料用途見 [ADR-0090〈Module metadata〉](../../../../docs/adr/0090-working-document-validation.md#module-metadata)，表單外編輯邊界見 [ADR-0089〈Library 與 Inspect〉](../../../../docs/adr/0089-inspect-document-commit.md#library-與-inspect)。

**規則。** 摘要每項一行 `key = value`，值用 YAML flow，`desc` 排第一。唯讀仍能看摘要，但停用 **Edit…**。Edit 的 Key／Value 表格可增刪列。OK 驗整張 mapping，成功只呼叫一次宿主；無效列留在彈窗並顯示原因。Cancel、Esc 或關窗不提交。Inspect OK 寫條目；寫回 Edit 的 OK、外層 Save 與持久提交的區別見 [Writeback〈Dialog lifetime〉](../app/measure/writeback/README.md#dialog-lifetime)。

**依據。** 使用者 2026-12-05 裁定採用保持可見的摘要及按鈕開啟的編輯彈窗，見 [Metadata 的原型比較](../../../../docs/discussions/2026-12-05-module-metadata.md)。

## Colours

顯示新狀態時，以擁有可見背景的 widget 呼叫 [`colours.py`](colours.py) 的狀態色函式。它按目前的 `Window` 亮度選前景；`secondary_colour` 混合 `Text` 與 `Window` 來淡化說明。Label 或文字控件用 `set_foreground`（詳見 docstring 的 palette roles），表格和清單項用 `setForeground` 套用算出的顏色。文字前景不靠 stylesheet；拒絕紅框可用計算後的狀態色暫時畫框。徽標若自行指定背景，就一起指定與該背景搭配的前景，不套依宿主背景算出的文字色。
