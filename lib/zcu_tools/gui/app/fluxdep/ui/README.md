**讀者：** framework-dev、agent。查 Fluxdep 的 Qt 接縫、譜工具與編輯何時發布。

# Fluxdep UI

## 視窗與分析頁

[`MainWindow`](main_window.py) 持 Spectra 和 Fit。Spectra 頂列的 **Spectrum**（`fluxdep.spectrum.select`）用來切譜，選項列出順序、名稱、Type、階段、點數和 Filter 排除數，flux jump 前顯示分隔線。旁邊的 **Edit…** 開啟編輯視窗，未選譜時隱藏 Align／Sample。沒有譜時不能開 **Edit…**。

[`EditSpectraDialog`](edit_spectra.py) 開著時不能操作主畫面。左側選譜只切右側預覽，不改主畫面的選擇。拖曳或用 ↑／↓ 重排，右側可改 Type、Device 和 flux jump。Device 先列集合已用的名稱，再加這張譜的 snapshot 名稱，不重複。也可手打，按 Enter 或失焦時提交，空白還原原名。Type 和 Device 只在欄位有焦點時接受滾輪。Flux jump 與 Align 共用旗標。

改有點的譜的 Type 或按 **Remove** 都先確認。改主畫面所選譜的 Type 時，主畫面回到結果預覽，不自動採點。Remove 不刪原檔；移除主畫面所選的譜時，先選下一張，沒有就選上一張。**Close** 只關視窗，不另套用。編輯對 fit 的影響見[譜集合](../README.md#譜集合與分析步驟)。

Fit 第一次打開才建立 [`AnalyzePanelWidget`](analyze_panel.py)。切 Spectra／Fit、Align／Sample 或 Filter／Search／Show 時沿用已建立的頁面。隱藏的 Filter 只記點、對齊或光譜有變，返回時讀當下資料更新一次；沒有變更就沿用畫面。Show 只在可見時重畫，返回時若結果、來源與已套用的顯示設定不變，就沿用上一張圖。Filter 何時能開、Search 何時能跑與何時仍可匯出，見 [Fluxdep 分析步驟](../README.md#譜集合與分析步驟)和[匯出條件](../README.md#export)。

[`PredictorExportBox`](_predictor_export.py) 在 Search 表單外呈現輸出路徑、收據與警告，用共用的 [`EntryQubitFields`](../../analysis_project/export_fields.py) 選取寫回目標，可留空。Open 替換工作時重用這些欄位。收據文字可選取。短收據可直接讀完。收據超出可見高度時，用滑鼠捲動收據，或按 Tab 移入收據後用 Page Up／Page Down 翻頁。搜尋參數獨立捲動，Search、Cancel 與 Export 按鈕留在可見區。

[`SpectrumLoadLab`](../lab.py) 將 lab 的實驗名對照與儀器讀法傳給載入視窗。`LoadSpectrumDialog` 用 `SpectrumTypeChoices` 接收實驗名對照及上次接受的 Type，供換檔時預選。

**Align。** 拖曳期間預覽兩條線與 Half／Integer 數字，放開才提交。改數值按 Enter、Swap Lines、Auto Align 完成或 Undo／Redo 也提交；不合法的值留紅框和原因。最小線距只限制拖曳。按 Enter 只提交改過的數值，兩線可接近但不能重合。Alignment source 在控制欄頂部。改選 Alignment source 只有線位改變才記一步 Undo。Conjugate Line、Magnitude only 和 Align on 不改跟隨關係。Magnitude only 只換顯示的譜；**Align on:** 選 Auto Align 與 mirror loss [比較的訊號](../../../../analysis/fluxdep/README.md#auto-align-的訊號與判斷)。Undo／Redo 保留兩者目前的選擇，工作檔都不保存。Auto Align 對不齊的線留在原位，狀態列寫出原因，下次提交後清除。來源規則見 [Fluxdep 的譜集合](../README.md#譜集合與分析步驟)，線位契約見 [SharedFluxPickPlugin](../../../interactive/README.md)。

**OneTone。** 首次 Sample 無結果時發布預設門檻的峰。Threshold 拖曳只預覽，放開提交；鍵盤改值或 Undo／Redo 立即提交。換譜才釋放上一張的 Align／Sample editor，回來時用保留的 Session、視野、工具設定和編輯歷史重建；Magnitude only、背景與 Erased area 是記憶體呈現設定，不保存到工作檔。 [開啟工作檔](../README.md#分析工作檔)後另有不同的還原邊界。

**編輯歷史。** Align、OneTone、TwoTone、Filter 都有 Undo 和 Redo 按鈕，沒有可操作的步驟時停用。[Session](../../../interactive/README.md) 定義歷史上限和新提交如何清除 Redo。

### TwoTone 採點工具

修改 Detection 分頁、門檻或選區時，讀 [TwoTone 採點工具](twotone.md#twotone-採點工具)。修改切頁、搜尋或保存的放行條件時，讀 [J3 預覽與發布](twotone.md#j3-分開計算當前預覽與發布結果)。

## 導覽與控制項

| 工具 | 輸入 |
| --- | --- |
| Erase／Select | E／S；左鍵圈選。Width 可用滑桿、Ctrl＋滾輪、`[`、`]` 調為 2–80 px。工具列顯示 px；狀態列顯示當前視野下的 MHz 半徑。 |
| Zoom／Pan | Z／P；左鍵框選或平移，不畫筆刷圓。亦可直接滾輪縮放、中鍵平移、Ctrl＋中鍵框選。 |
| Reset view、Undo、Redo、Keys | Home、Ctrl+Z、Ctrl+Shift+Z、F1。Keys 在右上角。導覽不進編輯歷史，重算、切頁和 Undo／Redo 保留視野。 |

輸入格內的單鍵不切工具。移入譜圖且沒有編輯中的輸入格時接手焦點，點譜圖也可取回焦點。工具列可拖動，也可拖出成浮動視窗；離頁時浮動的工具列會收起，回頁時在原位出現。具名控制項見 [`SpectrumToolbar`](interactive/_spectrum_toolbar.py) 和 [`_spectrum_keys.py`](interactive/_spectrum_keys.py)。

## Filter 選區工具

[`FilterStage`](filter_stage.py) 共用 [Sample 的像素筆刷、工具列與導航](#導覽與控制項)，在校準後的 flux／GHz 座標編輯原始格點。筆刷按下後以當時的視野換算兩軸半徑。拖曳即時更新點，放開才提交一步 Undo。Erase all、Restore all、Undo 和 Redo 立即提交，遮罩未變不重發。

右側 Display 欄可拖動或浮動，離頁時收回。按 V 循環 Mag、|z| 和 S，預設 |z|。|z| 和 S 用各譜已發布的 Sample 偵測參數，沒有就用預設。背景由工作執行緒計算，等待時可繼續編輯。拖直方圖的兩條線調灰階，每種背景各自保留上下限。OneTone 固定畫 dip 深度。不完整 IQ 的 trace 沒有背景，選點及遮罩仍可編輯。

Kept 和 Erased 分別顯示橘點和灰點。按住右鍵暫時藏點。Erased area 疊出遮罩擦掉的格點，在筆刷放開後更新。背景、灰階、點的顯示、視野、筆刷和歷史回頁時保留。呈現操作不發布、不存檔，也不使 fit 過期。

### 譜的清單

Filter 同時疊多張有點的譜。Display 在直方圖下依 Spectra 的順序列出各譜，譜多時只捲動清單。第一列是頻率與校準後的 flux 範圍，第二列是譜型、保留／總點數及來源末六碼。來源是 `data.h5` 時取上一層目錄名，其餘取檔名。滑鼠停在一列可看完整路徑。

點整行切換勾選。沒勾選的譜不畫背景、點或擦除格，也不接受筆刷、Erase all 或 Restore all。保留的點仍然送進 Search。狀態列只計勾選的譜，方便核對目前能編輯的點；各列仍顯示該譜的完整點數。勾選離頁後保留，不進 Undo、不發布、不存檔，也不使 fit 過期。

滑過一列時，圖上框出那張譜，將其點畫在最上面，其他譜的點變淡。沒勾選的譜也暫時顯示點與框，但不顯示背景與擦除格。移開恢復。懸停只更新 [`CrossSelectionPlot` 的動態圖層](../../../../plotting/fluxdep/README.md#picker-and-spectrum-renderers)，不重畫背景。

## Show 結果

`Result` 在 `Display` 下方，列出 GHz 參數、第二名及其相對分數、解釋點數與每條 transition 的點數。0 點的線也列出；列數多時在 `Result` 內捲動，不影響上方控制。沒有第二名，或 fit 來自工作檔時，不列第二名。舊工作檔沒有解釋點數，只列參數。

改過搜尋條件再 Search，Show 的 Transitions 會換成這次搜尋用的；條件沒變就保留使用者在 Show 改的內容。參考線選項兩種情況都保留。

## 命令、結果與拆除

命令由 Controller 協調；採點和 Filter 也可直接對 owner 的 Session 執行動作。Worker 不寫 State。替換 J3／J6 editor 時，先關本 view 的 [LifetimeScope](../../../README.md#callback-lifetime-lifetimepy)，解除 Session 訂閱及防抖再移除 widget。隱藏頁不接收快捷鍵，也暫停預覽排程。J3 和 J6 的預覽共用 app 的互動 runner；已送的工作仍歸 runner，晚到不畫已拆除的畫面。Open 或關窗會釋放保留的 editor；移除譜會釋放該譜的 editor，Filter 更新剩餘資料與底圖。[ADR-0067〈GUI callback lifetime〉](../../../../../../docs/adr/0067-gui-application.md#gui-callback-lifetime)定義生命週期邊界。

[`SessionCommands`](session_commands.py) 收 Open／Save 路徑並處理未存確認；[工作檔契約](../README.md#分析工作檔)說明何時取代分析， [〈關窗〉](../README.md#關窗)列出等待期限及強制退出。[ADR-0066〈Fluxdep 關窗〉](../../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)說明為何不使用 Measure 的 shutdown 方式。

## 決策

### Show 只陳述搜尋結果，不替使用者判斷

**規則。** 第二名只列參數與相對分數，不加唯一性警告、門檻或建議。結果摘要用解釋點數與每條躍遷的點數，不用距離分數或殘差統計。工作檔保存解釋點數，不存第二名。顯示內容見 [Show 結果](#show-結果)。

**依據。** 使用者 2026-12-17 裁定。

### Filter 和 Sample 共用筆刷與操作

**規則。** 兩頁的筆刷半徑都是固定的螢幕像素（2–80 px），放大視野就能擦得更細。若依譜的範圍換算，同一個設定在兩頁會有不同大小，滑桿也難微調。兩頁的工具列、手勢與多步 Undo／Redo 也相同。Filter 同時疊多張譜，所以多了[譜的清單](#譜的清單)。

**依據。** 使用者 2026-12-17 裁定。

### Filter 不抽稀點，也不標出上一筆改動

**規則。** Filter 沒有 Min distance。Search 自行抽樣並[按 flux 長度計分](../../../../analysis/fluxdep/search.md#搜尋按解釋的-flux-長度計分扣掉碰巧量)，不需要先抽稀；抽掉的點還會讓線看起來沒被蓋到。工作檔不存這項設定，開舊檔時忽略它。Filter 也沒有 Show changes，因為拖曳時點立即變灰，擦掉的點留在圖上，擦錯可以連退多步。

**依據。** 使用者 2026-12-17 裁定。
