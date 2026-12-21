**讀者：** framework-dev、agent。查 Fluxdep 的 Qt 接縫、譜工具與編輯何時發布。

# Fluxdep UI

## 視窗與分析頁

[`MainWindow`](main_window.py) 持 Spectra 和 Fit。Spectra 頂列的 **Spectrum**（`fluxdep.spectrum.select`）用來切譜，選項列出順序、名稱、Type、階段、點數和 Filter 排除數，flux jump 前顯示分隔線。旁邊的 **Edit…** 開啟編輯視窗，未選譜時隱藏 Align／Sample。

[`EditSpectraDialog`](edit_spectra.py) 開著時不能操作主畫面。左側選譜只切右側預覽，不改主畫面的選擇。拖曳或用 ↑／↓ 重排，右側可改 Type、Device 和 flux jump。Device 先列集合已用的名稱，再加這張譜的 snapshot 名稱，不重複。也可手打，按 Enter 或失焦時提交，空白還原原名。Type 和 Device 只在欄位有焦點時接受滾輪。Flux jump 與 Align 共用旗標。

改有點的譜的 Type 或按 **Remove** 都先確認。改主畫面所選譜的 Type 時，主畫面回到結果預覽，不自動採點。Remove 不刪原檔；移除主畫面所選的譜時，先選下一張，沒有就選上一張。**Close** 只關視窗，不另套用。編輯對 fit 的影響見[譜集合](../README.md#譜集合與分析步驟)。

Fit 第一次打開才建立 [`AnalyzePanelWidget`](analyze_panel.py)。切 Spectra／Fit、Align／Sample 或 Filter／Search／Show 時沿用已建立的頁面。隱藏的 Filter 只記點、對齊或光譜有變，返回時讀當下資料更新一次；沒有變更就沿用畫面。Show 只在可見時重畫，返回時若結果、來源與已套用的顯示設定不變，就沿用上一張圖。Filter 何時能開、Search 何時能跑與何時仍可匯出，見 [Fluxdep 分析步驟](../README.md#譜集合與分析步驟)和[匯出條件](../README.md#export)。

[`PredictorExportBox`](_predictor_export.py) 在 Search 表單外呈現輸出路徑、收據與警告，用共用的 [`EntryQubitFields`](../../analysis_project/export_fields.py) 選取寫回目標，可留空。Open 替換工作時重用這些欄位。收據文字可選取。短收據可直接讀完。收據超出可見高度時，用滑鼠捲動收據，或按 Tab 移入收據後用 Page Up／Page Down 翻頁。搜尋參數獨立捲動，Search、Cancel 與 Export 按鈕留在可見區。

[`SpectrumLoadLab`](../lab.py) 將 lab 的實驗名對照與儀器讀法傳給載入視窗。`LoadSpectrumDialog` 用 `SpectrumTypeChoices` 接收實驗名對照及上次接受的 Type，供換檔時預選。

**Align。** 拖曳期間預覽兩條線與 Half／Integer 數字，放開才提交。改數值按 Enter、Swap Lines、Auto Align 完成或 Undo／Redo 也提交；不合法的值留紅框和原因。最小線距只限制拖曳。按 Enter 只提交改過的數值，兩線可接近但不能重合。Alignment source 在控制欄頂部。改選 Alignment source 只有線位改變才記一步 Undo。Conjugate Line 和 Magnitude only 不改跟隨關係。Magnitude only 只換顯示的譜，Auto Align 與 mirror loss 一律比較複數 IQ。Undo／Redo 保留目前的 Magnitude only。來源規則見 [Fluxdep 的譜集合](../README.md#譜集合與分析步驟)，線位契約見 [SharedFluxPickPlugin](../../../interactive/README.md)。

**OneTone。** 首次 Sample 無結果時發布預設門檻的峰。Threshold 拖曳只預覽，放開提交；鍵盤改值或 Undo／Redo 立即提交。換譜才釋放上一張的 Align／Sample editor，回來時用保留的 Session、視野、工具設定和編輯歷史重建；Magnitude only、背景與 Erased area 是記憶體呈現設定，不保存到工作檔。 [開啟工作檔](../README.md#分析工作檔)後另有不同的還原邊界。

**編輯歷史。** Align、OneTone、TwoTone、Filter 都有 Undo 和 Redo 按鈕，沒有可操作的步驟時停用。[Session](../../../interactive/README.md) 定義歷史上限和新提交如何清除 Redo。

## TwoTone 採點工具

第一次開 J3 時，Display 用 |z| 畫合併點。按 1–4 或按 Detection 分頁；Signal 和 Display 共用背景選擇，按 V 或點背景按鈕可循環 Mag、|z|、S。各頁按需計算。改點的提交另排完整發布；在 [J3 的等待限制](#j3-分開計算當前預覽與發布結果)解除前可切 Detection 分頁，不能切到 Fit。

| 頁面 | 預覽 |
| --- | --- |
| Signal / Mag | 原始 IQ 幅值，不跑偵測。 |
| Signal / \|z\| | 白化幅值，只有共用訊號處理。 |
| Signal / S | 共用訊號和來源 2 的掃描，不找峰。 |
| Source 1／2 | 分別在 \|z\|／S 上畫該來源合併前的候選，不跑另一個來源或合併。 |
| Display | 以所選背景畫合併點；來源開關只影響可見的點。 |

### 調參時何時更新

`set_settings` 驗過就提交；數值拒絕保留原文和紅框，tooltip 與狀態列顯示原因，不添 Undo。同一格提交成功或 Reset 該組才清紅框。Kernels 的分段重用見 [TwoTone 自動採點](../../../../analysis/fluxdep/twotone/README.md#遮罩與重算)。預覽請求有 80 ms 防抖；比對整組已提交參數才採用預覽結果，不讓晚到的舊請求覆蓋新畫面。

SG 和中位數視窗用 MHz，旁邊列偵測器實際採用的視窗寬度（bin 數）。Source 2 斜率上限用 MHz/trace，Gaussian σ 用 MHz；清空 σ 以兩個 bins 換算回 MHz。NFA 欄填 `x` 表示 `10⁻ˣ`。調 NFA 或門檻會用最新檢定數換算另一欄，並將突出度設為門檻減雜訊水準；之後仍可獨立調突出度。等來源檢定數時 NFA 與門檻都停用，畫面可顯示 Calculating。若已有來源結果但檢定數為零，只留空且停用門檻；門檻上限對應最小可表示的正 NFA。錯誤以該欄的 x 或 σ 單位顯示。

### 分開調背景和點

灰階限值決定底圖如何映射黑白，改門檻與突出度不重設它。直方圖的顯示範圍是另一件事：預設橫軸從最小值到 99.5 百分位，來源頁至少到門檻兩倍；灰階線超出便擴到該線。下方 ▲ 黑線立即改灰階，來源頁上方 ▼ 門檻線放開提交。兩線重疊時，上半部拖門檻、下半部拖灰階上限。點狀雜訊線不可拖。Display 也可輸入灰階值。

Mag、|z|、S 各自存灰階。Reset source 1／2 還原該來源的參數和[預設灰階](../../../../plotting/fluxdep/README.md#twotone-顯示選項)，Reset signal processing／merge 只還原參數。參數變動記一步 Undo，灰階不記。等重算時，另改偵測參數（含 Undo／Redo）或手調同背景的灰階，會取消尚未套用的灰階重設。

### 修點、檢查與發布

預設整張譜都選，筆刷為 Erase，半徑 14 px。懸停在譜圖上時，Erase 顯示紅色實心，Select 顯示藍色空心圈。按下時把半徑換成當前視野的 device、GHz 單位，整筆沿用；放大後，同樣大小的圓覆蓋更窄的頻率範圍。各譜記自己的大小與模式。改筆刷設定不偵測、不發布、不寫入工作檔，也不受 Undo 或 Redo 影響。

拖曳時立刻擦掉或選回共享遮罩內的點，不重跑偵測、不補回合併淘汰的點。放開才提交一步 Undo。切到 Signal 或導覽工具會丟棄未提交筆畫。Signal 不畫點，停用 Erase、Select、Width。Erase all／Restore all 不受目前模式影響。按住右鍵暫藏點，放開恢復。

底部列可見點數、隱藏點數與擦除格數。來源統計列門檻、突出度與雜訊水準。Erased area 疊出擦除格；關 Origin 留白選區外背景。兩者以放開時提交的遮罩更新。移動指標、拖曳和改大小只重畫點與筆刷。底圖在資料、顯示設定、視野或視窗大小改變時重畫。若預覽未完成，顯示 Calculating，背景可沿用但不畫舊點。Open 後的 Display 先畫已存點，不猜來源；若尚未發布新結果且 Undo／Redo 回到已發布參數與選區，Display 恢復檔內點。

### 導覽與控制項

| 工具 | 輸入 |
| --- | --- |
| Erase／Select | E／S；左鍵圈選。Width 可用滑桿、Ctrl＋滾輪、`[`、`]` 調為 2–80 px。工具列顯示 px；狀態列顯示當前視野下的 MHz 半徑。 |
| Zoom／Pan | Z／P；左鍵框選或平移，不畫筆刷圓。亦可直接滾輪縮放、中鍵平移、Ctrl＋中鍵框選。 |
| Reset view、Undo、Redo、Keys | Home、Ctrl+Z、Ctrl+Shift+Z、F1。Keys 在右上角。導覽不進編輯歷史，重算、切頁和 Undo／Redo 保留視野。 |

輸入格內的單鍵不切工具。移入譜圖且沒有編輯中的輸入格時接手焦點，點譜圖也可取回焦點。工具列可拖動，Detection dock 可浮動或換邊；切到 Align 或 Fit 時，浮動視窗收回 Sample，回 Sample 才顯示 Detection。換譜或關窗會釋放浮動視窗。具名控制項查 [`FindPointsWidget`](interactive/find_points.py) 、[`SpectrumToolbar`](interactive/_spectrum_toolbar.py)、[`_spectrum_keys.py`](interactive/_spectrum_keys.py) 和 [`_twotone_display.py`](interactive/_twotone_display.py) 的 `fluxdep.picker.` 前綴。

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

## 命令、結果與拆除

命令由 Controller 協調；採點和 Filter 也可直接對 owner 的 Session 執行動作。Worker 不寫 State。替換 J3／J6 editor 時，先關本 view 的 [LifetimeScope](../../../README.md#callback-lifetime-lifetimepy)，解除 Session 訂閱及防抖再移除 widget。隱藏頁不接收快捷鍵，也暫停預覽排程。J3 和 J6 的預覽共用 app 的互動 runner；已送的工作仍歸 runner，晚到不畫已拆除的畫面。Open 或關窗會釋放保留的 editor；移除譜會釋放該譜的 editor，Filter 更新剩餘資料與底圖。[ADR-0067〈GUI callback lifetime〉](../../../../../../docs/adr/0067-gui-application.md#gui-callback-lifetime)定義生命週期邊界。

[`SessionCommands`](session_commands.py) 收 Open／Save 路徑並處理未存確認；[工作檔契約](../README.md#分析工作檔)說明何時取代分析， [〈關窗〉](../README.md#關窗)列出等待期限及強制退出。[ADR-0066〈Fluxdep 關窗〉](../../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)說明為何不使用 Measure 的 shutdown 方式。

## J3 分開計算當前預覽與發布結果

**規則。** 當前頁只補預覽所缺的段；來源頁不等合併。等該來源新的檢定數時停用 NFA 與門檻，避免用舊檢定數換算。首次需要採點、提交改點的參數／選區或 Undo／Redo 時，另送完整偵測；若回到已發布的參數和選區，沿用已發布的結果。完整偵測走背景，避免阻塞編輯。只改筆刷寬度或模式不重算。較新的提交取代尚未交付的偵測，只有最新工作完成才在 owner loop 發布；不用進 Display 或按 Finish。

待發布時 Sample 顯示 computing，不能切到 Fit、換譜、切階段、開 **Edit…**、開始 Search、Open、Save 或 Export。沒有譜時也不能開 **Edit…**。Detection 內仍可切預覽分頁。成功／失敗後解除。最新工作失敗時 Sample 顯示 unpublished，原因在按鈕 tooltip；上一次的採點、遮罩和 fit 不變。解鎖後 Search 與 Export 仍按各自的 [搜尋條件](../README.md#搜尋版本與繪圖) 和 [匯出條件](../README.md#export) 使用已發布資料，不要求先重試到成功。

**依據。** 使用者 2026-12-13 裁定按頁補算與來源頁畫法，2026-12-14 裁定提交觸發背景發布與既有等待限制，並覆核換算欄位的停用。見[逐 trace 白化與分段快取：從同步 Finish 改為背景發布](../../../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#哪些結果該隨頁面計算)。使用者 2026-12-16 裁定待發布時不切分析頁（含 Fit），避免進 Fit 後才發現需新點的操作無法使用。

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
