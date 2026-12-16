# Fluxdep UI

**讀者：** framework-dev、agent。查找 fluxdep 的 Qt 呈現 owner，以及 widget 與分析命令的接縫。

## 視窗與分析頁

`MainWindow` 接收 Controller，呈現 Spectra 與 Fit 頁。Spectra 頁把 **Spectrum** 選單、**Edit…** 和 Align／Sample 階段放在同一列，互動 editor 使用下方的整個寬度。未選光譜時，只隱藏階段按鈕。
載入、開啟、保存與匯出 dialog 收集輸入，再把命令交給 Controller。**Open…** 成功後回到 Spectra 的已發布結果預覽，不自動開啟編輯器。**Add spectrum…** 成功後打開 Align，即使新譜已有對齊來源也先顯示兩條線。`SpectrumLoadLab` 把 lab 的實驗名對照和 Device 讀法交給視窗。`LoadSpectrumDialog` 的 `SpectrumTypeChoices` 包含該對照和視窗上次接受的 Type，供每次換檔預選。
`AnalyzePanelWidget` 在第一次進入 Fit 頁時建立。`FilterStage` 保留建好的 Selector；離開時停止預覽排程。光譜、點或對齊變更時，Filter 若隱藏就記下待更新，回來時用當下的資料更新一次。未變更就保留畫面，不重算。架構仍由 Controller 擁有 Session，widget 只擁有畫面。
進入 Filter 時，`FilterStage` 開啟[跨譜選區 editor](#filter-選區工具)。有點的譜都對齊後才能打開。開啟時為缺少遮罩的譜發布全選。每張有點的譜完成 Filter 後才解鎖搜尋輸入與 Search 按鈕。即使搜尋輸入鎖住，有 fit 且至少一張譜已對齊時仍可進入 Search 頁[匯出參數](../README.md#entry-and-export)。

`interactive/` 擁有定線、OneTone、TwoTone 與預覽的 Qt widgets 和 canvas。
Align 的控制欄最上方是 **Alignment source:**。改選來源時套用該譜的線，只有線改變才記一步 Undo。重選目前的來源不發布。選 **None** 會停止跟隨，線不動。放開拖曳、在 **Half:** 或 **Integer:** 改值後按 Enter、Swap Lines、Auto Align 完成或 Undo 會提交；線變了才停止跟隨。Conjugate Line 和 Magnitude only 不會停掉跟隨。OneTone 的 Threshold 滑桿在拖曳中只預覽，放開時才提交；鍵盤改值或 Undo 則立即提交。Widget 連接 `FluxDepInteractiveOwner` 的 Session。重開已有結果的頁面不發布。同一張譜的 Align 和 Sample 切頁不重建。切譜才釋放上一張譜的 editor，之後重開時保留 Session、Undo 和視野。改 Type 或移除譜會捨棄該譜的 Session 和 Undo。Magnitude only、Show changes 與 Erased area 保留在記憶體，不寫進採點存檔。
Owner 與完整 pipeline 見 [fluxdep README](../README.md#architecture-and-owners)。

## 編輯譜

[EditSpectraDialog](edit_spectra.py) 開著時不能操作主畫面。左側選譜、拖曳或用 ↑ ↓ 調順序，右側預覽並編輯 Type、Device 與 flux jump。沒有譜或 J3 正在計算時不能開啟。**Close** 關閉視窗，不另套用變更。

Device 選單依序列出集合用過的名稱、這張譜的 snapshot 名稱，並去除重複。也可輸入新名稱。按 Enter 或離開欄位時提交；空白會還原原名。只有欄位有焦點時，滾輪才會改 Type 或 Device。flux jump 與 Align 的勾選值同步；排在第一張時仍保留原值，但不能勾選。

已有點的譜改 Type 前會確認。改 Type 會清掉點和兩種採點頁狀態，並結束 Align Session 和 Undo，因為背景與 Auto Align 依 Type 選擇處理方式。保留已發布的對齊、跟隨關係與 Filter 選區。**Remove** 確認後移除這張譜，不刪來源檔。如果移除主畫面正在看的譜，就改顯示下一張；沒有下一張時改顯示上一張。

## TwoTone 採點工具

J3 第一次開啟時在 Display 頁用 |z| 畫合併點。要判斷點是從哪裡來的，切到 Source 1 或 Source 2，只看該來源自己的點。只想檢查背景時，切到不畫點的 Signal。按 1–4 或點 Detection 分頁切換；Signal 和 Display 共用背景，可按 V 或點按鈕在 Mag、|z|、S 之間循環。

| 頁面 | 會用到的結果 |
| --- | --- |
| Signal / Mag | 顯示原始 IQ 幅值，不跑偵測。 |
| Signal / \|z\| | 顯示白化後的幅值，只需共用訊號處理。 |
| Signal / S | 顯示同調分數，需要共用訊號和來源 2 的掃描，不找峰。 |
| Source 1 | 在 \|z\| 上畫來源 1 合併前的候選點，不算來源 2 或合併。 |
| Source 2 | 在 S 上畫來源 2 合併前的候選點，不算來源 1 或合併。 |
| Display | 在所選背景畫合併後的點；來源開關只決定哪些點要畫。 |

### 調參時何時更新

`set_settings` 先驗證輸入，再立即提交。數值格拒絕輸入時加紅框並保留輸入，tooltip 與狀態列會顯示原因，不增加 Undo 步驟。同一格提交成功或重設該組參數時，紅框消失。改參數、Undo、切頁或切背景後，預覽只向背景 worker 要當前頁缺的結果。請求經 80 ms 防抖。已交付的預覽按整組已提交參數判斷是否可直接顯示。即使須發新請求，[分析層仍按段重用相容結果](../../../../analysis/fluxdep/README.md#twotone-自動採點)。例如在 Signal / |z| 改 SG 時，只更新 |z|；切到 Source 2 才補算 S 和候選點。舊請求即使較晚算完，也不會覆蓋新畫面。

Signal 頁的 SG 與中位數視窗用 MHz，旁邊顯示縮窗後的 bin 數。若無法明示視窗，便顯示偵測器實際使用的寬度。Source 2 的斜率上限用 MHz/trace；Gaussian smoothing σ 用 MHz，決定沿頻率累加弱線的寬度。清空 σ 欄位會回到 2 個 bin，並顯示換算後的 MHz。

兩個來源的 NFA 欄填 `x`，代表 `NFA = 10⁻ˣ`。改 NFA 或門檻會按最新的檢定數換算另一欄，並把突出度設為門檻減去該來源的雜訊水準。之後可另外調突出度。等該來源的新結果時，NFA 和門檻欄都停用；若檢定數為零，門檻留白並維持停用。門檻上限對應浮點數可表示的最小正 NFA。超出範圍時，提示用該欄的 x 或 σ 單位表示。

### 分開調背景和點

四頁的直方圖顯示各自背景的數值。橫軸預設從最小值到第 99.5 百分位；來源頁至少顯示到門檻的兩倍。灰階線若超出範圍，橫軸會擴到該線。拖下方標 ▲ 的黑線可立即改灰階；Display 也可用數字格編輯。來源頁另有上方標 ▼ 的門檻線，放開才提交。兩線重疊時，從上半部拖門檻，從下半部拖灰階上限。點狀細線是雜訊水準，不能拖。

Mag、|z|、S 各自保留灰階範圍，改門檻或突出度不重設灰階。Reset source 1 和 Reset source 2 還原各自的參數與對應的[預設灰階範圍](../../../../plotting/fluxdep/README.md#twotone-顯示選項)，來源 2 也還原平滑寬度。Reset signal processing 和 Reset merge 只還原各自的參數。有參數變動的 Reset 記一步 Undo，灰階不進 Undo。等待重算時若 Undo、另改偵測參數或手動調了同一背景的灰階，待套用的灰階重設會取消。

### 修點、檢查與發布

拖曳中的選區只篩選畫面上的點，不重跑偵測或補回合併淘汰的點。開啟時整張譜都選取，筆刷預設為 Erase（E，紅色實心圓）；Select（S）用藍色空心環。拖曳會讓筆畫內的點立即消失或出現，放開才提交一步 Undo。兩個來源共用選區。切到 Signal 或改用導覽工具會放棄未提交的筆畫。Signal 不畫點，也停用 Erase、Select 和 Width。

用滑桿、Ctrl＋滾輪、`[` 或 `]` 改筆刷寬度，Width 旁顯示半徑對應的 MHz。拖曳滑桿只預覽，放開提交。鍵盤與滾輪立即提交。Erase all 清空選區，Restore all 選取整張譜，不受筆刷模式影響。Undo（Ctrl+Z）還原最近一次選區或參數提交。按住譜圖右鍵可暫時隱藏點，放開後恢復；GUI 譜圖不加標題和圖例，Notebook 保留。從 v3 打開的 Display 先畫檔案保存的點，不猜來源、不重跑合併。改參數或選區才執行新的採點。新結果發布前，Undo 回到已發布的參數和選區時，Display 恢復檔內的點。

底部顯示當前頁的可見點和隱藏點數，以及擦除格數。來源統計包含門檻、突出度與雜訊水準。Erased area 疊出擦除格；關閉 Origin 則將選區外的底圖留白。兩者都不改選區。等當前分頁的預覽時，頁底顯示 Calculating，譜圖不畫過期的點，但可沿用上一次的背景。如果要同時看兩個來源的合併點，切到 Display 並打開兩個來源開關。

### 導覽與控制項

左鍵拖曳由工具列的 Erase、Select、Zoom（Z）、Pan（P）四種模式之一接收。Zoom 拉矩形放大，Pan 拖動視野；這兩種模式不畫筆刷圓。不切工具也能用滾輪縮放、中鍵平移或 Ctrl＋中鍵框選放大。Reset view（Home）回到整張譜。重算、切頁和 Undo 都保留當前視野。導覽不寫進 Undo。

Keys（F1）在譜圖右上角列按鍵與滑鼠手勢。輸入格內的單鍵供輸入，不切換工具。移入譜圖時，若沒有輸入格在編輯，焦點移到譜圖；點譜圖也能取回焦點。`FindPointsWidget` 內的 Qt 主視窗把譜圖放在中央，工具列可拖動，Detection dock 可移到其他邊或浮成獨立視窗。切到 Align 或 Fit 時，浮動視窗收回 Sample；再回 Sample 時 Detection 才顯示。換譜或關窗會釋放浮動視窗。

J3 具名控制項的 objectName 都以 `fluxdep.picker.` 開頭：

| 區域 | 後綴 |
| --- | --- |
| 譜圖與按鍵表 | `spectrum`、`key_hints` |
| 工具列 | `tools`、`erase`、`select`、`zoom`、`pan`、`reset_view`、`brush_width`、`brush_radius`、`undo`、`erase_all`、`restore_all`、`keys` |
| Detection 與分頁 | `detection`、`detection_tabs` |
| 背景切換 | `signal_background_mag`、`signal_background_z`、`signal_background_s`、`display_background_mag`、`display_background_z`、`display_background_s` |
| 直方圖 | `signal_histogram`、`source1_histogram`、`source2_histogram`、`display_histogram` |
| Display | `show_source1`、`show_source2`、`gray_lower`、`gray_upper` |
| 底部 | `status`、`show_erased`、`show_origin` |

## Filter 選區工具

Filter 和 TwoTone 共用 `SpectrumToolbar`、快捷鍵、視野導覽和工具列的 objectName。Filter 在校準後的 flux／GHz 座標上對各原始格點擦除或選取，預設 Erase（E）；按 Select（S）可把格點選回。Width 顯示正規化的筆刷半徑。拖曳滑桿只預覽，放開才更新工具。滑桿上用鍵盤或滾輪會立即更新；譜圖上可用 Ctrl＋滾輪或 `[`、`]`。模式和寬度不發布遮罩、不新增 Undo，也不讓 fit 過期。

Zoom（Z）拉矩形放大，Pan（P）拖動視野，Reset view（Home）回到完整範圍。滾輪縮放，中鍵平移，Ctrl＋中鍵框選放大。Keys（F1）列出按鍵和手勢。Erase all 擦掉所有有點的譜的格點，Restore all 全部選回，兩者不受筆刷模式影響。放開筆刷、按整批按鈕或 Undo（Ctrl+Z）立即提交；遮罩與距離都沒變就不重發。

側欄只有 Min distance 和 Show changes。Min distance 的滑桿範圍是 0–10%。拖曳時數字框跟著預覽，放開就提交顯示的數值。按住滑桿把手但沒有移動時，放開仍保留原本的精確值。在滑桿上用鍵盤或滾輪改值立即提交。調整譜的順序不改變 Min distance 保留的點。數字框接受有限非負的百分比，按 Enter 或離開欄位即提交。大於 10% 時只有滑桿停在右端，數字框、Undo 和工作檔不受滑桿刻度限制。無效輸入保留在紅框內，滑鼠停在框上可看原因；不改已提交的值。Show changes 對照上次編輯前後的點。底部的 Erased area 預設關閉，打開會在背景上疊出擦掉的格點。兩個顯示開關和視野都不發布，離開 Filter 再回來照舊。

## 命令、結果與拆除

背景計算透過 owner-loop delivery 交回結果，不從 worker 直接寫 State。
搜尋與擬合數值由 `analysis.fluxdep` 擁有。
搜尋診斷圖由 `plotting.fluxdep` 建立原生 Figure，再由共用 `gui.plotting` 呈現。
重開工作後，Search 在診斷圖的位置顯示已存 fit 摘要。Show 疊加目前的譜與選點，不重播原搜尋診斷。
Export 區獨立於 Search 表單。`PredictorExportBox` 顯示 predictor 路徑、收據與警告，並使用 `analysis_project.export_fields.EntryQubitFields` 選取寫回目標。Open 替換 Fit 頁的工作，但保留 Export 欄位。視窗高度不足時可捲動搜尋參數，Search、Cancel 和 Export 不跟著捲動。Fluxdep 不接 Measure 的硬體或 tab owners。

隱藏頁面不接收按鍵。J3 和 J6 預覽共用 app 的互動 runner。切頁只暫停送出預覽；runner 持有已送出的工作。替換 editor 時先關閉它的 LifetimeScope，解除 Session 訂閱並停止防抖計時，再移除 widget。晚到的結果不碰已拆除的畫面。

[`SessionCommands`](session_commands.py) 管理 Open、Save 和未存確認。若有未存變更，只有存檔成功或選 Don't save 才繼續 Open 或關窗。取消、關閉對話框或存檔失敗都不執行原操作。`MainWindow` 確認關窗後才停用編輯、停止預覽排程、關閉 runner 的工作入口並要求搜尋取消。等待逾時會留窗，讓使用者再等或強制關閉。強制關閉先解除回呼和訂閱再釋放畫面，晚到結果不改 State。關窗規則見 [ADR-0066](../../../../../../docs/adr/0066-operation-lifecycle.md#fluxdep-關窗)。
跨 app 的 owner 分界見 [ADR-0067](../../../../../../docs/adr/0067-gui-application.md)。

## 決策

### J3 分開計算當前預覽與發布結果

**規則。** 當前分頁的預覽只補它缺的段。每個來源頁只畫該來源合併前的候選點，不用等合併。該來源的新檢定數回來前停用 NFA 和門檻欄，避免拿舊檢定數換算。

每次會改點的提交另送一個完整偵測工作。它使用提交的參數及選區，經 app runner 執行。owner loop 收到最新結果才發布，不在主執行緒重算。等待期間 Sample 顯示 computing，Fit 分頁、階段按鈕、譜選單、Search、Open…、Save… 和 Export 停用。最新工作失敗時 Sample 顯示 unpublished，tooltip 列出原因。原有採點、選區遮罩和 fit 保持原樣。

**例子。** 在 Source 2 改斜率上限後，當前頁只等新 S 和候選點。完整偵測一結束就發布，無須進 Display。離開 J3 再回來只重新顯示預覽，不重新發布。

**邊界。** Fluxdep GUI 的長期規則。來源頁可以先顯示預覽，下游仍只讀完整偵測發布的結果。只改筆刷寬度或模式不重算點。

**否決的選項。** 同步計算會在編輯時卡住畫面。計算中允許切到 Fit、再分別鎖住用到新點的操作，使用者進頁後才看得出哪些操作不能用。

**依據。** 分段重算與來源頁畫法由使用者 2026-12-13 裁定。見[逐 trace 白化與分段快取](../../../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#哪些結果該隨頁面計算)。背景發布與等待期間的操作限制由使用者 2026-12-14 裁定，取代同日較早「Finish 保持同步」的裁定。計算中不能切到 Fit 由使用者 2026-12-16 裁定。原始討論未入庫。
