# Fluxdep UI

**讀者：** framework-dev、agent。查找 fluxdep 的 Qt 呈現 owner，以及 widget 與分析命令的接縫。

## 視窗與分析頁

`MainWindow` 接收 Controller，呈現 Spectra 與 Fit 頁。Spectra 頁把 **Spectrum** 下拉選單、**Remove** 和 Align／Sample 階段放在同一列，互動 editor 使用下方的整個寬度。未選光譜時，只隱藏階段按鈕。
載入與匯出 dialog 收集輸入，將命令交給 Controller，不另建領域 State。
`AnalyzePanelWidget` 在第一次進入 Fit 頁時建立，之後切頁只隱藏，保留分析階段狀態。
`FilterStage` 與 stage controls 呈現已提交的選點與遮罩，數值計算交給 app owner。

`interactive/` 擁有定線、OneTone、TwoTone 與預覽的 Qt widgets 和 canvas。
Widget 連接 `FluxDepInteractiveOwner` 的 live context，不以畫面是否可見決定草稿是否存在。
Active spectrum 只決定顯示，切譜不退休其他 spectrum 的草稿。
Owner 與完整 pipeline 見 [fluxdep README](../README.md#architecture-and-owners)。

## TwoTone 採點工具

J3 的 `FindPointsWidget` 內嵌一個 Qt 主視窗。譜圖在中央，工具列在上方，Detection dock 預設在右邊。可以拖動工具列，或把 Detection 移到其他邊或浮成獨立視窗。換譜、換階段或關閉 editor 時，浮動的 Detection 視窗一併關閉。

Detection 的分頁依序是 Signal、Source 1、Source 2、Display。按 1–4 或點分頁切換。Display 是起始頁，預設用 |z|。Signal 和 Display 共用背景選擇。在這兩頁可按 V 依 Mag → |z| → S 循環，也可點背景按鈕。

| 頁面 | 計算與呈現 |
| --- | --- |
| Signal / Mag | 只顯示原始 IQ 幅值，不跑偵測。 |
| Signal / \|z\| | 只算訊號處理。 |
| Signal / S | 算訊號處理與來源 2 的分數掃描，不找峰。 |
| Source 1 | 畫 \|z\| 與來源 1 的點。 |
| Source 2 | 畫 S 與來源 2 合併前的候選點。 |
| Display | 算完整偵測，在所選背景上依兩個來源開關畫合併後的點。 |

Signal 不畫點，也不能刷。離開 Display 不會改變背景或點的顯示選擇。

SG 視窗、中位數視窗與來源 2 的斜率上限顯示這張譜的數值預設。視窗欄用 MHz，旁邊顯示縮窗後的頻率點數。粗而短的掃描若無法使用明示視窗，視窗欄改顯示偵測器實際使用的寬度。
兩個來源的 NFA 欄填 `x`，代表 `NFA = 10⁻ˣ`。NFA 和門檻用符合已提交參數的來源檢定數換算。等候該結果時兩格停用，交付後才更新並啟用。若該來源沒有檢定格子，門檻欄留白並停用。
改任一格會把突出度重設為門檻減去該來源的雜訊水準，之後仍可手動改。門檻上限對應浮點數可表示的最小正 NFA；超出範圍時，訊息用欄位的 x 或 σ 單位表示。

改參數時，`set_settings` 驗證並立即提交。輸入不合法時，狀態列顯示錯誤，欄位回到已提交的值，不改 Undo 歷史。
改參數、Undo 或切換頁面與背景後，worker 經 80 ms 防抖只要求目前頁面缺少的結果。預覽以整組已提交參數判斷是否要重新請求，分析層沿用相容的計算段。等待時顯示 Calculating，不畫舊點，並停用 Finish。Display 使用同一次偵測的合併點與背景資料。只改選區時，立即篩選目前結果，不排偵測工作。欄位的衍生值與直方圖只用目前頁面所得的結果。
底部顯示目前頁面的點數、藏起的點數、擦除格數和所顯示來源的門檻、突出度與雜訊水準。Erased area 疊出擦除的格子，關閉 Origin 會讓選區外的底圖留白。這兩項都不改選區。Finish 同步補算缺少的段，依最新已提交的參數和選區發布合併後的點，不等其他頁的預覽。

筆刷預設為 Erase（E），游標是半透明的紅色實心圓。Select（S）的游標是藍色空心環。拖曳時，兩個來源共用暫時的選區，點即時消失或出現，不重跑偵測。放開才提交整筆，佔一步 Undo。切到 Signal 或改用導覽工具時，未提交的筆畫會丟掉。狀態列、Undo 與 Finish 只讀已提交的選區。
用滑桿、Ctrl＋滾輪、`[` 或 `]` 調筆刷寬度，Width 旁顯示半徑對應的 MHz。Signal 分頁停用 Erase、Select 與 Width。Signal 分頁或使用 Zoom、Pan 時不顯示筆刷圓。
Erase all 清空選區，Restore all 選取整張譜，兩者不受筆刷模式影響。Undo（Ctrl+Z）可還原最近一次選區或參數提交。
工具列的 Erase（E）、Select（S）、Zoom（Z）和 Pan（P）四選一，決定左鍵拖曳的功能。Zoom 拉矩形放大，Pan 拖動視野。也可用滾輪以游標為中心縮放、中鍵拖曳平移，或 Ctrl＋中鍵拖曳拉矩形放大，不必切換工具。Reset view（Home）回到整張譜。檢視範圍限制在整張譜內，重算、切換 Detection 分頁或 Undo 都會保留目前的範圍。檢視操作不修改選區或 Undo 歷史。

Keys（F1）在譜圖右上角列出按鍵與滑鼠手勢。輸入格內的單鍵用於輸入，不切換工具。游標進入譜圖時，若沒有編輯中的輸入，焦點移至譜圖；點譜圖也會將焦點移回譜圖。

四頁的直方圖都呈現目前背景的數值。橫軸從最小值到第 99.5 百分位，來源頁至少顯示到門檻的兩倍。灰階線超出這個範圍時，橫軸會擴到該線。黑線下緣的 ▲ 標記灰階上下界，拖曳時立即更新譜圖。Display 可用數字格編輯同一組灰階。來源頁另有來源色的門檻線，上緣有 ▼，拖曳放開才提交並重算。門檻與灰階上界重疊時，從圖的上半部拖門檻，下半部拖灰階線。點狀細線標示雜訊水準，不能拖曳。

Mag、|z|、S 各自保留灰階範圍。改門檻或突出度不重設灰階。Source 2 的 Gaussian smoothing σ 設定沿頻率累積弱線的寬度，單位是 MHz。清空欄位會換回兩個頻率 bin，欄位顯示換算後的 MHz。Reset source 1 或 Reset source 2 把該來源的參數設回預設（包含 Source 2 的平滑寬度），並恢復對應背景的[預設灰階範圍](../../../../plotting/fluxdep/README.md#twotone-顯示選項)。Reset signal processing 和 Reset merge 只重設各自的參數。每次有參數變更的 Reset 記一步 Undo，灰階不進 Undo。重算前若 Undo 或另改偵測參數，待套用的灰階重設會取消。重算前手動改了該背景的灰階，也會保留手動設定。

在譜圖按住右鍵會暫時隱藏所有點，放開後恢復該分頁的設定。譜圖不加標題與圖例，Notebook 保留。

J3 具名控制項的 objectName 都以 `fluxdep.picker.` 開頭：

| 區域 | 後綴 |
| --- | --- |
| 譜圖與按鍵表 | `spectrum`、`key_hints` |
| 工具列 | `tools`、`erase`、`select`、`zoom`、`pan`、`reset_view`、`brush_width`、`brush_radius`、`undo`、`erase_all`、`restore_all`、`keys` |
| Detection 與分頁 | `detection`、`detection_tabs` |
| 背景切換 | `signal_background_mag`、`signal_background_z`、`signal_background_s`、`display_background_mag`、`display_background_z`、`display_background_s` |
| 直方圖 | `signal_histogram`、`source1_histogram`、`source2_histogram`、`display_histogram` |
| Display | `show_source1`、`show_source2`、`gray_lower`、`gray_upper` |
| 底部 | `status`、`show_erased`、`show_origin`、`finish` |

## 命令、結果與拆除

背景計算透過 owner-loop delivery 交回結果，不從 worker 直接寫 State。
搜尋與擬合數值由 `analysis.fluxdep` 擁有。
搜尋診斷圖由 `plotting.fluxdep` 建立原生 Figure，再由共用 `gui.plotting` 呈現。
Entry／component 選擇使用 [analysis_project](../../analysis_project/README.md)，不接 Measure 的硬體或 tab owners。

UI 回呼與訂閱經 LifetimeScope 登記，替換 editor 前先關閉它的 scope。
Window 關閉時 dispose interactive contexts 並 quiesce runner，單純 detach view 不終止 Session。
跨 app 的 owner 分界見 [ADR-0067](../../../../../../docs/adr/0067-gui-application.md)。
