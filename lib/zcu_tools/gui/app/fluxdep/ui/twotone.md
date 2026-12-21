**讀者：** framework-dev。維護 Fluxdep 的 TwoTone 編輯器，區分預覽、提交和完整發布。

# Fluxdep J3 的 TwoTone 編輯器

編輯歷史由 [Interactive Session](../../../interactive/README.md) 管理。筆刷與快捷鍵見 [Sample 和 Filter 的導覽與控制項](README.md#導覽與控制項)。

## TwoTone 採點工具

第一次開 J3 時，Display 用 |z| 畫合併點。按 1–4 或按 Detection 分頁；Signal 和 Display 共用背景選擇，按 V 或點背景按鈕可循環 Mag、|z|、S。各頁的計算與發布時機見 [J3 的等待限制](#j3-分開計算當前預覽與發布結果)。

| 頁面 | 預覽 |
| --- | --- |
| Signal / Mag | 原始 IQ 幅值，不跑偵測。 |
| Signal / \|z\| | 白化幅值，只有共用訊號處理。 |
| Signal / S | 共用訊號和來源 2 的掃描，不找峰。 |
| Source 1／2 | 分別在 \|z\|／S 上畫該來源合併前的候選，不跑另一個來源或合併。 |
| Display | 以所選背景畫合併點；來源開關只影響可見的點。 |

Detection dock 可浮動或換邊；切到 Align 或 Fit 時，浮動視窗收回 Sample，回 Sample 才顯示 Detection。換譜或關窗會釋放浮動視窗。具名控制項查 [`FindPointsWidget`](interactive/find_points.py) 和 [`_twotone_display.py`](interactive/_twotone_display.py) 的 `fluxdep.picker.` 前綴。

### 調參時何時更新

`set_settings` 驗過就提交；數值拒絕保留原文和紅框，tooltip 與狀態列顯示原因，不添 Undo。同一格提交成功或 Reset 該組才清紅框。Kernels 的分段重用見 [TwoTone 自動採點](../../../../analysis/fluxdep/twotone/README.md#遮罩與重算)。預覽請求有 80 ms 防抖；比對整組已提交參數才採用預覽結果，不讓晚到的舊請求覆蓋新畫面。

SG 和中位數視窗用 MHz，旁邊列偵測器實際採用的視窗寬度（bin 數）。Source 2 斜率上限用 MHz/trace，Gaussian σ 用 MHz；清空 σ 以兩個 bins 換算回 MHz。NFA 欄填 `x` 表示 `10⁻ˣ`。調 NFA 或門檻會用最新檢定數換算另一欄，並將突出度設為門檻減雜訊水準；之後仍可獨立調突出度。等來源檢定數時畫面可顯示 Calculating，欄位停用條件見 [J3 的預覽與發布](#j3-分開計算當前預覽與發布結果)。若已有來源結果但檢定數為零，只留空且停用門檻；門檻上限對應最小可表示的正 NFA。錯誤以該欄的 x 或 σ 單位顯示。

### 分開調背景和點

灰階限值決定底圖如何映射黑白，改門檻與突出度不重設它。直方圖的顯示範圍是另一件事：預設橫軸從最小值到 99.5 百分位，來源頁至少到門檻兩倍；灰階線超出便擴到該線。下方 ▲ 黑線立即改灰階，來源頁上方 ▼ 門檻線放開提交。兩線重疊時，上半部拖門檻、下半部拖灰階上限。點狀雜訊線不可拖。Display 也可輸入灰階值。

Mag、|z|、S 各自存灰階。Reset source 1／2 還原該來源的參數和[預設灰階](../../../../plotting/fluxdep/README.md#twotone-顯示選項)，Reset signal processing／merge 只還原參數。參數變動記一步 Undo，灰階不記。等重算時，另改偵測參數（含 Undo／Redo）或手調同背景的灰階，會取消尚未套用的灰階重設。

### 修點、檢查與發布

預設整張譜都選，筆刷為 Erase，半徑 14 px。懸停在譜圖上時，Erase 顯示紅色實心，Select 顯示藍色空心圈。按下時把半徑換成當前視野的 device、GHz 單位，整筆沿用；放大後，同樣大小的圓覆蓋更窄的頻率範圍。各譜記自己的大小與模式。筆刷設定不寫入工作檔，也不受 Undo 或 Redo 影響。

拖曳時立刻擦掉或選回共享遮罩內的點，不重跑偵測、不補回合併淘汰的點。放開才提交一步 Undo。切到 Signal 或導覽工具會丟棄未提交筆畫。Signal 不畫點，停用 Erase、Select、Width。Erase all／Restore all 不受目前模式影響。按住右鍵暫藏點，放開恢復。

底部列可見點數、隱藏點數與擦除格數。來源統計列門檻、突出度與雜訊水準。Erased area 疊出擦除格；關 Origin 留白選區外背景。兩者以放開時提交的遮罩更新。移動指標、拖曳和改大小只重畫點與筆刷。底圖在資料、顯示設定、視野或視窗大小改變時重畫。若預覽未完成，顯示 Calculating，背景可沿用但不畫舊點。Open 後的 Display 先畫已存點，不猜來源；若尚未發布新結果且 Undo／Redo 回到已發布參數與選區，Display 恢復檔內點。

## J3 分開計算當前預覽與發布結果

**規則。** 當前頁只補預覽所缺的段；來源頁不等合併。等該來源新的檢定數時停用 NFA 與門檻，避免用舊檢定數換算。首次需要採點、提交改點的參數／選區或 Undo／Redo 時，另送完整偵測；若回到已發布的參數和選區，沿用已發布的結果。完整偵測走背景，避免阻塞編輯。只改筆刷寬度或模式不重算也不發布。較新的提交取代尚未交付的偵測，[`FluxDepInteractiveOwner`](../interactive.py) 只在最新工作完成時於 owner loop 發布；不用進 Display 或按 Finish。

待發布時 Sample 顯示 computing，不能切到 Fit、換譜、切階段、開 **Edit…**、開始 Search、Open、Save 或 Export。Detection 內仍可切預覽分頁。成功／失敗後解除。最新工作失敗時 Sample 顯示 unpublished，原因在按鈕 tooltip；上一次的採點、遮罩和 fit 不變。解鎖後 Search 與 Export 仍按各自的 [搜尋條件](../README.md#搜尋版本與繪圖) 和 [匯出條件](../README.md#export) 使用已發布資料，不要求先重試到成功。

**依據。** 使用者 2026-12-13 裁定按頁補算與來源頁畫法，2026-12-14 裁定提交觸發背景發布與既有等待限制，並覆核換算欄位的停用。見[逐 trace 白化與分段快取：從同步 Finish 改為背景發布](../../../../../../docs/discussions/2026-12-14-twotone-trace-whitening-stage-cache.md#哪些結果該隨頁面計算)。使用者 2026-12-16 裁定待發布時不切分析頁（含 Fit），避免進 Fit 後才發現需新點的操作無法使用。
