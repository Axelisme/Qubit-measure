**讀者：** framework-dev、agent。查共用 Qt dialog 的操作、資料來源與宿主接縫。

# Shared session UI

## Dialog owners

宿主經 [session ports](../README.md#結構)接上 dialog，並提供 `set_read_only` 的狀態；共用 view 不自行判斷 holder 或 Run。唯讀同步與宿主放行見 [ADR-0070〈RPC 與 GUI 寫入〉](../../../../../docs/adr/0070-control-identity.md#rpc-與-gui-寫入)。

| Dialog | 可用操作與資料來源 |
| --- | --- |
| [`EntryDialog`](entry_dialog.py) | New／Open entry，Switch／Create point。Create 的 Label、Mode、Clone from、Description 遵循 [entry seed 規則](../../../resources/entry/README.md#文件與-seed)；Clone from 只列同 entry 的點。Track device 從快取值與單位建議可編輯的 label，不讀硬體、不綁裝置。重開不改 binding；唯讀可選列、查路徑與描述，不提交。 |
| [`SocDialog`](soc_dialog.py) | 顯示時以快取預填 IP／Port 和 soccfg；SoC 事件更新連線狀態和 soccfg，不改位址輸入。斷線清掉舊 soccfg。唯讀只看資料，不改位址或 Connect。 |
| [`DeviceDialog`](device_dialog.py) | 專屬 panel 由登錄 adapter 提供。Eval mode 在 Apply 使用獨立 parameter provider，不加到 DeviceControlPort。切回直接輸入時，算不出或超出欄位範圍的結果不帶回，欄位顯示最近的直接值或讀回值，不夾到上下限。直接輸入保留打的數字，不限制範圍。Apply 建立新的裝置 Info 時[檢查上下限](../../../device/README.md#上下限由-info-檢查)，不過就不送出，狀態列顯示裝置名與原因。唯讀停 Add／Drop／Apply／Reconnect 及 panel 編輯；仍可查詢與選取。唯讀時有宿主提供的 `before_stop` 才能 Stop，先執行該 hook。 |
| [`InspectDialog`](inspect_dialog.py) | Parameters、Modules、Aliases 就地編輯。另可開 Arb Waveforms。見[提交時機](#inspect)。 |
| [`ArbWaveformDialog`](arb_waveform_dialog.py) | 用 `ArbWaveformPort` 預覽與保存 entry 的資產。唯讀保留草稿，可切資產、Refresh 和預覽，不編輯或 Save。 |
| [`PredictorDialog`](predictor_dialog.py) | 編輯獨立試算，不改量測元件。見 [Predictor 與生命週期](#predictor-與生命週期)。 |
| [`ProgressStack`](progress_stack.py) | 將 progress owner 給的狀態投影成 widgets，不控制 operation。 |

## Inspect

[ADR-0089〈Library 與 Inspect〉](../../../../../docs/adr/0089-inspect-document-commit.md#library-與-inspect)定義提交責任；[〈共用 Inspect 與來源〉](../../../../../docs/adr/0089-inspect-document-commit.md#共用-inspect-與來源)說明本機持權時 Run 期間的編輯與 Destination。三頁的 Destination 預設選作用中 point，沒有 point 時選 Global。焦點不變時保留所選目的地；選 Global 不切換 Session。三頁只把通過驗證的編輯交給 context owner，不直接寫文件。編輯中的原文不是文件，不提供 Revert 或 Undo。成功的文件事件更新 `Saved at` 提示，不代表手上的原文已提交。關閉或切換 entry／point 直接丟未提交輸入，不詢問。換選 Modules 條目只關舊 editor，不是提交動作。若已先完成普通失焦提交，那筆仍是寫入舊目標的獨立編輯；不把換目標或 teardown 當作提交。唯讀仍可瀏覽、捲動與折疊。

- **Parameters。** 雙擊 Value 或按 F2 後原位編輯；Enter 或普通失焦提交，Esc 取消。若祖先未設定，從最淺的未設定祖先組巢狀值。巢狀 model 若接受未宣告的 key（pydantic `extra="allow"`），它自己那列也能編輯：Value 顯示整個 mapping，改成 `{ch: 14, ch_4_5: 2}` 就加一個 key，拿掉就刪除。不用生成的 Form；樹的欄位與 metadata 顯示見 [`ComponentTreeWidget`](component_tree.py)。本機 Add 用 modal 保護輸入，remote 端不能在這時取得控制權。Finished 後晚到的 submit 不寫。
- **Modules。** Text idle 不提交。Enter、普通失焦、下拉或勾選完成時，用固定 capture 一次 replace 名稱及有效 Spec；成功保留表單及焦點，失敗保留輸入。Delete 按鈕先固定 capture 再確認。[Metadata 區塊](../../widgets/README.md#module-metadata-block)有自己的彈窗。 [`NewEntryDialog`](new_entry_dialog.py) 依所選 Template 固定 Destination capture，以同名 scalar alias 作明示 bindings；缺列、未綁、解析錯或清單停用 Create。換範本重建狀態與畫面，只保留手填 Name。Create 寫該 capture 的目的地；失敗留在 dialog。Spec 與寫入接縫見 [Session〈Inspect 的編輯與範本〉](../README.md#inspect-的編輯與範本)。
- **Aliases。** Add 的空列先留在 view；合法名稱的空 Value 表示未綁。完成 cell 編輯或 Remove 後提交有效整表。解析欄只讀已安裝表；Value 可填 YAML flow list。重複名稱或其他無效輸入不寫檔，保留草稿。提交 API 見 [`ContextService.apply_aliases`](../README.md#contextserviceapply_aliases)。

文件更新時，乾淨頁面換顯示，dirty draft 留在原 revision。FileBanner 的 Keep 只保留輸入，不提高 baseline；要在新 revision 使用留存文字，先自行複製，再 Reload 並重填。Reload 只有成功驗證並安裝來源後才丟草稿。這不是跨檔 merge，也不放寬 [`FileSync` 對提交比磁碟、對 Reload 比 installed base 的檢查](../services/file_sync.py)。

## Arb waveform editor

**規則。** 公式編輯器在 Normalize 旁顯示目前渲染用的 Samples/µs。預覽和保存用畫面上的密度。開啟密度為 10000 的 FAST-DRAG 資產，改公式後仍按顯示的 10000 重算，除非明確改密度。舊 recipe 沒填時顯示 1000；保存 1000 時省略該欄。非法密度或超過樣本上限時，顯示原因並停用 Save。格式與上限由 [Waveform 資產與 recipe 約束](../../../resources/waveform_assets.md#資產與-recipe-約束)定義。

**依據。** 使用者 2026-12-02 裁定。見 [FAST-DRAG 公式渲染密度的比較](../../../../../docs/discussions/2026-12-02-fast-drag-formula-render-density.md)。

Dialog 自持 QtAgg，由 QtAgg 調整 Figure 大小並轉換滑鼠座標。同步 Qt 截圖先交付待畫 frame；資料、游標、尺寸或 DPR 在畫圖中變動，返回後補畫。關閉時停未開始的工作，保留 Qt parent chain，等原生 draw／paint 返回才發 `finished`。用同一 instance 重顯示時建新 scope，重新排程未算完的草稿。一般生命週期見 [GUI 的 LifetimeScope](../../README.md#callback-lifetime-lifetimepy)。

## 裝置活動標記

可見時每 200 ms 在 GUI thread 讀活動快照。操作中與最後完成後約一秒顯示藍點；連續短操作不讓它閃爍。更新標記不重建選取。它不讀硬體、不決定操作放行，也不控制 setup 的 Stop。這是 agent 的呈現選擇，使用者 2026-11-18 過目並視為建議，不是裁定；覆核見 Git `1f4b16aa0`。[ADR-0076〈GUI 觀察與標記〉](../../../../../docs/adr/0076-device-activity-and-readback.md#gui-觀察與標記)定義活動來源。

另有一個 live value timer，只在 dialog 可見且有選取時，每秒請 port poll 選定裝置。Hide、close 或無選取就停。要查哪些背景讀取結果可以安裝，見 [DeviceService 的讀值契約](../README.md#device-的註冊讀值與關閉)。

## Predictor 與生命週期

參數與 flux 控件共用一份 [`PredictorTrial`](../predictor_trial.py)，曲線控件持 canvas、markers 和跨圖視野，不持物理模型。[`PredictorCurveCanvas`](predictor_canvas.py) 在 GUI thread 同步繪製 native 值／flux 雙 x 軸，拖動 marker 不作週期折回，出窗就平移視野。Dialog 協調 Load、校準和另存；查詢與 trial 的責任見 [Session〈獨立 predictor〉](../README.md#獨立-predictor)及 [ADR-0067〈獨立 predictor〉](../../../../../docs/adr/0067-gui-application.md#獨立-predictor)。

選檔後按 Load 才預填，Refresh files 只更新清單且盡量保留選取；空清單提示開 entry 或加入檔案。載入 frame 時讀裝置快取，缺值留白，預選檔內第一台作軸。重開不覆寫手填值；Dialog 不訂閱裝置。能量用 GHz、offset 用 Φ0、裝置用檔內單位。Fluxonium 有頻率及矩陣曲線，SQUID transmon 只顯示頻率。預填完成立即刷新並保存一次；手填先清舊結果、同步狀態和保存，再等 150 ms 重算。校準先呈現新 offset，再更新成功狀態，不修改元件。

宿主可啟用本機 cache，standalone 用 `enable_parameter_cache(cache_dir=...)` 設隔離目錄並還原。只在可寫且原稿可解析時保存；壞 cache 用空 trial 並報錯。只有 Save as 寫明示的 PredictorFile。唯讀禁本機編輯、模型另存及圖表工具列的 Customize、Subplots、Save；仍可檢視、縮放、平移或切圖，不在關窗寫 cache。圖表編輯是 Qt modal；儲存 chooser 用非原生 Qt modal，讓宿主能辨識 modal 狀態。圖檔錯誤交宿主的 `DialogPresenter`。控制權規則見 [ADR-0070〈Measure Predictor〉](../../../../../docs/adr/0070-control-identity.md#measure-predictor)。
