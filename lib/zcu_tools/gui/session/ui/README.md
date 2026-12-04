# Shared session UI

**Last updated:** 2026-12-04，Arb 波形預覽

**讀者：** framework-dev、agent。查找共用 dialog 的 owner，以及 UI 命令交給 session 的接縫。

## Dialog owners

| 元件 | 操作與責任 |
| --- | --- |
| `EntryDialog`、`SocDialog` | Entry 透過 EntryControlPort 開啟 entry、切換 Global／point，並以 inherit（預設）／empty／clone 建立 point。SoC 透過 SocControlPort 連線與瀏覽 soccfg。 |
| `InspectDialog`、`AliasPanel`、`ComponentTreeWidget` | 顯示與編輯 context、library 與 alias，將提交交給 context owner。 |
| `DeviceDialog` | 透過 DeviceControlPort 操作裝置，使用已登錄 adapter 的專屬 panel。 |
| `ArbWaveformDialog` | 透過 arb waveform port 讀寫 entry-scoped waveform 資產。 |
| `PredictorDialog` | 呈現獨立的 PredictorTrial，協調查詢、校準結果、cache 與另存 I/O。 |
| `ProgressStack` | 將 owner 提供的 progress 投影為 Qt 控件。 |

ArbWaveformDialog 的公式編輯器在 Normalize 旁提供 Samples/µs。預覽與儲存使用這個密度。
資產的 recipe 未指定密度時顯示 1000；儲存時若填 1000，recipe 不寫出密度欄位。
密度不是有限正數，或算出的樣本數超過上限時，編輯器用同一個警示標籤顯示原因並停用 Save。
密度與樣本上限的契約見 [資產與 recipe 約束](../../../resources/waveform_assets.md#資產與-recipe-約束)。

公式編輯器把渲染密度放在畫面上，不只在背後保留原值。例如打開 FAST-DRAG 資產時 Samples/µs 顯示 10000，改公式後照 10000 重算與預覽。這條只約束 ArbWaveformDialog 的公式編輯器；密度的格式與上限由 resources 擁有。使用者 2026-12-02 採用這個建議：「好，这两个都采用建议」。比較過的選項見[討論紀錄](../../../../../docs/discussions/2026-12-02-fast-drag-formula-render-density.md)。

本目錄只依賴所需的窄 control ports，不反向 import app。
ContextControlPort 與 PredictorControlPort 直接由 owner service 實作，UI 不因移除純轉發層而取得額外能力。
App 決定 dialog 的呈現與生命週期，session services 擁有狀態提交與資源操作。
Widget 不直接寫入文件或管理 driver 連線。
Inspect 的 Parameters、Modules、Aliases 各有 Destination，列 Global 與目前 point 名；GLOBAL 時只有 Global。
Global 讀 owner 已安裝的 global cache，選了 point 也不讀磁碟候選或改 active selection。
明確 entry 寫入成功後，owner 發布 EntryDocumentsChangedPayload，三頁經 LifetimeScope 訂閱。
乾淨頁面更新顯示，dirty draft 保留原值與原 revision。
Modules New 固定 capture 與 Create 的 scope，不能從 point 取 alias 卻寫 entry。
各 port 與組合 facet 的完整責任見 [session README](../README.md)。

## Arb 波形預覽

Dialog 把驗證成功的 preview series 交給本機預覽元件。Agg 依預覽區的實際寬、高排版，按裝置像素比產生 RGBA 像素與圖框座標，不傳回 Figure、Axes 或 canvas。Qt 用同一個圖框放置游標、換算滑鼠時間並插值 I/Q/Abs。游標拖曳和 paint 不呼叫 Agg。

預覽元件合併連續尺寸變動，用最後一筆成功的預覽重畫，保留游標時間。這個計時器不驗證公式、不讀取資產、不改警示或 Save。改公式後，原公式 debounce 成功才換圖；公式錯誤保留上一筆預覽。Dialog 關閉時經 LifetimeScope 退休公式與尺寸計時器。重開只接收新的工作。

規則只適用 Arb 本機預覽，不改資產、遠端 PNG 或其他 QtAgg 圖。使用者 2026-12-04 回覆「可以」。取捨見[討論紀錄](../../../../../docs/discussions/2026-12-04-arb-preview-detached-agg.md)，生命週期依 [ADR-0067](../../../../../docs/adr/0067-gui-application.md#gui-callback-lifetime)。

## 裝置活動標記

GUI 在主 thread 定時讀取活動快照，初始約每 200 ms。Device dialog 擁有「運作中」標記的呈現與時序。初始做法在操作中或最後結束後約 1 秒保持標記，合併後更新。連續快速操作保持穩定標記，停手後熄滅。後續 UI/UX 打磨由 GUI 負責，不改變 device 的狀態來源。

使用者 2026-11-18 過目此條：「我大概看了一遍，基本上是没问题」，並說明這類規則「并不算是裁决，而算是建议」；它是 agent 的選擇，引用時視為僅供參考的先例。 原始討論未入庫，覆核見 Git `1f4b16aa0`。

標記只呈現活動，不參與操作授權。共用活動來源與 admission 邊界見 [ADR-0076](../../../../../docs/adr/0076-device-activity-and-readback.md#gui-觀察與標記)。

## Predictor 與生命週期

Qt-free 的 `PredictorTrial` 擁有 model、能量草稿、flux frame、offset、各儀器值與所選軸，集中請求組裝、欄位驗證與校準規則。它提供 snapshot／restore 與 PredictorFile 匯出，不持有 widget。
`PredictorParameterEditor` 與 `PredictorFluxEditor` 必須接收同一份 trial，負責控件呈現與草稿提交。`PredictorCurveTabs` 持有曲線與跨圖互動。
Dialog 保留版面、tracked table、live mode、timer、status、檔案對話框、marker 與生命週期。它只在載入 frame 時讀 device cache，沒有 device 訂閱；live 值由宿主供應。
Dialog 將保存、還原與匯出交給 trial，再協調 caretaker、控件呈現與檔案 I/O。Programmatic 預填只通知一次；user edit 保留清結果、同步狀態、保存與 debounce 順序。校準先呈現 offset，再發布成功 status。
Snapshot 與 codec 位於 `gui/session/predictor_cache.py`，predictor.json v2 格式不變，非法草稿不覆寫上次 cache。
Trial 不安裝到量測 session，也不寫回 component。明確的 Save as 才寫指定 predictor 檔案。
宿主以 `set_read_only` 停用 Predictor 的本機編輯、模型另存與圖表工具列的 Customize、Subplots 和 Save，不切換 live mode。唯讀時關窗不寫 cache。表格與曲線仍可查看，縮放、平移與切圖照常。圖表編輯器使用 Qt modal，模型與圖片的儲存 chooser 使用 Qt 非 native modal。圖片匯出失敗由宿主提供的 `DialogPresenter` 呈現。控制權交接由宿主決定，見 ADR-0070。

UI 回呼、訂閱與 timer 經 [LifetimeScope](../../README.md#callback-lifetime-lifetimepy) 登記。
Owner 在拆除時關閉 scope，先停用回呼再釋放資源。
共用與 app-local 邊界、predictor 分工見 [ADR-0067](../../../../../docs/adr/0067-gui-application.md)。
