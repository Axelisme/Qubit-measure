---
status: draft
---

# 演化選路與共用耗散的遷移契約

**讀者：** framework-dev、agent。查找演化選路、guard 與共用 bath owner 已裁定但尚未實作的契約。

本頁列遷移目標，不是目前可呼叫的介面。現行契約見 [[0078]]，機制准入見 [[0086]]。

## 演化工具的公開邊界

**規則。** `simulate.evolution` 提供中性演化工具。第一批讓環境逐段以 family 名稱指定算法、略過 guard，並提供「判不過」警告與「未檢查」計數。預設選路、白名單、`RoutingHistory`、`inspect_dispatch` 移到 `simulate.routing`；已公開的模型、壽命入口與診斷不變。

**例子。** 環境指定一段用某個 family。guard 判不過而仍照跑時，工具記「判不過」；環境跳過 guard 時，工具記「未檢查」。

**邊界。** 遷移後長期約束工具的公開介面。略過 guard 不略過算法前置條件。環境可以讀決策資料與中間產品、控制壽命，但不能改內容。Kernel class 與中間產品型別留在內部，等有環境要用才公開；bath owner 不對環境公開。仍不提供 callback、偏好順序或公開 kernel registry。完整 collapse operators 仍只走固定 Hamiltonian 的 CPU `dop853`。

**否決的選項。**
- 一次公開所有 kernel class 和型別：沒有使用者，會把算法內部調整變成公開介面改動。
- 允許環境改中間產品：guard 的判定只對原產品有效。
- 只讓環境讀、不讓它控制壽命：無法安排跨 acquire 重用。

**依據。** 使用者 2026-12-03、2026-12-06 裁定。原始討論未入庫。

## 環境掌握語意，routing helper 提供預設選路

**規則。** 環境逐段接手它知道物理語意的部分，其餘交給 `simulate.routing`。Helper 直接讀各算法的 guard、價格與中間結果；各算法擁有自己的 guard。`Engine` 和 helper 不辨認裝置架構；環境可以依接線和 pulse 的物理量判斷是否接手。

**例子。** FTF 接手符合接線與物理條件的 coupler flux 段。同一個 CZ 改由 charge line 輸入時走預設選路，不依 CZ 名稱改路。

**邊界。** 這是遷移後長期的選路分工。各環境先寫自己的接手邏輯。兩個環境需要同一套、且條件只用物理量就能表達時才上收。不為分隔數值資訊新增 `Protocol` 或 registry；改算法時可能也要改 helper。

**否決的選項。**
- 預設選路仍由 Engine 決定：Engine 沒有接線等物理語意。
- 各環境自己實作整套選路：會重寫相同的數值決策。
- 把共用選路放在 `simulators`：通用演化工具和量表不能在封閉的 `simulate` 內共用這層。
- 先建環境 hook 或 registry：尚無第二個使用者。用宣告介面隔開選路與算法也會漏掉實際中間結果。

**依據。** 使用者 2026-11-30、2026-12-03 裁定。原始討論未入庫。

## 前置條件、guard 與數值失敗

**規則。** 前置條件不符時，工具在入口報錯。Guard 計算後若判不過，工具回傳判定，不替呼叫者拒絕合法輸入。仍照跑的段落按 family 記錄，每次 evolve 發一次警告。指定 family 並略過 guard 時，只按 family 記「未檢查」段數，不發警告。Prepare 或 apply 的數值失敗照舊報錯。

**例子。** T1 掃描一開始的 π pulse 在各點相同。環境檢查第一點後，後續點指定同一 family 並略過 guard；診斷記後續段落未檢查，不能把它們當成 guard 通過。

**邊界。** 遷移後長期適用於演化工具。只有指定 family 才能跳過其 guard；不能因略過 guard 接受算法無法表示的輸入。已檢查而判不過的警告不能關掉。

**否決的選項。**
- Guard 判不過就報錯，除非呼叫端明示豁免：仍會預設拒絕合法輸入。
- 只回傳判定而不記錄：呼叫端忽略時沒有紀錄。
- 跳過 guard 也發警告，或一律不准跳過：前者讓正常優化反覆報警，後者只省候選比價，不能省重複檢查。

**依據。** 使用者 2026-12-03 裁定。原始討論未入庫。

## 共用 bath owner

首批 `t4` 與獨立參考解已支援共同浴。現行規則見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。

**規則。** 遷移後，各 family 與 guard 只經同一個 bath owner 讀耗散。環境提供數值模型，不直接呼叫 owner。

**例子。** 遷移某個留用的 secular family 時，該 family 和它的 guard 改從共用 owner 取所需耗散數值。環境仍只交 `SecularModel`。

**邊界。** 這是演化層的長期目標。其他 family 在去留判定後分批遷移，要刪的不遷。未遷的 secular family 不算相干轉移。非 Markov bath 與非 secular 完整 `L` 不納入。

**否決的選項。**
- 一次遷完所有 family：會先改可能刪除的 family。
- 只靠刪 family 降維護成本：其餘 family 仍各自讀耗散。
- 把 bath 一律拆成獨立半步：拆開已有的精確 generator 會引入分裂誤差。

**依據。** 使用者 2026-12-06 裁定。見[分批遷移討論](../../discussions/2026-12-06-secular-coherence-transfer.md#問題)。
