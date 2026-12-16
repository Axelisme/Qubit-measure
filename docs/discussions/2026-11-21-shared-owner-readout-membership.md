---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0083-program-macros-and-timelines.md
  - 2026-11-21-ftf-readout-device-time-pairing.md
  - ../../lib/zcu_tools/simulators/README.md#shared-readout-planning
  - ../../lib/zcu_tools/simulate/adc/README.md
  - ../../lib/zcu_tools/simulators/ftf/environment/README.md
basis:
  - "本 repo merge base 163fbeb51d62ba21c671915d8bad584781a192bf"
  - "原幾何候選 19897d3464c7f7a5d9b3d7e69145525f4f37c756；review 候選 a8ece4a3d7089a9dca7abce793ffc0e9ea86dbea；修後幾何候選 3480a4ffe713178b7ad731affcca70c38c815d66"
  - "外部來源：無"
---

# 同 owner 的讀出窗共用脈衝歷史

## 結論

2026-11-21，designer 代裁：同一 point、ADC 與 owner 的有場事件，使用各視窗相交 block 的 pulse 聯集，每個 block 只收一次。各窗仍有自己的交集、owner、ADC grid 與輸出 column，不從其他 ADC 或 owner 借脈衝。這修改了原本「不和這個窗相交的 block 不能進事件」的驗收條文，不是宣稱候選已符合舊條文。

當時使用者授權 designer 處理這類細節，條件是計算正確、機制統一、好維護、知道近似存在且不引入 bug。聯集規則先以代裁生效。原安排是若覆核推翻，須另記裁決與討論快照，再改程式。

## 哪兩個視窗暴露矛盾

當時 `rpi_length` 長度餘量固定 0.11 µs，首點從零起算的 column 62 與 block 62、63 相交，column 63 只交 block 63，兩窗 owner 都是 terminal block 63。候選事件的 pulse 清單是 `[63,62]`，與舊條文對 column 63 的限制衝突。這是離線規劃幾何，沒跑 rounds 或 evolution，不是 I/Q 量測。

一個 `ReadoutEvent` 只有一份 pulse 清單與多個 grids，同事件的場和 CTMC path（連續時間 Markov 跳躍路徑）在各 grid 間延續。如果移除 block 62 的 pulse，卻沒傳它留下的場，也會減掉後窗的 ringdown。CTMC path 可按 logical event 跨 ADC 共用，但各 ADC 的 pulses 與 grids 仍各自保存。

## 為什麼保留一個事件

聯集決定保住單一場路徑、CTMC path、輸出對應和既有型別，但事件早段的 pulse 也可能影響只交 owner 的後窗。每 grid 各用一組 pulses 則要保存各自的 pulse list，或新增初場交接；只遮脈衝無法保住 ringdown，帶初場會改共用 ADC 和三個模擬器的介面。拆成不同事件還可能改 logical event、projection、抽樣 stream 與輸出拓撲。

交集不同就拒絕會擋掉當時合法的 `rpi_length`。連續場與狀態模型可直接表示各時刻的入射場，但要重定義投影、ADC jump、state history 和場的交接，須另行設計與驗證。保持候選及舊條文也不可行，因為 review 無法從互相矛盾的契約判定預期輸出。

## 沒有量到什麼

[裝置時間配對當時的近似及 I/Q 對照](2026-11-21-ftf-readout-device-time-pairing.md)中，`rpi_length` 固定 pulse 聯集，只比整窗 owner state 和分段 state；`chain/t1` 比較 vacuum-start 與帶入前事件殘場。當時沒有單獨對照 column 63 的 `[63,62]` 和 `[63]`，不能用那兩組對照判斷 block 62 的 I/Q 貢獻。若後續要量，要先說明結果能回答哪一項物理取捨；結果也只回答固定 model、grid、state、phase 和 receiver 校準下的差，不是對硬體的誤差或無門檻的通過判定。歷史幾何不代表[後來的表單長度餘量](2026-11-21-rpi-length-fixed-margin.md)。

這次沒有處理跨事件殘場、沒有把 ADC jump 回饋給 qubit evolution，也沒移動投影時間。跨投影沿用一個 owner state 是使用者另作的裁決。使用者當時指出投影時刻這項取捨只影響 ADC，不等於核准這次 pulse 聯集。幾何與對照的原始工作檔未入庫；現行 [FTF 近似表](../../lib/zcu_tools/simulators/ftf/environment/README.md#known-approximations)有兩組對照的數值，但都不是該 pulse tuple 的比較。代裁與覆核範圍見 [ADR-0094〈ADC plan〉](../adr/0094-simulation-readout.md#adc-plan)。ADC 獨立時軸見 [ADR-0083〈Timeline 只存結尾，與 reference 分開〉](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)。跨窗 owner 與 ADC 共用的現行限制見[共用讀出規劃](../../lib/zcu_tools/simulators/README.md#shared-readout-planning)。ADC README 以 [`ReadoutEvent(pulses, grids)`](../../lib/zcu_tools/simulate/adc/README.md)說明每事件的脈衝和觀察窗如何交給取樣器。

## 後續怎麼處置

2026-11-22，使用者說可以衡量保留殘場的成本，成本大則可不保留。Designer 用這個條件決定是否保留同一事件內的尾場。在 `5713326f` 直接編譯 `rpi_length` 單點，比較聯集與逐窗讀出回應的耗時，不含演化與 raw 物化。聯集只快約 0.2%，差異在雜訊內，不代表完整 Run；designer 因此在 2026-11-23 保留聯集。
