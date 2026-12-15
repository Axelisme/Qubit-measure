---
date: 2026-10-29
status: active
superseded_by: null
related:
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/discussions/2026-11-20-herald-reset-shot-masks.md
  - docs/discussions/2026-10-29-readout-classifier.md
basis:
  - "repo@c30bf2bbd；qick 0.2.436（pyproject.toml 釘住版本）"
  - "兩份唯讀可行性調查與設計輸入為未入庫的工作檔（2026-10-29），結論與必要事實寫在正文"
---

# Heralding：在 host 取數時後選，不做 FPGA active reset

## 結論

2026-10-29，使用者選擇由 host 取數層用 herald 讀出篩選 shot，不做 FPGA 即時判斷或回饋重置。當時決定比照 `mux/*` 另開 `heralding/*`，先做單 qubit 的 pulse readout，再做 Mux。單 qubit 只看自己的 herald，雙 qubit 則要求所有參與者通過。

2026-11-20 [Herald reset 與逐 shot 遮罩的裁定](2026-11-20-herald-reset-shot-masks.md)改把單類篩選放進既有實驗的 reset 欄位。同次也改了[普通平均的分母與接受率不另存的取捨](2026-11-20-herald-reset-shot-masks.md#為什麼每一層都收到同一張遮罩)，因此不能把下文的 `pass_fraction` 存欄位當成現行設計。Host 後選和不做 active reset 仍成立。現行取數分工見 [ADR-0093 的 reset、平均與接受率](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)及[保留獨立 heralded 實驗的條件](../adr/0093-acquisition-reduction-and-masks.md#保留獨立-heralded-實驗的條件)。

## 為什麼需要 herald

雙 qubit FTF 模擬中，熱激發布居 Pe 約 0.45 時，conditional-phase 對比只剩約 1%。Herald 的目標是找出從 g 開始的 shot，不能再把所有 shot 一起平均。中途讀出本身也有物理限制。用 r1 的標準讀出 7079.70 MHz、gain 0.05、1.5 µs 時，讀出腔驅動引起的 Stark 位移使能階順序反轉，觸發 `zcu_tools.simulate.evolution.secular` 的 `ShiftOrderingError`。當時的最終讀出不再演化 qubit，因而沒有同一問題。

## FPGA 回饋與 host 後選

使用者起初認為存逐發資料的記憶體負擔太大，只能用於可行性測試，正式方案要用 FPGA 判斷。當時先查這條路。使用者偏好圓形分界，也接受用 single-shot 校準後的旋轉直線；介面起初希望做成 Reset 模組。

QICK 0.2.436 可用 `read_input`、`cond_jump`、`read_and_jump` 做直線門檻。圓形門檻需要平方，tProc ALU 無乘法，非同步 ARITH 又只回低 32 bit，未除以積分長度的暫存器讀值平方後容易溢位。從讀出結束到暫存器可用的延遲在 QICK 與 repo 都沒數字，當時要上機才知道。當時的 [QICK v2 bitfile 原始接線 XML](../../bitfiles/qick_216_v2.hwh)只有 avg buffer 0–7 接進 tProc，PFB 輸出 6、7 未接。本文沒有記各 tone 的對應。重試到通過也會和 `Trigger.preprocess` 編譯出的固定讀取筆數衝突，streamer 不會按重試結果改筆數。模擬每個掃描點只有一條 timeline，不支援資料相依 feedback；要移植須改架構。

調查則發現 QICK 的 `finish_round` 本來就把整輪的逐 shot 積分 IQ 放進 host 的 `acc_buf`，由 `_average_buf` 做平均。後選可在這批資料丟掉前完成，不必存逐發 IQ。以 101 點、1000 reps 的 T1 估算，多一次 herald 讀出使每輪緩衝從 1.6 MB 增至 3.2 MB。兩顆 Pe 約 0.45 的 qubit 只保留約 30% 的 shot，FPGA 回饋重置則不必丟 shot。模擬已有中途投影讀出，可讓 herald 與終端讀出沿同一發的結果演化。使用者據此選擇 host 後選與獨立實驗組，不採 FPGA，也不在既有實驗新增 herald 欄位。不採逐發存檔後才篩選；逐發存檔只留給一次性的可行性測試。

## 當時選定的取數契約

框架在每輪用 readout classifier 的圓判斷 herald，只平均通過的 shot；跨輪以通過數加權，等同把全部通過的 shot 一起平均。Herald 與最後一次讀出當時用同一 readout module；如何由作者傳入型別化規格、不讓 `acquire` 自動搜尋，見[當時 readout classifier 的取捨](2026-10-29-readout-classifier.md)。

`acquire` 不增加 herald 讀出軸，也不改回傳形狀。Program accessor 提供各點通過比例，由實驗決定是否保存；此處使用者選擇讓 Result 保存同一網格的 `pass_fraction`。雙 qubit chevron、CZ 振幅和條件相位原來存逐發 IQ 到分析時才分四態，原因是取數只接受一組套到各 ADC 的 g/e 中心，只回邊際比例，沒有跨 tone 配對。使用者要求改為取數時用各 tone 自己的分類器，逐發分四個聯合態，再對通過的 shot 平均四態機率。

## 未量的成本與物理限制

當時不知道 r1 的 herald 要降多少 gain 或縮短多少時間才能避開 guard，也沒記錄交換的能階與安全餘量，需要一次小掃描。Mux 各 tone 的 gain 在宣告 generator 時固定，同一組 ADC 不能放兩個 MuxReadout；herald 與終端讀出只能同功率，模擬得由量測流程選有效範圍內的讀出增益。多一次讀出會減少 streamer 每次可傳的 shot，實機 `avg_maxlen` 未知。模擬每輪產生逐發資料的成本也未量，且能量基底的理想投影不含量測誘發躍遷，較實機樂觀。

依據是當時的 `SingleShotMixin`、FTF 模擬、QICK 0.2.436 和 v2 bitfile；當時的 FTF 說明在 basis commit 的 `lib/zcu_tools/experiment/ftf/README.md`，該路徑已移除。可行性調查與成本探針未入庫。本文沒有記 r1 的裝置條目與對比估計的完整掃描設定、雙 qubit 的聯合分類如何處理落在各 tone 分類圓外的讀值，或哪些 Result 後來實際存了 `pass_fraction`。
