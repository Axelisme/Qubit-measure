---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0083-program-macros-and-timelines.md
  - ../adr/0084-simulation-integer-time-base.md
  - 2026-11-21-chain-readout-spacing.md
basis:
  integration_commit: 7df1ebc5910c5b993926704342112a4a60c46d62
  main_base: 6e44c21321f8099993e20346fce2ff49daac5123
  external_sources: none
---

# FTF 合法讀出時序：ADC image、drive admission 與到達時間缺口

## 結論

2026-11-21，designer 把具名 ADC config 與無來源 raw 頻率字分開：前者保留指定的物理 image，後者曾按 DDS 同餘類解調。同日，使用者追認按接線建立 ADC routes、另行宣告純 drive DAC，以及暫時以規劃守門拒絕漏配在途 pulse，不回傳缺訊號的 IQ。端到端驗收的重排由 designer 決定。使用者也推翻了保留「trigger 早於 pulse block 就拒絕」的限制，因為該時序合法。

**已取代的部分。** 使用者同日先覆核保留 raw 同餘解調和消費端同餘選路，後來改成[編譯時拒絕無來源 raw 字](2026-11-21-raw-adc-word-reject.md)。[裝置時間配對](2026-11-21-ftf-readout-device-time-pairing.md)接著取代按發射時間配對的做法並移除了在途守門。具名 image、drive admission 和整份範本沒有讀出脈衝時的 receiver-only 輸出沒有被這兩項後續裁定取代。

## 為什麼不能全部折頻

舊 tProc ADC 解碼要求窗內有 pulse carrier，並以它作 DDS word 的物理參考，但窗起點的 ADC config 在沒有 carrier 時也已生效。當時採用的區分是看來源，不看 static 或 tProc 指令種類。具名 config、保留來源的 WMEM／`r_wave` 修改及 sweep 沿用語意頻率；無來源字傳 DDS 同餘類與 `f_dds`，ADC 將 `f_demod − f_ref` 折入 `[−f_dds/2,f_dds/2)`。Single、Six 等消費端對明示 image 比絕對距離，對 raw 類比 `min_m |f_phys − (f + m·f_dds)|`。合成 ADC6 例因此選到 Q4；同餘距離平手時，raw 字無法指出 ADC 該讀哪個 cavity，因此拒絕而不任選。

若不分來源全域取模，具名 MG12 ADC3 的 7079.6527 MHz 與 7189.9614 MHz 參考相差 −110.31 MHz，已超過 PFB 的 `f_dds/2`（19.2 MHz）。當時比較的 5520／5520 個具名 IQ 分量因而改變。單將 6000 MHz 換成 folded 1084.8 MHz、仍用絕對時間解調，在另一次對照也使 36 個複數樣點轉了 257.14°，72／72 個 I/Q 分量不等，旋轉隨 trigger tick 變。兩項是當時固定對照，不是硬體量測；本文沒有記各自的執行 commit，原始調查與驗收收據未入庫。相位仍採 [ADC 的絕對 shot-time 原點](../../lib/zcu_tools/simulate/adc/README.md#readout-model)，當時沒有硬體 phase epoch、reset 或 trigger 到首樣點相位的 RTL 或實測證據；同餘類契約不聲稱模擬這些相位。時基與具名來源見 [ADR-0084〈取捨與範圍〉](../adr/0084-simulation-integer-time-base.md#取捨與範圍)。

使用者最初不採編譯時拒絕，因為擔心非等距 one-tone table sweep 會失去具名來源。同日回歸測試排除了這個理由，見[拒絕 raw 字的接替裁決](2026-11-21-raw-adc-word-reject.md#為什麼改判)。

## 怎麼避免假接線與漏訊號

舊 routes 把 generator × receiver 的笛卡兒積當接線。預設只有 gen0 到 ADC0、gen7 到 PFB ADC2／3，gen2／3 是 charge DAC。採 `SimulationSoc` 的 `drive_generators` 明示純 drive DAC，不替它們建假的 ADC route，也不放行所有板卡範圍內未宣告的 DAC，因為會改其他模擬器的 admission，且不知未宣告 DAC 有沒有物理路徑。板卡範圍與逐窗 route 檢查保留，見 [Program v2 的 routes 與 drive admission 欄位](../../lib/zcu_tools/program/v2/README.md#呼叫端-yaml-編譯設定)。舊 pulse path 不能建立 receiver-only event。改後整份 `TimelineTemplate` 都沒有讀出 pulse 時可建這類事件；只有部分點沒 pulse 時仍拒絕。

當時 `Outputs._routes` 按發射時間從窗內選 generator。第一層修正按「下一 block 起點 + receiver flight time」決定前窗是否結束；較晚 pulse 在前窗內抵達時一起相干相加，同 ADC trigger 仍不得重疊。這還不會替較早發射、仍在途的 pulse 重新配對，於是另在規劃檢查：若到達區間與窗重疊卻不是 event 成員，就報 ADC、window、generator 和發射時間。使用者要求合法但不合理的參數不報錯；這條擋的是尚未能算對的訊號。

那次沒有一次處理 trigger lookback 和跨 block 殘場。殘場須與 projective outcome 對齊，統一時間、相位與 flight time 的交接，並擴大多個模擬器共用的 `ReadoutEvent`／`ReadoutBatch`。R1 fixture 的零 post-delay、0.99 µs 視窗只做單模估算：漏掉的場振幅約為穩態的 9.5%（窗首）、0.4%（窗末）。這不是 IQ 實測。[FTF 的已知近似](../../lib/zcu_tools/simulators/ftf/environment/README.md#known-approximations)記現行限制及後續 IQ 對照；[讀出鏈時序背景](2026-11-21-chain-readout-spacing.md)解釋 `chain_length` 掃什麼，不是上述估算的收據。

## 驗收做到哪裡

原樹僅跑一次 chain_length，250 秒期限發出取消時在 projective evolution，每步 24 態、14／15／15 次投影。沒看到 Run 終態，程序以 exit 134 結束，沒有三點端到端結果。本文沒有記這次 Run 的執行 commit。

最終樹的 0.2／1.2／2.2 µs 三點都通過離線編譯；0.2 µs 被當時守門拒絕；若略過守門，會靜默漏掉一個與窗重疊的 pulse。其餘兩點通過規劃。兩個 heralded 實驗的 14 份離線 timeline 也通過，幾何與原輸出相同。這不證明最短窗正確或 Run 完成。Projective 成本也不能由輸入尺寸直接推出，所以 E2E 改排落地後的排他重測，沿用[牆鐘工具的單列期限與 stack dump](../../tools/simulation-run.md#實驗-run-牆鐘)。當時預期 0.2 µs 為 `run_failed`，其餘點的耗時待定位，均不是實測結果。

以下是模組分工的依據，不是本次驗收或排他重測的收據。見 [ADR-0072 的封閉 simulate 邊界](../adr/0072-module-boundaries.md#模擬器是封閉的子模塊模型由使用方聲明)、[ADR-0094〈ADC plan〉的 receiver-only 與裝置時間配對](../adr/0094-simulation-readout.md#adc-plan)與 [ADR-0083〈Timeline 只存結尾，與 reference 分開〉的 ADC 時序](../adr/0083-program-macros-and-timelines.md#timeline-只存結尾與-reference-分開)。
