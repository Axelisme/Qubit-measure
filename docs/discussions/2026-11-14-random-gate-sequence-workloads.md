---
date: 2026-11-14
status: active
superseded_by: null
related:
  - ../../tools/README.md
  - ../../tools/simulation-benchmark.md
basis:
  repo_commit: f9ec2fe2e70418c6af2a54e8b41df603c1bdc651
  sequence_source_commit: 46a4291cfdf1b1617bc1fb03499813450b16ed7e
  external_sources: none
---

# RB 型相位序列作為固定量表輸入

## 結論

2026-11-14，使用者同意在 family 量表加 constant 與 Gaussian 兩個 RB 型場景，沿用 N、S 的模型和單顆 gate 參數，掃描列改用固定的 RB 相位前綴和 recovery，並不固定原序列長度。原循環場景不變，以免改掉既有摘要的輸入。Designer 選擇把相位前綴與 recovery 離線固定成一份共用資料，不讓量表在 runtime 重新做 Clifford 代數。同日參考解逾時後，designer 把原定 24 點減為八點，沒有縮小模型。

## 為什麼只取相位序列

N 的 X、Y、−X、−Y 循環會讓部分 RWA 誤差抵消。離線調查在隨機順序看到完整序列誤差超過 `2e-3`，原本 N 表不能代表其他相位順序。該調查未入庫，本文沒有記逐點輸入與量測 commit；正式誤差當時記在歷史量表的兩個隨機相位場景（`6374a1368` 時的 `tools/data/family_pareto/summaries/random_gate_sequence.md` 與 `random_shaped_gate_sequence.md`，已刪除）。Gaussian 也需要觀察相位變換時的 gate 重用，故未只加 constant。

原 RB 程式以 seed 產生 Clifford prefix，接 inverse recovery，用 virtual Z 追蹤相位 frame，並區分 X90 和 X180 等實體 gate。Designer 沿用使用者先前只取核心 pulse 序列、人工選場景的範圍。起先把 20 個 seed 與 9 個 depth 依 seed-major 展開，從含兩端的等距整數索引取 24 點。工具只編譯離線產出的相位，不 import lab、不讀它的 YAML，也不執行原實驗。若把分解、inverse 與 virtual-Z 轉換搬入工具，就能在 runtime 從 seed 重建，但要維護第二份代數，而固定量表不會在每次量測換 seed。場景也沿用掃描型態當名稱，不把實驗名變成 runtime 依賴。

固定 gain 與 pulse length 沒校準成 Clifford rotations；recovery phase 不保證物理狀態回到 identity。新場景驗的是演化精度，不估計 RB fidelity，也沒有藉此改 guard、family 行為或 `2e-3` 門檻。換 seed 或 depth 須重新產出和審閱輸入。固定控制資料（`6374a1368` 時的 `tools/data/family_pareto/random_gate_sequences.json`，已刪除）有來源 commit、母軸、seed 及選擇索引；場景 builder（`6374a1368` 時的 `tools/family_pareto_scenarios.py`，該部分已刪除）可查公開 program 編譯和模型接線。

## 參考解太慢，先減選點

24 點 constant 整批參考解在 1,800 秒逾時，沒有完整 cache。後續同 seed、depth 32 的 44-gate 點，以兩級容差求解，constant 與 Gaussian 的單點牆鐘各為 49.406 和 281.058 秒，後者是 5.688775 倍。這不是 family 計時。七點方案會少 depth 16 和一個 seed，估計只省約 209 秒；九點方案加餘裕估 5,049 秒，超過當時剩餘的 4,749 秒額度。後兩項是規劃外推，不是完成時間上界。這些數字的原始工作檔未入庫；`f9ec2fe2e` 是本篇 repo 基準，本文沒有記兩次求解的量測 commit。

Designer 因而選八點。兩個場景仍共用相位資料，保留母軸兩端、depth 32 的試算點和最大 depth 128。最高 depth 只有一個 seed，約占總 gate 數的 66%，不能代表 RB 的 seed 統計。參考與完整矩陣仍留共用本機儲存，摘要才入庫；求解與正式計時分開授權，新增場景也不自動改寫 kernel 結論，後續彙整才讀新摘要。為何將參考解留本機、只入庫摘要，見[單場景重量與摘要](2026-11-14-family-pareto-remeasurement.md)；N、S 的控制與固定輸入當時由工具說明的〈場景、伴隨與參考快取〉一節說明（`6374a1368` 時的 `tools/simulation-benchmark.md`，該節已刪除）。

## 後記（2026-12-30）

使用者裁定刪除用不到的場景，這兩個場景、相位資料和摘要一併刪除，見 [ADR-0096〈場景庫〉](../adr/0096-simulation-validation.md#場景庫)。序列場景要用隨機相位、不用固定循環的理由仍寫在該節。現行的非週期相位場景是 `feature_single_plateau_long` 和 `feature_single_shaped_phase_order`。
