---
date: 2026-11-21
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0073-measure-form-derivation.md
  - ../../tools/README.md
  - ../../lib/zcu_tools/simulators/README.md
  - ../../lib/zcu_tools/program/v2/simulation/README.md
  - 2026-11-21-experiment-run-wall-time.md
  - 2026-11-16-frozen-scene-storage.md
  - 2026-11-23-simulator-speed-per-point.md
basis:
  - "本 repo 調查時的 main 32c7db0b57a71d503d2eca6ef29430416e9654cb"
  - "第一張耗時表的 commit fce233b5ce8d593d73897869bd9fcb1da550952a"
  - "本 repo 落地候選 f4c11395b1c5ec565be08c7d19f22ae1e37de029"
---

# 模擬器核心耗時從完整 Run 讀取

## 結論

2026-11-21，使用者選擇沿用 `tools.experiment_wall_time` 跑現行表單的完整 Run，不建凍結場景；180 秒目標改用模擬器的核心耗時判定。Designer 把指標定為該 Run 各次 acquire 的編譯、演化、讀出與 raw materialize 四項相加，不計 Controller、表單、Qt、繪圖、Analyze、Save 或 `ShotReducer` 等 host 處理。

11-23 的[每點速度裁定](2026-11-23-simulator-speed-per-point.md)取代了掃描與逐次評估的整次 180 秒判定，無軸 shots 的目標、核心定義和不完整資料的下限語意不變。[ADR-0096〈模擬器的測試與量測分層，不做 e2e〉](../adr/0096-simulation-validation.md#模擬器的測試與量測分層不做-e2e)區分完整 Run 工具與 kernel／family 計時。[〈模擬器速度目標〉](../adr/0096-simulation-validation.md#模擬器速度目標) 2026-12-23 的裁定取代了「四項相加」：核心耗時另計入建物理模型。

## 為什麼不用凍結場景

[原牆鐘工具](2026-11-21-experiment-run-wall-time.md)以整個 Run 的牆鐘判 180 秒，照當時的 adapter 清單逐實驗量測。使用者指出要衡量的是模擬器本身，一度選擇從參考輸入抽取主迴圈與 acquire，讓修改實驗不必重測；是否經過 QICK program 都可以。後來使用者要求改從維護和擴充成本比較。

- 錄製重播要在明確更新時跑每個 adapter 一次，再經 `SimulationCallbacks(on_end)` 與 `AcquireOutcome.rounds` 擷取各 acquire 的資料，存下 `CompiledStream`、routes 來源、`soccfg` clocks、board profile、有效 FTF 設定、逐輪 DC 快照及抽樣身分，重播 lowering、FTF 後端與 raw materialize。`AcquireRequest` 的 `frozen=True` 不會凍結巢狀陣列，須深拷貝；單存它也量不到 lowering。當時估計要另寫版本化 codec、錄製器、計時 CLI 和文件。這些型別在優化時常改，一改又得跑完整 Run 重錄。依前次結果決定下一步的 3 個 adapter、13 處 `stop_condition` 呼叫和 4 個 workflow 只能重播錄到的軌跡。只錄 request 不跑後端則沒有結果讓它們繼續。
- 手寫 6 到 10 個代表場景可以沿用 `family_pareto` 的固定輸入做法再加讀出，但每列只代表某種形狀，序列也得跟著 program API 和現行實驗維護，否則會偏離真實工作量。只測 `Engine.evolve` 又量不到讀出。[固定 optimizer benchmark 的存放討論](2026-11-16-frozen-scene-storage.md)談的是自持的固定輸入，不是現行實驗的 Run 表。
- 照舊跑完整 Run、補上 raw materialize 的計時，沿用工具已自備的 FTF 設定與 board profile。不需凍結格式；實驗改動後用 `--select` 重跑那列，比較模擬器前後則固定同版實驗。工具當時會自動把新增實驗列入表，後由[手選場景的裁定](2026-11-23-curated-wall-time-scenes.md)改成由手選場景決定整張表收哪些列。

使用者採納最後一案。當時用有未提交改動的工作樹跑合成樣本，QICK build 為 8.91 ms、lowering 為 2.74 ms，只作量級診斷。本文沒有記該樣本的完整輸入、次數或量測 commit。

## 為什麼補第四項

`simulate.adc` 為 raw shots 產生物理訊號、雜訊與取整。過去的 acquire 紀錄只有編譯、演化、讀出，晚於 acquire 的 raw materialize 混在餘項，與 host 的 `ShotReducer` 分不開。首表在 `fce233b5c` 以當時的表單預設跑 FTF；三列已完成的 Run，扣掉 acquire 後各留 0.714、54.285、100.358 秒，不能拆出這兩種工作。舊三項加總會把 `mux/onetone_flux_local` 從整 Run 的 181.664 秒改看成 91.152 秒、把 `twotone/ro_optimize/auto` 從 267.004 秒改看成 48.204 秒，超過門檻的列由 10 減至 8。這是各 Run 的實測和舊口徑的重算，不是補入第四項後的驗收。先前估計的 acquire 外 0.1 至 0.2 秒只適用於 heralded 的 live 路徑。

## 落地時的代裁

以下三項由 designer 代裁，使用者未覆核。

1. `run_acquire_shots` 在 acquire 主紀錄寫出後才呼叫 `get_shot_result()`，例如 `singleshot/ge`、`check`、`amp_rabi`、`len_rabi`、`qutrit_population`。只量 acquire 內的 materialize 會少算，還會把零當成完整分項；延後主紀錄又會改變 Schedule 的寫出順序，影響其他讀取方。改由模擬 binding 在 getter 成功後回報耗時，writer 另寫一筆帶原 acquire 身分的紀錄，不改主紀錄，不在 getter 失敗時重試或補寫。實機沒有模擬器紀錄。
2. Run 須在期限內到終態、有主紀錄、每筆主紀錄分項齊全且所有補充紀錄均配對，才報完整核心。其他列只加總齊全的主紀錄及配對補充紀錄；沒有齊全的主紀錄就寫 `null`。當時新 writer 按設計整筆寫出，不輸出部分分項，不完整來自尚未寫出的 acquire 或補充紀錄，或紀錄寫入失敗。只加零散分項會混入不同量測範圍。舊工具以期限至少 180 秒為由，把所有逾時列算作 Run 超標；改後只有完整核心或下限嚴格大於 180 秒才證明超標。也不由 Run 不超過 180 秒推定達標，因當時未查證 acquire 不重疊、核心工作都在 Run 內。舊 journal 的餘項意義不同，為免維護兩套格式與語意，新工具拒讀，須回原 commit 重建。
3. 「完整」只對現存 telemetry 成立。Writer 採盡力寫入，保留上限不足會刪舊檔，寫入失敗只發警告；整筆遺失而無配對異常時，工具可能誤報完整。當時認為診斷量表若誤判一列，可從下次全表或單列重跑發現。沒有為未量到的遺失率加入跨 producer 與 consumer 的完備性協定，留待出現具體遺失或誤判案例再議。

[牆鐘工具〈實驗 Run 牆鐘〉](../../tools/simulation-run.md#實驗-run-牆鐘)說明報表欄位與續跑；[acquire telemetry](../../lib/zcu_tools/simulators/README.md#acquire-telemetry)說明主紀錄與補充紀錄，[program 的 raw materialization timing](../../lib/zcu_tools/program/v2/simulation/README.md#raw-materialization-timing)說明 getter 和 callback 的計時邊界。[Acquire wall 討論的 11-22 後記](2026-11-16-acquire-wall-analysis.md)另把不完整紀錄未走到的階段改記 `null`，不再當實測零；正常返回而不需的階段仍可寫 `0.0`。這不是本次判讀規則的一部分。

## 當時的驗證範圍

`4dd7e11ab` 在非排他 runner 上跑了一列 `singleshot/ge`，exit 0，兩筆延後補充紀錄都配到主紀錄。該 Run 實測 `materialize_s` 3.154541253 秒、`core_s` 14.695911851 秒、`remainder_s` 0.130404188 秒，只作診斷。不完整列僅以合成 Controller 走 `main(argv)` 驗證逾時下限；測例也含缺第四項的舊 acquire 與其補充紀錄，確認不納入下限。另有測試確認報表不讀缺核心欄位的舊 journal，程式沒有加舊格式相容邏輯。首表沒有 materialize 欄，完整核心和真實逾時列都待下次全表；下限不超過 180 秒的逾時列仍須量完整 Run 才能判定。若有比較已修改的兩版實驗的需求，再考慮凍結場景。原調查、代裁工作檔、首表批次輸出和診斷收據未入庫。

## 後記

後續的[投影區段重用討論〈問題〉](2026-11-21-projective-span-reuse.md#問題)列出 `3d73c92af` 排他重測的 `chain_length` 2.2 µs 案例。早期摘要把約 358.5 秒寫成核心；該數字是已記錄的讀出，另有約 4 秒演化，不能當完整核心。原始重測輸出未入庫。
