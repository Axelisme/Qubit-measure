**讀者：** framework-dev、agent。判讀實驗牆鐘、火焰圖、選路紀錄與 capture。

# 完整 Run 與模擬診斷

量完整 Run 前先確認[重計算授權與時間預算](README.md#重計算執行器)。若要比較固定場景，改看[模擬器效能比較](simulation-benchmark.md)。

## 實驗 Run 牆鐘

用已安裝 Qt 與 QICK 的環境量維護者指定的完整 Run。[場景清單](data/experiment_wall_time/case-inputs.json)用唯一 `scene_id` 指定 adapter、工作量 `metric`、Form 覆寫和理由。`--select` 接精確 ID 或 adapter 家族，不掃 registry 補場景。新增場景時審閱 `basis` 與 `unpinned` 的輸入來源；CLI 不驗註記。要追首批派送驗收的十個 ID 與 `RunStarted`／admission token 條件，見[當時的場景驗收](../docs/discussions/2026-11-23-curated-wall-time-scenes.md#首批場景與派送驗收)，不要拿現行 manifest 當驗收收據。

工具自持 [FTF 設定](data/experiment_wall_time/ftf-settings.yaml)、[板型](data/experiment_wall_time/board-profile.yaml)與 [fixture](data/experiment_wall_time/fixture/)，無視窗、無遠端服務或實機。[Fixture 的環境組裝](_entry_fixture.py)停用模擬等待，不把 pacing 算成 Run 成本。每列複製工作點 `ftf-demo/initial`，先用現行 adapter 開表，再套用該列宣告的不重疊欄位路徑。覆寫不補 Open 缺少的來源；表單 Ready 才派送。合成 classifier、gate correction 和限定的掃描窗只供路徑計時，不用作校準。Lab 依賴界線見 [ADR-0072](../docs/adr/0072-module-boundaries.md#使用者空間的依賴原則)。

正式比較在乾淨且不再更動輸入的 checkout，用同一 manifest、環境與 worker 數。全表或排他比較用 runner 的 `--exclusive`；非排他子集可診斷，但秒數不代替排他比較。若要仿 GUI 的 worker 配置，按 runner 分到的 `cpus` 明填 `--workers`，策略見[當次比較的 worker 說明](../docs/discussions/2026-11-22-wall-time-worker-policy.md)。先指定不存在的 `$out` 與本次核准的 `$budget_s`。

```bash
uv run --directory . --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out.log" "$budget_s" -- \
  python -m tools.experiment_wall_time --select twotone/freq --output "$out" > "$out.receipt.json"
```

`wall_s` 從 Run dispatch 到 Controller 終態。`core_s` 是 `compile_s + model_s + evolve_s + readout_s + materialize_s`，含用 `acquire_id` 接回的延後 materialize，不含 `ShotReducer` 等 host 工作。此報表的 `remainder_s` 只扣 acquire 牆鐘**內**的核心分項，不扣延後 materialize。不要拿 Run 牆鐘當 [ADR-0096 的核心速度判定](../docs/adr/0096-simulation-validation.md#模擬器速度目標)。欄位來源見 [acquire telemetry](../lib/zcu_tools/simulators/README.md#acquire-telemetry)與 [Program 的 raw 計時](../lib/zcu_tools/program/v2/simulation/README.md#raw-materialization-timing)。若有 telemetry 寫入或保留上限警告，即使現有分項齊全也不能斷言達標。

- `scan` 從 Result 指定陣列的軸長取乘積。`shots` 不算每點。
- `report.json` 的 `core_judgement` 依未四捨五入數字判定。`core_s` 不完整時，只在有足夠下限及分母時證明超標，不判達標。
- 報表只有實測值。場景用覆寫縮短了外層掃描或 rounds 時，自己換算成完整工作量：總核心時間乘兩者的倍數，每點時間只乘 rounds 的倍數。例如 11 點、2 rounds 換算成 31 點、8 rounds，總時間乘 `(31/11) × (8/2)`，每點乘 `8/2`。完整的點數和 rounds 寫在場景的 `basis`。只從 `core_s` 完整的列換算，不用逾時的下限。引用時註明是外推。
- `timeout` 先存 `timeout-stack.txt` 再取消，Run 精確秒數為 null，期限是 Run 下限。若在取消寬限內未同時觀察到終態及 idle，停止派送。取消寬限是 30 秒，不是 GUI Stop 的延遲上限。`run_failed` 在 `run-failure.json` 保留 Controller 診斷，摘要按相同診斷分組，不填 Run 或核心秒數。`missing_defaults` 不派送；`missing_adapter` 是註冊缺失，不是 selector 無效。
- `incomplete` 表示有 `start.json` 沒有結果；`not_run` 連 `start.json` 都沒有。兩者不填 Run 秒數或下限，不以 journal 起迄推算核心。工具錯誤不轉成場景結果。

`summary.md`／`report.json` 從 journal 產生。Exit 0 表示所選列均有結果，可以含 `timeout` 或 `run_failed`；3 表示有未判定列；1 是工具或環境錯誤，2 是用法或輸入不符。若程序被強制停止，可用原 commit 重建報表，不派送 Run：

```bash
uv run --directory . --no-sync -- python -m tools.experiment_wall_time --report-only --output "$out"
```

### 續跑

批次停在一半時，先確認原程序已結束，再到原 commit 的 checkout，在原目錄接著跑：

```bash
uv run --directory . --no-sync -- python tools/run_heavy.py --exclusive \
  --log "$out.resume.log" "$budget_s" -- \
  python -m tools.experiment_wall_time --resume "$out" > "$out.resume.receipt.json"
```

- 已有結果的列保留，包含 `timeout` 和 `run_failed`。沒跑、跑到一半和 `missing_adapter` 的列重跑，半途的舊紀錄會刪掉。要重跑已有結果的列，用 `--select` 開新批次。
- 場景、worker 數和逾時沿用原批次，不能另給。
- Commit、場景清單、設定、板型或 fixture 變了就回 2，並列出哪一項不同。未提交的程式改動不在比對範圍，續跑前自己確認 checkout 乾淨。
- 每個程序的首個 Run 標 `cold start`，所以續跑過的報表不只一列有這個標記。

`batch.json` 的 `format_version` 是 5。更早的批次要用它們原 commit 的工具讀，見[格式歷程](../docs/storage-format-history/2026-12-30-wall-time-batch.md)。

## 火焰圖

想看一次 Run 的時間花在哪些函式，加 `--flame`。它用 `py-spy` 取樣，沒裝時不開始量，並印出安裝命令 `uv tool install py-spy`。`$out` 與 `$budget_s` 的規則同上。`$row_timeout_s` 設得比 `$budget_s` 短，留時間寫圖。

```bash
uv run --directory . --no-sync -- python tools/run_heavy.py --log "$out.log" "$budget_s" -- \
  python -m tools.experiment_wall_time --select twotone/freq \
  --row-timeout "$row_timeout_s" --output "$out" --flame "$out.svg" > "$out.receipt.json"
```

Exit code 和沒加 `--flame` 時一樣看報表。沒產生圖檔時回 1。圖檔已存在就不開始，不覆寫。`--resume` 也能加 `--flame`，圖只含續跑的部分。

用瀏覽器打開 `$out.svg`。上層呼叫下層，色塊越寬，被取樣到的次數越多。點色塊放大，按 Ctrl+F 搜函式名。

- 圖包含整個程序。匯入和開表單在 `tools/experiment_wall_time.py` 底下，Run 在 `qt_background.py` 的 `run` 底下，點它就只看 Run。
- Numba 編譯後的函式沒有名稱，時間算在呼叫它的 Python 函式上。
- 改過 `lib/zcu_tools/simulate/` 後，第一次 Run 可能要編譯，圖上會有很寬的 `numba/core/`。要看編譯以外的成本，用同一版程式再跑一次。
- `py-spy` 結束時可能印 `No child process`，不影響圖和報表。
- 圖只用來找該查的函式。取樣會影響速度，比較秒數要用沒加 `--flame` 的 Run。

## Routing telemetry analysis

給 [`analyze_routing_telemetry.py`](analyze_routing_telemetry.py) 一個或多個 JSONL 檔案或目錄。工具合併所有輸入，不按 commit、dirty、或路徑推定的 simulator 篩選。要分環境統計，從錄製時就用不同 `numerics.telemetry.directory`，再逐目錄執行。

報表列 family、邏輯 rows、cache hits、prepare/apply thread CPU 與估計偏差。`dp54_rows`、`dop853_rows` 是用 DP5(4) 與 DOP853 積分的端點數；舊紀錄沒有這兩欄，不計入總和，全部沒有時是 null。`guard_failed_by_family` 與 `guard_unchecked_by_family` 分開彙整；null 不算已檢查，沒有任何可用列時總數也是 null。`wall_by_complete` 分正常返回、拋錯與未知。正常返回可含 Stop 的部分結果。只有總牆鐘、compile、evolve、readout 四欄都存在且為數字，才計入該組牆鐘。`remainder_s` 是總牆鐘扣這三段，所以含建物理模型與 materialize；附加的 materialize 列不算 acquire。壞列印檔名與行號後略過。

## Simulator capture inspection

給 [`inspect_simulator_capture.py`](inspect_simulator_capture.py) 一份 capture 或目錄，搭配 `--telemetry-directory "$telemetry"` 指出對應的紀錄目錄。省略 capture 時用 [Evolution 的 capture 目錄](../lib/zcu_tools/simulate/evolution/README.md#capture-persistence)；若是舊容器，看[格式相容範圍](../docs/storage-format-history/2026-12-19-simulator-physical-v4.md)。

JSON 分列 caller 和 worker 選路。`unchecked` 是略過檢查，不是通過；`停在deferred` 是已延後但沒有 worker 結果；prefix adopter 顯示沿用的 representative，不算另一次演化。Guard 計數是整次 evolve 的，會在該次各 batch 重複，不能加總 batch。以 `capture_file` basename 配對唯一 telemetry 列；沒有才報未配對，多列會失敗。Acquire 中途拋錯時，沒跑到的階段沒有時間：報表照列量到的時間，缺的與 `remainder_s` 都是 null。`remainder_s` 與 routing analyzer 一樣只扣三段。

每個 batch 照列錄製時的精度預算、允許的 family 和版本。選路與 guard 都是錄製時的，不重算。沒有獨立參考解，不提供精度誤差。

```bash
uv run --directory . --no-sync -- python tools/inspect_simulator_capture.py \
  "$capture" --telemetry-directory "$telemetry"
```
