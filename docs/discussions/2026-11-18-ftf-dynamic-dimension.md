---
date: 2026-11-18
status: active
superseded_by: null
related:
  - 2026-11-18-ftf-subspace-reduction.md
  - 2026-11-18-remove-private-replay.md
basis: main 1ae244996 與 integration 7b45c6a19（含 TimelineBatch.select_points）。原始量測工作檔未入庫，必要數字寫在正文。
---

# FTF 動態維度：以 `retained_levels` 為上限，用 pilot 選維度

## 結論

2026-11-18，使用者選擇預設啟用動態維度，將 `retained_levels` 從固定維度改成上限。當時方案由 FTF runtime 先在一條 timeline 做 pilot，划算才驗一次較小基底；Engine 不約化。這接替[由使用者手動改固定維度](2026-11-18-ftf-subspace-reduction.md)的做法，並未聲稱通過逐點 guard。

## 為什麼只做一次 pilot

原 GUI 預設 24 態，單 qubit／單 tone 掃描可用較少，CZ 等雙 qubit 序列卻需要它，使用者得手動來回改。由小到大逐個試會在太小時反覆演化，二分搜尋最壞也約需 log₂ 次；先樂觀地以小維度跑完整批，驗算失敗則全部白算，還會改 Engine 排程邊界。只看 `drop(k)` 也不夠：它只是補零後完整 density 差的下界。截斷會改變保留態的動力學，例如上層態帶來的 AC Stark 相移。[前次單 tone 比較](2026-11-18-ftf-subspace-reduction.md#單-tone-ftf-掃描)的相鄰維度估計已有超標實例。

當時限於至少 8 條 timeline、只有終點讀出、沒有早期 cavity drive 的 acquire，其他 acquire 照設定維度，結果不變。用上限基底解驅動最強的一條。從結果取 `drop(k)`，即前 k 態以外最大的 density 元素絕對值，找最小的 k 使它不超過半個 budget。只有預估其餘列省下的成本大於一次驗算，才在 k 態重算 pilot。完整 density 最大差在 budget 內才用 k；跳過或不過就用上限、不再試別的 k。估價是因正式量測看到某次 k 接近上限，單次驗算花上限解的 84%，待算只剩一輪；本文沒有記該筆的輸入與 commit。

原本為了[配合逐位 replay 的求解形狀](2026-11-18-remove-private-replay.md#問題)才考慮提高到 16 條。使用者否決提高門檻並丟掉 pilot 輸出，要求降低前置成本。原案讓 pilot 保留上限解，其餘列以所選 N 整批解，取能量最低前 N 態，補零回上限基底後讀出。當時帶 pilot 的 acquire 也以跨 acquire 的 preparation 保存 N，相同 acquire 不重做 pilot。即使沒有 herald，早期 cavity drive 也會讓 pilot 跨多段 evolve，當時未量成本或收益；若再支援 projective，還要定 history 權重、缺失 branch 和逐 branch density 誤差。

實作選擇由 `TimelineBatch.select_points` 切列，FTF 只選索引。自己重建 ragged flux schedule 和 waveform offsets 會漏接批次後續新增的 point-aligned 欄位。F1 與四個正式案例中，兩種切法的各欄、完整 density 與逐列 family 逐位相同，因此沿用切列前的正式耗時。

## 預算與落地門檻

當時比較兩個精度檔都開、只讓 fast 開、獨立開關預設關閉、或維持手改。使用者先選兩個精度檔都預設啟用，另否決用「有沒有 flux pulse」辨認寬窄預算，因為 CZ 也可走 charge line，模擬器不該知道用的是 FTF、單 F 還是其他硬體架構。精度由使用者宣告，未宣告用 FTF 預設 `1e-3`，未做精度檔切換。

使用者接受較快場景稍微變慢，換慢場景的大幅加速；特別同意 pilot 判定不降維時只記錄，演化 wall 超過基準 1.2 倍才回報。算法去留與驗收門檻交 designer 判斷。Designer 將 F1 的加速門檻從 1.3 倍改為 1.1 倍，因為 F1 單次約 150 ms，wall 受固定成本主導，CPU 時間約為原本的 1／2.8，而慢的雙 qubit 同時驅動已量到較大收益。

## 數字

Repo 依據為含 CPU DP5(4) 的 main `1ae244996` 與整合 `7b45c6a19`。正式量測以 main `1ae244996` 的 CPU DP5(4) 路徑為基準，用 7 workers、三組 ABBA 比演化階段 wall；原工作檔未入庫，本文沒有記各輪候選 SHA，雙 qubit 數字是較早一次正式量測。

| 場景 | 演化階段結果 |
| --- | --- |
| F1 gain 24 點 | 快 1.2025 倍。對 N=32 oracle 的完整 density 最大差 `2.69e-4`，低於該對照的 `2e-3`；四種掃描均選 N=12。 |
| 雙 qubit 同時驅動 24 點 | 快 2.49 倍。 |
| 判定不降維 | 慢為基準的 1.157 倍。 |
| 估價不回本，跳過驗算並保留上限 | 慢為基準的 1.117 倍。同 fixture 在加入估價前做了驗算但不過，該輪為基準的 1.46 倍。 |

F1 兩臂可辨識的 Joblib wall 約 14 ms，其中約 12–13 ms 是最後一個 job 完成後的 completion polling。診斷沒證實早先由 CPU 與 wall 推估的共同 50 ms 固定成本。Polling 影響所有多 worker evolve，這次未處理。驗算不過的分支只用合成 density 驗，未有真實場景觸發的證據。非 pilot 點和後續 DC 仍靠 pilot 代表，未發現超標但沒有逐點保證。

查現行[維度選擇](../../lib/zcu_tools/simulators/ftf/environment/README.md#dimension-selection)、[telemetry 欄位](../../lib/zcu_tools/simulators/ftf/environment/README.md#routing-telemetry)與[重用邊界](../../lib/zcu_tools/simulators/ftf/environment/README.md#preparation-reuse)。當時的分工記於舊 `docs/adr/draft/simulation-environments.md`〈分段引擎與 debug capture〉。現行診斷分工見 [ADR-0097〈Debug 接線〉](../adr/0097-simulation-environment.md#debug-接線)。
