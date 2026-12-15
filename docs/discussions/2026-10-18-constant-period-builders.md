---
date: 2026-10-18
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-dyson-input-reuse.md
  - docs/discussions/2026-10-18-shaped-period-and-gates.md
  - lib/zcu_tools/simulate/evolution/README.md
basis:
  - "repo main@f152eff67：研究整理的截止版本"
  - "repo@058963f1a、b0cb487f3、12f9e96a3：Padé、continuation 與 Sambe 研究基線"
  - "repo@956c86ddb：constant Sambe 正式比較基線"
---

# 常數 tone 的週期準備：從積分到 Sambe

## 結論

截至 `f152eff67`，低載頻的週期準備先後採用 compiled DOP853、adaptive CF4 與 Padé7，並加入 gain anchors 和按 key 選用的 constant Sambe。這幾輪省下的工作不同，不能把各輪降幅相乘。L7strong 的載頻 continuation 共 1103 次嘗試都沒有通過檢查；gain 的研究則留下了可重現且受記憶體限制的版本。依 worker 而變的 trajectories 和較密的 anchors 曾使 CPU 或 RSS 超標；這些失敗限制了後來的 workspace 設計。

這裡的取捨屬於當時的實作與量測。要查後續 kernel 的適用條件，見 [Evolution kernel 表的 `floquet_period` 列](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)；後來的窄頻常數 CF4 重用見 [後來的 CF4 載頻 anchors、驗證與退路](../../lib/zcu_tools/simulate/evolution/README.md#facts-and-algorithm-groups)，不是本次 1103 次全敗的原型。

## 低載頻不等於好積分

週期 builder 仍要解析高能階的相位：50 MHz 模型保留 16 能階，`H0` 譜寬約 7.99 GHz。L7strong 是 49.991 MHz 模型的強驅動頻譜，L8 是同模型的 Rabi gain 掃描。較早的 L1–L6 用另一個模型；實算躍遷 581.742664 MHz，並未刻意調成 400 MHz。L1–L3、L5 在 `dcdc02353`，L4、L6 在 `a5ffa6135`，每場景只以兩 workers 量一次完整 acquire，均完成且沒有 exceedances。分類只占 0.004–0.48%，值得研究的是強 T6 與 shaped build。原摘要沒列逐 run 的負載干擾標記；這批也不是加速的成對證據。

在 `a5ffa6135` 的 50 MHz coverage audit，單 row 的 T6 prepare wall 為 99.170 秒，direct wall 為 1.257 秒，population 差 `1.63e-7`。另一個弱驅動頻譜的 population 雖只差 `2.34e-9`，譜線卻被抹平，peak 偏了 5.72 個格距。小的絕對誤差不能代替譜特徵驗收。這是單 row 診斷，不是完整掃描的交錯速度驗收，沒有逐 pair 的其他程序負載占比。[T6 後來的兩路比較](2026-11-14-t6-direct-strategy.md#問題單次-channel-建置不值得高重用呢)交代舊 channel 的建置單位，那是不同的量測。

## 先降低每次積分的成本

- **Compiled DOP853。** 當時低頻門檻為 0.3 GHz。低頻路徑先把 SciPy callback 換成 native dense polynomial，再融合 stage buffers（實作 `1980cca65`、`bf56fb006`）。L2 的 prepare thread CPU 依序為 18.045、5.968、3.960 秒。同 process 交錯、兩 workers、native threads=1，只比較 prepare 階段；原報告沒列各 pair 的其他程序負載占比。
- **Strang。** 實作 `cda550a6c` 試了 0.03 GHz 門檻與 `m ≤ 4` 的分段。L7、L8 避開 T6，完整尺寸卻仍外推為 165、25.5 秒，未達 60、5 秒。外推不算通過驗收。這一輪沒有另加 T6／DOP 的成本分支。
- **Adaptive CF4。** 實作 `8babdf75e` 把 `m` 的上限擴到 64，`≥ 1 GHz` 仍用 DOP builder。294 MHz 的 201 點 length 掃描實測 1.967 秒，強驅動 10 µs 的 2001 點頻譜為 43.825 秒。L8 中位數為 6.788 秒，不能以首次的 4.887 秒宣稱通過 5 秒門檻。Strang 與 CF4 都在同 process 用兩 workers 交錯，暖機後清 prepare cache；沒有逐 pair 的干擾比，不能當獨占吞吐量或跨輪相除。
- **Padé7。** 以 `058963f1a` 為基線，prototype 將 CF4 每步兩次 Hermitian exponential 的 eigendecomposition 改成縮放後的 `[7/7]` Padé，用矩陣乘法、linear solve 與平方求值。Grid、refinement、九個 endpoints 的比較及 dissipative split 照舊。兩 workers、native threads=1、完整目標暖機後清 cache，獨立 process 的乾淨配對中，L7strong（2001 點）完整 acquire 從 31.539 降至 20.670 秒，L8（201 點）從 5.851 降至 3.961 秒。較早的 Padé9 只省 17.61%、12.65%，比 Padé7 慢，因此未保留第二套；Padé7 也不保證所有輸入都省三成。

## Gain continuation 有效，carrier continuation 無效

在 `b0cb487f3` 基線上的原型，L8 的最後一組 cold-preparation 配對，完整 acquire 從 3.087 降到 2.215 秒（28.3%）；那是一組，不是中位數。重建相位與積分仍貴，`H0` interaction-picture DOP853 並非主要收益。同一原型的 L7strong 從 17.154 升到 19.195 秒（慢 11.9%）。即使先拿掉 `H0` phase、使用 normalized-phase nodes，1103 次 carrier continuation 仍都未通過原檢查。相鄰載頻可能平滑，不代表值得付預測和驗證成本。因此只保留 gain 方向，未直接採用整份原型。

正式版（實作 `000fabbcb`，收整為 `956c86ddb`）排序整組不同的 gain，每隔 24 個及兩端建一個 anchor。其餘在 interaction picture 插值，照跑原 coarse grid 及八相位 defect check；失敗就重用 coarse grid 回到原 refinement。那是校準過的收斂檢查，不是嚴格插值誤差界。

L8 的正式 201 點比較在 CPU 0／1 交錯配對。兩 workers 的 wall 從 3.207 降到 2.193 秒，RSS 增 8.7%，距 10% 上限剩 1.3 個百分點。六 workers 的 acquire CPU 比為 0.641，RSS 增 5.7%；affinity 仍只有 CPU 0／1，不是六核心吞吐量。以 1、2、6 workers 和不同 chunks 產生的 197 張 tables 與 populations 逐位相等，workspace 上限與峰值皆為 15.67 MB。

## 按 key 比 Sambe 與 CF4 的成本

在 `12f9e96a3` 基線的 study，L7strong（2001 點）從 17.861 降到 3.788 秒。這組兩 workers、獨立 process 的配對在完整目標暖機後清了 prepare cache，其他程序負載占比為 2.58%、2.00%。1107 個 keys 全用 cutoff=3，即 112×112 的 Hermitian Sambe matrix；一次 eigensolve 就提供整週期與週期內 endpoints，不插值 eigenvectors。原型在九個 endpoints 比相鄰 harmonic cutoffs 的最大 Frobenius defect，沿用 `min(1e-4, budget×0.1)`，並非全時間的 operator bound。高 gain 的 L8 要 cutoff=4。

正式版按 key 比 CF4 的步數估計與 Sambe 的矩陣成本。Sambe 候選及其 CF4 fallbacks 不進 gain-anchor plan，免付兩套準備費。相對 `956c86ddb` 的 L7strong 乾淨配對為 18.357 → 4.220 秒，1107 次 builds、沒有 fallback，其他程序負載占比為 3.35%、2.53%。這不是前一組 prototype 配對。其他可用配對仍有干擾，雖然兩側占比相差不超過五個百分點；L8 耗時比為 0.502，F4 為 1.006，不能都算乾淨收益。當輪 36 場景的 routing 與基線相同。

## 被否決的選項與理由

- **更密的 gain anchors 或固定 trajectories。** Spacing=16 的 CF4 工作最少，但 RSS 超標。第一版 fixed trajectories 雖逐位不變，六 workers 時 CPU 為基線 2.04 倍、RSS 增 33%；當時的 stride 只適合兩 workers。
- **替 F4 的常數 period 加 physical-U carrier workspace。** Sambe 每 key 約 5 ms，比原 DOP853 的約 3.1 ms 慢。加 workspace 後首組兩 workers 看似省 30.9%，但基線受干擾；對稱重跑慢 10.4%，六 workers 慢 9.8%。這無法證明達到 20% 的候選門檻。
- **放鬆精度守門。** 上述收益不靠放寬 error budget，也不靠略過 polar、split 或 convergence checks。

## 沒有再做的量測

`f4309632f` 以兩 workers 重掃 34 個原尺寸場景，普通 `period_table` 的 routing、prepare share 與 apply share 都是零。原用普通 table 的四案已走 shaped Sambe，沒有場景達到繼續做 adaptive counts 所需的 prepare CPU share `≥25%`。研究依停止條件結束，沒有原型或新舊配對。這只說明當時場景的優先級，不代表合法輸入不可能到達該 family，也未驗證 workspace 跨 evolve 的壽命。

## 依據

量測分為 prepare CPU、evolve wall、完整 acquire wall 與外推，不能跨版本當作同一組比較。原始工作檔未入庫；本文沒有記未入庫原型或所有重跑的精確量測 commit。要了解何時週期法比 distinct-input contraction 便宜，見 [Dyson input reuse 的比較](2026-10-18-dyson-input-reuse.md)；[shaped 研究的 carrier 插值](2026-10-18-shaped-period-and-gates.md)是另一套 workspace，不能與本篇否決的 constant 原型混用。
