---
date: 2026-10-16
status: active
superseded_by: null
related:
  - docs/discussions/2026-10-18-dyson-input-reuse.md
  - docs/discussions/2026-10-18-constant-period-builders.md
  - docs/discussions/2026-10-18-shaped-period-and-gates.md
  - docs/discussions/2026-10-18-two-tone-floquet.md
  - docs/discussions/2026-10-18-direct-integration.md
  - docs/discussions/2026-10-18-readout-discrete-sums.md
  - docs/discussions/2026-10-18-planner-evidence-and-overhead.md
  - docs/adr/draft/simulation-environments.md
  - docs/discussions/2026-10-15-offline-propagator-library.md
basis:
  - "repo@e7f32506c：prototype 量測用的 measure-simulation-environment 06 lane commit"
  - "repo@0130b613c：撰寫時的 main HEAD"
  - "本機：8 核 CPU，與其他 agent 共用；Intel Arc OpenCL（FP64）；Python 3.13.11、NumPy 2.4.6、SciPy 1.17.1、Numba 0.65.1、OpenBLAS 0.3.31、pyopencl 2026.1.4"
---

# FTF 模擬加速：統計抽樣、分段分派與快取

## 結論

2026-10-16，使用者同意 FTF 以快速算法作預設，把不變的每點演化從 reps 和 rounds 的重複工作中移出，再按統計生成 shots 的結果。序列採 runtime 分段分派與可重用的傳播子，刪除[不能服務含耗散請求的離線 U 表](2026-10-15-offline-propagator-library.md)和按輸入 density 命中的 exact record。第一批選 Numba，不做 GPU、Rust 或 process pool。使用者採用了規劃，也明確要求先別開工。

原案的動態 ready queue 同日改為依 kernel 的 A 階段先算傳播子及波次排程。後來又調整了固定重用門檻、RWA 的位置及 prepare／replay 的做法；下文是早期比較，不是現行決策圖。當時要求把快速算法、離線表移除與重算式 replay 寫入 ADR。[模擬環境草稿〈分段引擎與 debug capture〉](../adr/draft/simulation-environments.md#分段引擎與-debug-capture)記錄如何接替早期 prepare／replay，[Evolution README〈Decision graph〉](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)可查現行路由。

<a id="問題"></a>

## 慢在重複工作

使用者回報 Twotone flux-dependent spectrum 慢，要求先調查和試作。`e7f32506c` 的 128 ns 基準點約 2.9 秒，演化約 18 秒／µs、讀出約 3 秒／µs。放開 `max_step` 幾乎不減步數；lab frame 的 H0 頻寬約 7.7 GHz，coherence 振盪使 DOP853 的容差把步長壓到約 0.019 ns。Frontend 又逐 shot 解譯 timeline，每 execution 約 73 µs；當時記為只建 timeline 估約 12.5 小時，卻沒記這筆外推用了多少 execution。使用者提供的上限是 301 flux × 2,001 freq、1,000 reps × 100 rounds；若全部相乘，建 timeline 約 1,221 小時，不能把兩者當同一口徑。

若只加速物理、仍做重複工作，同規模外推約 8.1 天，含逐 shot 抽樣約 146 h、grouping 約 23 h、逐 round 重算物理約 20 h。每格只演化一次再統計抽樣，外推為 13 分鐘至 2 小時，差別在逐 execution 的 bookkeeping 能否移除。兩者不是全表實測。使用者要求把試作縮成小規模、每項一次、重用 baseline，獨立項目分開並行，不反覆跑舊路徑。

## 當時的精度和 compact acquire

最初把 population 誤差上限設為 `1e-3`，因為低於 `1e4` shots 的 shot noise。使用者要求把約 10 µs 實驗中的累積算進去，並接受最終 readout-basis population 誤差 `≤ 1e-2`。Ramsey 之類的實驗會把 coherence 誤差轉成 population 誤差，因此提案也對最低四態間的 `|Δρij|` 使用同一門檻。

使用者提議一個 acquire 不重複解譯 timeline，按點批次演化初態。具體方案是每個 sweep 點只解譯並演化一次，reps 和 rounds 重用演化結果。每個 `(round, 點)` 只做一次統計：用 multinomial 抽各投影結果的 shot 數，再對總和加 `Gaussian(0, reps·Σ)` 接收雜訊。只把平均值加接收雜訊會少投影雜訊，讓 SNR 比實機好。這個工作負載最後只用平均值，逐 shot 抽樣卻仍要花數小時。使用者也同意按需延後生成 raw，與 averaged 共用一次隨機實現。為了與實機 `get_raw` 相同，raw 保留 `int64`，用來產生平均結果的總和計入取整變異 `reps/12`，不改 `float64`。使用者區分 reps 內的獨立 timeline 和外層重複；若同一點的 timeline 隨 rep 變，方案直接報錯，不為這種少見情況再維護一條逐 shot 的慢路徑。

整合原型同輸入 1 flux × 6 freq 由 129.2 秒降到 0.25 秒；3 flux × 201 freq 全優化約 3.2 秒；誤差均 `≤ 1e-3`。向量化抽樣每個 flux 的 201 freq × 2 rounds 約 0.37 ms。下列原型實測也以 `e7f32506c` 為 lane 基準，原始 P1–P13 報告未入庫，本文沒有記各次追加原型的工作樹或完整參數。

## 先做哪些數值路徑

| 試作 | 當時證據與取捨 |
| --- | --- |
| 讀出 response 快取、constant readout 的 `expm` | response 快 115–541 倍，採用。單做跨 round 重用收益低，因預設環境已注入 library；整合到 compact acquire。 |
| Dense superoperator RHS、同 flux 多 freq 批次 DOP853 | 各為舊路徑速度的 0.44–0.52 和 1.03–1.05 倍，未採用。 |
| Interaction picture、四階 Magnus | 前者快 1.08–1.40 倍，但 U0 共軛後仍有 Bohr 相位、步數只少三至四成且 population 誤差上升。Liouville space 的 Magnus 中，H0 頻寬與時變 ΔH 形成巢狀 commutator，要把步長壓至 0.03 ns，較舊路徑慢。都未採用。 |
| H 仿射分解、每 interval 設一次 bath | flux 路徑快 4.5–4.8 倍，density 差 `≤ 5e-14`，排第二批。 |
| 解析靜態傳播子、週期傳播子 | 靜態 idle 快 97 倍。週期路徑快 13–1,172 倍，10 µs 仍合格，強 drive 每週期要 8 步。約 0.2–0.3 秒／像素，不隨 pulse 長度增加；Numba DOP853 隨長度增加。使用者需要 amplitude／length Rabi 的強驅動，故提早到第一批。 |
| Flux 值量化 | 快 30–79 倍，跨點命中 87–91%，排第二批。 |
| 二階 Dyson 和 reduced RWA | 弱驅動 spectroscopy，每 flux 的 2,001 freq 約 1.9 秒，95 個驗證點通過；當時列為 twotone 的主路徑，排第一批。 |

一階低通的 flux tail 不會精確歸零，妨礙固定生成元的分段。使用者選以 flux 絕對值截尾，不用 `k·τ`，仍以好實作和算得快為衡量標準。使用者也要求 flux 值一律量化、不設開關。方案比較格距 `3e-3 Φ₀` 和 `1e-3 Φ₀`，最大 phase 誤差分別 `3.9e-3`、`7.7e-4`，對 `1e-2` 約有 2.5、13 倍餘量，採較細格距讓多 pulse 有餘裕。時間 sample-and-hold 可能引入 GHz 級非絕熱假象；flux 軸插值有 avoided crossing 附近 eigenvector 的 gauge 與排序風險，而每個 flux 預算只要數十 ms；3D flux 全表估 750 PB，改為按需快取。

模型的溫度、電容及電感 Q、quasiparticle 比例、flux noise、coupler 線路阻抗、腔 κ 與熱占據數決定耗散輸入。速率還取決於躍遷頻率、矩陣元、噪聲譜，隨 flux 改變。當時 FTF 在 H0 eigenbasis 的 secular jump 是 `|i⟩⟨j|`，dephasing 為對角，active 簡併直接報錯。方案由模型提供 rate matrix、coherence 衰減和 eigenbasis，缺 secular 形式即在入口報錯，不在 runtime 驗後退回原 Evolution。拆 population 轉移與逐元素 coherence 衰減可避開 256×256 dense matvec；隨機 ρ 對照殘差是 `3e-18`。

## 為什麼第一批不用 GPU、Rust 或 process pool

原型在共享 8 核主機、負載約 3–5，每項只跑一次，加速比取同 process 前後。Dyson 的 2,001 freq：NumPy 單 thread 1.37 秒、四 thread pool 0.94 秒（1.47 倍）、Numba `prange` 六 thread 0.40 秒（3.47 倍）、OpenCL 0.26 秒（5.40 倍）、Rust rayon 四 thread 0.52 秒（約 2.6 倍）。退回路徑單個 128 ns 點：原 Evolution 5.58 秒、secular dissipator 加 NumPy RHS 2.91 秒（1.92 倍）、全 Numba DOP853 1.01 秒（5.50 倍）。誤差均 `≤ 1e-13`；編譯改累加順序所以不與 NumPy 逐位元同，但同一後端不同 thread 數相同。使用者同意不保留 NumPy 後端：差至 `1e-15` 對實驗沒有影響，卻要維護第二份 kernel。

Rust 在兩個受測 kernel 都沒勝 Numba，還得維護另一份數值 kernel 和 native 建置鏈。256×256 小矩陣的多 thread BLAS 或 GPU 批次 matmul 沒勝出。8 個像素的 process pool 試作，4 workers 快 3.05 倍、6 workers 快 2.96 倍；退回比例未明，使用者採 Numba 加 compact acquire，第一批只開一層平行，先量實際的退回像素再決定是否加 process pool。Gaussian、DRAG 等非 constant 強驅動沒有週期路徑，使用者為 amplitude Rabi 選沿退回點 `prange`。12 點 Gaussian sweep 六 thread 快 3.5 倍，101 點外推約 44 秒；Gaussian 與 DRAG 誤差 `≤ 1e-13`，不同 thread 數逐位元相同。首次 JIT 約 12 秒，不能讓 GUI 同步等待。

同日比較認為只有 Dyson 的 OpenCL 值得另試，對 Numba 約快 1.5 倍。先保留數值陣列進出的接縫，不用在第一批導入 GPU；批次 expm、gate 建表、DOP853 未見好處。`client` extra 已有 joblib，可留給無法 Numba 化的 SciPy expm、模型／bath 建立或 Floquet prepare。對 Numba kernel，pool 與 `prange` 速度相當，但 pool 另有啟動及 pickle 成本；等第一批 profile 顯示 Python 或 SciPy 成為最大項才加。

## 多 gate 和兩 tone

離線 U 表和 exact density record 當時都是 `EvolutionLibrary` 的快取。Exact density record 把輸入 density 放進 key，序列中間態不同，命不中；有 compact acquire 和段快取後，只剩跨 process 重跑同一點的用途。Direct solve 又要 `fsync` 寫檔，退回點一多就是 I/O 瓶頸。離線 U 表只支援 closed、static plateau，含耗散的 FTF 不走它。支援耗散的替代案是 superoperator 表加振幅插值，每格大 256 倍，而固定 DC 已可用含耗散的懶建傳播子。使用者要求多 gate 優化，方案改按模型與段內容快取不依賴輸入態的 runtime 傳播子，private replay 在相同數值及 RNG 版本重算。

Gaussian 原型用 64 ns X90、128 ns X180、361.87 MHz carrier 對準主躍遷，粗調 gain 使 Ω/ω 偏大，較實機保守。有效相位連續，最近 bin 即使 K=256 也超 `1e-2`；Fourier 插值 K=8、16 誤差 `6.6e-7`、`1.6e-11`。完整 superoperator 的一個 64 ns gate 相位要 69–257 秒。閉系統 U 加 secular 耗散做一次 Strang，兩種 gate、K=16 合計 16.7 秒、約 140 KiB，故採此方案。命中比 Numba DOP853 快 2,500–8,000 倍；50 gate 從 58.9 秒變 1.4 ms，4 µs 序列的 population／low-four 誤差 `4.1e-4`／`2.9e-3`。誤差主要來自 Strang，不能靠增 K 修；長序列擬把 gate 再分 m 個 Strang 子段。400 條 RB、19–38 萬 gate，含建表外推約 22–27 秒，逐點 batch DOP853 外推約 20–40 小時，並非 RB 全表實測。

AC Stark 與 dual-tone reset 的兩個 carrier 當時視為沒有共同週期，不能直接套原週期傳播子或 Dyson。Trotter 交錯的每段依賴當下兩個 phase，dt 又須遠小於 carrier 週期，不能快取，預期不比直接積分快；使用者指出 0.1 MHz 頻率量化所需共同週期 10 µs 長於 pulse；stroboscopic interleave 加 probe phase 插值夠準，但計入單週期 superoperator 預算後只達嚴格解速度的 0.1–0.43 倍，K=3 有約 `1e-6` 的負 Choi eigenvalue。使用者同意納入 Floquet k=0 作法，先把 Stark tone 換為等效 H_F 與 micromotion，弱 probe 在 H_F 上演化。12 個參考點含 gain 1.2、失諧 8 MHz，最大誤差 `6.4e-5`、快 7–15 倍。AC Stark 21 gain × 201 freq 的單核成本記為 44–64 分鐘，嚴格解 5–11 小時；本文沒有記這兩組成本是如何取得的。在 H_F 上對 probe 做 Dyson 並批次向量化的速度和精度仍待補測；強 probe、激發初態的 dual-tone reset 在另驗通過前退回兩 tone DOP853。

## 從 ready queue 改成波次

使用者要以分派圖為後續修改算法的依據，並指出不只 freq，reps 內都可批次，段的位置不必同步。當時預設將 reps 內各 sweep 點按 kernel 和模型相容性合批，不依段的位置或順序。原圖在 pulse 起訖、flat-top ramp／平台交界、flux 變化及 readout 起點切段。段記錄模型與 secular 形式、起點和長度、flux 是否固定、tone 的 port、carrier、gain、包絡、起始相位、r、r₂、guard 及重用數。Readout 走快取與精確 `expm`；變 flux 在第二批前退回原 Evolution，之後量化子段再分派。零 tone 走靜態解析；單 tone constant 的原圖在弱驅動且有入口態時以 `r ≤ 0.1` 試 Dyson、`0.1 < r ≤ 0.2` 或 guard 觸發試 reduced RWA；其他走每週期 1／4／8 步、相位用 Fourier 插值的傳播子。`cosine`、`arb`、`ramp` 等成形段若重複，走 gate 快取；不重複走 DOP853。兩個 constant tone、有弱 probe 且過 guard 才走 Floquet；其餘或三個以上走合併 drive DOP853。傳播子作用到當前 density，狀態類直接吃入口 density；共用前綴只算一次，實際路徑寫 diagnostics。

原案對整批 acquire 中輸入態無關的內容去重並分批，可任意排序；對 Dyson、RWA、DOP853 則用 ready queue，須等同一 timeline 的入口態就緒。使用者提議把等初態的工作留到一起批次。改後規劃時去重計次，波數取各 timeline 的狀態類段數最大值。A 階段按 kernel 分批平行計算用至少兩次的傳播子，順序不限；每波先沿傳播子乘積到下一狀態類段，再把各 timeline 的段按 kernel 合批；最後推到終點接讀出和抽樣。Twotone、Gaussian amplitude Rabi、AC Stark 預期一波；constant Rabi、T1、Ramsey、echo、RB 預期零波。只用一次的傳播子在波次中建立，作用後即丟棄；若把 2,001 份約 1 MiB 的週期傳播子全存，約 2 GiB。個別 ready 就呼叫會減少 `prange` 和 Dyson 向量化效率，增加呼叫成本，而 acquire 本來整批交出。

逐 shot 解譯、分組、抽樣和逐 RHS 以 Python 組 H(t) 都是瓶頸。使用者要求 Python 迴圈不隨點數、段數乘點數、reps 或 rounds 增長，只隨模板、唯一內容、kernel 或波次增長。提案按模板以 NumPy 廣播，`np.unique` 去重、Numba 單 kernel 依段索引作用與連乘，組批和還原使用索引陣列。驗收擬在使用者規模另 profile Python，點數加倍不能讓這項也加倍。

## 當時未決與後續證據

第一批還包括 compact request、讀出、靜態與週期傳播子、依 flux 批次、統計抽樣、跨 round 重用及 Numba 退回。Gate 快取與 Floquet 已決定要做，尚未指定批次。舊 Evolution 在第二批 flux 量化後預計沒有呼叫端，是否保留當時未定。統籌者與開工時間由使用者決定。長序列當時還未驗。尚待驗的包括 Strang 子段數和 950 gate 累積、gate 建構重用門檻（當時粗估每種 6–11 秒，DOP853 每次 0.5–1 秒）、平頂週期成本交叉、avoided crossing 的分類和量化、DOP853 rejection、10 µs 強驅動及 flat-top 的連續 carrier phase。範例 YAML 的 gain 0–1.0 無 crossing，最小 gap 136 MHz，不代表一般情形。離線表與 record 須等原環境交付後才刪。

10-18 的[解析 Dyson](2026-10-18-dyson-input-reuse.md)比較 B2、共用前綴與 sparse scan；[constant builders](2026-10-18-constant-period-builders.md)比較 CF4、Padé7、Sambe 與 gain anchors；[shaped preparation](2026-10-18-shaped-period-and-gates.md)記成本交叉與窄 carrier 重用。[Two-tone Floquet](2026-10-18-two-tone-floquet.md)記 sideband 放行限制和 direct-first 交叉；[direct integration](2026-10-18-direct-integration.md)記 IP 與 gain grouping 撤回，[readout sums](2026-10-18-readout-discrete-sums.md)記 v6 離散樣本和。不要把這些算法收益再算成 [planner 的收益](2026-10-18-planner-evidence-and-overhead.md)，其 whole-acquire admission 曾敗於固定成本。這些後續研究也不是 `f152eff67` 的完整現行圖。
