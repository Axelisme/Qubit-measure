**讀者：** framework-dev、agent。新增或修理演化 family，查選路、數值放行及產品的持有者。

# Evolution kernels

從[選路圖](#選路圖)查哪個 dispatch 提出候選，再查 [family 的適用域與放行](#family-適用域與放行)。要改建構或播放，先看[內部接縫](#內部接縫)和 [WorkPlan 壽命](#workplan-與準備壽命)。只呼叫 Engine 時，從 [Evolution 公開入口](../README.md#public-entry-points)開始，不匯入本目錄的 kernel class。

[ADR-0078](../../../../../docs/adr/0078-evolution-module-boundary.md)管派送、guard 與共用算法；[ADR-0096](../../../../../docs/adr/0096-simulation-validation.md)管精度、效能驗證與 family 去留。[浴遷移紀錄](../../../../../docs/adr/draft/evolution-routing-and-bath.md)記完成範圍及排除項。

## 選路圖

1. [`_planning`](../_planning.py)按 drive、flux、plateau 和明示邊界切段。[同載波合併](../_carrier_fold.py)在每列先比帶符號 carrier。整群的 pulse 起點、長度與原生 `sample_ns` 網格必須相同，包絡只可差一個複數常數，不重採樣。Sampled 包絡以最大絕對實部或虛部的樣本定比例，對放大後的複數樣本逐項比，relative tolerance 為八倍 float64 epsilon，absolute tolerance 為零。零樣本不能藏真實的 drive。符合才折疊；任一不符就保留整群。折疊用第一條非零縮放量的線為基準。同參考時刻直接減相位，異參考時刻先精確求時間差。相對係數決定虛擬 I/Q 運算子與配方身分，列上的共同相位決定播放；原 tracks 與 capture 仍保留完整輸入。
2. [`_dispatch`](../_dispatch.py)從切好的幾何、已知輸入與完整 acquire 的準備鍵用量提出候選，不讀實驗名稱。`families` 過濾折疊後的候選。白名單不改 guard 或用量；被成本捷徑擱置的允許 family，仍可在最後一輪嘗試。Prefix 用 CPU。單音平頂與成形報價從同一份 acquire inventory 取得獨立執行列：每個前綴只計代表，後綴排除已採用前綴的副本。各 Schedule 分開計價，worker 借用 caller 分母。
3. 先判前置條件，再判精度。Kernel 把僅精度遭拒而仍可執行的列另行回報，讓 classifier 暫記首次的可執行退路。用盡候選是否可照跑及哪些失敗不能重選，見 [ADR-0078〈前置條件、guard 與數值失敗〉](../../../../../docs/adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)，診斷見 [Evolution 的失敗契約](../README.md#accuracy-failures-and-lifecycle)。
4. Floquet 若要等 live density，先發 provisional plan。Worker 在該列起點完成檢查。若拒收，density 保持原值，以原 acquire 順序重選剩餘允許候選再推進；不拆鄰列已排出的 chain。[`direct_plans`](../_dop853_dispatch.py)在整份已分類表或 worker 的完整 timeline 上組 chain。同一 timeline、同一 direct family 的相鄰列首尾相接才串鏈。Live 拒收後才選的 DOP853 列不入現有 chain；以自己的末態交還 timeline 的下一列。

| 該改哪一種候選的成本 | Dispatch owner |
| --- | --- |
| 低載波與 DC | [`_slow_dispatch` 的耗散 DC 報價](../_slow_dispatch.py)。非零或無浴 DC 先試 `slow_envelope`。耗散 DC 以 [`SlowEnvelopeKernel` 的 prepare key](slow_envelope.py)比對整段輸入，按同一 acquire 的相同鍵用量攤 M⁶ 的 channel build，再加 M⁴ 的 apply，和 `dop853` 比。 |
| 單音 plateau | [`_plateau_dispatch`](../_plateau_dispatch.py)在 `families is None`、16–32 能階、8–1000 ns 時，所有 plateau 頻率都按準備和播放成本比較 `dyson`、`single_tone_rwa`、`floquet_period` 和 direct `t6`。各 Schedule 的同鍵列攤準備費；起相不分 Floquet 週期鍵。Dyson 收縮按模型鍵、port 和共用輸入分組；非零段首須有已解析的前綴，不能只憑先前沒有 drive。先假設全組能分攤。更便宜的候選通過 guard 才能排除 Dyson。若 Dyson 仍有機會，檢查它的 guard，每次排除拒收或改選其他算法的列後重算，直到分母不再變。白名單與校準範圍外沿用原順序和 guard，`t6` 放最後。逐段 pin 保持原指令。 |
| 成形單音 | [`_shaped_dispatch`](../_shaped_dispatch.py)先在 caller 比 [`single_tone_gate` 的冷價](#成形單音)，可能略過報價試算。只有 gate 報價搶先時才先試 gate，再排其餘候選，worker 借用此順序。通常先試 `shaped_sambe`，再按成本排 `period_table`／`dop853`。預設選路中，同一 band 內能搶先試表的短、平滑實包絡列，只有省下的 Sambe 準備費能付清整張表及額外播放成本時，才先試 `period_table`；拒收仍試 Sambe。已選 gate 和明示非 Sambe 的列不算 Sambe 用戶；只要同頻譜仍有可能用 Sambe 的列，就不拿它的準備費補貼建表。若先試 Sambe 且下一步的 table 可跨 timeline 共用，先解 Sambe guard；只為共用頻譜而同批的拒收鍵仍可由 worker 處理。 |
| 雙音 Floquet | [`quote_two_tone` 與 `price_state_bound` 的報價公式](../_two_tone_dispatch.py)。放行不是成本函式的責任，見[雙音 Floquet guard](#雙音-floquet)。[ADR-0078 的建 frame 前比較](../../../../../docs/adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)用完整 acquire 的同鍵用量攤 frame／probe-bin 冷成本；只有初報價的準備項加安全邊際，不能拿來計 CPU 秒。此預篩只用於沒白名單、沒逐段指令的預設候選；冷報價不保證建完 frame 仍能放行。 |
| 常數雙音、gate 或 sampled RWA 單獨出價 | [`_multitone_dispatch`](../_multitone_dispatch.py)按 gate key 攤 30 個 endpoint nodes 和 Fourier fit，另計各列工作及播放，無固定次數門檻。常數 pair RWA 的冷價、gate 和 [`_sampled_rwa_dispatch`](../_sampled_rwa_dispatch.py)的 spot 價都只用本次 evolve 的用量。探針積分用固定 DOP853；直接播放的替代路徑按生產 tableau 估價。 |
| 成形雙音 gate 和 RWA 同時可用 | [`_shared_multitone_dispatch` 的群價、gate 重核及 `_prefix_gpu_groups`](../_shared_multitone_dispatch.py)按群比總 CPU 秒，不除以 worker 數。原路由可用 common frame 時取其價格，否則取允許的 direct 路徑，均排除 gate／sampled RWA。RWA 計抽查及整群播放。若整群原路由都是時間線首段的獨立 CPU 直接積分，且輸入符合下述端點共用條件，整群只報一次直接積分，均攤到各列。若有後段，須已確定不接續直接積分。後段選路可能拆開 direct chain，因此按當下仍可用 OpenCL 的列判斷。每條時間線先跑完前面的 CPU 工作，才交出第一列可用 OpenCL 的直接解。若這些列都已確定且不會串鏈，先按整個首波比價。即使單看本群是 GPU 較快，加入指定列後可能多出一批，改由 CPU 勝出。此時報價不自檢裝置。仍可能走 GPU、群不完整或同鍵使用者在本次競價範圍外時，維持逐列報價。本輪已選定解法的指定列不算範圍外。gate 對各鍵與原路由取低價並攤建構，分母可含群外使用者。抽查完成後用剩餘用量重核 gate：付得起的 key 才建；其餘走原路由，若無 key 付得起且 RWA 仍有價格優勢可試 RWA。原 GPU wave 以未定鄰段當 direct 判斷。若 GPU 勝出，不以 gate 的 CPU 秒比 GPU 牆鐘，走原本 RWA／common frame／GPU 比較。鄰段後來改選時，只重查是否能折價，不重開原本的 GPU 競價。CPU prefix 報價只略過和 prefix 共用候選 gate key、所有成員在 suffix 且能在未定鄰列視同 direct 時仍獨立勝出的 GPU 群；其餘維持原用量。查具體報價需用完整幾何與同鍵用量，不能由單列估。 |
| Full-drive gate 與 CPU direct 比價 | [`_multitone_dispatch`](../_multitone_dispatch.py)只對 direct 競品用 25 ns 以內 0.0891、100 ns 起 0.412 的係數，中間線性；不改 gate、RWA spot 或 solver。[定價討論](../../../../../docs/discussions/2026-11-18-gate-direct-duration-price.md)記校準口徑。 |

## Family 適用域與放行

Tone 數以[折疊後](#選路圖)為準。`B` 是逐段 `budget`、`d` 是 ns 時長、`T` 是載波週期，`m` 是週期內子步數、`n` 是 gate 段數。其他指標從各 family 連結的 docstring 查；RWA／common frame 的指標可用 [公開 guard 診斷](../README.md#dispatch-inspection)逐列核對。列在表中的 family 只是候選，不一定是每列的最快路徑。限縮或明示 family 不會讓前置條件失效。

| 列的物理域 | 可用 family（適用條件見下文） |
| --- | --- |
| `idle`，固定 flux 無 tone | `t4` |
| `adiabatic`，無 tone 的 flux motion | `adiabatic_map` |
| `flux`，有 tone 的 flux motion | `flux_dop853` |
| `slow`，固定 flux 單恆幅 tone，載波絕對值 < 30 MHz | `slow_envelope`、`dop853` |
| `plateau`，固定 flux 單恆幅 tone，載波絕對值 ≥ 30 MHz | `dyson`、`single_tone_rwa`、`floquet_period`、direct `t6` |
| `shaped`，固定 flux 單 sampled tone | `single_tone_gate`、`shaped_sambe`、`period_table`、末選 `dop853` |
| `two`，固定 flux 雙恆幅 tone | `common_frame`、`multitone_rwa`、`floquet`、末選 `dop853` |
| `multiple`，固定 flux 雙 tone 至少一個 sampled，或至少三音 | 前者可用 `common_frame`、`multitone_gate`、`multitone_rwa`。`dop853` 也可處理更多 tone。 |
| `full_loss`，完整 collapse operators | `dop853`，固定 flux、無 waveform，CPU 專用 |

### 等待、flux 與慢載波

- [`T4`](t4.py)只收無 tone。布居用精確 semigroup；相干與 H0 相位、衰減和轉移一併計算。用實際輸入能把省略轉移的上界壓至 `0.01B` 時才只套衰減與相位。
- [`AdiabaticMapKernel`](adiabatic_map.py)要求無 tone、有 waveform samples。布居按量化的列 bath 弛豫；相干在連續 eigenbasis 帶動力學和幾何相位。每個 knot interval 從 4 倍增到 4096 nodes，複數相位因子變化須 ≤ `B/10`；overlap < 0.25 再細分。達不到則數值失敗，不檢驗非絕熱躍遷、交叉或簡併。連續列間 scheduler 保留實際端點基底，轉其他族時才轉量化基底。
- [`FluxDOP853Kernel`](flux_dop853.py)要求有 tone、有 waveform samples。積分完整 `H(flux(t))`，每列以固定量化浴基底套用 ODE，沒有 midpoint 凍結。停點及局部容差同 direct solver。
- [`SlowEnvelopeKernel`](slow_envelope.py)要求單個恆幅 tone，`|f| < 0.03 GHz`，不依 `B` 自動調精度。有浴非零載波在兩個 secular 浴半步之間保留步內載波相位。步數取 `ModelSource.slow_envelope_segments_per_period` 設定的載波下限（預設每週期 20）與群組浴分裂下限的較大值，不按 midpoint 曲率加步。準備時計算最多 32 步一批的 midpoint 與相位修正 Hermitian 指數，仍逐步依原順序夾浴半步。無浴非零載波只按載波細分，使用 midpoint unitary。耗散 DC 直接取常數 Lindblad channel，不分浴半步；無浴 DC 只做一次 unitary。舊的 `1e-2` 是布居校準預算，不是 full-density 驗收。

### 恆幅單音

**比價依據。** 使用者 2026-12-24 裁定，所有頻率先比價，Dyson 只向實際使用者分攤建表費。direct `t6` 也參與比價。[移除 channel 的討論](../../../../../docs/discussions/2026-11-15-t6-channel-removal.md)不限定現在的次序。

[單音報價](../_plateau_dispatch.py)估算單 worker 暖跑的 CPU 毫秒，含 guard、準備、綁定與播放。校準取 41724144f 的 FTF 24 態相位掃描八個單用輸入，以及同模型單 port 的弱場掃頻。分別強制合格算法，單點取交錯重測中位數，掃頻量整批再按用量分攤。Dyson 在段首能量基底區分對角與相干輸入。建表費和維度縮放是估值，不是精度門檻。週期鍵不含播放時長，CF4 的建表實作按維度選，不改 8–1000 ns 以外的選路。

- [`DysonKernel`](dyson.py)的 docstring 列固定 flux、單恆幅 tone 的 `r ≤ 0.1` 播放前置條件，以及 `r`／`r2`／`B2` 與剪枝預算。`B2` 用已知輸入或任意態的界，認證無驅動前綴才略過。超過播放上限不能當精度拒收備援。較強的近共振一光子旋轉會讓二階近似出現負布居；`r` 的播放上限用來排除這類輸入。二階 modal 播放不是 multilevel remainder 證明。[Dyson accuracy guard 的討論](../../../../../docs/discussions/2026-10-17-ftf-dyson-guard-and-classification.md)記 `r`、`r2`、布居與相干預算的取捨；[固定版本的播放前置修改](https://github.com/Axelisme/Qubit-measure/commit/47403efb6)對應 `r ≤ 0.1` 的適用域。
- [`SingleToneRWAKernel` 和 `SingleToneRWADiagnostic`](single_tone_rwa.py)列固定 flux、`B ≥ 1e-3`、`|f| ≥ 50 MHz`、kappa2 `≤ 0.08`、strength `≤ 0.25`、phase `≤ 0.06 rad`、pruning `≤ min(B,1e-3)` 和實維度 `≤ 64`。Retention 起於 50 MHz 視窗，按 `5.8e-3` transfer 恢復邊及 adjoints；kappa2 的 `0.08` 來自[固定候選驗收](../README.md#recorded-real-workload-evidence)，不代表任意序列界。初、末端 kick 用 resolved mask 的補集，含對角項；無同浴轉移時，初 kick 後低於 `1e-5` 的跨 component 元素可丟棄。含轉移時保留浴所需相干，見[算法 owner](#算法-owner)。播放直接演化 secular generator，不做 Strang 分裂。
- [`FloquetPeriodKernel` 的驅動界 V、浴率 Γ 和分步契約](floquet_period.py)列 `|f| ≥ 0.03 GHz`、`m ∈ 1..64` 與 `d·T²·Γ·V²/m² ≤ 1` 的分裂門檻。含相干轉移時另外要求轉移分裂估計整段 ≤ `B`。無轉移沿用逐元素快路及原 split 門檻；[浴 adapter](_floquet_period_bath.py)從 `LabBathGenerator` 取整週期、子步及分數尾段半步，有轉移的小維度長列可用[整週期組合映射乘冪](_period_channel.py)。低於 1 GHz 時 CF4 或相鄰截斷的 Sambe 要通過 `min(1e-4,0.1B)` endpoint defect；高載波用 DOP853，rtol `min(1e-8,1e-4B)`、步上限 `T/4`。16–32 能階的 CF4 每批用 NumPy 算八個獨立步，再依序累乘，避免首次建表與尾段播放載入大型 JIT 函式。其他維度沿用編譯迴圈。Sambe 的 builder 拒收退 standalone CF4；family 未通過可試 `t6`。局部分裂估計不證明整段 density。

### 成形單音

只在預設選路且內建 kernel 齊全時用下限預篩。Sambe 拒收後仍有接受所有合法列的 DOP853。先統計本次 evolve 各 canonical gate key 的完整用量，再逐個 Sambe 頻譜群比價。群內同鍵的固定 flux 判定一致時，若四段 gate 的最低成本仍嚴格高於該鍵的 Sambe 播放費加上整群建構費，就略過只為報價的 gate 試算。即使其餘鍵全用 gate，這個鍵單獨負擔建構費也划算。浮點邊界仍做完整比價。這不算 guard 拒收。若仍需試 gate，照常執行 guard、切分和準備，實際數值失敗照常傳出。

`shaped_sambe` 與 `period_table` 共用 [drive bound](_workload_facts.py)：強度是 `X − iY` 的譜範數，單位是 GHz／gain。換時間原點只讓複驅動算符乘上單位相位，譜範數不變。

- [`SingleToneGateKernel`](single_tone_gate.py)要求固定 flux、`B ≥ 1e-3`、`|f| ≥ 50 MHz`、至少三個 real 或 complex sampled samples。以包絡峰值歸一的斜率及曲率 ≤ `0.025/ns`、`0.003/ns²`。Retention 要 transfer ≤ `0.0058`、phase ≤ `0.0045 rad`、實維 ≤ 256，剪枝 ≤ `min(B,1e-3)`。實或複數包絡都查 `π·d·abs(gain)·peak·spread ≤ B`，其中 `spread` 是 `diag(X) − i·diag(Y)` 的最大兩兩距離。換時間原點只旋轉複對角，距離不變。這個界只約束被省略的載波對角項。[共用 gate owner](_rwa_gate.py)在無轉移時取 `n ≥ 4` 且 `d³ΓV²/n² ≤ 0.01`。有轉移則從 `4,8,…,128` 選起始 n，使 `2n` 細格步的最大 Bohr 頻差和 retained-drive 旋轉都少於半圈；倍增 n，比固定 coherence probes 的 `n` 與 `2n` 末態，最大元素差須 ≤ `B`。載波相位取樣為 `0` 和 `π/3`；折疊列以第一條非零縮放量的線相位為零點，讓估計不隨時間原點改變。精算報價、guard 和播放共用段數。找不到段數則拒收，非有限差值擲出例外。探針估計不是任意態的上界。播放在端點帶 dressed-charge phase。[共用浴半步](#算法-owner)在 unitary 前後套用。拒收依[選路圖](#選路圖)試其餘成形單音候選，不試 ordinary multitone RWA。
- [`ShapedSambeKernel`](shaped_sambe.py)要求非零 peak、`|f| ≥ 0.03 GHz`、`m ≤ 32`，包絡斜率 ≤ `2·peak·|f|·m`、peak drive bound ≤ `0.5·|f|·m`。取能讓實／複數運動指標 ≤ `0.01/0.0025` 且 secular split ≤ `0.01` 的最少子週期。用相鄰 cutoffs 2/3 或 3/4、4 或 8 個幅度 nodes，使累計 spectral 加插值估計 ≤ `B/2`。有轉移且要合併整週期凍結區塊，再以完整區塊長度重查 split。未放行依[選路圖](#選路圖)試剩餘候選。矩陣的 [`test_guard_edge_density` / `KNOWN_EDGE_ERRORS["shaped_sambe"]`](../../../../../tests/simulate/evolution/contract/test_accuracy_matrix.py)記 strict xfail，不把 guard 當精度證明。
- [`PeriodTableKernel`](period_table.py)用 8 個幅度 Chebyshev nodes、16 個 phase samples；motion ≤ `0.05`、amplitude-band bandwidth ≤ `0.5`、split ≤ `0.01`，不隨 B 變。拒收依[選路圖](#選路圖)試剩餘候選。DC 可直接積分，預設 routing 讓 DOP853 先於它。與 `shaped_sambe` 共用[含轉移的浴估計與尾段規則](#算法-owner)。

折疊後的同載頻線以相對相位建立配方，共同相位留給播放。兩族都不以時間原點分割頻譜。

- [`period_table`](period_table.py) 以折疊線的第一個非零尺度相位為基準，在每載波週期取 16 個樣本。`+8` 與 `−8` 諧波仍混疊到同一頻槽，但換時間原點時，取樣的物理相位不變。Fourier 係數留在取樣的相位座標，[播放](_period_table.py)用同一座標求值。Guard 和直接積分尾段沿用原契約。
- [`shaped_sambe`](shaped_sambe.py) 只在同一折疊 port 有超過九個相近載頻時才嘗試共用插值頻譜，另外須符合[載頻分組條件](../_carrier_plan.py)。頻譜分組只讀相對折疊配方；共同相位不分割載頻群。物理上不同的相對配方不併組。不符合分組條件時仍逐載頻建構頻譜。[載頻插值](_carrier_reuse.py)對每個區塊的探針使用 `1e−7` 容差。

單線不折疊，相位留在列上，不受這兩處影響。

### 多音

- [`CommonFrame`](common_frame.py)／[`CommonFrameKernel`](common_frame_kernel.py)只收固定 flux 雙音，`|mean(f)| ≥ 1e-10 GHz`，SW denominator 必須 `>1e-10 GHz`。Coherent ≤ `0.0018`、bath ≤ `0.01`，獨立於 B。[Coherent 收窄的校準](../../../../../docs/discussions/2026-11-15-common-frame-coherent-narrowing.md)是常數雙音，不是 sampled 的精度證明。Valid denominator 的精度拒收仍可當備援。播放基步受 8 ns 和最快保留頻道 `0.08` cycles 所限；每個 knot-free interval 用實際 density 比一整步與兩半步，逐段 `1e-3` 依步長分配。即使有轉移也可試到基步 32 倍。浴 split 項在 guard 仍按基步估，播放在 unitary 兩端交接共同載波的相位。
- [`MultitoneGateKernel`](multitone_gate.py)只有結構檢查，要求固定 flux、雙音、正長度且至少一個 sampled。以完整 drive 做四個 Hilbert 子段，各子段前後加 lab bath 半步。每 key 一張 5×6 Fourier 網格，rtol/atol `2.75e-7/2.75e-9`，不再細分網格或跑精度探針。建構鍵不含起始時間及兩相位；同一 evolve 只建選出的鍵。數值失敗直接傳出，單族 pin 只略過比價。
- [`MultitoneRWAKernel`、`MultitoneRWADiagnostic`](multitone_rwa.py)列雙音固定 flux、`B ≥ 1e-3`、各 `|f| ≥ 50 MHz`、transfer ≤ `0.0058`、phase ≤ `0.0045 rad`、實維 ≤ 256。常數兩個 port 須不同，最終 mask 的 `ε_dom²·Ω_ret·d ≤ 1.476e-4` cycles；來源見[常數雙音放行紀錄](../../../../../docs/discussions/2026-11-16-constant-multitone-guard-diagnostic.md)。每端先合計兩個 tone 的 omitted-edge kick 再作用，與播放用相同長度，步上限 16 ns。Sampled 用同一個 kick，各 tone 乘上該端的複數包絡值：脈衝在中途被切段的一端會修正，兩個 tone 的包絡都為零的一端不變。Sampled 的步上限是 4 ns，不以斜率、曲率或 spacing 拒絕；改用下面的群檢查，檢查的是修正後的結果。

[_multitone_spot](_multitone_spot.py)把通過 proxies 的 sampled 列按 model、duration、ports、carrier、起始相位、native grid 及 pulse 切片偏移分群。各 tone 的 I/Q 只可差一個正振幅倍率，無旋相或容差。獲選的群對每個 tone 抽 `abs(gain) × peak` 最大的列，重複列只試一次。在固定 coherent probe 用同一個已套 shift 的浴，分別跑 full-drive CPU DOP853 與 RWA，比完整 density。各 spot 最大元素差 ≤ `0.1B` 才放行；任一拒收把**該群**交回其他允許候選。不證明任意態或累積誤差。整群放行及價格不跨 evolve；可借來的只是一筆 exact probe 證據，見 [WorkPlan 與準備壽命](#workplan-與準備壽命)。

### 雙音 Floquet

[`floquet.py` 的 frame 定義與建構](floquet.py)用絕對 gain 較大的 tone 當 Stark，平手取第一個，該 carrier 必須為正。Frame overlap ≥ 0.5、modal condition ≤ `1e8`、最大實本徵值 ≤ `1e-10/ns`、residual ≤ `1e-9`，sampling extent ≤ 128 且至多 4096 phase samples。這一族和單音 `floquet_period` 不共用傳播方法。三條通過路徑如下：

| 放行 | 門檻與播放 |
| --- | --- |
| Input-independent k=0 | [_floquet_k0](_floquet_k0.py) 的 omission 和 convergence 各 ≤ `B/3`。Modal Dyson 還查 `r ≤ 0.1`、probe `abs(gain) ≥ 0.1` 時 `r2 ≤ 0.05`、action `v ≤ 0.5`、`v+v²/2 ≤ 0.02`、`exp(v)·v³/6 ≤ B/3`。Modal 不適用則用週期 channel：adaptive step-doubled RK4 積一週，整週乘冪，不足一週直接積分。 |
| Retained sideband | [_floquet_sidebands](_floquet_sidebands.py)要求 convergence 加 frame charge ≤ `B/40`、modal 實部譜寬乘 `d` ≤ 14，且 bound ≤ `0.95B`；保留失諧 0.1/ns 內的邊，其他諧波平均到四階。 |
| 實際輸入的 k=0 bound | 前兩條未過且 `d > 0` 才用已知初態或 apply 起點的 density。[_floquet_state_bound](_floquet_state_bound.py) 的界加 convergence 和 frame charges 須 ≤ `2B/3`，只放行滿足第一列 modal 條件的 Dyson，remainder 預算仍為 `B/3`。[狀態界討論](../../../../../docs/discussions/2026-12-13-floquet-state-bound.md)記推導。 |

當 direct 還可選時，dispatch 對第三條另計逐列檢查及同 frame 的 kick 分攤；已有 checked pin 在該 frame 確定需要 kick 時不再攤這筆。用完整批次而非 worker 進度決定，不改最初排序，不收前兩條已通過的列。拒收後依[選路圖](#選路圖)重選；有可用 frame、但耗盡候選或明示略過 guard 時，可用 periodic k=0 播放。這些是有限 Fourier 的估計，不證明連續生成器、取樣網格外 alias、全局 ODE 誤差或嚴格數值界。

### Direct 積分

`dop853` 選路後，同一次 evolve 內的獨立 CPU 列可跨批共用端點。只有同一 ModelSource 的 level、位移、時間、作用中的驅動與包絡切片、段首 density、積分法和誤差預算都相同才共用。點號不同不影響判等。Chain、OpenCL 和試算仍各自執行。[計數](../README.md#routing-telemetry)保留每個邏輯列，只計一次實際積分。

[`dop853.advance_endpoints`](dop853.py)實作完整 drive，不做 RWA。固定 flux `dop853`、`t6`、period 的 direct tails 及 sampled RWA probes 共用這個入口。`dop853` 無可分離精度 guard；要有 model ports，完整 collapse operators 另受[固定 flux 與 CPU 的限制](../README.md#public-entry-points)。[`T6Kernel`](t6.py)要求一個 unity envelope，不限強度；在 H0-rotating frame 積分，不修輸出、不重試。鍵含 level、shift、port、signed carrier、signed gain、duration；phase 與 start 只在 apply 用。理由見 [t6 裁定](../README.md#t6-只保留-direct)。

[`advance_endpoints`、`cpu_dp54_rows`](dop853.py)定義 DOP853 的局部 rtol `min(1e-4,0.03B)`、atol `min(1e-6,0.0003B)` 及 lab-frame chain 的 bare-phase cap。僅 `dop853` 的 CPU row 無顯式跳躍、`d ≤ 10 µs`、`B ≥ 1e-3` 才用 DP5(4)，兩容差各除以三。`t6`、period fractional direct tails、`flux_dop853` 仍用 DOP853。兩個 CPU tableau 和 [flux direct](flux_dop853.py)在作用中的控制／flux knots 停步並重設初步長，[interval owner](_dop853_intervals.py)保留原座標的兩端和相位；`nextafter` 的橋接間隔只限制該區間，不壓縮整段步長。[OpenCL](../README.md#gpu-backend)有另外的裝置選擇和適用條件。

CPU interaction frame 的 DP5(4) 只在同一列的同一包絡區間內重用[導數](_dop853.py)與[驅動 Hamiltonian 和旋轉相位](dop853.py)。換列或跨過包絡切口時，即使時刻相同也要重算。

## 內部接縫

[`kernel.py`](../kernel.py)定義 `SegmentTable`、`Kernel`、`Prepared`、`RowPlan`、`KernelContext` 和 `ApplyContext`。Dispatch 編入 builder、frame、chain。Scheduler 按 global row index 綁定 `RowPlan` 並原樣傳遞，數值欄位只給 owning family 讀。設計理由見 [ADR-0078〈內部允許實質耦合〉](../../../../../docs/adr/0078-evolution-module-boundary.md#內部允許實質耦合dispatch-擁有決策知識)。

- `Prepared` 是唯讀數值產品，`nbytes` 計自有陣列。`prepare` 不看 density；`bind_input` 可對 known input 回傳暫時產品，沒產品回 `None` 照常 apply。Dyson 對初態及已認證前綴使用此接縫。共享前綴從上游開始依時間演化代表，再供各 adopter 使用。
- `RowPlan` 是逐 family 的唯讀 global-row 決定；dispatch 每族至多給一份，另給 chain IDs。Floquet 和 CPU direct solvers 要求自己的 plan，缺了是 `ValueError`，給錯族型別是 `TypeError`。沒有 plan 的 family 拒絕非 `None`。Known-input 證明不能換另一個 density 後沿用。
- `guard_builds=True` 的 `guard_prepared` 必須給 `GuardResult`，拒收或空列也不能回 `None`。Handoff 含可重用的 model-only 產品以及必要的 plan；沒 build 的 guard 用 `assess_guard` 或 `guard`。可執行的精度拒收也能交產品，但只有獲選才進 apply。沒選中的產品不用繼續保留，除非還有未解的 worker。
- `apply` 就地推進 density，回 row-aligned exceedance mask。Pending 精度拒絕走另外的 mask，保持被拒 density 不變，只由 scheduler 改路。略過精度不略過 cutoff、retention、分母、frame 與執行所需的分步限制。按 worker 或 prefix 切片不可改 guard 的接受遮罩。

## WorkPlan 與準備壽命

[固定損耗的 FTF](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)可在呼叫端的重用範圍內借用 `shaped_sambe` 週期表與誤差。建表鍵含完整準備鍵、位移前後的模型（含有序驅動和浴）、分段數、誤差預算、數值與算法版本。WorkPlan 有載頻插值群時不查表。命中後，主週期播放沿用表內的浴半步。載頻絕對值至少 1 GHz 時，尾段使用表內的直接解準備；較低載頻的尾段用本次模型與浴。表不保留密度或整份 guard 結果。

[`WorkPlan`](../workplan.py)每次 evolve 或 inspection 一份。先以不可變 `complete_table` 提供完整幾何；發佈的 lazy fact 同一鍵只算一次，陣列唯讀。Prefix、caller 和 worker 共用。計價使用完整幾何，而不是目前 chunk。Routing 在成功、取消或失敗時等 worker 排空才 close，丟掉完整表、facts、anchor 與 workspace。Kernel 物件不跨次保存這些資料或 density。

準備鍵跟著數值依賴走。會使用合併 drive 的產品以虛擬 port 識別本次 recipe；常數雙音 RWA 按本次 evolve 的 recipe digest 計用量，不用虛擬 port 號碼。Model-only `dop853`／`flux_dop853` 準備不依 recipe，apply 才選 active ports。跨 timeline 共用鍵先解 guard、集中準備；一般 local keys 隨 worker 逐 timeline 釋放，在 apply wave 才準備一次性鍵。`multitone_gate` 鍵產品到 evolve 結束才退役。完整分類只有 `t4` 和 `shaped_sambe` 且無延後列時，[排程器](../_schedule.py)可按 chunk 批次準備靜態鍵；預設至少每 worker 兩條 timeline、平均每條至少 64 rows，明示 `chunks_per_worker` 則保持 streaming。批次準備的靜態圖要留 `24·M²·K` bytes，`K` 為本 chunk 的相異 local keys，`M` 是模型維度。這不改鍵、路由或數值順序。

[`SampledRWAProbeMemo`](../_probe_memo.py)是 caller 借用的有界 memo，只留 exact sampled multitone probe 的差值／判定，含 active drive matrices、同浴群組的端點和複數線振幅，不把虛擬 port 重新編號當物理相同。[FTF〈Preparation 的壽命〉](../../../simulators/ftf/environment/README.md#preparation-的壽命)界定可借用到何時。借用不保存挑選的 spot 或整群放行；查詢不借 memo。跨呼叫另有 [caller 精確重用檢查](../README.md#evolve-local-preparations-and-caller-reuse)，兩者都不使 Engine 保存演化結果。跨輸入的等價與資料所有權見 [ADR-0078〈preparation lifetime〉](../../../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。

### 獨立端點

[`EndpointReuse`](_endpoint_reuse.py) 協調同一次 evolve 的 `dop853` 獨立 CPU 積分與 `shaped_sambe` 播放。兩個 family 不互借結果。[Direct 積分](#direct-積分)只比實際播放的包絡範圍。Sambe 除了模型、位移、時間、驅動、段首 density 和預算，還比完整包絡、準備鍵和每週期分段數。載頻插值網格由當次 WorkPlan 固定。各列照常執行 guard，邏輯列數不變。

只有完整表中重複的幾何會暫存輸入與端點。同一幾何出現 `N` 列時，最多暫存 `N−1` 組。每組的輸入和端點合計 `32·M²` bytes，`M` 是模型維度。最後一列取用後就移除該幾何，未用完的組隨 WorkPlan 釋放。計算失敗時，等候者回報原批的錯誤位置，整次 evolve 不交出部分結果。

### Facts 與演算法分組

| 共用產品 | 識別、驗證與壽命 |
| --- | --- |
| RWA graph 與 gate admission | Graph 按模型、level、ordered ports、policy 和最終 Fourier mask（含恢復邊）；同 mask 不共用 carrier-local Stark diagonals。Gate 按全物理、B 和數值 policy，略去起點與 covariant phase 但逐列查 flux 支持。Fact hit 不替代 row-local guard。 |
| 單音 grouped RWA 的浴與常數分區 | 同一次 evolve 內，`WorkPlan` 按完整模型身分（含 shift）及 flux level 借用唯讀 `SecularBathODE`，包含同浴相干轉移。浴只留一組，陣列限 1 MiB。`ConstantSectorReuse` 按精確保留圖、完整模型及 gain 共用常數分區與 CSR 非對角項。頻率掃描可能輪用八組鍵，因此按最近使用順序保留至多八組分區，合計陣列仍限 1 MiB。每列依自己的載波、Stark 項及 charge 原點建對角，並持有自己的生成器。 |
| Floquet frame 和候選方程 | 每 source、B 和完整 prepare key 共用 frame，含無效或全拒的 frame。完整表先確立 sideband demand 及只用到的虛擬 probe ports，物理 ports 全留。保留 rotation samples／Nyquist bounds 而不是 FFT。按需求共用 compact harmonic inventory 和 kick；逐列證書不當 fact。 |
| CF4 gain／constant-carrier anchors | [`GainGroupPlan`、`GainBuildPlan`](../workplan.py)固定 builder、work limit 與 gain anchors；[`CF4CarrierGroupPlan`](../workplan.py)固定窄頻 constant CF4 的四個 carrier anchors。非 anchor 共用粗 grid eigensystems／overlaps，不跳過原本九個 probe。Roundoff 邊緣用原 Padé coarse grid，未通過的預測也從該 grid refine。[CF4 grid](_cf4_grid.py)有 guard。 |
| Shaped carrier／ramp 頻譜 | [`CarrierFamilyPlan`、`RampFamilyPlan`](../workplan.py)以物理頻譜輸入分組。Carrier 插值要求超過九個非零同號載頻且最大／最小絕對值比 ≤ 1.1。Ramp 可有不同時長、斜率與 prepare key，cutoffs、amplitude nodes 與收斂仍屬 kernel。`CarrierWorkspace` 是跨 prefix 和 worker 借用的可變 tile workspace，有自己的鎖，只到 WorkPlan close。 |

Anchor 資源在完整 inventory 排位置，再由實際已放行的 key 消費。已無延後使用者才封組，最後 handoff 後釋放；有延後使用者留到 WorkPlan close。Prefix 不可提早封組。Carrier prefixes 和粗 eigensystems 不加到常駐 period payload。表索引 fact 含表身分，不能讓重新編號的前綴讀到完整表的另一列；pack DOP853 樣本也區分是否含 flux。Density、solver 自適應歷史、lab-frame 暫存矩陣都不是 facts。

## 算法 owner

[Padé 核心](_pade.py)供單音 Floquet 和雙音 common frame 共用七階分子、分母與線性求解。各算法自行決定縮放與平方次數。

共用浴不綁定一種傳播法的理由見 [ADR-0078〈算法內聚〉](../../../../../docs/adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。[`simulate.baths`](../../baths.py)把方向率換成 Q，[`SecularBathMap`](_secular.py)把 Q、衰減與共同浴轉移結合。模型與物理 flux level 決定轉移區塊的佈局，保存在 `ModelSource`，close 時釋放；shift 改率或相位，不重編群組。`t4` 用 batched Padé 算同尺寸區塊的指數，避免近簡併對角的相消；`adiabatic_map` 把連續相位交給同一 owner，保留端點 geometric phase。

- `period_table`／`shaped_sambe` 取不含 H 相位的 lab bath 半步。與 `single_tone_gate`、`multitone_gate`、`common_frame` 一樣，驅動可在段內製造相干，省略轉移要按**整段**估最壞任意 density 的界，≤ `0.01B` 才能省。兩個 period 表族向 owner 取 Strang 領先缺陷估計，保留自由 Bohr detuning，以端點積分界限制 drive 項。前者以整個載波週期，後者以候選子週期估。只有一個子週期時，Sambe 仍用原凍結區塊上限，再查合併區塊的轉移分裂。Sambe 的 spectral 尾段沿用整段決定；兩族的 DOP853 尾段都含轉移。
- Gate 和 common frame 共用 `driven_half_step`／`split_lab_bath_step`，端點座標由 family 給。`multitone_gate` 在 lab 基底，`single_tone_gate` 用 dressed-charge 相位，`common_frame` 用共同載波相位。單音 Floquet 的 variable-step adapter 和乘冪見 [`floquet_period` 放行與播放](#恆幅單音)。
- `dop853` 的 CPU／OpenCL、`t6`、`flux_dop853` 取同一個 `SecularBathODE`，稀疏轉移疊加在逐元素項上。H0 旋轉 frame 用 source 與 target 的相對相位；flux direct 在各列固定浴基底，不加旋轉相位。完整 `L` 不由此 owner 拆成方向率。只在固定背景 Hamiltonian、沒有 flux waveform 時，由 CPU `dop853` 一起轉換 recycling 和 anticommutator；微波 drive 仍可隨時間變化。
- 雙音 `floquet` 在 [`fourier_averages`](_floquet_frame.py)用 `SecularBathODE` 的 row-major 轉移係數建 Stark-frame bath 諧波；無轉移有逐元素快路。k=0、retained sideband 和 state-check 後的 modal playback 用同一 frame 浴數值，不取單音 Floquet 的半步 adapter。[_floquet_k0](_floquet_k0.py)擁有 frame 評估、k=0 admission 及播放；[_floquet_plan](_floquet_plan.py)持有 row plan，[_floquet_state_model](_floquet_state_model.py)建 residual 和 kick。
- `slow_envelope` 用 owner 的浴數值和常數 Hamiltonian 組耗散 DC 的 row-major generator。非零載波用 owner 的 lab 浴半步；沒有同浴群組時走布居矩陣及逐元素相干衰減。
- `dyson` 的模態準備、播放和耗散 guard 取同一浴。無同浴群組時保留逐元素衰減路徑。
- [`_single_tone_bath`](_single_tone_bath.py)對保留驅動圖的各連通分量選 charge 原點。如果每條浴轉移的來源與目的 charge 差相等，就對相連密度區塊取常數矩陣指數。只有兩個不同的 dense 區塊經密度座標轉置對齊後，生成器有限且逐項精確共軛，且兩個輸入各自非零，才共用一個矩陣指數。分區只記錄非對角比對與對齊索引；每列重新核對實際對角。兩個輸入各自作用，不從其中一個區塊重建另一個。如果 charge 差無法一致，就用 DOP853 積分同一個保留 Hamiltonian 和帶相對相位的轉移項。不按 Hamiltonian support 或小輸入相干裁剪浴。
- `multitone_rwa` 的常數與 sampled 路徑都用同一 owner 的 ODE 浴。在 H0 interaction picture 以轉移目的與來源的 Bohr 頻差計算相位，保留含任一浴端點的完整驅動矩形。

| 共用的其他算法 | Owner |
| --- | --- |
| Density 換基底 | [`state.transform_density`](../state.py)，使用者仍決定基底。 |
| 近簡併三角生成元的矩陣指數 | [`stable_expm`](../../_expm.py)。相鄰對角元素幾乎相等時，scipy 的三角捷徑會相消。 |
| Flux waveform 與 model keys | [_flux_expansion](_flux_expansion.py)插值並累加 Hamiltonian；[_workload_facts.model_keys](_workload_facts.py)供 Dyson、flux direct 共用 level／shift-content 鍵。 |
| Dyson path | [_dyson_paths](_dyson_paths.py)管共用 path 與剪枝；`DysonKernel.bind_input` 剪固定輸入，普通列的路徑組裝由 [dyson](dyson.py)管。 |
| Tableau、density packing 與 chain | [_dop853](_dop853.py)擁有兩套 tableau 和控制；[_dop853_data](_dop853_data.py)打包；[_dop853_chain](_dop853_chain.py)串列播放。 |
| Period、gate 節點與相位 | [_period_table](_period_table.py)供兩個 shaped period 族；[_gate_endpoints](_gate_endpoints.py)積分 full-drive gate 節點，[_multitone_gate_phase](_multitone_gate_phase.py)擬合 dual-phase 係數。 |
| RWA 係數與 phase graph | [_rwa_numeric](_rwa_numeric.py)持 admission、retention 和 `rwa_coefficients` adapters；[_rwa_fourier](_rwa_fourier.py)持 `RWACoefficients`、compiled `interaction_hamiltonian`、omitted-edge kick。[_rwa_graph](_rwa_graph.py)組 phase graph，[_rwa_gate](_rwa_gate.py)建 covariant gate。[套件入口](../__init__.py)直接從各 owner 匯出係數型別、assembler 及 `rwa_coefficients`。 |

## 新增 family

1. 先用 [ADR-0078〈演化改動的准入〉](../../../../../docs/adr/0078-evolution-module-boundary.md#演化改動的准入)區分同契約加速、guard 改動或新機制。[共用維護流程](../../maintenance.md)列場景、精度、計時與完整 Run 的順序。
2. 在 family 模組實作 prepare key、guard、準備和 apply，在 [kernel 集合](__init__.py)實例化；將候選放進擁有該域的 [classifier](../_dispatch.py)。已有成本排序的分支用具名 score map，不加平行 tuple、數字索引或 registry。Family 特有 inventory 及 builder／frame 選擇放對應 dispatch helper。
3. 加 [Engine 契約測試](../../../../../tests/simulate/evolution/contract/)與數值 edge，更新本頁的[適用域](#family-適用域與放行)。測試與量測入口看 [Evolution〈Kernel summary〉](../README.md#kernel-summary)的精度矩陣和歷史證據。只在核對某族的優勢場景時查 [Pareto 場景庫](../../../../../tools/data/family_pareto/README.md#family-優勢場景)；要查過去否決了什麼，再看[模擬器優化紀錄](../../../../../docs/simulator-attempts/INDEX.md)。
