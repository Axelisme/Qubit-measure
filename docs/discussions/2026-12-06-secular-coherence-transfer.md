---
date: 2026-12-06
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-23-frozen-physical-v2.md
basis:
  repo_commit: 2dc73fd644d71d34c5a6ef018be4d3c9037e0d5d
  baseline: 5d54864c85ba24bc2be2340b760a0f4666214e89
  calibration: 49a5666bd5d3a19caafacfcdf9b51243d8a58cf6
  toy: c9dc78f07
  remeasurement: d3bee67ae35f6448777446943ee996e99af49bb9
---

# Secular 浴保留旁觀 qubit 的相干轉移

## 結論

2026-12-06，使用者決定分批遷移到共同浴。首批產品路徑只讓無驅動等待的 `t4` 使用共同跳躍。參考解也使用共同跳躍，包含有驅動場景。共同跳躍保留同浴近頻躍遷間的相干轉移。FTF builder 同時提供方向總率與共同跳躍，ADC 仍只用方向總率。當時沒有更改派送，也沒有把其他尚未遷移的 secular family 當成已修正。各 kernel 的現行適用範圍見 [Evolution 的 kernel 表](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。

## 問題

若浴不能憑 Q2 的翻轉頻率分辨 Q1 在 g 或 e，翻轉應將 Q1 相干從一個 Q2 條件區轉移到另一個。當時的逐對分跳保住了 population 率，卻丟掉非對角的轉移項。即使兩條旁觀躍遷完全同頻，也會低估 Q1 的 Ramsey 時間。

2026-11-30，使用者擔心較正確的模型會拖慢模擬。原案由 FTF 模型提供共用浴映射、各 family 共用、不設暫時繞道；同一波形的 wall-clock 增幅以 10% 為門檻。後來先用第一批定下映射介面，其餘留用 family 在去留定案後，按七組接點逐批遷移，每批一個 task。過渡期未遷移者繼續用逐元素近似。

比較過三種模型：

- 保留逐對分跳。遠頻線可分辨時適用，近頻時丟失可轉移的相干。
- 以同來源、同頻率方向的 matching 線合成共同跳躍。這保留方向率與線振幅相位。群內沒有共用起點或終點，所以新增的交叉項只作用於非對角元素。
- 全量 Bloch–Redfield。用於 toy 交叉驗證；本批不把它放進 fast path，也不以別的 family 取代 `t4`。

在先前 `c9dc78f07` 的四態 toy，Q1 起始為 `|+⟩`，Q2 以 50 mK 熱布居起始，ZZ/2π = −0.970349 kHz。X/Y 各 8,192 shots，0–480 µs 每 8 µs 一點。第一次穿過 1/e 的擬合中心 [測] 為分跳 `102.52 ± 1.38 µs`、共同跳躍 `186.31 ± 2.71 µs`、Bloch–Redfield `190.83 ± 2.29 µs`；± 是一次擬合的標準誤。從生成器估得共同跳躍與 Bloch–Redfield 的慢極點都是 `169.565 µs` [估]。這兩個結果沒有區分兩種方法在多能階或有 drive 時的誤差。

## 兩比特校準如何定分組係數 k

令 `c=(c_g,c_e)` 是依 Q2 g/e 分開的 Q1 相干，初始 `c=(1−p,p)`，讀出 `C=c_g+c_e`。去掉 Q1 載頻後，生成器對角為 `−Γ₁−u`、`−Γ₁−d−iχ`，共同浴另有 `g←e` 的 `d` 與 `e←g` 的 `u`。`Γ₁` 是 Q1 的 `1/(2T₁)+Γφ`，`u,d` 是 Q2 上下翻率。分跳只移除這兩個轉移項。

校準輸入為 Q1/Q2 的 T₁ `105.409574/109.538035 µs`、純退相 `1.3383e−5/1.0246e−5 µs⁻¹`、Q2 熱激發布居 `0.447696`。分組用 **Q2 躍遷**兩條線較窄的 `0.00865291979 µs⁻¹`。它等於 Q2 `1/(2T₁)+Γφ` 加上較小的 Q1 離態率，不是 Q1 Ramsey 矩陣的對角衰減。

在 `|χ|=k·Γ` 代入 2×2 的雙指數閉式解，計算 `maxₜ |C_grouped−C_split|`。分母是初始 Ramsey 振幅 1，所以門檻也涵蓋 X 和 Y 投影，不以已接近零的晚尾振幅為分母。`k=49.58` 有時間點超過 2%，所有更小的 0.01 格點也有。`k=49.59` 的上界為 `1.999862%`，極大值在約 `7.17 µs`。0–1600 µs 用複數插值誤差界補足網格間隔，之後兩曲線之差由 `2 exp(−Γ₁t)` 約束。方向率門檻保留零。用兩比特的解析式校準分組邊界，選定 k 後只在 Colab 量 FTF 名義點的前後差異。不掃 FTF 的 flux 邊界，所以這個結果不是任意 FTF 工作點的誤差界。現行同噪聲來源與近頻分群的規則，見 [FTF 近頻分群的現行條件](../../lib/zcu_tools/simulate/README.md#ftf-circuits-and-noise)。

同一閉式解代入名義 `|ZZ|/2π=0.970349 kHz`，得到分跳／合併的 Ramsey 1/e `102.739 / 188.770 µs`、慢極點 `113.072 / 169.565 µs`、理想 echo 1/e `107.999 / 203.694 µs` [估]。慢極點不是有兩個模態相消時的單窗擬合值。

## FTF 名義點的 24 態確認

前側 `5d54864c8` 與新側 `2dc73fd64` 都用 Device A v2。在 `(0.5, 0.658, 0.5) Φ₀`、50 mK，native 24/8/24、local 4³、joint 24。F1 的 EJ/EC/EL 為 6.27/1.41/0.80 GHz，F2 為 5.71/1.30/0.59 GHz。兩者的電容 Q、電感 Q、準粒子比例與純退相振幅為 `1e6 / 1e8 / 2e−7 / 2e−6`。SQUID 的 EJmax/EC 為 16.4/0.32 GHz，asymmetry 為 0.5853658536585367，ng=0，電容 Q 與純退相振幅同上。F1–C、F2–C、F1–F2 耦合為 0.57/0.56/0.125 GHz。兩讀出腔熱光子佔據為零。Q1 在 Q2=g 時的 dressed 頻率是 294.213257 MHz，新側共 112 群，沒有候選因共用端點被拒絕。

從低四態準備 Q1 的 `|+⟩` 與 Q2 的條件熱混合，以 Q1 charge matrix element 定相。量 0–800 µs，每 1 µs 一點。Echo 在兩段 idle 中間施理想 π，只交換這兩對 Q1 g/e 態。不計製備、讀出、shot noise 或 flux 漂移。下表是 `Engine.evolve` 後取 Q1 複相干的單輪確定性 [測]，1/e 用第一次交點，τ 用 192–480 µs 的 log-amplitude 斜率。

| Q1，µs | 分跳 | 共同浴 |
| --- | ---: | ---: |
| Ramsey 第一個 1/e | 97.01 | 170.38 |
| Ramsey 尾端 τ，192–480 µs | 77.89 | 156.48 |
| Echo 第一個 1/e | 101.40 | 182.06 |
| Echo 尾端 τ，192–480 µs | 102.33 | 167.27 |

四態 toy 與 24 態模型都得到較長的共同浴 Ramsey 和 echo，絕對時間不同。新側 Ramsey 用 480–800 µs 重估為 154.35 µs，接近早一窗。分跳時兩條條件相干會相消，同一晚窗給 146.40 µs，不能把 77.89 µs 或 146.40 µs 當成分跳生成器的慢極點。

## 速度驗收

固定 `t4`，同一個 100 µs 無驅動段與上述 24 態相干初態。前側仍是 `5d54864c8`、新側是 `2dc73fd64`。兩側在同一 Colab CPU VM 交錯，各組七個區塊，每區塊取 101 次熱機 `Engine.evolve` 的中位數，再取區塊中位數。只計 evolve，模型建構與 history 清除在計時之外。Preparation 和 apply 另用開 telemetry 的呼叫計 CPU 秒，不和關 telemetry 的 wall-clock 相加。

| 比較，[測]，每次 evolve | 前側 | 新側 | 新／前 |
| --- | ---: | ---: | ---: |
| 初測 wall-clock | 4.792 ms | 10.609 ms | 2.214× |
| 初測 preparation CPU | 0.294677 ms | 5.725204 ms | 19.429× |
| 初測 apply CPU | 0.022363 ms | 0.074550 ms | 3.334× |
| 複測 wall-clock | 4.797 ms | 10.525 ms | 2.194× |
| 複測 preparation CPU | 0.290254 ms | 5.750375 ms | 19.812× |
| 複測 apply CPU | 0.022190 ms | 0.073522 ms | 3.313× |

複測仍超過 +10%。不能用這段時間推估完整實驗的速度。因此另用[實驗 wall-time 工具](../../tools/simulation-run.md#實驗-run-牆鐘)量 102 列場景，計入建模、preparation 與預設路由。同一台 Colab VM 交錯量兩側，保留 wall-clock、比值及各 family 使用次數。當時先量 `chain/amp_rabi` 估全表耗時，兩側各一個 Run 的 wall-clock 為 489.868 s／530.487 s（1.083×，`5d54864c8` → `49a5666bd`）。原定首測超過 +10% 就複測，仍超過再交使用者判斷。當時全表未出齊，不用這一列判定端到端速度。

## 凍結場景與留下的問題

Physical v3 保存非空的有序共同浴躍遷線，v3 reader 不讀舊容器。未變的數值輸入保留物理 pin 與參考解 key。FTF 分組參數也進入 model identity，數值物理變動時，不沿用修正前的參考解。重建採用[凍結場景 producer](../../tools/simulation-benchmark.md#freeze-numeric-scenes)。原始分析與遠端工作檔未入庫；[重建結果分類與 hash 定義](../../tools/data/family_pareto/README.md)記結果總數和索引位置，不含本次的逐筆比對。[debug capture v3 的存檔歷程](../storage-format-history/2026-12-03-simulator-debug-physical-v3.md)記升 v3 不留 v2 的裁決。

用 `5d54864c8` 與 `944a67ce2` 在同一 Colab VM，各以單 native thread 和 `OPENBLAS_CORETYPE=Haswell` 重建並讀回 64 筆。17 筆 FTF 場景的物理與 oracle hash 改變，換成新 pin。另有 18 筆符合原 pin，共發布 35 筆 v3 場景。

另外 29 筆非 FTF 場景的三個 hash 在前後兩側一樣，卻和原 pin 不符。這是基準已存在的冷快取缺口。保留原 pin，也不把不相符的重建檔發布到共用快取。

用 `944a67ce2` 的凍結 `multitone_gate_gaussian_n1` 在 Colab 求獨立交互作用繪景參考解。這個場景有 32 態、595 個共同跳躍群，量一個 100 ns 的完整 Gaussian gate 點。兩組容差 `rtol/atol = 2e−10/2e−12` 與 `2e−12/2e−14` 得到的完整 density 逐元素最大絕對差是 `1.66767e−10` [測]，低於 `2e−6` 的收斂門檻。同一解已按新場景的 reference key `91a04bbd8879baad07ff157b89b488aebfc8120b1d5edb0728452db9a1fb334c` 寫入共用快取。這是單一場景的 oracle 收斂檢查，不是其他 secular kernel 的正確性結果。

舊版格式隔離的脈絡見 [physical v2 討論](2026-11-23-frozen-physical-v2.md)。紀錄當時，[ADR-0078〈算法內聚，共用數值有單一 owner〉](../adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner) 的共同浴規則另待核准；其他 secular family 尚未遷移。

## 後記：2026-12-07 重量與速度驗收

### 24 態重量

Device A v2 名義點、24 態、0–800 µs，每 1 µs 一點。同一台 Colab CPU VM 的 `5d54864c8` 分跳、`d3bee67ae` 共同浴，Q1 的 Ramsey 1/e 分別為 97.01、170.38 µs，echo 為 101.40、182.06 µs。共同浴的 192–480 µs 尾端 τ 為 156.48、167.27 µs。舊 SciPy 路徑 `2dc73fd64` 的兩個共同浴 1/e 也是 170.38、182.06 µs。兩個重量值和舊值的差都小於 1e−8 µs。SciPy 在三角區塊的對角項幾乎相等時會因相減而失去精度。這組輸入換用整疊 Padé 後，表列數字不變。

### 同一波形速度

固定 `t4`，同一個 100 µs 無驅動段與上述 24 態相干初態。前側 `5d54864c8`、新側 `d3bee67ae`。兩側在同一台 Colab CPU VM 交錯，各組取七個區塊中位數，每區塊量 101 次熱機 `Engine.evolve`。只計 evolve，模型建構與 history 清除不計。Preparation 和 apply 另開 telemetry 計 CPU 秒，不和 wall-clock 相加。

| 每次 evolve，ms | 前側 | 新側 | 新／前 |
| --- | ---: | ---: | ---: |
| 首輪 wall-clock | 3.107 | 3.419 | 1.10031× |
| 首輪 preparation CPU | 0.1883 | 0.4304 | 2.286× |
| 首輪 apply CPU | 0.01487 | 0.03975 | 2.673× |
| 複測 wall-clock | 3.074 | 3.398 | 1.10553× |
| 複測 preparation CPU | 0.1814 | 0.4229 | 2.331× |
| 複測 apply CPU | 0.01379 | 0.03902 | 2.830× |

複測為 +10.55%，超過原定的 +10%。同一波形先前在另一台 Colab VM 量 `5d54864c8` → `2dc73fd64`，複測為 4.797 → 10.525 ms（2.194×）。這裡只比較各 VM 內的比值，不比較兩台 VM 的絕對耗時。

本次接受同波形 ×1.100／×1.106，不為這兩筆比值改程式。

### 端到端速度

端到端比較同為 `5d54864c8` → `d3bee67ae`。在同一台 Colab VM 各暖一次再交錯量，暖輪不計時。先縮小掃描，保留各軸兩端與約五分之一的中間點，rounds 與 reps 降到 Form 允許的最小值。必須連續的整數軸保留原長度。

這次驗收以完整尺寸達 2× 為回退。縮小首測達 1.5× 才需要在同一台 VM 依原尺寸複測。縮小低於 1.5× 不是完整尺寸通過的證明。暖輪 3,600 s 內沒跑完，列為不可比，不重量。這些判準只用於本次驗收。

當時的清單共 102 列（[現行場景檔](../../tools/data/experiment_wall_time/case-inputs.json)只列輸入，不含這次收據），84 列有成對時間。12 列兩側同缺預設。兩列暖輪逾時：`twotone/chain` 為 62 頻點、1 round、12 reps，`singleshot/ac_stark` 為 62 gains × 162 頻點、1 round、1 rep。另有四列兩側的暖輪同樣失敗：三個 fast-flux distortion 場景在 flux domain 找不到合格的 kernel，`two_qubit/cz_optimize` 的任意波形超過 DAC 緩衝上限。

縮小首測最大 1.172×，沒有達到複測門檻。依原門檻已排定的五組完整尺寸複測均未達 2×，最大為 1.243×。84 列的完整尺寸合計估計為 8.252 → 8.321 小時，約增加 0.84%。有完整尺寸實測的七列用實測，其中五列為複測，另兩列取自暖快取 smoke 與冷啟動 pilot。其餘 77 列的縮小 wall-clock 乘上各掃描軸的完整點數／縮小點數之積。這個換算也會把固定開銷放大，不另校準 rounds、reps 或最佳化器走過的候選點。估值不是完整尺寸的實測。缺預設、逾時與兩側暖輪失敗的 18 列未納入合計。

## 依據

使用者分別在 2026-11-30 裁定共同浴與同波形比較，2026-12-03 裁定端到端量法與兩比特 k 校準，2026-12-06 裁定分批遷移，2026-12-07 裁定縮小篩查、同波形結果、逾時處理與本次端到端門檻。原始討論及量測工作檔未入庫。
