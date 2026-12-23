**讀者：** framework-dev、agent。從數值模擬入口找到模型、讀出與快取的呼叫契約。

# 數值模擬工具

`zcu_tools.simulate` 提供不匯入 QICK、裝置、GUI 或環境的數值工具。`simulate-closed` 禁止本套件直接或間接匯入其他 `zcu_tools` package；反向亦有 `C19` 禁止 `core` 依賴 `simulate`。見 [ADR-0072〈可執行投影〉](../../../docs/adr/0072-module-boundaries.md#可執行投影)。要組裝可取數的環境，從 [Simulators 的工廠入口](../simulators/README.md)開始。

| 要做什麼 | 入口 |
| --- | --- |
| 由電路參數求頻譜、矩陣元或 T1 | [Fluxonium](fluxonium/README.md)、[SQUID transmon](transmon/README.md)。 |
| 將具名控制演化到讀出開始 | [Evolution 的公開入口](evolution/README.md#public-entry-points)，包含如何建立模型、引擎與批次。 |
| 產生條件 IQ、統計或逐發讀出 | 從 [ADC 入口](adc/README.md)選輸出與取樣方式；時基交接、樣點與訊號約定見[讀出模型](adc/README.md#readout-model)。 |
| 接收線路的白雜訊模型，不求解量子態 | [`simulate.white_noise`](white_noise.py) 的統計、raw 和 seed 契約。 |
| 讓正值參數在明示時間上漂移 | [`drift.LogOU`](drift.py) 用呼叫端的秒數與 RNG 做 exact log-OU transition。設定、取樣時刻與 truth I/O 屬環境。 |
| 將控制脈衝換成迴路磁通 | [Flux source lines](#flux-source-lines)。 |

## Acquisition boundary

[`simulate.boundary`](boundary.py) 是 frontend 與環境共用的數值紀錄：`TimeBase` 定義有理數共用時鐘與整數 tick 轉換；`AcquireRequest`、`RoundRequest`、timeline slots 和 signals／statistics 在各自型別上定義單位、形狀與借用壽命。整數時基的交接見 [ADR-0084](../../../docs/adr/0084-simulation-integer-time-base.md#時間契約)；取數驗證、輪次與 ADC transport 見 [Program simulation](../program/v2/simulation/README.md)。

## Evolution and explicit populations

給 [`routing.evolve`](routing.py) `Engine`、含初始 DC density 的 `ModelSource` 和 `TimelineBatch` 序列，取回讀出起點的 DC-basis densities，不是步進軌跡。`SecularModel` 的模型欄位和單位見 [Evolution 的公開入口](evolution/README.md#public-entry-points)。共用浴和完整 collapse operators 的適用邊界見 [ADR-0078〈算法內聚，共用數值有單一 owner〉](../../../docs/adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)；慢載波、RWA、Dyson 與各族的取浴條件見 [Evolution kernels 的放行條件](evolution/kernels/README.md#family-適用域與放行)和[算法 owner](evolution/kernels/README.md#算法-owner)。`slow_envelope` 專算低載波恆幅單音，`dop853` 仍可直接積分。耗散 DC 的比價見 [Kernel 選路圖](evolution/kernels/README.md#選路圖)，channel 的儲存量見 [`SlowEnvelopeKernel`](evolution/kernels/slow_envelope.py)。

讀出前先用 [`populations` 或 `batch_populations`](evolution/state.py) 將 density 轉到目標基底的布居；基底向量是在同一座標中的有序欄。結果依目標態順序，不 clipping。交給 ADC 前核對[布居正規化與投影契約](adc/README.md#projection-readout-and-sampling)。要追查非有限結果、誤差或路由，見 [Evolution 的精度與失敗](evolution/README.md#accuracy-failures-and-lifecycle)及 [Engine capture](evolution/README.md#engine-capture)。演化用記憶體內準備資料，不讀寫離線 U-table 或持久 density。整次取數的合作式 Stop 與已完成輪的處置見 [ADR-0097〈FTF Stop〉](../../../docs/adr/0097-simulation-environment.md#ftf-stop-用合作式檢查點設計上-5-秒內)。

## FTF circuits and noise

[FTF physics](../simulators/ftf/physics/README.md) 組裝固定座標的 F1–SQUID–F2 模型。[`simulate.spectra`](spectra.py) 定義 loss spectra、各通道的參數與單位；[`simulate.dephasing`](dephasing.py) 提供純退相干工具。

[`baths.bath_spectrum`](baths.py) 在一組帶符號的 GHz 頻率查同一浴的方向譜，正值是放能，負值是吸能。入參不含矩陣元；[光子躍遷表](#光子躍遷表)用這個入口取得各諧波的損耗。

[`baths.grouped_rates`](baths.py) 用複數矩陣元，只配對同一噪聲來源、同一躍遷方向的近頻線。配對尺度用兩線中較小的總 linewidth；預設乘數 `k=49.59`，最低參與方向率為零。回傳共同跳躍、總及殘餘方向率與不匹配候選數。共溫 bath 在固定且無驅動時保留 Gibbs stationary state，但不保證是唯一極限；精確簡併的 active 躍遷會拒絕，非零的小能隙通過也不保證 secular 近似有效。[兩比特 Ramsey 校準](../../../docs/discussions/2026-12-06-secular-coherence-transfer.md)解釋乘數怎麼選，不是任意多能階模型的誤差界。總率如何交給 ADC、共同浴如何交給演化，見 [ADR-0078 的共用浴規則](../../../docs/adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)。

### 光子躍遷表

環境把同一 DC 能量基底的能階、裸腔頻率、耦合算符、浴、溫度和真空方向率交給 [`PhotonModel`](photon_transitions.py)。真空方向率的索引是 `[終態, 起始態]`，單位是 1/ns。單電路用 [`SingleFluxoniumModel.photon_model`](fluxonium/model.py) 傳入同一組損耗和 DC 磁通，聯合模型不填 `single_flux_phi0`。建表後不要改動輸入陣列。

[`PhotonTable(model)`](photon_transitions.py) 在光子網格上算一個裸腔載波週期，同時取準能階交叉和場混態後的額外耗散。交叉附近三個光子數標準差內，同一能態對只用交叉率。建構時不算任何格點，查詢需要更多光子時才沿同一組 Floquet 分支往上延長。每筆歷程只用到自己的峰值加五個標準差，最多 1000 顆光子；超過上限只保留端點的額外耗散。結果只由模型和這筆歷程決定，與先前的查詢和同批的其他歷程無關。若延長前 BLAS 設定變了，整張表重建，避免混用兩種捨入。

側帶耗散以每一格點、每個浴的最大矩陣元平方為基準。低於或等於該最大值的 10⁻⁶ 的項不求浴譜；頻率差小於 20 MHz 的項和 Purcell 浴保留原本 10⁻¹² 的門檻。零頻率項由交叉模型處理，不算側帶耗散。所有浴都略過 Boltzmann 因子低於 exp(−30) 的吸收項。這些門檻是數值近似，不是任意磁通、損耗或脈衝的誤差界。

`integrated_rates` 接受各時間段、各 DC 態的平均光子數，回傳 `[起始態, 終態]` 的額外躍遷率時間積分。兩顆腔同時有光子時，先相加兩張表的積分率，再由 `transfer_from_rates` 以單一 Markov 矩陣指數求轉移機率。單腔的 `transfer` 依序做這兩步。這項近似不重算逐段量子演化、不建腔的 Fock 空間，也不含零光子時已存在的躍遷率。

[`PhotonTableCache`](photon_tables.py) 讓一個環境的多次準備共用這些表。`PhotonModel` 的全部輸入逐位元相同才共用一張，所以換脈衝或接收器校準仍用原表，改 DC、溫度、腔參數或會造成躍遷的損耗則得到新表。`table` 借出一張表，準備期間一直持有它；準備結束時呼叫 `resize`，計入表長大的位元組，再淘汰最久沒用的表。容量由[環境的準備快取](../simulators/README.md#preparation-cache)分配。

借表時可另給[磁碟快取](#確定性數值的磁碟快取)，再由 `save` 把長大過的表各寫一次。每個模型只存目前最長的一張。磁碟鍵除了模型內容，還含格點設定、CPU 架構、NumPy 與 SciPy 版本及 BLAS 設定。檔案只存數值陣列，含延長所需的驅動分解與 Floquet 終點。讀回時檢查欄位、形狀、型別、格點、物理範圍與驅動基底的正交歸一性，不合格就重建。更改交叉判準、分步公式、浴譜、側帶截斷或檔案格式時，須提升 `PHOTON_TABLE_VERSION`。哪些環境可以存檔，見 [ADR-0078 的 MIST 例外](../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。

## Quantum resonator mode

[`diagonalize_resonator`](resonator_mode.py) 在完整 native qubit × Fock 空間對角化，輸出能量與降算符投影，用來算 dressed Purcell 損耗。它不建立演化模型。模擬器不支援顯式腔 Fock 態，見[機制目錄](../simulators/README.md#mechanism-catalog)；讀出腔用 [Fluxonium 的色散模型](fluxonium/README.md#modelpy--單-fluxonium-演化與讀出模型)。

## Flux source lines

[`lines.FluxLine`／`FilteredFlux`](lines.py) 先對各 source 套 causal delay 與 scalar filter，再混合到任意正數個 reduced-flux loops；DC 向量與迴路數須相符且有限。`DistortionTerm` 將帶符號的指數權重與正衰減時間加到 base lowpass step response。零 base time constant 保留瞬時 feedthrough；空 terms 保留一階響應。被動尾巴在一發內無 cutoff，不跨 shot。Planner 負責把連續磁通轉成演化輸入；線路工具不凍結讀出。[`ControlSequence`／`Envelope`](evolution/controls.py) 與 [`NumericModel`](evolution/model.py) 是連續控制與物理模型的數值輸入，本身不是取數 backend。

## 確定性數值的磁碟快取

[`simulate.numeric_cache.NumericCache`](numeric_cache.py) 只收[逐項核准的數值](../../../docs/adr/0078-evolution-module-boundary.md#損耗漂移下的結構與-preparation-lifetime)。數值 owner 給固定名稱、正整數版本與完整輸入鍵，負責編解碼、驗證與重建。數值語意或格式改變就升版。儲存層以 SHA-256 核對鍵與內容，不能代替數值驗證。首例見[光子躍遷表](#光子躍遷表)。

- 預設 `ZCU_TOOLS_SIM_CACHE=on`。建構前設為 `off` 可略過這一層，不影響記憶體或 Numba。其他值會拋 `ValueError`。
- 只用可信的本機個人目錄。SQLite 位於 `<user-cache-root>/simulation/numerics.sqlite3`，根目錄沿用 [Numba 的解析規則](#numba-machine-code-cache)。Windows 只用可保存 ACL 的本機磁碟。除目前使用者、系統和管理員外，其他帳戶不得在快取目錄或既有 SQLite 檔案取得權限。快取不放寬或修補權限，不使用網路磁碟。需要手動清理時，先關閉所有使用它的程序，再移除 `simulation/`，不要刪整個快取根目錄。
- 每筆最多 16 MiB。寫入或通過完整性檢查的磁碟讀取會更新使用日。UTC 日期相差 30 天即過期，下次存取資料庫時清理。記憶體命中不續期。所有 owner 與版本合計超過 1 GiB 時，按寫入順序淘汰。索引、空頁與交易日誌不計入，刪除資料不代表檔案立即縮小。
- 多個程序可以同時重算。每次寫入在同一交易內替換舊值及淘汰，讀者只會取得完整內容或未命中。鎖忙超過 20 ms、權限不足或資料庫損壞時會警告並略過失敗的操作，不自動刪庫。

## Numba machine-code cache

只從 `zcu_tools.simulate` 匯入 `value2flux` 或 `flux2value` 只需要 NumPy，不載入 Numba／SciPy、不掃描來源、不碰快取儲存區，也不設定 Numba 政策。首次匯入 `simulate.evolution`、`simulate.adc` 或 `simulate.compilation` 時，[共用 bootstrap](_numba_cache.py) 在 dispatcher 建立前設定一次程序全域的 Numba 快取。初始化失敗會傳遞例外；下次匯入會重試。

- 未指定 `NUMBA_CACHE_DIR`：用 `<user-cache-root>/numba/<digest>/`。`ZCU_TOOLS_CACHE_DIR` 若設定，必須是非空絕對路徑，否則拋 `ValueError`。未設定則用 `platformdirs.user_cache_dir("zcu_tools", "zcu_tools")`，平台查詢失敗時用 `<tempdir>/.zcu_tools`。 [Engine capture](evolution/README.md#capture-persistence) 共用此 root，解析方式和 [`utils.cache.user_cache_root`](../utils/cache.py) 相同，不必匯入 `utils`。
- 已指定 `NUMBA_CACHE_DIR`：用 `<NUMBA_CACHE_DIR>/zcu-simulate-<digest>/`。覆寫值在首次相關匯入前設定；改值須重開程序。背景編譯子程序收到原始設定而非展開後的目錄，避免疊第二層 digest。
- Digest 取 `simulate` 全部 `.py` 的相對路徑與內容，以及 Python、Numba、NumPy、SciPy 版本。任何來源不可讀就停止匯入；假定來源在程序期間不變。Numba 另檢查自己的 ABI／CPU keys。此隔離不追蹤別的 package、monkeypatch 或外部 native library，也不保證別的 package 跨模組快取的安全。
- Bootstrap 固定 `NUMBA_CACHE_LOCATOR_CLASSES` 為 `UserProvidedCacheLocator` 並重載設定。之後建立的 dispatcher 受影響，已有的保留原位置。儲存區不可用時 cached dispatcher 建立失敗，不回退到未隔離快取。

來源、版本與 signature 相符時，下次啟動可從磁碟載入機器碼，包含 ADC 的 raw dispatchers。快取不存模型、密度、preparation 或 IQ；匯入不清除舊 namespace。

### Declare background compilation targets

用 [`compilation.warmup_njit`](compilation.py) 宣告要背景編譯的 argument signatures。Decorator 在匯入時驗證簽名字串並建 cached dispatcher，但不編譯；worker 用 `compile_warmup_targets()` 編譯而不執行函式。連續一維陣列用 `[::1]`，可寫、唯讀與 `None` 分開宣告。字串可引用 `numba.types` 和模組內的型別；回傳型別由 Numba 推斷。Plain `@njit` 不加入暖機；原生 `@njit("signature")` 在匯入時就編譯。

未宣告的 signature 仍可執行；若編譯，`zcu_tools.simulate.compilation` 對每個函式及 signature 每程序警告一次。Cache hit 不警告；inline 函式不一定有獨立事件。驗第一次 Run 有無編譯應數 Numba compilation events，不以無警告判斷。啟動、等待與接手見 [Simulators 的背景編譯](../simulators/README.md#background-compilation)及 [ADR-0097 的分工](../../../docs/adr/0097-simulation-environment.md#背景編譯)。

## 數值改動與驗證

改 kernel、guard、成本或場景前走[模擬器維護流程](maintenance.md)，准入與量測分層見 [ADR-0096](../../../docs/adr/0096-simulation-validation.md)。[凍結輸入與參考解](evolution/README.md#frozen-numeric-inputs-and-references)說明 codec 與驗證；[速度排名](../../../docs/simulator-attempts/speed-ranking.md)索引實驗瓶頸與優化記錄，不是復算參考解的入口。

<a id="measured-performance"></a>

歷史實測見[單機 acquisition 與首輪磁碟快取對照](https://github.com/Axelisme/Qubit-measure/blob/94d3d97d7c2053da7088d8843a678901b9ed8982/lib/zcu_tools/simulate/README.md#measured-performance)、[Six fluxonium 的單音慢載波 Q1 布居校準](../../../zcu_lab/simulation_envs/six_fluxonium/field-guide.md#low-frequency-drive-evolution)及 [Colab 首次 Run 編譯證據](../../../docs/reference/simulator-warmup-validation.md)。計時與簽名覆蓋只適用於各記錄的測例，不是 GUI 開窗計時。
