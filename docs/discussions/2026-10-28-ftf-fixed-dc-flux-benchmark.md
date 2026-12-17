---
date: 2026-10-28
status: active
superseded_by: null
related:
  - ../../lib/zcu_tools/simulators/ftf/physics/README.md#flux-pulse-evolution-and-limits
  - ../../lib/zcu_tools/simulate/evolution/README.md
  - ../adr/0078-evolution-module-boundary.md
basis:
  repo_commit: 84e9a420abe862b5f2ea38b86272fc4037f3ebb6
  external_sources: none
---

# FTF 固定 DC 投影：flux reset 的截斷差與失敗上限

## 結論

這次只量到界限，未認證 reset fidelity。F1 從 `0.4 Φ0` ramp 到 `0` 再返回時，M8 和 M16 在同一組 DC 最低八態上仍有大差異；M16 只是成功執行的最大尺寸，不是真值。第一個 M24 和唯一 M32 參考都撞到 phase／gauge quadrature 的 4096-node 上限，其他五個 M24 沒跑，不能算失敗。成功的合成場景每點 0.379–4.333 秒，長 hold 可用常數段表示，當時沒有足夠證據為此更換算法。

## 在 `84e9a420a` 量了什麼

用合成的非對稱 F1／C／F2 模型，不是擬合的實機，也沒有微波 drive。目的在量固定 DC 投影的 population 差，以及截斷、ramp 和 hold 的成本，不是驗 UI 或 state machine。

| 模型輸入 | 設定（GHz、ns、K、Φ0） |
| --- | --- |
| DC 與溫度 | F1、C、F2 都是 0.4；0.08 K |
| F1 的 EJ、EC、EL | 3.0、0.8、0.6 |
| F2 的 EJ、EC、EL | 3.3、0.7、0.55 |
| Coupler 的 EJmax、EC、asymmetry | 10.0、0.3、0.2 |
| g1c、g2c、g12 | 0.05、0.06、−0.04，乘完整 charge operator |
| Native 截斷 | Fluxonium 24、coupler ncut 8；每個 local circuit 保留 4 或 5 能階，parent dimension 為 64 或 125 |
| F1 baths | `q_cap=1e4`、`q_ind=2e5`、`xqp=1e-7` |
| F2 baths | `q_cap=1.2e4`、`q_ind=2.2e5`、`xqp=1e-7` |
| Coupler bath | `q_cap=2e4` |
| 純退相干與 residual photons | 關閉；兩個 resonators 的 charge coefficients 和 thermal occupation 均為零 |
| 執行 | 演化預算 `1e-4`、一 worker，BLAS、OMP、MKL、Numba 各一 thread |

主序列是 F1 cosine ramp、constant hold、cosine return、2 ns DC terminal。每條 ramp 在 2 ns DAC 格點取樣，長 8、32 或 128 ns。主網格 `tau=0`、`park=0`，固定 DC joint 投影保留 `M=8、16、24` 態，各規劃 local4、local5；M32 只排 local5／ramp8 一個參考。

主網格一律 hold 18662 ns。先從八個 M／local 組合的公開 park model 取最大的第一激發態 outflow lifetime（3732.292 ns），乘五後向上取到 2 ns 的倍數。Lifetime 是 `1/sum_i R[i,1]`，`R[target,source]` 是公開 directional rates，並不是整個多能階模型的 mixing time。

另用 M8／local4／ramp8 跑 C 到 0、F2 到 0、F1 到 0.25、F1 到 0 且 `tau=20`。每點從自己的公開 rates 算 hold，沒有套用 F1 的 lifetime。`tau=20` 兩側各保留 `40tau` 的 causal settling，中段用兩個端點表示常數 plateau，略過的指數殘差小於 `0.4*exp(-40)=1.7e-18 Φ0`；沒有把濾波過渡改成階躍。

## 同一組 projector 下的差異

每點都透過 `native_embedding()` 回到相同的 oscillator × charge × oscillator 座標，再投到 local5／native24／ncut8 模型的 DC 最低八態 projector（K8）。沒有用各自的能態索引假裝對到相同態，也不把 K8 population 重新正規化；K8 外的 mass 另報。

M32 失敗後，選同 ramp 的 M16／local5 作未認證基準，排除對自身的零差。`p0` 是共同 DC projector 下最低能態的布居。下表是模型間差異，不是對真值的誤差上界。

| 每條 ramp | M8／local5 p0 | M16／local5 p0 | K8 L1 差 | M16 的 K8 外 mass |
| --- | ---: | ---: | ---: | ---: |
| 8 ns | 0.809094 | 0.626069 | 0.359636 | 0.0309563 |
| 32 ns | 0.809094 | 0.626069 | 0.359636 | 0.0309563 |
| 128 ns | 0.810178 | 0.626874 | 0.360355 | 0.0307602 |

8 ns 時 p0 差 0.183025，K8 L1 差 0.359636，遠超 `1e-3` 判準，不能推薦 M8 用於這個 `0.4 Φ0` excursion。初始 DC Gibbs 的 K8 L1 已差 0.129075；用 reset 前後的變化量相比仍差 0.355126，差異不只來自初態 Gibbs 截斷的重正規化。固定 M16 和 ramp 時，local4／local5 的最終 K8 L1 差為 `3.843e-5` 至 `3.855e-5`；這一組 local 對照不能代替 M 或 native 收斂。兩種 M 都提高了各自模型的 p0，也不能據此判定截斷正確。

| M8／local4 覆蓋點 | Hold ns | Hold／outflow lifetime | 最終 p0 | p0 增量 | Ordered final 對 park Gibbs L1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Coupler 到 0 | 20202 | 5.00010 | 0.584616 | 0.162209 | 0.001903 |
| F2 到 0 | 6618 | 5.00094 | 0.820889 | 0.398481 | 0.042425 |
| F1 到 0.25 | 8068 | 5.00055 | 0.563061 | 0.140654 | 0.007203 |
| F1 到 0，tau20 | 10346 | 5.00050 | 0.787744 | 0.365336 | 0.052531 |

五倍 outflow lifetime 沒有保證全系統達到 Gibbs。表中的差還含 ramp 路由與 terminal 段，不能單獨當 plateau mixing error。覆蓋點都沒有更大 M 的對照，不能據此認證任何幅度可用區，包括 `0.15 Φ0` excursion；native cutoff 也沒有做收斂比較。

18 個成功的正式點與成本診斷點中，最大 trace 誤差 `2.84e-13`，最小 density eigenvalue 0.001877，這只檢查 density 的數值合法性。沒有 clipping 或 renormalization；K8 外約 `−1e-14` 的 mass 保留為浮點殘差。

## 成本與表示

下表是同 commit 各點內部 wall，含模型、timeline、levels、演化與保存，不含 process 啟動和 imports。每點用新 process、新 JointModel 和 Engine，共用同版磁碟 Numba cache。各點 quadrature 工作量不同，不能只用 level 數擬合成本。

| M／local | ramp8 秒 | ramp32 秒 | ramp128 秒 |
| --- | ---: | ---: | ---: |
| 8／4 | 0.718 | 0.379 | 0.855 |
| 8／5 | 0.824 | 0.568 | 0.853 |
| 16／4 | 4.106 | 1.885 | 1.799 |
| 16／5 | 4.333 | 1.903 | 1.917 |

M8 三種 ramp 分別有 6、18、64 個 unique quantized levels，waveform nodes 是 11、35、131。開模要 0.003–0.010 秒，M8 的 level 建構 0.017–0.286 秒。M16／ramp8 演化較慢，row 少不代表較快。Tau2 小 pilot 曾保守外推六個 M8 點 90–246 秒，實測合計 4.196 秒；以 M8 為基準，按 M³ 縮放演化成本、按 M² 縮放 level 成本，對 M16 外推每點 2–6 秒，實測是 1.799–4.333 秒。M24 每點 6–18 秒和 M32 的 40 秒上限只是估計，提早失敗沒有量到成功成本。

四個覆蓋點依表列順序為 0.395、0.432、0.427、2.091 秒。Tau20 有 811 nodes、90 個 unique levels、98 個 `adiabatic_map` rows 與一個 `t4` park row。有效正式點和 hold 診斷合計 24.878 秒；加上 pilots、失敗和表示錯誤的全部演化嘗試，內部 wall 合計 41.234 秒，不到十分鐘。峰值 RSS 約 276 MiB，含 imports 與 JIT，不能當成模型陣列大小。

### Hold 拉長不必加格點

| M8／local4／ramp8 hold | Nodes／timeline bytes | 建 timeline 秒 | 演化秒 |
| --- | ---: | ---: | ---: |
| 18.662 µs，正式點 | 11／672 | 0.108 | 0.551 |
| 186.620 µs，診斷 | 11／672 | 0.154 | 0.503 |
| 1866.200 µs，診斷 | 11／672 | 0.137 | 0.445 |

這三次沒看到演化成本隨 hold 增長。Tau20 另做只建 timeline 的對照，4、40、400 µs 都是 811 nodes、29088 bytes，warm build 約 4 ms。不能外推其他 pulse 表示也有同樣成本。

### 八項 FIFO 不是所有工作都重算

公開 eigensystem 依同順序查兩遍。7、8 個 unique levels 的第二遍各重用 7、8 個原 array；9、32 個都沒重用，第二遍各 1.83、5.69 ms。同一 workload 的 ModelSource 第二遍保留全部 level models，約 4–19 µs，第一遍為 19.8–93.8 ms。前者超過 FIFO8 可重算，後者沒有同樣的八項限制。Continuous quadrature 另用 FluxExpansion 建瞬時 Hamiltonian，不能都算成 JointModel FIFO miss。Array identity 重用只是這版觀察，不是新增 API 保證。

## 失敗邊界與沒有補跑的項目

| 輸入 | 失敗位置 | 演化／總 wall 秒 |
| --- | --- | ---: |
| 舊 pilot：M32／local4、F1 0.4→0.2、tau2、ramp8、hold20 ns | Evolution prepare 的 phase／gauge quadrature 到 4096 nodes 未收斂 | 約 4.17／4.799 |
| 正式 M24／local4、F1 0.4→0、tau0、ramp8、hold18662 ns | 同上 | 2.039／2.256 |
| 唯一 M32／local5 參考、F1 0.4→0、tau0、ramp8、hold18662 ns | 同上 | 2.515／2.952 |

正式失敗點先成功建完 quantized level models 和公開 rates，接著才在演化 quadrature 失敗，並非 active exact-degeneracy 的 bath-rate raise。三迴路已走過的 levels 沒有觀察到此 raise，不能外推所有 flux 和 M。其餘五個 M24 按成本與未認證界限決定不執行。當時沒有提高 quadrature 上限、沒有替 M32 試更多參數，也沒有硬把 ODE 當替代真值。本次未量 exact ODE 慢路徑。上表的慢成本界限只量到撞上 quadrature 上限為止，不是 ODE 吞吐量。

第一次 M8／local4／ramp128 合併相同 quantized level，遺失實際 ramp-end 邊界，127 rows 都走 `adiabatic_map`，不能當有效 reset。使用者核准腳本加公開 `segment_boundaries`，只補跑該點一次；保留原錯誤資料，沒重跑其他成功點。

## 近似與待查原因

當時 continuous waveform 的 `adiabatic_map` 保留 ordered populations、只衰 coherence；有效正式點另有 `t4` 的 constant park，不是把保留人口當 reset。Ramp 遠短於 T1 時，忽略 ramp 內弛豫可作近似；接近 T1 會低估弛豫。Quadrature 收斂不認證 slow-motion、noncrossing 或 nondegenerate 的物理絕熱條件。當次未用精確非絕熱動力學驗 8、32、128 ns。

8、32 ns 的 terminal 2 ns DC 段各有 `t4`；128 ns 的 terminal 段與最後 return motion 共用 row，仍是 `adiabatic_map`。因此不同 ramp 的人口差不能當物理收斂曲線。同 ramp 的 M 對照則都用同一物理序列與邊界表示。

下一步原先分成兩題：先重現並處理 M24／M32 的 quadrature 不收斂，區分高態截斷、能態排序、gauge transport 或積分條件；再在同 DC K8 projector 下分別驗 M、local 與 native 的收斂，區分固定 DC joint 投影與 local／native 截斷對 M8／M16 差異的貢獻。較大的 M 未必較準。當次只把這兩題交給後續模擬器效能研究，未改 engine、kernels、family 或 cache。

## 依據

數字都屬 `84e9a420abe862b5f2ea38b86272fc4037f3ebb6` 的公開 `simulate.ftf` 模型與 flux API、`simulate.evolution` 的 TimelineBatch、Engine 和 native embedding。算法與 cache 語義以當時 README、docstring 為準。原始腳本、逐點 JSON／NPZ、CSV、PNG、命令和失敗 logs 未入庫。後續的固定座標截斷與 flux 模型見 [FTF physics](../../lib/zcu_tools/simulators/ftf/physics/README.md#flux-pulse-evolution-and-limits)，`t4`／`adiabatic_map` 的後續路由與布居行為見 [Evolution kernel 表](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)。[ADR-0078 的 Evolution 黑盒邊界](../adr/0078-evolution-module-boundary.md#黑盒邊界是-simulateevolution)與[算法內聚](../adr/0078-evolution-module-boundary.md#算法內聚共用數值有單一-owner)供查模組分工，不記這次停跑或補跑的個別決定。
