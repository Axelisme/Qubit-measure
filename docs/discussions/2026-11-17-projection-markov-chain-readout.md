---
date: 2026-11-17
status: active
superseded_by: null
related:
  - ../adr/0078-evolution-module-boundary.md
  - ../adr/draft/simulation-environments.md
  - ../../lib/zcu_tools/simulate/adc/README.md
  - ../../lib/zcu_tools/simulators/single_fluxonium/environment/README.md
  - ../../lib/zcu_tools/simulators/six_fluxonium/environment/README.md
basis:
  repo_commit: ed552a79b287db464bce43c1414252f221f16fdb
  acceptance_commit: 60cc37798469a6e7aee259f7c2f9958bde5cc606
  external_sources: none
---

# Projective read 的輸出改成 Markov chain

## 結論

2026-11-17，designer 依使用者授權，把 single／six 的 projective read 從枚舉 outcome history 改為逐點 Markov chain。Raw 和 trace 沿 chain 逐 shot 取樣；integrated 依狀態計數，不展開全部路徑。ADC 擁有共同 bins 的編碼器，six 的 integrated 合併也使用它。原 2 GiB 拒絕門檻移除，`projection_prune_floor` 改為逐點的 identity 近似，欄位、範圍與預設不變。使用者同日追認這些取捨，包含有 projective read 時同 seed 取樣改變、當時的舊 private replay archive 拒讀、bins 不是實際 shot 路徑。

本次不改 FTF：當時 FTF history 帶腔記憶，僅 DC 末態不足以決定後續。[後來的 FTF Markov 方案](2026-11-22-ftf-projective-markov.md)另外改了 FTF 投影後的腔場假設。[ADR-0078〈Projective read 的 Markov chain 表示〉](../adr/0078-evolution-module-boundary.md)記現行表示的責任分工。

## 為什麼不能保留完整 history

使用者 11-16 要求解決 OOM，把選方案交 designer。預設 `chain/amp_rabi` 有 51 個 gain 點、21 levels、150 µs initial delay、15 次 projective read 加一次 terminal。Single 的原模式連合法輸入也會被 2 GiB 預算拒絕；此次要找能在 8 GiB process cap 下跑完的最小改動。

原 runner 為 P 個點、K 條 histories、S 個狀態保存 `weights (P,K)`，每個 read 另存 `populations (P,K,S)`，K 隨投影次數指數成長。在 `ed552a79b` 的調查，21 levels 單點實測 K=183,665、populations 471 MiB，花 15.5 秒，峰值 RSS 3.94 GiB。若 51 點沿用同 K，一份輸出估 23.5 GiB，建構複製後 47 GiB。ADC integrated 還有 K·S 個 categories，單 channel 的 conditional means 算術估計為單點約 0.92 GiB、51 點約 47 GiB。51 點、21 levels 實測在第 12 次 split 被擋，候選 K·S 為 1,089,501，workspace 約 2.48 GiB；51 點的 4–21 levels 都失敗。

若維持 dense 輸出和 2 GiB 預算，只在文件說明可行範圍，這個掃描在 21 levels 仍最多容納兩點。Caller 每次拆 1–2 點，依 15.5 秒 × 51 點估約 13 分鐘，每批仍有 K·S 展開，並須保留 delayed raw 所要的輸出，或改 lazy 抽樣契約。整數 history 加上依末態索引的 terminal 仍有指數成長；只交 integrated 的各 read 邊際計數會丟掉 read 間的路徑關聯，raw／trace 仍需 dense 輸出。用前綴樹抽出本輪實際路徑作 category，數量還會隨 reps 成長，當時估 `10^6` reps 單 channel 約 12 GiB。

## 哪些資料足以抽樣

當時 single／six 的 rank-one DC 投影，使每段輸入可由 plan、點、時間與投影後 density 決定。精確鏈的路徑機率是首個 read 的 population 乘上每次條件轉移的機率。因此 `simulate.adc.ProjectionChain` 只存每點的初始 populations、每個後續 read 依前一狀態的轉移表。51 點估約 2.7 MB；integrated 的 bins 每 channel 約 4.2 MB，均不隨 reps 成長。程式取平均只用 `ChannelStatistics.sums`，six 原合併器也已有累積邊界的 bins 做法。

Integrated 先按初始分佈抽 reps 的 multinomial counts；後續每個來源態按自身的 count 和轉移列抽流量，按目的態相加得到下一讀的 counts。各 read 的 state histogram 用累積邊界編到共同 bins；E 個 read、S 個狀態，每點最多 `1+E(S−1)` bins，本例 321。推導與 `Fraction` 窮舉驗過，各 read 的無雜訊 totals 聯合分佈與逐 shot 抽完整路徑相同，但共同 bins 不表示實際路徑。現行讀出契約見 [ADC 的 chain 表示、bins 與逐 shot 抽樣](../../lib/zcu_tools/simulate/adc/README.md#projection-chain-sampling)。

## 為什麼把低機率列設成 identity

保留一個低於 floor 的近似來源態，不續演化，令轉移留在原狀態。不刪機率、不需重正規化，也沒有全剪光的空列。刪機率時逐列重正規化和全體重正規化會得出不同路徑律。schema 設 `extra="forbid"`，移除欄位會讓原有 YAML 讀不進來；保留卻不讀是相容分支，而 floor=0 已給精確 chain。

固定初始分佈與 solver 轉移矩陣，路徑 total variation（TV）不超過每步近似 source marginal 中被設 identity 的機率總和。Floor 小於 `1/S` 時，每步至多 S−1 個低於 floor；15 次轉移、21 態、floor=`1e-9` 的界是 `3.0e-7`，不含 solver 或選路誤差。單個 read 的平均 I/Q 差除以中心直徑，不超過 TV；若條件化於機率 π_A 的 herald，界放大為 `2TV/π_A`，這時 π_A 至少 `3.0e-4` 才保證不超過 `2e-3`。原 history 剪枝的 21 態單點曾實測丟掉 `1.19e-4` 機率。

判斷逐點進行，不讓同次 acquire 的相鄰點改變一點的近似。同一 plan 可用所需狀態的聯集演化，但某點低於 floor 就不用該列。改成逐 plan 要等其所有點都低於 floor 才停；把同一 request 的所有 plans 一起判斷則須在同 cavity、同 route pattern 的 plans 間同步轉移，將 event 放在外層迴圈、plan 放在內層；跨不同 cavity 又沒有共同狀態軸。當時 native 只有單 template，例如 `chain/amp_rabi` 51 點、`twotone/chain` 301 點；當時只有 six 會有多 template；同 route pattern、同 cavity 的各點按 active incident tone 數分開。這種跨 plan 方案所謂不隨分組改變，也只在一次 preflight 內成立。

三種範圍沒有普遍的呼叫數或精度排序，誤差界相同。3 態、2 點、2 次轉移的 `Fraction` 窮舉只用有效 stochastic kernel，不是物理 workload。找得到逐點少呼叫（5 對 6）或 TV 較小（0.12·floor 對 0.98·floor）的例子，也有將整個 request 的 plans 合判比逐 plan 少（10 對 11）。首度使用不同轉移列後，下一步 marginal 也會不同。當時沒有裁定或文件回答一點的近似能否依其他點。逐點在兩種答案下都能使用，不比另外兩者普遍更貴，也不必把 template 邊界交代給使用者。這沿用原 history 剪枝的逐點判斷與 plan 聯集演化。當時診斷按採用 mask 計 `continued_states[p][t]`，不看矩陣值是否恰為 identity；`uncontinued_probability[p][t]` 加未採用來源態的機率，t 共 reads−1。含 prefix 的 `evolution_calls` 記真實呼叫，不能用各點採用數倒推。

## 哪些舊約定保留

使用者 11-12 已允許整理後的輸出不逐值相同，只要誤差達標。原 ADR-0078 列 outcome weights、各 event populations 與 conditional sums 為可重用產品；這次把初始分佈和轉移列納入同一規則，並以逐點 identity 接替舊草稿已核准的全域 history 剪枝與重新正規化方向。單 carrier CTMC raw 那次改動承諾的是直接平均維持 conditional moments 與既有 RNG stream，該承諾不延伸到本次的 projective 取樣。無 projective read 與 FTF 仍走原路，遵循單 event 的 RNG 順序和既有 unprojected parity 測試。`ed552a79b` 為避免 OS kill，曾採用使用者接受的依末態共用 density 和 2 GiB 超限 `ValueError`；去掉指數型輸出後不保留該預算錯誤，不是承諾任意輸入不 OOM。當時 single private replay 升版，比照舊版本契約拒讀；[隔日移除 replay 的決定](2026-11-18-remove-private-replay.md)記後來改用 capture 的方向。依 apply-call 組成改結果的問題，也有[撤 gain grouping 的先例](2026-10-18-direct-integration.md)，但不是同一項使用者裁定。先前使用者允許為速度少一點一致性，條件是可能的 kernel 皆在 `2e-3` 內且歷史可控；這項規則也沒有裁定一個點能否受其他點影響。

## 依據

下列把成本 probe 和 8 GiB 下的最終驗收分開。

調查用 tracked single fluxonium 預設模型，21 levels、floor=`1e-9`，drive 580 MHz constant 1 µs，gain −0.3 到 1.0，readout 7,000 MHz、gain 0.1、1 µs。`ed552a79b` 的 51 點成本 probe 先用目的態剪枝並重正規化，實測 44.3 秒、557 MiB 峰值、121 次 evolve（8 GiB scope），不是採用的 identity。Identity 當時估 121–316 次，316 次外推約 114 秒。

記憶體上限須有 cap 下的峰值 RSS 證據。`60cc37798` 以 8 GiB、swap 0 scope 量峰值 RSS 作驗收，使用 `tools.family_pareto_settings` 的 tracked `SINGLE_MODEL` 與 `BOARD_PROFILE` 加上述設定，不是使用者本機校準。`ChainAmpRabiExp` 編譯一次，21 態的輸入核對 1 plan、51 點、16 reads；100 reps，floor=`1e-9`。各 seam 單獨量一次，未做 e2e。

| Levels | Seam | Wall 秒 | 峰值 RSS MiB | Evolve 次數 |
| --- | --- | ---: | ---: | ---: |
| 21 | producer | 70.0 | 778 | 139 |
| 21 | integrated | 0.11 | 406 | 0 |
| 21 | raw | 6.6 | 550 | 0 |
| 12 | producer | 9.1 | 480 | 144 |
| 12 | integrated | 0.06 | 399 | 0 |
| 12 | raw | 5.8 | 540 | 0 |

RSS 含 import 與 setup，wall 只包該 seam；兩個維度的差混有 JIT／cache，不能當縮放倍率。逐點跨轉移的 `uncontinued_probability` 總和，最大為 21 態 `1.875e-8`、12 態 `1.864e-8`。原工作檔未入庫。Tracked 合成校準不證明使用者本機會選同一 kernel。記憶體仍隨點數線性成長，raw 另隨 reps 長。是否把同一狀態跨 plan 合併送給 Engine 與逐點規則無關；native 只有一個 template 時沒有差別，six 則會改 batch、reuse key 和峰值，待多 template profile 顯示 setup 佔比高後再議。
