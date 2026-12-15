---
date: 2026-11-19
status: active
superseded_by: null
related:
  - lib/zcu_tools/simulate/fluxonium/branch/floquet.py
  - lib/zcu_tools/simulate/fluxonium/branch/full_quantum.py
  - zcu_lab/simulation_envs/integer_fluxonium/field-guide.md
  - zcu_lab/recipes/mist_power_trace.py
  - zcu_lab/recipes/mist_drive_frequency.py
  - zcu_lab/recipes/mist_flux_dep.py
  - docs/discussions/2026-11-03-repeated-readout-chain.md
basis:
  - "repo@d1034e121（main）"
  - "數值結果來自一次性 qutip 5.3.0／scqubits 4.3.1 模擬：scqubits 能譜、非 RWA 量子化腔 branch analysis、QuTiP Floquet 與 Sambe gap、Floquet–Markov 速率、量子化腔 Lindblad。程式與輸出在未入庫的工作檔；本文寫入方法、參數、數字與結論"
  - "一個獨立核對 agent 以自寫程式重算 An 的 g／χ 校準、g↔18 位置與 E_C 敏感度、drive-frequency 線、平滑浴速率比、parity crossover 與 g↔9 線、Wang／Liu 參數自洽性，皆一致"
  - "Mencia et al., Integer Fluxonium Qubit, PRX Quantum 5, 040318 (2024), arXiv:2403.16780v2"
  - "An et al., Hardware-efficient erasure-error detection with an integer fluxonium, arXiv:2607.27123v1（前印本）"
  - "Liu et al., Converting qubit relaxation into erasures with a single fluxonium, arXiv:2601.11086v1（前印本）"
  - "Wang et al., Erasure Conversion in Integer Fluxonium Qubits, PRX Quantum 7, 020339 (2026), arXiv:2603.21003v1"
  - "Nesterov & Pechenezhskiy, Phys. Rev. Applied 22, 064038 (2024), arXiv:2402.07360v2；Dumas et al., arXiv:2402.06615；Zwanenburg et al., arXiv:2606.17866v1；Thorbeck et al., Phys. Rev. Lett. 132, 090602 (2024)"
  - "Measurement-induced state transitions across the fluxonium qubit landscape, arXiv:2604.08515（只用於說明其掃描範圍）"
  - "外部來源存取日 2026-11-19"
---

# Integer fluxonium 的 MIST 與 erasure check

## 結論

整數磁通和半磁通的甜點都以 joint parity 限制量測誘發態躍遷（MIST）。不同之處在於半磁通的近簡併對是兩個計算態 g/e，integer fluxonium 的近簡併對卻是 e/f；在 gf 編碼裡，一個是 erasure 態，一個是計算態。精確在零磁通時，單頻 drive 不會讓 e、f 經零光子避交叉交換，偏離甜點約 10⁻³ Φ₀ 就可能破壞這項保護。

An 模型的 bright-e 讓兩個計算態都暗，將 MIST 風險集中到 erasure 態；還要在整段 pulse 和 ring-down 中維持 g、f 的腔 pointer 相近。最危險的是把 erasure 變成無旗標的邏輯錯誤，或漏進不會被標記的高態。沒有通用的安全光子數。An 裝置在 check 時的 e→g 弛豫加快，本文的閉系統 MIST 和平滑浴都不能解釋；窄頻損耗可以重現量級，但不是已證實的機制。

## 問題與比較方法

使用者要求用論文裝置與 QuTiP、scqubits，研究 integer fluxonium 和一般 fluxonium 的 MIST 差異。第一輪偏向替 An 的裝置歸因後，使用者重申沒有實機，目的是找出 integer fluxonium 及 erasure check 的特有機制，同意調參讓機制容易看見。以下調參案例不是器件預測。

模型取 $H/h=4E_C\hat n^2+E_L(\varphi-2\pi x)^2/2-E_J\cos\varphi+f_ra^\dagger a+g_n\hat n(a+a^\dagger)$，$x=\delta\Phi/\Phi_0$ 是以零磁通為原點的外加磁通座標；零磁通與半磁通對應 $x=0$ 和 $x=0.5$。耦合 $g_n$ 乘完整無因次電荷算符 $\hat n$，不先乘 $|n_{ge}|$。$\chi_{ij}=f_{r|i}-f_{r|j}$ 取腔頻全差，沿用 An Appendix B。

- **量子化腔。** 依 Dumas 2024 的非 RWA branch analysis 對角化 joint Hamiltonian，用 $a^\dagger$ 接續光子階梯，零磁通時分 joint parity 算。這裡 $N$ 是光子階梯的 Fock 指標。
- **半經典 drive。** 用 $2g_n\sqrt n\cos(2\pi f_dt)\hat n$，以 QuTiP FloquetBasis 看週期平均成分和 Sambe gap，$n$ 是 drive 的光子數參數。零磁通時按反射加半週期平移分類，Floquet 副本比較時要乘 $(-1)^m$，$m$ 是副本指標。
- 兩法在基準點找出同樣的夥伴。重算 Nesterov 與 Pechenezhskiy Fig. 2 在 Φ=0.1 的 0↔4 共振，得 $N=31$、gap 14.0 MHz；論文為 30、約 15 MHz。LC cutoff 160–190、retained levels 40–64、Fock pad 16；窄線取 Δn=0.025–0.05。加大截斷後 e 線與 g↔18 的中心與 gap 不變。6.10 和 7.59 GHz 附近的粗圖未收斂，不用來判讀混合深度。
- Repo 當時的 [Floquet 分支程式](../../lib/zcu_tools/simulate/fluxonium/branch/floquet.py)預設 flux=0.5，逐 branch 在 $t=0$ 各自取 argmax。[量子化腔的 calc_branch_population](../../lib/zcu_tools/simulate/fluxonium/branch/full_quantum.py)回傳 $\langle N_q\rangle$。用於 integer 時要明傳 flux=0；$\langle N_q\rangle$ 也分不出 e/f 混合和高態混合，因此研究另寫依 parity 辨識的版本。

### 裝置的基準值

| 來源 | $E_J/E_C/E_L$（GHz） | 編碼 | 讀出及校準核對 |
| --- | --- | --- | --- |
| Mencia 2024 D | 6.78/1.47/0.22 | ge，f 算 leakage | 7.46 GHz，κ/2π 15 MHz，χ01 14.3 MHz，未報 g、tone。由 χ01 全差反推 $g_n=114.9$ MHz；模型 $f_{03}=7.24$ GHz，實測 6.86 GHz。 |
| An 2026 Cycle 1 | 5.056/1.392/0.193 | gf，e 為 erasure | 裸腔 7.39109 GHz，tone 7.39020 GHz，$g_n$ 97 MHz，κ/2π 1.448 MHz，1.1 µs，$n_e\approx1.7$。用 $\chi_{ge}=1.86$ MHz 校準得 $g_n=97.117$ MHz；預測 $\chi_{gf}=-6.18$ kHz，在實測 −11.9±13.8 kHz 內。 |
| Liu 2026 | 7.07/1.72/0.32 | gf，e 為 erasure | Tone 6.993 GHz，κ/2π 1.02 MHz，1.6 µs，未報裸腔與 g。用 e 腔與 χ01 校準印刷參數，預測 $\chi_{02}=+0.044$ MHz，實測 −0.147 MHz。 |
| Wang 2026，理論 | 4/2/0.133 | gf，e 為 erasure | 13.634 GHz，$g$ 0.3 GHz，κ/2π≈0.318 MHz。印刷 Hamiltonian 給 pull 0.739/6.819/0.753 MHz，表列 0.378/3.820/0.379 MHz；原文排除明文的 half-χ 或 √2 解釋。 |

Mencia 2024 的四個裝置都以 ge 編碼，只用 D 對照 parity 和能階。[Repo 的 Device D 同源合成環境](../../zcu_lab/simulation_envs/integer_fluxonium/field-guide.md)可以對照電路基準，但沒有跑本文的 MIST 或 check 模擬。An、Liu 才是直接做 gf erasure 的實驗。

## 零磁通與半磁通的共同規則及差異

兩個甜點都守恆 $P_q(-1)^{a^\dagger a}$，其中 $P_q$ 是 qubit 的反射 parity，$(-1)^{a^\dagger a}$ 是光子數 parity。$|i,N\rangle$ 與 $|j,N-k\rangle$ 間要開 gap，兩個 qubit 態的 parity 必須滿足 $p_ip_j=(-1)^k$。對同一個高態、同一 $k$，近簡併對只能有一員接上去。最接近的裸共振未必最危險，例如 An 的 g→12 三光子僅偏 +112 MHz，卻受 parity 禁戒。

零磁通的 g 在中央井；e、f 是 ±2π 側井 fluxon 態的反對稱、對稱組合；$|3\rangle$ 是中央井 plasmon。An 的 g 有 99.6% 權重在中央井，e/f 分別有 97.5%/99.0% 在側井。半磁通的 g/e 則都超過 99.9% 在 ±π 雙井。An 的 $|n_{g3}|=0.489$，$|n_{ge}|=0.093$；7.391 GHz 腔中，g 的弱場 dressing 有 96.6% 來自 g→3。讀出時 g 像由 plasmon 主導的 transmon，e、f 則連到側井高態。

成對線在 Mencia D 可見於 g→3（7.2418 GHz）和 f→5（7.2380 GHz），e→5 禁戒。用 An 電路把 $E_L$ 改為 0.160 GHz，e→7、f→8 兩光子線分別在 4.4726、4.5305 GHz，gap 為 5.33、4.19 MHz；交錯配對的數值 gap $<4\times10^{-12}$ MHz。半磁通的 g/e 對適用同樣的選擇規則。

在精確零磁通和單頻 drive 下，e、f 的 generalized parity 相反，$k=0$ 不開 gap。偏磁後，An 在 $|\delta\Phi|\approx2.16\times10^{-3}\Phi_0$（$f_{ef}=30.5$ MHz）、Mencia D 在 $6.6\times10^{-4}\Phi_0$（$f_{ef}=10.8$ MHz）便各有約 15% 混合。甜點附近新開的線只有 Hz–kHz 大小的 gap；離開後例如 An 的 g→9 二光子線，零磁通禁戒，$|\delta\Phi|=0.027$–$0.030\Phi_0$ 時在 $n_g=4.3$–20.7 開 1.35–6.81 MHz 的 gap，兩側鏡射。

### 閉系統的光子數門檻不能跨裝置比較

| 電路與讀出 | 分支、光子數差 $k$ | 算到的位置及型態 |
| --- | --- | --- |
| Mencia D，$g_n=114.9$ MHz、$f_d=f_r$ | g→3、f→5，1 | $n\approx8$–9 為平滑 dressing，失諧約 −218、−222 MHz。 |
| 同上 | e↔24，5；3↔16，3 | 窄線分別在 $n\approx39$、$n\approx16$；e 的 gap 為 0.111 MHz。 |
| An C1，check tone | g↔18，4 | 第一個可解析的成分交換，Fock $N=149$、Floquet $n=155.9$，gap 1.53 MHz。$E_C$ 少 1% 即移到 $n=28.9$，gap 0.051 MHz。 |
| 同上 | e→6、f→5，1 | 平滑混合，至 $n=150$ 都未達 25%。125 levels 時 e↔81、$k=-16$ 在 $n\approx104$ 有極窄 gap，無法定量。 |
| An C1，固定腔改 tone | g→8，2，7.111 GHz；e→16，3，7.560 GHz | 前者在 $n=1.7$ 的 gap 0.748 MHz，後者在 $n=8$–10 換態。離腔 280 MHz 時維持同光子數約需 $1.5\times10^5$ 倍輸入功率。 |
| An 電路，等 e 對比改腔到 8.0 GHz | f↔12，2 | $N=9$、$n=14.2$，gap 0.938 MHz；7.0、7.2 GHz 時至 150 未見。 |
| Wang，13.634 GHz | e↔10，1；e↔48，5 | $n\approx22$ 先平滑混合，$n\approx106$ 出現 gap 0.343 MHz 的窄線。 |
| Liu，印刷參數 | g↔18，6 | $n\approx152$ 有窄線。改用另一組可重現低能譜的擬合，該線消失，改在 $n\approx27$–29 先混合 e↔7 二光子。 |

以 $n_{crit}$、$f_r/f_{ge}$ 或 $E_J/E_C$ 排序會漏掉每態的 plasmon 矩陣元、$k$ 光子失諧、parity，以及達到同一資訊量需要的 $g_n$。Nesterov 2024 也指出 $n_{crit}$ 不是 MIST 門檻。arXiv:2604.08515 的圖固定半磁通、排除 $|g_{ij}/\Delta|\ge0.15$，不能直接套用：Mencia D 用 $g_n=100$ MHz、7.46 GHz 時，0↔3 就約為 0.248。

$E_L$ 是 integer fluxonium 的主要取捨：增加耐偏磁程度，代價是較強的耦合及較早混到高態。在 An 電路固定 8 GHz 腔及 $g_n$，$E_L$ 由 0.12 增至 0.30 GHz，$f_{ef}$ 14.4→165 MHz，磁通 crossover 0.0016→$0.0086\Phi_0$；同時 $|n_{ge}|$ 0.062→0.245，e→6 的 25% 混合點由 $n>50$ 降到 $n=4$。

弱場 $\chi_g=\chi_f$ 也不能排除強場下的交叉。An 電路改 $E_L=0.120$ GHz、$f_r=f_d=9.077$ GHz、$g_n=172.3$ MHz，差動 Stark shift 使 e/f 在 $n=8.19$ 真交叉；偏磁 $10^{-4}$、$10^{-3}\Phi_0$ 開出 0.89、8.94 MHz gap。An 原參數反而拉大間距：$n=0$、1.7、100 對應 30.5、33.7、204.5 MHz，dressed crossover 由 0.00216 升至 $0.00239$、$0.0166\Phi_0$。

## Erasure check 會把哪一種錯誤留下

Check tone 的位置決定哪個輸入暴露於 MIST。選 e 的 dressed 腔頻作 tone（bright-e，An 與 Wang 用法），把光子主要放進 erasure 態。An 模型在同功率下，bright-e 得 $(n_g,n_e,n_f)=(0.22,1.70,0.22)$；用 g/f 的 dressed 腔頻（bright-gf）是 $(1.70,0.22,1.70)$，中點為各 0.64。e→g/f 使本應被標記的 erasure 消失；g↔f 是無旗標 bit flip；g/f→e 雖是假 erasure，仍有位置可用，只增加 erasure 成本。漏進其他高態也未必被抓到。調參例的 e↔16 中，$|16\rangle$ 在 matched-template 座標（code=0、e=1）只有 0.126，較像計算態；f↔12 的 $|12\rangle$ 為 0.688。

### 不漏態仍可能洩露邏輯資訊

Check 全程應維持 $\alpha_g(t)\approx\alpha_f(t)$，兩者是 g 或 f 條件下的腔場。An 在 Φ=0 時，which-path 指數 $D=(\kappa/2)\int|\alpha_g-\alpha_f|^2dt=6.3\times10^{-5}$/check，偏到 $0.003\Phi_0$ 後為 0.086。直到 $N=20$，$\chi_{gf}(N)$ 仍小於 $\chi_{ge}$ 的 1%。要 $D<10^{-3}$ 則須 $|\delta\Phi|<8.0\times10^{-4}\Phi_0$，比保布居的條件更嚴。

把 An 電路調到共振翼，$E_L=0.19201$ GHz、$f_r=7.9886$ GHz、$g_n=160$ MHz，bright-gf 且 $n_0=2$ 時，一次 check 的 gf Ramsey contrast 少 1.39%，相位 +0.18 rad，但終態 $P_{12}$ 只有 0.049%。這時 coherence 先反映問題；再靠近共振至 $E_L=0.19198$ GHz，contrast 損失 16% 與 $P_{12}=9.6\%$ 同時出現，沒有普遍的先後。用同一電路改 bright-e 並保持相同 e–code pointer 距離，which-path 指數由 $1.4\times10^{-2}$ 降為 $1.2\times10^{-5}$。

共振翼案例單次 check 的複相干因子為 $0.986 e^{i0.179}$。逐次相乘後，100 次的 contrast 為 0.246；不補償單次 Stark 相位，通過的樣本中 Ramsey 錯誤由 6.4% 升至 59.5%。An 參數下取 $\delta\Phi$ rms 為 $3\times10^{-4}\Phi_0$，100 次 check 的 contrast 在每次獨立偏移時為 0.975，每 shot 固定偏移時為 0.573。磁通雜訊的時間相關性會改變累積結果。

### 經過共振後的布居取決於 tone、腔頻和 pulse 邊緣

保留 An 電路與 κ，讓線性標稱光子數 10 在共振上。Bright-e 的 e↔16（$k=3$，$f_r=7.5605$ GHz、$g_n=140$ MHz）由 e 起始，在 1.65 µs 等待後得到 $(g,e,f,L)=(0,0.66,0,0.34)$。Bright-gf 的 f↔12（$k=2$，$f_r=7.9968$ GHz）則由 f 起始得到 $(0,0,0.62,0.38)$，L 表示漏態。腔頻朝避開共振的方向挪 12 MHz，plateau 光子數反增到約 9.2，排空後漏態卻降到 $4\times10^{-5}$、$7\times10^{-5}$。邊緣由 20 ns 放慢到 450 ns，末端漏態約為 49%、52%；匹配 pulse 能量後為 38%、41%。也可能在下降段回復，例如 g↔8 的 $|8\rangle$ 從 plateau 59% 降到排空後 8%。這些模型只含共振子空間，不含 qubit 浴。

### An 實驗的 20 µs 還沒有歸因

An 的 e→g $T_1$ 由 idle 的 200–300 µs 降至 check 中的約 20 µs。用 An 原參數及 $n_e=1.7$，閉系統 e branch 的 g/f 裸權重只有 $1.1\times10^{-5}$、高態權重 0.25%；無 qubit 浴的有限脈衝在 pulse end 給 $P_g\approx4.7\times10^{-6}$，不足以解釋。

Floquet–Markov 加入介電、電感及濾波 Purcell，以 idle 的 f→e、e→g、f→g 的 $T_1$ 校準，1164 組參數得到 e→g 的 check/idle 速率比 0.9989–1.0001，$T_1\approx250$ µs。Ge 的 $k=\pm1$ sideband 對奇浴算符禁戒；偶殘餘通道含 $k=-1$ 熱吸收，速率也不夠。

若在 ge 線之下 2 MHz 假設一個 TLS，HWHM 0.10 MHz，check 改變 ge 發射線的位置和線形後可得約 20 µs，pulse end 的 $P(g|e)\approx5\%$。這只證明窄帶損耗在量級上可行，並不唯一。Thorbeck 2024 實驗看到讀出讓 $T_1$ 變長或變短；An App. L 也提出譜線展寬碰到 TLS 的解釋。不能把 branch 權重、排空後布居、$1-e^{-1.1/20}=5.35\%$ 和實測 false negative 7.8±1.7% 互換；實測分類還含準備、門檻、效率及躍遷時刻。An 跨 cadence 的 RB 附加誤差 2.49±0.19%/check 也不能由 pointer dephasing 解釋，來源未定。

## 對量測的含義及仍未解的事

當時的 [mist_power_trace](../../zcu_lab/recipes/mist_power_trace.py)、[mist_drive_frequency](../../zcu_lab/recipes/mist_drive_frequency.py)、[mist_flux_dep](../../zcu_lab/recipes/mist_flux_dep.py)分別掃 gain、tone 和磁通，量的是 probe 後平均 IQ，不是轉移矩陣 $T(j|i)$。若要從重複讀出估古典轉移，可另讀[讀出鏈的估計方法](2026-11-03-repeated-readout-chain.md)，該討論沒有上述 check 的 Ramsey 數字。若用在 integer fluxonium，要分別準備 g、e、f。甜點附近，mist_flux_dep 需要 $5\times10^{-5}$–$10^{-4}\Phi_0$ 的步距，原預設約 $0.005\Phi_0$ 會跳過 e/f 的混合尺度。不同 tone 或磁通下，同一 gain 對到不同腔內光子數，需要逐點換算。可逆 dressing 和雙次穿越未必在 post-probe IQ 留訊號。

要驗 An 的損耗來源，還需要 idle $T_1(f_{ge})$ 掃描和 check-on 線形，並用同一組參數預測另一個 tone。單模高能階的誤差足以移動所有高光子數的預測，例如 Mencia D 的 $f_{03}$ 差 0.38 GHz。Zwanenburg 的 11 個 MIST 區域中有 5 個要算 array modes，此處未建模。An 在 $n\approx104$ 的 e↔81 是否在動力學上重要，仍不知道；Wang 和 Liu 未公開能重現各自 χ 的擬合參數或 convention。

原始工具模組、各子題腳本與 npz／csv 輸出未入庫。裝置參數與實驗數字取自 frontmatter 所列論文；存取時 An、Liu、Zwanenburg 為 arXiv 前印本。Tone、漏態分類、which-path、e/f Stark 交叉、脈衝邊緣和重複 check 的調參示例只含共振子空間或少數近腔 block，沒有全 lab-frame Lindblad、TLS／array modes、完整高態級聯或逐發 IQ；中點 tone 的強場 e 分支在 $N=50$ 未收斂。這些是機制示例，不給 assignment 或 RB 預測。
