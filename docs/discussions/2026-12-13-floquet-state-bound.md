---
date: 2026-12-13
status: active
superseded_by: null
related:
  - lib/zcu_tools/simulate/evolution/README.md
  - lib/zcu_tools/simulate/evolution/kernels/floquet.py
basis:
  - "repo@bfa0ca88a0f4：finite-Fourier 狀態上界試驗的數值基線"
  - "repo@5e4cbce644a5da1b986d173232479cc2c0778910：原 k=0 與 retained-sideband 放行"
---

# Floquet k=0 的實際狀態誤差上界

## 結論

2026-12-13，使用者裁定選路與精度判斷應採用當時已知的狀態。試作因此用保留路徑的 density 估計省略項，再以 Gronwall 不等式界住兩條路徑的差。這只比較同一組有限 Fourier 諧波，不是連續原方程的誤差保證。

試作另加一條供二階 modal Dyson 播放使用的 k=0 放行，不取代原 k=0 與 retained-sideband。前兩條放行及新放行的預算比例見 [Evolution kernel 表的 Floquet 列](../../lib/zcu_tools/simulate/evolution/README.md#kernel-summary)，拒絕後如何重選見[選路圖](../../lib/zcu_tools/simulate/evolution/README.md#decision-graph)。[ADR-0078〈選路與 guard 拿得到執行當下的資訊〉](../adr/0078-evolution-module-boundary.md#前置條件guard-與數值失敗)記何時要等實際 density、如何在同 frame 攤 kick，以及拒絕後由誰重選；本篇只記省略界的推導。

## 問題

舊算子範數界不看 density，會連幾乎沒有布居的能階也照最壞情況計入。例如 Stark drive 主要耦合這些能階時，省略項在當前狀態的作用比算子範數小。只跑一條 Gibbs 初態的 ODE 也不能界住其他輸入；只取路徑網格的最大值則漏掉格間的峰值。

## 推導

### 比較的方程

以下 `T` 是段長，不是載波週期。`L_F` 是 Floquet quasienergy 的交換子生成器，`B₀` 是浴的零模。令 `L₀ = L_F + B₀`。`P(t)` 保留 probe 在 Stark 諧波軸的零模，仍包含 probe 自身的載波相位。`Δ(t) = B(t) + V(t)` 收錄浴與 probe 在這個軸上省略的諧波。從同一個 frame 內的 density 出發，`ρ` 走完整有限諧波 generator，`ρ̄` 走 `L₀ + P`，兩者差記作 `δ = ρ−ρ̄`。`Φ̄(t,s)` 和 `S(t) = exp(t L₀)` 為 CPTP，由其對偶的算子範數收縮可知，它們對任意矩陣的 trace norm 收縮。下文 `‖·‖₁` 是矩陣 trace norm，`‖·‖` 是它的誘導範數。`s₀ = max(1, ‖ρ(0)‖₁)` 也覆蓋帶小數值誤差的 continuation 輸入。

### Kick 和殘差

浴 kick 是 `Q = Q₁ + Q₂`。對每個 Stark 諧波先在 `L₀` 的 modal 座標近似解 Sylvester 方程。`Q₁` 的右側是核心浴諧波，`Q₂` 的右側是 `−Q₁ B_core`。低於除數門檻的分量不相除。Probe kick 是 `X = −2πi[G,·]`，以 Hilbert quasienergy 差和組合載波作除數。令 `K = Q + X` 和 `DK = K′ − [L₀,K]`。對 Duhamel 式的 `Φ̄(t,s) K(s) ρ(s)` 分部積分可得：

```text
δ(t) = K(t)ρ(t) − Φ̄(t,0)K(0)ρ(0) + ∫₀ᵗ Φ̄(t,s)F(s)ρ(s) ds
F    = Δ − DK + [P,K] − KΔ
F_B  = B − DQ − QB
F    = F_B + (V − X′ + [L_F,X]) + B₀X − X(B₀+B) + [P,Q+X] − (Q+X)V
```

直接重算 `F_B`，所以浴的近共振分量與 Sylvester 殘差仍在式內。對沒組裝的浴諧波，付 `(1+q)Σ‖B_tail,j‖`，其中 `q = Σ‖Q_j‖`。合併後略過的 `F_B` 小係數也付其範數。令 `A_j` 是保留的 `F_B` 係數，`p`、`v`、`x` 分別界住 `P`、`V`、`X` 的全時段範數。直接對上式取範數和可得 `f ≥ sup‖F‖`、`k = q+x ≥ sup‖K‖`。這兩個上界不看輸入。

Liouville 算子的誘導範數可用 Hilbert–Schmidt 算子範數的上界乘 `√M`，其中 `M` 是 Hilbert 維度。另一個上界由 Choi reshuffle 的 SVD 給出。把 `A(ρ) = Σ_i L_i ρ R_i` 寫成左右乘，再用 operator Cauchy–Schwarz 得 `‖A‖ ≤ sqrt(‖Σ_i L_i†L_i‖₂ ‖Σ_i R_iR_i†‖₂)`。兩者取小。直接對 density 或其作用矩陣取的 SVD 不乘 `√M`。

### 數值路徑與誤差

用 `L₀ + P` 的一階 modal Dyson 路徑 `z = z₀ + z₁` 來界 `ρ̄`。旋轉初態 `r = U_F†ρ_in U_F` 使用 Fourier frame。以 `U_F` 的 polar factor 作 exact 初態的 frame，兩個初態差至多 `ε₀ = s₀ ‖U_F−polar(U_F)‖₂ (1+‖U_F‖₂)`。

寫數值 eigensystem 為 `V_m, Λ, W_m`，`u = W_m r`。零階路徑是 `z₀(t) = V_m exp(t Λ)u`。令 `g_a = exp(T max(0, Re λ_a))`、`E = L₀V_m−V_mΛ`。用收縮性積分 ODE 殘差，得到整段的零階誤差：

```text
ε_free = ε₀ + ‖V_m W_m r−r‖₁ + T Σ_a ‖E_a‖₁ |u_a| g_a
```

一階項的數值 source 是 `V_m W_m P z₀`，不是 `P z₀`。令 `c_a` 界住數值一階解 `z₁` 的模態係數，不是 source 的係數。則一階誤差至多：

```text
ε_first = T Σ_a ‖E_a‖₁ c_a + pT [‖V_m W_m−I‖ (s₀+ε_free) + ε_free]
```

令 `d = λ_b + iσν − λ_a`，其中 `ν` 是 probe 角頻率，`σ = ±1` 是兩個載波相位分量的符號。每個一階 divided difference 的模長 ≤ `exp(T max(0, max_a Re λ_a)) min(T, 2/|d|)`。第一項來自積分表示，第二項來自指數相減。乘初態模態係數及 probe coupling 後按絕對值加總，得到 `c_a`。末端的 `z(T)` 則直接用 divided difference 值計算。

`z` 漏掉的 Dyson 餘項取 `s₀(pT)²/2` 和 `pT(Σ_a ‖V_m,a‖₁ c_a + ε_first)` 的較小值。前一式在第二層 Duhamel 保留 exact propagator，套收縮與 simplex 面積；後一式對 exact 一階項再積分。這個一階界只用於比較路徑。計算省略項的作用時，路徑界 `ε` 由 `ε_free`、`ε_first`、上述一階 Dyson 餘項，以及 zero-mode convergence 與 frame 額度相加。細網格點數為偶數、粗網格取其偶序點時，細減粗的 zero mode 差等於 Nyquist 係數的相反數，因此 convergence rate 取現行 rate 與 `‖B_Nyquist‖ + |gain|(‖comm(X_Nyquist)‖ + ‖comm(Y_Nyquist)‖)` 的較大值。此式的 `X_Nyquist`、`Y_Nyquist` 是 probe 正交分量的 Fourier 係數，不是 probe kick `X`。

### 對整條路徑取作用範數

對每個 `A_j`，分開處理 `|Im λ_a| ≤ 0.1 rad/ns` 的慢 mode 與剩餘 mode。慢 mode 在 100 個等寬區間的端點求 `Σ_j ‖A_j z_slow(t)‖₁`。若步長 `h`，`H = Σ_{j,a slow} ‖A_j V_m,a‖₁ |u_a λ_a²| g_a`，線性內插與真路徑的差 ≤ `h²H/8`。用範數的凸性，端點範數的梯形面積加上 `T h²H/8` 即界住慢 mode 的積分。快 mode 不取樣，直接加 `T Σ_{j,a fast} ‖A_j V_m,a‖₁ |u_a|g_a`。浴 Fourier phase 的模長為一。

一階積分另加 `T Σ_{j,a} ‖A_j V_m,a‖₁ c_a`。將 `z` 換成 `ρ̄` 再加 `T ε Σ_j ‖A_j‖`。同一套慢／快 mode 算法也界住 `Qρ̄` 的全時段 supremum，這時用最大端點值加 padding，不用梯形面積。

Probe 以 `r` 當固定參考。對任何時間，`‖ρ̄(t)−r‖₁` 至多是 reconstruction 差、`Σ_a ‖V_m,a‖₁ |u_a| min(1+g_a,T|λ_a|g_a)`、`Σ_a ‖V_m,a‖₁ c_a` 與 `ε` 的和。各個 probe 諧波先作用在 `r` 上取 trace norm，再加誘導範數乘這個漂移上界。未組裝的尾項乘 `s₀`。對 `B₀X` 先算各 `X_j r`，接著左作用 `B₀`，最後補漂移。對 `X(B₀+B)`，則先界住 `(B₀+B)ρ̄`，再乘 `x`。其餘乘積依序用 `Qρ̄`、`Pρ̄`、`Vρ̄` 或 `Xρ̄` 的作用界。每組分項仍能與輸入無關的範數界取小。

### 回饋與終點預算

在 kick 恆等式代入 `ρ = ρ̄ + δ`。兩端先對 `K(0)r` 和 `K(T)z(T)` 取 trace norm，再付 `k(ε₀+ε)`。令 `a(t)` 為對參考路徑的端點、積分及數值補量。用全段積分上界與 `sup‖Qρ̄‖₁ + x s₀` 取代終點值，即得 `a(t) ≤ A_*`。若 `k < 1`，由 Gronwall 得：

```text
(1−k)‖δ(t)‖₁ ≤ A_* + f ∫₀ᵗ ‖δ(s)‖₁ ds
D = A_* /(1−k),  α = f/(1−k)
‖δ(t)‖₁ ≤ D exp(αt)
‖δ(T)‖₁ ≤ a(T) + ‖K(T)‖ D exp(αT) + (1−k)D (exp(αT)−1)
```

最後一項積分整條 prefix envelope，不用較鬆的終點最大值乘 `T`。終點省略界含上述路徑誤差對省略項的作用；對完整有限諧波方程的放行帳還另加 convergence 和 frame 本身的額度。對實際的二階 modal Dyson 播放，另以指數級數界 `exp(pT)(pT)³/6` 限制三階以上項；若初態 trace norm 大於一，這一項亦乘 `s₀`。周期播放的局部 RK4 誤差估計不是整段的同類證明，因此沒有這條 state-aware 放行路徑。

## 界的適用範圍

推導假定保留路徑和零階傳遞完全正且保跡（CPTP），沒有要求完整有限諧波 generator 在取樣點之間保持正性。Convergence 和 frame 額度沒有認證未取樣諧波、frame ODE 的全域誤差、浮點捨入或 eigensystem。

原始討論與試作未入庫。實作如何選浴諧波並分 core 與 tail，見 [state model 與 kick 組裝](../../lib/zcu_tools/simulate/evolution/kernels/_floquet_state_model.py)；如何加總各作用界及檢查點，見 [state bound 實作](../../lib/zcu_tools/simulate/evolution/kernels/_floquet_state_bound.py)。[`floquet.py`](../../lib/zcu_tools/simulate/evolution/kernels/floquet.py)先篩哪些列能走 modal 播放；對這些候選，[`StateCheck`](../../lib/zcu_tools/simulate/evolution/kernels/_floquet_plan.py)才查含 `s₀` 的播放誤差預算。這些連結不是試作收據。
