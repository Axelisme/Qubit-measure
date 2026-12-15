---
date: 2026-10-21
status: active
superseded_by: null
related:
  - zcu_lab/simulation_envs/FTF/field-guide.md
  - lib/zcu_tools/simulators/ftf/environment/README.md
  - docs/discussions/2026-10-16-ftf-simulation-speedup.md
  - docs/discussions/2026-10-17-ftf-dyson-guard-and-classification.md
basis:
  - "repo@14c13fbea：半古典 finite-drive 腔模型 partial land，CKP 對完整 Lindblad 的驗收維持未通過"
  - "研究工作檔（歷史項分解、候選 closure、成本計時）未入庫；結論與必要數字寫在本文"
---

# CKP 的約化腔模型：六點精度通過，全圖成本不合格

## 結論

2026-10-21，使用者先同意落地半古典腔模型，有真實物理對應的算法另外研究，不以它擋其他工作。候選比較後又選擇研究 joint Fock 的速度，沒有接受以半古典精度收尾。當時沒有同時滿足精度與成本的約化模型。Dense displaced-Fock 截到總激發數 2 時通過六點精度，但耗時約為半古典模型的 42 倍，2,550 點外推 4,466 秒，遠超 200 秒目標。保存的 joint Fock Lindblad 參考全圖實跑 714 秒，起點反而較好。[Joint Fock 性能研究的配對表](2026-10-21-joint-fock-performance-study.md#比較範圍)區分這組 714 秒與另一設定的重測外推，也列六點 `Pe`／shot `σ` 門檻、solver 和 cutoff。

## 目標：補上有限驅動下的 CKP 缺口

[FTF field guide 的舊板 CKP（conditional phase 校準）對照](../../zcu_lab/simulation_envs/FTF/field-guide.md#cavity)記掃描設定及兩種模型各自的 e−g 腔中心差；半古典 Run 和獨立兩能階 × 兩腔 Fock Lindblad 用同一 κ、χ、drive、Γ1／Γ2、時序與溫度，中心差仍達 18.57 倍的 scaled SE，沒過驗收。`14c13fbea` 是保留此限制的部分落地；本文沒有記下面原型的量測 commit。

診斷把差異定位到模型不等價，而非實作 bug。半古典 Stark 頻移 `Σ(χe|αe|²−χg|αg|²)` 不等於 Lindblad 的 coherent-overlap 相位項 `Re Σ(χe−χg)αe*αg`；半古典外線 dephasing 係數又只有 Lindblad 的一半。只拿掉段平均仍有 0.03–0.04 的局部 `Pe` 差。於是研究改問：哪些腔歷史必須保留，才能逼近 Lindblad 且在 200 秒內算完圖？

## 六點能分辨哪些腔歷史

從保存的 Lindblad 參考取單一腔頻率 `rf`、三個 qubit 頻率 `q`、兩種 preparation，共六點。每點 4096 reps，`Pe` 的逐點 shot 標準差 `σ` 為 0.0040–0.0053。

| 歷史項 | 在六點比較的受控變體 | 最大 `ΔPe` | 超過 `σ` 的點 | 當時判定 |
| --- | --- | ---: | ---: | --- |
| Qubit flip 留下的非真空腔激發 | `Γ1=0` 的 exact 減 polaron-vacuum | 0.0374 | 5／6 | 必須留 |
| Jump 後的腔 transient | Full 減「jump 時腔重置到 pointer」 | 0.0000072 | 0／6 | 這六點的門檻下可捨棄 |
| 有限驅動高階項 | Full 減 `Ω²` 弱響應 | 0.0062 | 2／6 | 不能只留 `Ω²` |
| `Γ1` 布居演化 | Full 減 no-jump exact | 0.0057 | 不作獨立判定 | 必須留 |

三項效應重疊，不能將差值相加。單一 `rf`、三個 `q` 不足以識別五參數 line fit。約 −12.5 kHz、+6.1 kHz 是單事件相位代理的解析尺度，不能當 CKP 中心通過或失敗的證據。

## 考慮過的候選

| 候選 | 保留的歷史 | 六點最大 `ΔPe` | 半古典耗時倍數 | 2,550 點外推與判定 |
| --- | --- | --- | ---: | --- |
| Polaron-vacuum | Coherent cross phase、兩 port dephasing、瞬時 overlap | 0.037，中心不可辨識 | 1.19 | 未外推；否決。與 Lindblad 的差異主要來自丟掉 flip 的非真空激發，擴樣不能修復 |
| Displaced-Fock N1 | Flip residual、完整 `Ω`、`Γ1`、jump transient | 0.0089（`1.95σ`） | 10.7 | 1,118 秒；精度和成本都沒過 |
| Displaced-Fock N2 | 同 N1，總激發上限從 1 提到 2 | 0.00144（`0.36σ`） | 約 41.9（原摘要列 41.95） | 4,466 秒；六點精度過、成本沒過 |
| Displaced-Fock N3 | 同 N2，總激發上限提到 3 | 0.0002 | 143.3 | 15,236 秒；只作 cutoff 診斷 |
| 單 Gaussian | Mean、covariance、flip／jump source | 無法定義 | 未定義 | 否決；無法表示所需 coherence |

Displaced-Fock 從腔驅動開始連續演化兩條 no-flip pointer。用 displacement 把 density 移到 pointer 框架，再投影到 `n1+n2≤N` 的 Fock 子空間，再解有限維 Lindblad。投影後的 displacement 不再 unitary，`Γ1` 通道的 tail 也被截斷。Dense 顯式 DOP853 被 off-resonant 第二腔的最大虛頻率 690 rad/µs 限住。當時沒有實作 interaction picture、implicit 或 sparse solver。

單 Gaussian 的障礙不是速度。Coherence block `ρ_ge = c(|α⟩⟨α|−|β⟩⟨β|)` 的 trace 為零，一階矩卻非零；單一指數型 Gaussian 無有限表示。Ground 初態的 coherence trace 本來就是零，沒有補 epsilon 來湊計時。

714 秒是保存參考在另一設定的實跑，不能拿它算同條件速度比。成本分母是固定 commit 的 16 能階半古典 production 入口，分子是兩能階 displaced-Fock，在獲分配的重型量測時段以單核、BLAS=1 量三輪取中位數，並非同維度 solver microbenchmark。原始工作檔與 JSON 未入庫，本文沒有記原型的確切量測 commit；表中全圖數字是外推，不是相同條件下的全圖實跑。使用者挑 joint Fock 而非繼續優化 N2 時，後者的 4,466 秒外推也比已保存的 714 秒全圖參考不利。

## 留下的問題

當時還沒量 joint Fock 的 sparse Liouvillian 加 Krylov、逐 `rf` 共用 preparation 及自適應 cutoff 能省多少，也沒量擴充到 16 能階的成本。其他 `rf`、完整 `q` 線形、κ 和 fit-window 穩定性、其他溫度及強驅動也未驗；六點 `Pe` 通過不能外推中心精度或更嚴門檻下的 jump transient 取捨。

## 依據

數字取自 2026-10-21 歷史項、候選推導與計時的綜合研究報告。[FTF environment 的腔驅動契約](../../lib/zcu_tools/simulators/ftf/environment/README.md#cavity-drives)供查半古典入口；若要追此前的效能工作，[FTF 速度研究](2026-10-16-ftf-simulation-speedup.md)記 twotone 的重算與批次化，[Dyson guard 和分類](2026-10-17-ftf-dyson-guard-and-classification.md)記分段選路的固定成本。這些不是本篇的六點精度或腔中心證據。
