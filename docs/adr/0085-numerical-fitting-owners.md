---
status: accepted
date: 2026-11-12
---

# 0085 — 共用擬合數值的 owner

## 決策

`zcu_tools.analysis.fitting` 持有共用數值計算與具名結果。入口只收數值計算需要的輸入，不讀 lab 的 cfg、Result、Options 或 Analysis。數值陣列與數值或布林控制參數由呼叫端整理；ALLXY 另接收要建模的閘對序列。Lab 直接用其結果型別，不為同一結果另定一個型別，也不透過別的實驗取得工具。這樣雙比特 RB 能用單比特 IRB 所需的共同 IQ 投影與成對種子重抽樣所需的數值工具，而不依賴單比特實驗的資料選擇和畫圖。

規則涵蓋 ALLXY、IRB、雙比特 RB、gate-count quadrature 的共用 slope 擬合、phase modulation 及相位 unwrap 後的加權 slope 擬合。RB 與 IRB 的共同工具放在 `zcu_tools.analysis.fitting.rb`，從 `analysis.fitting` 匯出既有入口與結果型別；內部 helper 不因搬移而公開。即時圖與 IRB 擬合共用 IQ 投影，前者可單獨呼叫，不放寬擬合的輸入條件。[Fitting README](../../lib/zcu_tools/analysis/fitting/README.md)列入口與契約；各入口的 docstring 定義 shape、axis、單位及失敗條件。加權 decay fringe 另行納入，數值契約見 [加權 decay fringe 的輸入與共用頻率](../../lib/zcu_tools/analysis/fitting/README.md#named-fitting-results)。

**依據。** 使用者 2026-11-12 裁定搬移六組數值計算，算法沿用；2026-11-20 裁定合併 RB 與 IRB，見 [RB／IRB 數值工具合併的取捨](../discussions/2026-11-20-rb-errorbars.md#裁定與實作範圍)。加權 decay fringe 由 designer 2026-11-24 代裁，使用者未覆核。

### RB 圖上的 seed 間標準差

Fitting 計算每臂、每個 depth 的 seed 間樣本標準差。IQ seed 先投影到計算均值的同一軸。即時圖用該點已有的 seeds，擬合圖用實際納入擬合的完整 seeds；不足兩個 seed 不畫。這是跨 seed 的散布，不是均值的標準誤，也不取代 heralded 的 binomial 擬合權重。這項診斷不另加 shot-noise 參考線，也不把散布數值加進 Analyze 回傳。它不限制 pooled 圖另外呈現逐點 shot SEM，見[普通 RB 的圖例](../../zcu_lab/v2/two_qubit/rb/guide.md#read-the-figures)與 [heralded RB 的圖例](../../zcu_lab/v2/heralded/rb/guide.md#read-the-figures)。一般圖形政策見 [ADR-0092〈能推導的誤差棒都畫〉](0092-experiment-figure-presentation.md#能推導的誤差棒都畫)。

**依據。** 使用者 2026-11-20 裁定，見[用 seed 散布回答什麼問題](../discussions/2026-11-20-rb-errorbars.md#要從每個點看出什麼)。

## 實驗保留的責任

Lab 選擇資料、解讀保存軸、建立完整度遮罩及判定接受門檻，並擁有即時圖的 callback、最後的圖與摘要。Fitting 檢查數值輸入是否足夠做估計。實驗先決定測點代表哪個物理條件，哪些條件算有效；前者的數值檢查不替代後者的資料資格。例如 herald 的類別、符號與逐列門檻由實驗決定；雙比特 RB 的 `d=4` error 與信賴區間也由實驗解讀。IRB 的既有 `d=2` 比值仍由原數值入口處理，不套用雙比特的換算。

雙比特 RB 的 herald bootstrap 由實驗決定重抽哪些 seed identities，同一批 identities 用於每個 seed 的 survival 與標準誤，重複抽中的 identity 仍按次數計入。樣本交給既有數值入口統計與擬合，每格的標準誤由實驗從計數算出，統計與擬合只收標準誤。實驗不另算 seed 統計，也不從已聚合資料反推每格誤差。加權 decay fringe 的類別選擇、有效點、符號、ζ 與發布同樣留在實驗，見 [Idle ZZ 的頻率定號與 ζ 解讀](../../zcu_lab/v2/two_qubit/idle_zz/guide.md#assign-the-frequency-sign)及 [heralded Idle ZZ 的分類與估計](../../zcu_lab/v2/heralded/idle_zz/guide.md#read-the-figures)。

**依據。** 延續使用者 2026-11-12 裁定的搬移範圍，並沿用 [ADR-0072 的實驗計算與 GUI 接線分界](0072-module-boundaries.md#實驗計算與-gui-接線)。只服務個別實驗的選峰、投影或回歸，不因本裁定搬進共用 fitting。
