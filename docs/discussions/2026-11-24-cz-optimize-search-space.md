---
date: 2026-11-24
status: active
superseded_by: null
related:
  - 2026-11-24-cz-optimize-native-labber-format.md
  - 2026-11-20-arb-asset-writeback.md
basis:
  repo: afe83cadce8c19ee1674131cfef2bf4c2db82181
  external: null
---

# CZ 最佳化只搜尋等長的 arb 脈衝

## 結論

2026-11-24，使用者選擇先只做一個等長 arb 搜尋家族。評估 0 仍照原樣播放校準脈衝和原 local Z，起點可以是 flat-top。後續候選固定在起點總長，I 對稱且中心可變，Q 反對稱。搜尋包含兩線共同的場倍率 g 和抵消 CZ 相位遞增的兩個 local Z 角，不包含兩線間的載波相位差。翌日[改用 FAST-DRAG 傅立葉權重](2026-11-25-cz-optimize-fourier-basis.md)表示候選形狀，保留等長與原樣播放的取捨。2026-12-21，使用者裁定[移除 CZ optimize 的普通與 heralded 入口](../storage-format-history/2026-12-21-two-qubit-experiment-removal.md)，本篇不再對應現行程式。

## 為什麼不另做 flat-top 家族

2026-11-23 比較過只調 ramp 與平台、用 g 取代平台時長，以及時長和 g 都搜。平台時長受時脈量化，不能取代連續振幅調整；g 則直接控制 2π 回返，和 [CZ amplitude 的振幅校準](../../zcu_lab/v2/two_qubit/cz_amplitude/guide.md)用的是同一個控制量。只調 g 又不能在當時的 flat-top 家族內搜尋時長。使用者當日選擇時長和 g 都搜，並加入兩個 local Z，因為改動波形或 gain 後，每次 CZ 帶來的單 qubit 相位也會變。

當時的 ramp 將中心鎖在 `(1, 0)`，FAST-DRAG 的中心卻不一定等於這個值。這意味著某些起點可以播放，卻不是可搜尋的形狀。隔天比較了把 flat-top 和 arb 分成兩家族、按照起點決定家族、以及只做 arb。兩家族方案讓 flat-top 的 ramp 中心固定為 1，arb 的中心不固定。使用者指出還沒實際使用過，懷疑是否需要額外的 flat-top 家族，選擇只做 arb，不再搜尋平台時長。保留 I／Q 的對稱結構避免節點數加倍，自由中心則納入原先被排除的形狀。

## 為什麼以複數峰歸一

若令 I 峰為 1，只要同一點 Q 非零，複數樣本就會超出播放範圍。直接拒絕超界會漏掉這類形狀。另一案先以複數峰歸一，再用增益補回候選自己的 I 峰，會讓 g 的可用範圍逐候選變動。

使用者同日覆核，接受非零候選的 I、Q 都除以複數包絡峰，候選的歸一因子不乘回 gain。g 只乘在每線固定的參考 gain 上。參考 gain 由初始擬合在縮放前的複數峰 P0、原帶號 gain 和 Program 的新舊輸出尺度比換算。這只替換 I 峰歸一的條款，不改 arb 家族或評估 0。

複數峰相同不代表 I 峰、脈衝面積或閘保真度相同。當時不新增保持 I 峰的模式，也不重設 CMA 的比例座標。若日後真的要搜尋 flat-top，再重開家族的選擇；能用 flat-top 作起點不是這項需求的證據。

## 依據

原始比較和裁決工作檔未入庫。Program 的 pulse 輸出尺度（當時 `lib/zcu_tools/program/v2/README.md` 的一節，已刪除）說明表示轉換的增益。CZ optimize 指南（當時的 `zcu_lab/v2/two_qubit/cz_optimize/guide.md`，已刪除）說明總長的範圍、播放與寫回，共用波形模組（當時的 `zcu_lab/v2/support/cz_optimize_waveform.py`，已刪除）定義候選樣本、P0 及參考增益的尺度比。[具名結果欄位](2026-11-24-cz-optimize-native-labber-format.md)記評估 0 為何不用擬合波形，[arb 資產寫回](2026-11-20-arb-asset-writeback.md)說明勝出候選如何發布。
