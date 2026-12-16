---
date: 2026-11-22
status: active
superseded_by: null
related:
  - 2026-11-22-ge-gate-split-from-diagnostic.md
  - ../adr/0072-module-boundaries.md
  - ../../zcu_lab/v2/figure-style.md
basis:
  repo_commit: af1ebbd9fb6437e88e0c7a080eca7a07795ed951
  external_sources: none
---

# GE 診斷圖保留四格

## 結論

2026-11-22，使用者選擇保留 GE 的四格診斷圖，把 assignment 移到兩列之間。左上用未轉正的原始 IQ 並標擬合中心，左下放合併直方圖與模型，右欄各放一種準備的擬合成分。當時同意 IQ bin 用準備點數多者的顏色，且直方圖柱子不加黑邊。隔天保留版面，改銳化混色並撤掉圖上的中心門檻判定。

## 為什麼四格不拆

[前次因參考磚碰字而決定先交寫回保護](2026-11-22-ge-gate-split-from-diagnostic.md#為什麼寫回可先交)。把 assignment 從左下縱軸標籤旁移到列間，就不必縮短 `Fraction per bin` 或拿掉分解。把 assignment 疊在 IQ 圖內又使窄磚文字太小。使用者看過 360×375 px、800×800 px 的參考圖後選這個版式：「保留4格，每一格其实都还蛮重要的」。

逐點疊畫會讓後畫的一組蓋住另一組。當時沒選按比例直接混色，因為同一 IQ bin 裡兩種準備的點數接近時，藍紅兩團都會偏紫，看不出哪組為主。改按多數取色，同數取中間色，總點數只改透明度。柱子不畫黑框，以免遮後方的顏色。

## 分工與當時的範圍

總標題當時列同次 fit 的 SNR、標準誤和中心警示。Core 決定何時畫及圖名，擬合 owner 的 renderer 只讀當次 covariance，不新增分析或保存欄位。兩個 core 和 adapter 共用 lab 的中心判讀，adapter 仍按原規則決定寫回初選；圖不讀 writeback note，也不反過來決定選取狀態。見 [ADR-0072 的分工](../adr/0072-module-boundaries.md#實驗計算與-gui-接線)。

先恢復 Single 的 `diagnostic` 和 Mux 的 `diagnostic_i`；[Mux core 的出圖說明](../../zcu_lab/v2/mux/singleshot_ge/core.py)可查 `i` 用哪個 tone 索引。Live、Fit 和 Post 散點也接上新取色，但保留各自的 IQ 座標方向。只有診斷圖左上改用未旋轉的原始 IQ。參考磚只驗版面，不能取代桌面 Analysis 與 Data 判讀。參考圖及原始討論未入庫。

## 後記（2026-11-23）

使用者比較取色後改選 γ=6 的銳化混色，不再只取多數色；也撤回圖上的門檻判定，確認品質值是事實、過不過門檻是判斷。總標題改列同次聯合 fit 的 SNR、SE 與品質值；中心相對誤差未過門檻的理由仍由 Writeback note 說明。[R4](../../zcu_lab/v2/figure-style.md#r4尺度跟著資料走)有取色、等比例與柱子的規則；[R3b](../../zcu_lab/v2/figure-style.md#r3b結果旁寫-fit-品質)說明圖上的品質值及寫回判定的分工。圖中的柱高、assignment 與擬合品質怎麼讀，見[單 tone GE 的讀圖說明](../../zcu_lab/v2/singleshot/ge/guide.md#read-the-figures)與 [Mux GE 的讀圖說明](../../zcu_lab/v2/mux/singleshot_ge/guide.md#read-the-figures)。
