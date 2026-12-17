---
date: 2026-11-21
status: active
superseded_by: null
related:
  - zcu_lab/v2/support/measure/mux_forms.py
  - zcu_lab/v2/mux/onetone/guide.md
  - zcu_lab/v2/two_qubit/guide.md
  - docs/adr/0073-measure-form-derivation.md
  - docs/adr/0093-acquisition-reduction-and-masks.md
  - docs/discussions/2026-11-21-herald-wait-readout-post-delay.md
basis:
  - "repo@3d73c92af：實作前的 main"
  - "2026-11-21 使用者覆核與 FTF 調查工作檔未入庫，正文保留比較數字與裁決"
---

# Mux readout 的 post_delay 從五個光子衰減時間起步

## 結論

2026-11-21，使用者追認 herald 與 terminal 共用 `post_delay`，選擇在 guide 說明怎樣估起點，也讓啟用 ring-up 推導的 Mux 表單在 Open／Reset 給初值。初值是 `5 / (2π · κ)` µs，κ 是以 MHz 表示的半高全寬。數個腔共用等待時用最小的 κ。用該值試跑後，再用更長等待比較 herald 後名目 Xπ 的終端 e 比例，操作者據此選自己的設定。

## 為什麼不是 2 µs

[前次的 FTF 模擬調查](2026-11-21-herald-wait-readout-post-delay.md)只比過 0 µs 和 2 µs。使用者指出，依其經驗，五個光子衰減時間可能不到 100 ns；2 µs 並不是從線寬推導出的通用值。當時 FTF 的 R2 線寬約 1.2 MHz，五個光子衰減時間約 0.66 µs。2 µs 約等於 15 個光子衰減時間。若 guide 只列 0／2 µs，線寬較大時容易誤把微秒等級的等待當成通用值。前次用的是場的衰減時間，這次按使用者指定改用光子數的衰減時間，不能互換。

只改 guide 雖能解釋這個差異，從範本開始的操作者仍須手算。在 FIT 後代填可用更新的線寬，卻會覆蓋本次 Run 的設定，且操作者不能在 Run 前檢查。因此採用 Open／Reset 重用 ring-up 的線寬來源及公式，先顯示初值，讓操作者確認或修改。

## 範圍

有 readout 副本時，用已有的 κ 推導並保留較長的原值；全部缺 κ 就保留原值。新範本只有線寬齊全才推導，缺任何一筆則留 0 µs。不做新量測。FIT 不重算等待，寫回沿用 Run 捕捉的 module，保留 Run 前的手動編輯；初值改動也不會批次更改既有 library。這遵循[表單的簡單推導](../adr/0073-measure-form-derivation.md#自動推導點到為止)與[herald 同終端讀出共用設定](../adr/0093-acquisition-reduction-and-masks.md#herald-reset-與逐-shot-遮罩)的分工。

FTF 沒有比較 0.66 µs 與 2 µs 的翻轉比例，不能從該案例認定五個光子衰減時間足夠。[Two-qubit guide](../../zcu_lab/v2/two_qubit/guide.md#herald-reset-and-dedicated-heralded-entries)說明名目 Xπ 的驗證，[Mux onetone 指南](../../zcu_lab/v2/mux/onetone/guide.md#readout-defaults-without-a-slot)說明有無 slot 及線寬缺值時的初值和 FIT 行為，[mux 表單程式](../../zcu_lab/v2/support/measure/mux_forms.py)定義 Open／Reset 的初值來源及保留條件。原始覆核與 FTF 調查工作檔未入庫。
