---
date: 2026-11-23
status: active
superseded_by: null
related:
  - zcu_lab/v2/README.md
  - docs/discussions/2026-11-20-heralded-experiment-pruning.md
basis: 8cd18afcda65bba24a81f0b7e6c03b8e7f56e613
---

# 以準備後的 herald 分支量條件頻譜

## 結論

2026-11-23，使用者同意新增獨立的 heralded conditional spectroscopy。先打四種名目 I／Xπ 準備，再以 mux herald 將讀數分類為 gg、ge、eg、ee。按 herald 當下的實測類別畫終端 P(e) 頻譜，不聯合擬合。一般條件頻譜的行為與存檔格式不變。

使用者 2026-12-20 裁定取代其中的序列、分組和訊號，保留獨立入口。現在先讀 herald，等待後輪替 II、IX、XI、XX 四種 X mask，按 herald ⊕ mask 分組，畫雙 Xπ 後的終端聯合機率，每組各擬合一個谷。現行做法見[指南](../../zcu_lab/v2/two_qubit/conditional_spectroscopy_heralded/guide.md)。

## 為什麼把 herald 放在 Xπ 後

[一般條件頻譜](../../zcu_lab/v2/two_qubit/conditional_spectroscopy/guide.md)若選 gg herald，先篩選，再用 Xπ 做其他準備。半磁通點的熱布居會降低 gg 保留率。Xπ 即使沒把 qubit 轉到預定態，shot 仍列在名目準備分支。使用者要求依實測 gg／ge／eg／ee 分類，也要求保留 π pulse 準備，目的是讓分類比例不受熱布居影響；順序是先打 Xπ，然後才讀 herald。

獨立入口的四種名目準備各嘗試同樣多的 shots，將熱布居分配到不同類別，再保存 herald 與終端聯合計數。Xπ 誤差會影響各類留下幾發，卻不決定 shot 歸到哪類。若只 herald 而不先用 Xπ 平衡，各類保留發數仍隨熱布居變；若在 Xπ 前 herald，就無法按準備後的態分組。若維持原狀、不做獨立入口，就得提高嘗試數彌補 gg 篩掉的 shots；若在同一入口加模式，同一 tag 就要兼收 9 類及 81 類資料，Analyze 也得有兩條路。

這成為[當時只為共用參數保留入口的規則](2026-11-20-heralded-experiment-pruning.md)的例外。RB、conditional phase 當時保留入口是為了估同一個參數；條件頻譜要的是分別觀察四個條件。當時把兩個判準都記進 Two-qubit 實驗清單。單純篩初態仍用 herald reset。

## 能從圖上讀到什麼

從峰谷找候選 RF，不辨識單一高能階，也不擬合峰位或寫回。準備 × herald 診斷顯示各類的 shot 比例，既不是態純度，也不是 gate fidelity。實測比例不保證各為四分之一。原始決策工作檔未入庫。

## 後記（2026-11-24）

入口搬到 `heralded/conditional_spectroscopy`，原 Native tag 和 schema 保留。現行入口與 tag 同名，序列與讀圖見[指南](../../zcu_lab/v2/two_qubit/conditional_spectroscopy_heralded/guide.md)。當時準備在前、按實測類別分組的做法不變，後來的取代見〈結論〉。保存多類改為[獨立 heralded 家族的通則](2026-11-24-heralded-family.md)，不再是共用擬合的例外。
