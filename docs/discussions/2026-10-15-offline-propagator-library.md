---
date: 2026-10-15
status: superseded
superseded_by: docs/discussions/2026-10-16-ftf-simulation-speedup.md
related:
  - docs/adr/draft/simulation-environments.md
  - docs/discussions/2026-10-13-simulation-environment-ftf-preset.md
basis:
  - "repo@57f3370d3e24301b7554bf90ef8180f20c9c6b23，文件整理時HEAD；研究來源與既有未提交文件不在此commit內"
  - "本機研究產物截至2026-10-15；Python 3.13.11、NumPy 2.4.6、SciPy 1.17.1、Numba 0.65.1、scqubits 4.3.1"
  - "既有GPU CZ研究：Linux Intel Arc、OpenCL、driver 26.35.39758、FP64；本輪未新增外部資料調查"
---

# 離線建庫與插值重用（已取代）

## 結論

2026-10-15，使用者選擇離線預建傳播子檔案，模擬時載入及插值。一輪使用中的 simulation YAML 通常不改，可跨掃描攤建庫成本。當時有 CPU 建表與插值原型，正式載入未驗證；GPU 平行建庫仍是提案。10-16，使用者指出 FTF 一定有耗散，除非找到支援耗散的算法，否則可以刪離線 U 表。使用者後來同意移除離線 U 表及 exact density record；[FTF 模擬加速的 runtime 路線](2026-10-16-ftf-simulation-speedup.md)用按需建立、含耗散的常數 flux 傳播子處理平頂段：當時採 flux 值量化與 secular 解析演化，gate 段改用 runtime 分段快取。刪除排在原模擬環境工作收票之後，模擬環境 ADR 也要同步更新；表的依賴與失效規則由它決定，不由這篇原型紀錄另訂。當時的重算式重播方向後續也變更，見[模擬環境草稿〈分段引擎與 debug capture〉](../adr/draft/simulation-environments.md#分段引擎與-debug-capture)。

## 當時如何分段與重用

在[前案的 two-qubit gate 與每點成本目標](2026-10-13-simulation-environment-ftf-preset.md)下，這次比較如何重用演化，包含取得 gate 參數的前置量測。每點積分會重複工作，預先算完所有 amplitude、frequency、phase 與波形又太貴。試驗先後涵蓋標準 pulse、振幅插值、相位接續、雙路振幅和短平台頻率重用。原型對選定範圍建表後在記憶體求值，雖已輸出 NPZ，未驗證正式載入及快取管理。

分段時仍按連續 envelope 與 carrier 細步積分，每段存一個演化矩陣，不把包絡變成階梯。不能在邊界任意重設相位或態；分段耗散的誤差與插值誤差分開。固定 YAML 也不保證逐 round 的實際 flux 相同。磁碟插值表能求新設定，exact 快取只重用完全相同條件，兩者都不重用獨立 shot 的隨機結果。

相比每次重建、首用建整表或逐點 lazy 累積，使用者選擇離線建表，分開揭露建庫、首次載入與 warm 求值。Tensor 插值需要指定完整格點，但不必先建所有表。可按 pulse family 或區塊建小表，也可保存部分格點再續做；逐點 lazy、adaptive refinement 和區塊接縫當時未驗，不能沿用完整表的精度。嘗試直接以兩個完整單路 U 合成雙路解，已有比較的 population 差約 `9.51e-4`，不支持替代。

## CPU 原型的精度和成本

數字來自截至 10-15 的本機研究。`57f3370d3` 是整理本文的 tracked 基準，不包含研究檔；本文沒有記各輪量測 commit，最新完整 spectroscopy 也未補專屬 manifest。

- 雙振幅插值用相同時間積分步長。四階 25 個直接格點、係數 3.91 MiB；六階 49 點、7.66 MiB。階數是插值階數；density 與 bath 成本不變，不能推定整段 warm 也快兩倍，當時沒有公平的分階計時。四階跑 512 個 LO-reset 雙路 pulse，population 最大絕對差 `2.65e-7`，trace 偏離 `7.49e-7`。Agent 初判略超保守的 population 研究門檻，使用者要求比較相對誤差與成本。相對於 0 至 1 的滿刻度，差值是 0.265 ppm，實際 population 的相對差仍需相應分母，尤其是近零 leakage；原始逐項參考值未保存。不能把絕對誤差當 gate infidelity，四階仍是候選，沒有正式採用或排除，研究門檻不能當產品規格，應看 frequency、π amplitude、RB／gate 參數偏差及成本。
- 弱 spectroscopy 的 Q1 振幅 0.002 GHz、平台 1,000 ns、兩個 20 ns sin² 邊緣、frequency 範圍 ±3 MHz，係數約 5.625 MiB。三組新 frequency／phase 對直接解的最大 U 元素差約 `6.25e-9`，population 差約 `3.03e-10`。CPU 建庫約 63 秒，warm 約 9 ms／點，含一個 thermal 初態演化、耗散和十個 population effects，不含載入、GUI、I/Q、抽樣或 packing。載入當時沒量。
- 把同一次 build 與 warm 分項攤回 25／81 點，估每點 2.53／0.787 秒；加初始化和 JIT，為 2.75／0.857 秒；再加三組直接驗證，是 7.32／2.27 秒。這三對是加總，不是獨立 cold-start 實測，也不是完整 acquire 驗收。

## 為什麼 GPU 先放在離線格點

較早的 FP64 GPU CZ 試驗在 Linux Intel Arc OpenCL 上，81 個設定整批約 11.106 秒、攤每設定 0.13711 秒，同場 CPU 2 workers 為 0.23517 秒／設定，GPU 約快 1.72 倍。這是批次演化，不是建庫或單點延遲；準備、分析和 I/Q 仍有 CPU 成本，當時沒有可報的 utilization 或 occupancy 百分比。另一個長平頂比較，GPU 全程逐步積分輸給 CPU 週期重用。這支持先減重複工作再選硬體，不排除還沒實作的 GPU 分段重用，也不能把 1.72 倍套到離線建庫。當時提議 GPU 批次建立彼此獨立的格點；最近幾輪實際建表與插值都在 CPU，GPU 常駐表、跨設定或初態的批次演化與傳輸成本未驗。

## 被接替前還沒解的問題

表格式、模型身分與完整性、版本、缺表行為、分區、4 GB 快取在 host／GPU 的歸算及淘汰策略都未定。NPZ 只是研究格式。GPU 建庫應在相同格點及精度和 CPU 比，另記傳輸、初次編譯、峰值記憶體。雙路幅頻相覆蓋、更大基底、長 continuous-phase 序列和動態 flux 尚有缺口，固定 DC 表不能拿來宣稱支援 flux pulse 或任意 waveform。當時研究已暫停，這次只整理文件，沒有授權重啟研究或改正式程式。原始報告、JSON、NPZ 與 manifest 未入庫，本文不代替它們。
