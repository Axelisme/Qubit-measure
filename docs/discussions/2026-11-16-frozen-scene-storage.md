---
date: 2026-11-16
status: active
superseded_by: null
related:
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - 2026-11-16-frozen-simulator-inputs.md
  - 2026-11-14-family-pareto-remeasurement.md
  - ../../tools/README.md
  - ../../tools/data/family_pareto/README.md
basis:
  repo_commit: c82f24522e8009defb7567a17abffe677a85821e
  external_sources: none
---

# 凍結場景改存跨 worktree 快取（共用場景庫另有入庫例外）

## 結論

使用者 2026-11-16 選擇每筆凍結場景各存一個 gzip，放在同一個 repo 的 worktree 能共用的快取。包括 730 bytes 的 synthetic 場景在內，數值都不入庫。Git 只留下 synthetic、real 兩份清單，以名稱和 physical、oracle、metadata hash 釘住選用的場景。重建不符就停，只有明確更新清單才改變選用的身份。12-11 的使用者裁定取代「全部數值不入庫」的範圍：Pareto 共用特徵場景庫的數值檔改入庫，其他凍結數值仍留快取，見 [ADR-0072〈使用者空間的依賴原則〉的例外](../adr/0072-module-boundaries.md#使用者空間的依賴原則)。

## 問題

「檔案大就請不要入庫，用類似快取的方式來減少重複計算，記得考慮跨worktree也能復用的方案」是使用者當時給的限制。兩包 gzip 在同一個改 28 檔的 commit 加入；若直接落地，只刪 tip 仍會留下 Git 歷史中的資料，故存放方式得在落地前決定。

本文以 `c82f24522` 為 repo 基準。遷移前的容量盤點中，兩個 gzip 合計 10,374,837 bytes：18 筆 real 為 10,374,107 bytes，一筆 synthetic 為 730 bytes。解壓後的 physical 合計 51,819,897 bytes，real 為 51,818,118、synthetic 為 1,779。Metadata 分別為 328,967 與 79 bytes，real 最大單筆 45,185 bytes。19 筆的 physical hash 與 oracle hash 各自全不相同。這是檔案容量盤點，不是重建耗時。

| 做法 | 當時沒有採用的原因 |
| --- | --- |
| 保留兩個入庫 gzip，或去重後入庫 | 都違反數值不入庫的限制，去重只會延緩成長；共用包絡表還會改格式、hash、reference key，須重算參考解。 |
| Physical 與 metadata 拆 blob，以內容定址 | 同物理不同名可以省空間，但當時沒有可共享的 physical，須多維護一種格式卻無收益。 |
| 兩個 bundle 原封移入快取 | 改一筆就得重寫整包，不同場景集合仍不能共用個別資料。 |
| 改用跨 clone 的使用者快取 | 超出當時的跨 worktree 需求，和 repo 的參考解快取分開，刪 repo 不會刪它。 |
| 量測遇缺檔自行建構 | 把 program／simulators 依賴與建構成本帶回 consumer，無法保證量測前只讀資料。 |

每筆各存一檔可沿用原容器，只改動一筆時也不必重寫全包。當時估計增加約 50–80 行及測試，約為拆 blob 的一半。改名或 metadata 變動時會重存該筆 physical，當時這些變動罕見，因此接受代價。

## 遷移、重建與查找

首次遷移直接搬既有 payload，沒有重建模型或重算參考解；三個 hash、point order 和 reference key 都保留。舊 gzip 沒進落地歷史，後續 checkout 接乾淨 base。[原凍結討論](2026-11-16-frozen-simulator-inputs.md)保留原容器與仍沿用的數值交接。一次舊建構共 19 筆、約 8.9 秒，使用 4 CPU 且四個 native thread 變數均設為 1。這是舊單一 manifest、dirty tree 的總耗時；本文沒有記精確的 checkout。不能用它驗收兩份新清單的冷重建，後者當時仍待運算授權。

當時比照 repo 參考解與 [Ratchet 段內的 Full Pyright 共用快取](../../tools/README.md#ratchet-比較與-exit-code) 用 Git common-dir，允許顯式覆寫快取位置，payload 逐檔原子發布。場景讀端遇缺檔就停，不仿 ratchet miss 時重算。不同於 Numba 編譯產物或測試隔離的需求，場景要跨 worktree 共用。[當時重測碰到的浮點差異](2026-11-14-family-pareto-remeasurement.md#原本為何將凍結和量測放同一命令) 記 native thread 設定改變浮點末位的觀察。若遺失快取且不能逐位重現，producer 要先停；要改釘住身份得明確更新清單，再重算受影響的 reference。當時保留容器 owner、metadata 不透明與 solver 顯式配對，撤回舊數值入庫與大小上限；本文沒有記原上限值。若有大量同物理異名場景才再比較拆 blob，需跨 clone 時才再比較使用者層級快取。

[Tools README〈Freeze numeric scenes〉](../../tools/README.md#freeze-numeric-scenes) 列共用位置和重產指令；[場景清單 README](../../tools/data/family_pareto/README.md) 記單檔命名，區分現行入庫場景庫與歷史快取。當時格式讀寫留給只收顯式路徑的 `simulate`，Git 位置由 tools 解析；consumer 缺檔只提示入庫的 producer；量測不 import `program`、`simulators` 或 `tests`，不建場景或求解。現行分工見 [ADR-0072〈使用者空間的依賴原則〉與〈開發工具的數值交接〉](../adr/0072-module-boundaries.md#使用者空間的依賴原則)；codec 與 reference key 見 [ADR-0096〈凍結數值輸入與參考解交接〉](../adr/0096-simulation-validation.md#凍結數值輸入與參考解交接)。原調查、提案與挑戰工作檔未入庫。
