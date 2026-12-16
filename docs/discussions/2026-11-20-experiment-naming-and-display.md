---
date: 2026-11-20
status: active
superseded_by: null
related:
  - 2026-11-24-registry-key-paths.md#結論
basis:
  repo:
    light/n1-two-qubit-display: 6536e2d32
---

# v2 命名先定顯示名稱，第一批只改 two_qubit 圖與首標

## 結論

使用者 2026-11-19 選擇全 v2 共用分類，按 family 分批。先定看得到的名稱，再對應目錄、registry key、GUI、cfg 與 MCP；tab ID 和預設 Run 檔名由 key 推出。第一批只對齊 `two_qubit` 的 Live／Analyze 和 guide 首標，不改 key、tag、cfg、Result 或分析數值。使用者 11-20 授權 agent 代裁設計並推進，不必再逐項詢問；agent 選定這個範圍，使用者同日覆核。

## 為什麼先改圖

`mux` 按讀出方式分組，`two_qubit` 按 qubit 數，`mist` 按物理現象；各 family 自定分類會延續混用。另一方面，全 v2 一次改名會同時碰到存檔識別和 cfg 版本。第一批的 18 個 key 原已和存檔 tag 相同，圖和 guide 也不牽動持久資料。9 個普通版保留描述性首標，9 個 heralded 版用 Heralded 接普通版首標。

使用者也指出 Live 和 Analyze 差異太大。整個 v2 的盤點發現 22 對 Live 已關格線而 Analyze 沒關，不限第一批。各實驗分開繪製兩處，前端不替它們對齊。當時統一排版、標記、顏色和格線，把既有同量同軸的量測圖移到 Analyze 第一張，沒有就補一張；其他診斷保留，不改共用繪圖預設。若讓 Live 跟著原 Analyze 首圖，量測中的圖可能改畫擬合或另一診斷量；若讓所有 Analyze 圖跟 Live，又會失去診斷。Local Z 因此把 X／Y 量測圖提到相位診斷之前。只有原來把多條線疊畫的二維 chevron 和 constructive phase（含 heralded）反向把 Live 改成既有的 Analyze 熱圖，兩個掃描量直接作座標，不改量測量、結果或擬合。現行[圖型與格線 R8](../../zcu_lab/v2/figure-style.md#r8圖型對應資料)和 [Live／Analyze 一致性 R9](../../zcu_lab/v2/figure-style.md#r9liveplot-與-analyze-盡量一致)分開查。

未入庫的程式碼盤點不是畫面比較。第一批另用 CPU FTF 對 18 個 key 跑 Run 和 Analyze，沒有開 GUI 或接實機。五個 heralded 個案剪枝後重試成功；剪枝只用來看圖，不作校準。逐張核對了軸標、單位、格線、marker、擬合線、colormap 和 Analyze 首圖，原始 probe 未入庫。

## 改實驗 cfg 名稱時怎麼處理舊 Run

風格指南原本不為命名一致性改既有 cfg 名，同義欄位因而會繼續用不同名字。使用者准許為一致改名，但不留 alias 或遷移。沿用 Local Z 把 `gate_counts` 改成 `gate_count` 的先例：實驗欄位改名升 major，舊 cfg 明確標成不可用。若當成同 major 的小改動，Load 可能忽略舊 key 而套新預設。若 tag 與結果仍相容，舊 Run 保留 Result 與 metadata。[ADR-0063〈歷史 Load 與 cfg 版本〉](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)記現行相容規則。

## 下一批尚未處理什麼

後續要逐 family 定名稱和舊檔處置，解決 key 與 tag 不同、或多個 key 共用 tag 的情況。盤點時有 33 個 key 與 tag 不同，重複 tag 出現在 singleshot tone 掃描和 twotone zigzag 掃描。當時 [Registry 的 adapter 配對](../../lib/zcu_tools/gui/app/measure/registry.py)先找相同 key，再以 tag 找；同 tag 多個候選會報歧義，改 tag 也可能讓舊 Run 找不到 adapter。不能當成只改顯示文字。[後來的目錄與 key 對應](2026-11-24-registry-key-paths.md#結論)不是這批 18 個入口的對照表；再後來，[偏離命名慣例只告警](2026-11-24-registry-key-paths.md#後記改為命名慣例)。
