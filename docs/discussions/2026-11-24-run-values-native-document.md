---
date: 2026-11-24
status: active
superseded_by: null
related:
  - ../adr/0063-persistence-ownership.md
  - ../adr/0080-datafile-generic-container.md
  - 2026-11-24-cz-optimize-native-labber-format.md
basis:
  repo: 234bf075f043c1cb4e663ff9bf1686ad9772e1ac
  candidate: 6a3ea9e2d2c0d77b6eaff386753d95fc21605c55
  external: null
---

# Run 時固定值另存 Native 文件

## 結論

使用者 2026-11-24 裁定在 `data.h5` 內另設 `docs/run_values`，保存 Run 才確定而不隨格點變的值。Experiment 宣告欄位與單位，透過同一 codec 還原 typed Result。使用者授權 designer 決定缺值處理：缺文件按缺欄處理，選填欄未知、必填欄拒讀，不查舊變數。2026-12-29 起，Native major 4 改用具名陣列保存固定值。這裡的文件格式只適用於舊版離線匯入。詳見 [ADR-0063〈Run 時固定值〉](../adr/0063-persistence-ownership.md#run-時固定值)。

## 為什麼不放 cfg、量測變數或 metadata

Mux Echo／Ramsey 的實際 detune 隨 Tone、不隨 delay；舊做法把它和從 cfg 複製的 carrier 存成量測變數，單 qubit Echo／Ramsey 則沒有把實際 detune 存下來。CZ 起點時長只描述一次 Run，不屬於 evaluation 軸，原同名資產也可能已搬移或換樣本。使用者只想找 `data.h5`：可用 Load 看，遇不相容格式才讓 agent 解析。

- 若真的讀回裝置設定，applied cfg 可沿用 cfg 欄位比較請求值和實值。但 detune 是估值，不該混進輸入；CZ 時長也沒有對應 cfg 路徑。
- 量測變數可直接保存單位、dtype 與 Tone 軸，但沒有哪個 CZ 變數負責整次 Run 共用的起點時長。輔助座標能對 Tone，也不適合表達這個純量；公開變數屬性或輔助座標還要改通用 reader。
- `docs/metadata` 可放自訂 key 而不擴標準欄，但只讀 Run 身分的 caller 不需要實驗欄位，兩份契約也不必同步演進。根屬性夠放純量，向量則需另定表示。不透明 `groups` 能存大陣列，為短向量另維護 HDF5 codec 不划算。新增命名空間會擴通用格式。另存檔可獨立演進，卻容易在搬移時漏帶。
- 同檔獨立 JSON 用既有容器介面就能存純量和短向量，datafile 不解釋實驗欄位。這不是把 Run 固定值當成可選量測變數；[ADR-0063 的 Native／Labber 分工](../adr/0063-persistence-ownership.md#歷史-load-與-cfg-版本)另定量測變數的驗證和匯出選集。

## 缺值、版本和遷移

缺文件一律拒讀會讓現有 Echo／Ramsey 即使不需實際 detune 也不能 Load 擬合；到舊 `vars/actual_detunes` 找又要加逐實驗相容分支。Designer 採同一條缺欄規則，原檔仍可另查，不重寫，也不在正常 Load 加 Labber fallback。[CZ 舊欄位切換](2026-11-24-cz-optimize-native-labber-format.md)拒讀的是當時僅有模擬測試檔的格式，不套到有實機檔的 Echo／Ramsey。

共用 v1 用整數版本，條目的 `unit` 和 `value` 放一起，避免版本鍵與欄名碰撞或兩張表的 key 不一致；未知用 JSON `null`，不寫 NaN 或可能是真值的 0。借 cfg／Container 或分 leaf 版本會把不同讀者的改動綁在一起，或失去共用版本。同版只驗宣告欄，typed 重存不保留陌生欄，免得另外保存原文並處理衝突。

四個離線 importer 只採有證據的歷史值。Mux 沿用 typed 整數 Tone 映射按原序比對，不拿裸浮點拒絕近整數，也不接受重排。Carrier log 仍驗形狀、有限值與 Tone；與 cfg 不同不拒匯、不覆寫 cfg。單 qubit 舊 log 沒存 detune 就寫 `null`。這會新增固定值文件、移除 mux 兩個舊 Native 變數，與 [MIST 同版等價](2026-11-23-mist-legacy-labber-equivalence.md)不同；新舊 writer 不共用原 profile revision 的 manifest。

## 依據與邊界

使用者 2026-11-24 追認 liaison 依授權代答的 v1 和離線 writer 取捨。歷史 carrier 與原 cfg 不同時，Mux Ramsey 頻率建議基準可能和舊畫面不同。當時不改 workflow aggregate 或選集，若要存大量陣列，再評估表示方式，不沿用 v1 短向量的假設。作者接縫見 [experiment 文件](../../lib/zcu_tools/experiment/README.md#實驗介面與資料)，盤上 JSON 讀寫見 `encode_run_values`／[`decode_run_values`](../../migrations/run_values.py)（當時在 `lib/zcu_tools/experiment/run_values.py`，通用 writer 已刪除），離線輸入與寫入邊界見[遷移說明](../../migrations/README.md#legacy-resultdatabase--native-storage)。原調查與裁定工作檔未入庫。
