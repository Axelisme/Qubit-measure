---
date: 2026-11-21
status: superseded
superseded_by: 2026-11-23-curated-wall-time-scenes.md
related:
  - ../adr/0067-gui-application.md
  - ../adr/0072-module-boundaries.md
  - ../adr/0078-evolution-module-boundary.md
  - ../../tools/README.md
  - 2026-11-21-experiment-run-wall-time.md
basis:
  repo_commit: f8c537af1f3424d62cb7ee3cb47f65acfdfb8bfd
  external_sources: none
---

# 牆鐘報表的 guide 與輸入（全表稽核已取代）

## 結論

當時由 adapter 的公開唯讀屬性交付已宣告的 guide 路徑，牆鐘工具把全 adapter 的宣告和目錄掃到的 guide 檔案比對，不核對 Markdown 內容。工具分檔保存校準 point、FTF 設定和表單覆寫，只跑到 Run 終態，不執行 Analyze 或 Save。後來[手選場景的裁定](2026-11-23-curated-wall-time-scenes.md)移除牆鐘工具中的 guide 稽核，只核對選定場景的 adapter；adapter 的 guide 路徑與 GUI 讀 guide 不因此變更。

## 為什麼不猜 guide 檔名

單一 tracer 原來手填路徑。擴到全 adapter 時，同一目錄可能有 `guide.md` 和 `guide_heralded.md`；光讀 `guide()` 的文字不能辨認檔名。當時盤點有 18 個 adapter 不符合 `<key>/guide.md` 的慣例；按 key 猜再維護例外表，搬檔就要改第二份宣告。Designer 11-21 代裁由 adapter 公開原宣告值，使用者同日批次覆核接受。宣告缺值、檔案不在盤點中、檔案無 adapter 宣告，分開報。原 `guide()` 仍讀呈現用的 Markdown，Run 不需要開這些文件。這也保持 tools 只經 assembly 讀 lab 宣告的分工，沒有重組 lab 內部配置。

## 固定的是哪個工作點，計時停在哪裡

載入 point 只會換表單來源，不會設定虛擬電流。若用 0 A 起跑，校準 pulse 和 carrier 就在不同工作點執行。當時工具的 FTF 副本把起始電流設成校準時的 F1 156.63 µA、F2 83.34 µA、coupler 0 µA，模型係數不改。校準來自 2026-11-20 的 FTF CZ 模擬，原始工作檔未入庫；當時盤點實作 `43689f7f9` 的 `tools/data/experiment_wall_time/ftf-settings.yaml` 記電流來源，`overrides.json` 記覆寫的依據。當時覆寫 twotone／mux 的 Ramsey 掃描時間、步數和 detune，以及 Echo 掃描時間（twotone 另覆寫 `detune_ratio`）。[現行 工具專題〈實驗 Run 牆鐘〉](../../tools/simulation-run.md#實驗-run-牆鐘)記手選場景的設定，不是當時批次的快照。

Designer 11-21 另定只走原 Controller Run 到終態，不加 Analyze，也不留一欄固定寫「未執行」。Analyze 是另一個指令；若有 Run 紀錄或使用者回報指出也在等待路徑上，另量，不併入 Run。首版 T2 衰減估值來自短窗診斷，不能當精度驗收或持久校準。

首版記錄的三分鐘指標是 Run 牆鐘；使用者當天澄清應量[模擬器核心](2026-11-21-simulator-core-time.md)，沒有更動 guide、固定輸入或不做 Analyze 的安排。[ADR-0067〈Adapter capability 與事件〉](../adr/0067-gui-application.md#adapter-capability-與事件)記宣告歸屬，現行[牆鐘工具說明](../../tools/simulation-run.md#實驗-run-牆鐘)記計時邊界。
