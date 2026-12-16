---
date: 2026-11-20
status: active
superseded_by: null
related:
  - ../adr/0008-cfg-editor-session.md
  - 2026-11-20-in-memory-arb-waveforms.md
  - ../../lib/zcu_tools/resources/waveform_assets.md
basis:
  repo: a987118b6
  external: none
---

# 用 writeback 發布 CZ 的 arb 資產

## 結論

使用者 2026-11-19 同意由 GUI 與 MCP 共用 writeback 發布 CZ 任意波形資產。Analyze 只提候選；Apply 先發布 entry 內不覆寫的資產，再寫引用它的 library。當時的同一批提案讓 `cz_f1`、`cz_f2` 用同一份最佳樣本，也把這次選出的 local Z 角度寫回 coupler 參數。資產由 entry 的 global 與各 point 共用。

發布順序見 [ADR-0008〈Writeback proposal 與提交〉](../adr/0008-cfg-editor-session.md#writeback-proposal-與提交)。使用者 2026-12-11 只撤除原先的 [Apply 引用預檢](../adr/0008-cfg-editor-session.md#arb-引用只在解析波形時檢查)，不改發布決定。

## 為什麼另做發布提案

當時寫回只能寫 library 引用，不能發布它指向的 NPZ。GUI 的 arb 編輯只能編公式，MCP 沒有發布原始樣本的入口。讓 Analyze 直接寫 NPZ、writeback 只改引用，不必擴充 Apply；但就算不接受引用，也會留下檔案。使用者說 recipe 寫檔也可以，但這個案例要讓 GUI 和 MCP 都能預覽並接受同一類提案，故不走只有 MCP 的 recipe 路徑；這不是一般性的 recipe 寫檔禁令。

當時方案新增 `ArbAssetWriteback`。不同於 [range_find 可覆寫既有參數](2026-11-16-range-find-writeback-upsert.md)，這個動作不能覆寫既有資產。同 key、同 time／I／Q 視為已存在；同 key 樣本不同則整個資產組不寫，後續組也不提交，因別的 module 可能正在引用舊資產。Library 後續寫入失敗不移除已發布資產，同樣本可重提。同名比較與 I/O 失敗的處理見[資產文件的 `publish_batch`](../../lib/zcu_tools/resources/waveform_assets.md)；[候選試播](2026-11-20-in-memory-arb-waveforms.md#結論)不經這個發布流程。

## 代裁與追認

使用者 2026-11-20 授權 agent 繼續代裁設計及推進此任務，不必逐項先問。Agent 同日代裁兩項細節，使用者 2026-11-20 追認：

- Apply 在送出 accepted 前，檢查已選 module 沿作用中 library 能解析到的 arb key，要求 key 已有於作用中 entry，或同份 draft 有已選發布提案。找不到資產就在追加 accepted 前報出提案與 key。找不到 library child 不在這一步加錯；後提交的 draft 也不能替先提交的 draft 補 key。後來只取代這項預檢。
- CZ 優化以 `cz_opt_` 加樣本 hash 前 12 個十六進位字元為 key；[全零 Q 的裁定](2026-11-20-in-memory-arb-waveforms.md#全零-q)說明樣本雜湊如何看待省略 Q。同樣本可重用；短 hash 撞名也得比完整樣本，不覆寫。

## 當時未驗與依據

使用者 2026-11-19 希望最後把量測流程決策樹整理進知識庫供審閱，也提醒實機 single-shot 品質可能遠低於模擬；低 SNR 的量測選法待實機或低 SNR 模擬驗證。設計比較與原始工作檔未入庫。
